"""Run upstream Basic Pitch audio inference twice per WAV and score saved MIDI."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path
import runpy
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
REVISION = '9991303bba609a3b93089d13ec80d1d495083596'
MODEL_SHA256 = '2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(parsed, moving, held, glide) -> dict[str, Any]:
    # The independent reader asserts a constant 120 BPM and 220 PPQ.
    ticks_per_second = 440
    by_key = defaultdict(deque)
    for pitch, channel, tick in parsed['off']:
        by_key[pitch, channel].append(tick)
    notes = []
    for pitch, channel, start in parsed['on']:
        end = by_key[pitch, channel].popleft()
        assert end > start
        notes.append(dict(pitch=pitch, channel=channel, on_tick=start, off_tick=end,
                          on_s=start / ticks_per_second, off_s=end / ticks_per_second))
    assert not any(by_key.values())
    window = [ceil(glide[key] * ticks_per_second) for key in ('start_s', 'end_s')]
    moving_notes = [n for n in notes if n['pitch'] == moving['pitch']]
    held_notes = [n for n in notes if n['pitch'] == held['pitch']]

    def spans(other_notes):
        result = []
        for note in moving_notes:
            for other in other_notes:
                lo = max(window[0], note['on_tick'], other['on_tick'])
                hi = min(window[1], note['off_tick'], other['off_tick'])
                if lo < hi:
                    result.append((note['channel'], lo, hi))
        return sorted(set(result))

    def wheel_summary(intervals):
        eligible = [(ch, tick, val) for ch, tick, val in parsed['wheel']
                    if any(ch == c and lo <= tick < hi for c, lo, hi in intervals)]
        nonzero = [(ch, tick, val) for ch, tick, val in eligible if val]
        peak = min(nonzero, key=lambda e: (-abs(e[2]), e[1], e[0])) if nonzero else None
        return dict(intervals_channel_start_end_ticks=intervals, wheel_count=len(eligible),
                    nonzero_count=len(nonzero), signed_value_counts=dict(sorted(Counter(v for _, _, v in nonzero).items())),
                    peak=None if peak is None else dict(channel=peak[0], tick=peak[1],
                         seconds=peak[1] / ticks_per_second, signed_value=peak[2],
                         sign_matches_intended=peak[2] * glide['semitones'] > 0))

    return dict(notes=notes, source_glide_ticks=window, moving_identity_present=bool(moving_notes),
                held_identity_present=bool(held_notes), moving=wheel_summary(spans(moving_notes)),
                intended_overlap=wheel_summary(spans(held_notes)), total_wheel_count=len(parsed['wheel']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    git = ['git', '-C', str(upstream)]
    revision = subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip()
    assert revision == REVISION, revision
    subprocess.run(git + ['diff', '--quiet', 'HEAD', '--', 'basic_pitch'], check=True)
    model_path = upstream / 'basic_pitch/saved_models/icassp_2022/nmp.onnx'
    assert sha256(model_path) == MODEL_SHA256
    fixture = runpy.run_path(str(ROOT / 'basic-pitch-audio-fixture.py'))
    read_midi = runpy.run_path(str(ROOT / 'basic-pitch-bend-check.py'))['read_midi']
    sys.path.insert(0, str(upstream))
    from basic_pitch import inference
    assert Path(inference.__file__).resolve() == upstream / 'basic_pitch/inference.py'
    model = inference.Model(model_path)
    assert model.model_type == model.MODEL_TYPES.ONNX
    assert model.model.get_providers() == ['CPUExecutionProvider']
    trials: dict[str, dict[str, Any]] = {}
    results = dict(basic_pitch_version='0.4.0', revision=revision, model=str(model_path.relative_to(upstream)),
                   model_sha256=MODEL_SHA256, providers=model.model.get_providers(), python=sys.version.split()[0],
                   packages={p: version(p) for p in ('librosa', 'numpy', 'onnxruntime', 'pretty-midi', 'mido', 'music21')},
                   source=dict(moving=fixture['MOVING'], held=fixture['HELD'], glide=fixture['GLIDE'],
                               mono_pcm_bits=16, sample_rate=fixture['RATE'], duration_s=fixture['DURATION']),
                   midi=dict(format=1, ticks_per_quarter=220, tempo_bpm=120, channel_base=0),
                   scoring='Source glide & matching note intervals are half-open; ties by earliest tick. Control requires positive peaks in both modes.',
                   trials=trials)
    for name, wav in fixture['generate'](args.output).items():
        trial: dict[str, Any] = dict(wav_sha256=sha256(wav))
        trials[name] = trial
        baseline = None
        for mode, kwargs in [('default', {}), ('multiple', {'multiple_pitch_bends': True})]:
            output, midi, events = inference.predict(wav, model, **kwargs)
            path = args.output / f'{name}-{mode}.mid'
            midi.write(str(path))
            trial[mode] = score(read_midi(path), fixture['MOVING'], fixture['HELD'], fixture['GLIDE'])
            trial[mode]['midi_sha256'] = sha256(path)
            trial[mode]['inferred_notes'] = [dict(pitch=int(p), on_s=float(s), off_s=float(e),
                contour_bin_counts=dict(sorted(Counter(map(int, bends or [])).items())))
                for s, e, p, _, bends in events]
            if mode == 'default':
                baseline = output
            else:
                assert baseline is not None
                assert output.keys() == baseline.keys()
                assert all(np.array_equal(output[k], baseline[k]) for k in output)
                assert trial[mode]['inferred_notes'] == trial['default']['inferred_notes']
                trial['identical_inference_and_pre_export_notes'] = True
    control = trials['isolated']
    control_passed = all((control[m]['moving']['peak'] or {}).get('sign_matches_intended', False)
                         for m in ('default', 'multiple'))
    overlap = trials['overlap']
    pair = overlap['multiple']['intended_overlap']
    if not overlap['multiple']['moving_identity_present'] or not overlap['multiple']['held_identity_present']:
        outcome = 'missing intended note identity'
    elif not pair['intervals_channel_start_end_ticks']:
        outcome = 'no intended overlap during source glide'
    elif pair['peak'] is None:
        outcome = 'no nonzero opt-in bend during intended overlap'
    elif not pair['peak']['sign_matches_intended']:
        outcome = 'opt-in signed peak has wrong sign'
    elif overlap['default']['intended_overlap']['nonzero_count']:
        outcome = 'nonzero default bend also present during intended overlap'
    else:
        outcome = 'sign-correct opt-in bend absent from default during intended overlap'
    results['verdict'] = dict(isolated_control_passed=control_passed, overlap_outcome=outcome,
                              hypothesis_met=control_passed and outcome.startswith('sign-correct'))
    (args.output / 'basic-pitch-audio-results.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results['verdict']))


if __name__ == '__main__':
    main()
