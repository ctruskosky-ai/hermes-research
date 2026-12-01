"""IR-04: serialize real Spotify Basic Pitch exports; read with independent music21."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import runpy
import subprocess
import sys

from music21 import midi

REVISION = '9991303bba609a3b93089d13ec80d1d495083596'
FIXTURE = [
    (0.125, 0.625, 60, 0.75, [0, 1, 0]),
    (1.000, 2.000, 64, 0.75, [0, 2, 0]),
    (1.250, 2.250, 67, 0.75, [0, -3, 0]),
]
# Notes: (pitch, zero-based channel, absolute tick), sorted by pitch.
# Pitch wheels: (zero-based channel, absolute tick, signed 14-bit value),
# kept in file track order and in event order within each track.
EXPECTED = {
    'default': {
        'on': [(60, 0, 55), (64, 0, 440), (67, 0, 550)],
        'off': [(60, 0, 275), (64, 0, 880), (67, 0, 990)],
        'wheel': [(0, 55, 0), (0, 165, 1365), (0, 275, 0)],
    },
    'multiple': {
        'on': [(60, 0, 55), (64, 1, 440), (67, 2, 550)],
        'off': [(60, 0, 275), (64, 1, 880), (67, 2, 990)],
        'wheel': [(0, 55, 0), (0, 165, 1365), (0, 275, 0),
                  (1, 440, 0), (1, 660, 2731), (1, 880, 0),
                  (2, 550, 0), (2, 770, -4096), (2, 990, 0)],
    },
}


def read_midi(path):
    smf = midi.MidiFile()
    smf.readstr(path.read_bytes())
    result = {'on': [], 'off': [], 'wheel': []}
    tempos = []
    for track in smf.tracks:
        absolute = 0
        for event in track.events:
            if isinstance(event, midi.DeltaTime):
                absolute += event.time
            elif event.isNoteOn():
                result['on'].append((event.pitch, event.channel - 1, absolute))
            elif event.isNoteOff():
                result['off'].append((event.pitch, event.channel - 1, absolute))
            elif event.type == midi.ChannelVoiceMessages.PITCH_BEND:
                signed = ((event.parameter2 << 7) | event.parameter1) - 8192
                result['wheel'].append((event.channel - 1, absolute, signed))
            elif event.type == midi.MetaEvents.SET_TEMPO:
                tempos.append((absolute, int.from_bytes(event.data, 'big')))
    result['on'].sort()
    result['off'].sort()
    assert smf.format == 1, smf.format
    assert smf.ticksPerQuarterNote == 220, smf.ticksPerQuarterNote
    assert tempos == [(0, 500000)], tempos
    assert len(smf.tracks) == len({channel for _, channel, _ in result['on']}) + 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path, help='Basic Pitch git checkout at v0.4.0')
    parser.add_argument('output', type=Path, help='directory to write both MIDIs')
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    revision = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    assert revision == REVISION, revision
    subprocess.run(['git', '-C', str(upstream), 'diff', '--quiet', 'HEAD', '--', 'basic_pitch', 'tests'], check=True)
    sys.path.insert(0, str(upstream))
    from basic_pitch import note_creation
    assert Path(note_creation.__file__).resolve() == upstream / 'basic_pitch/note_creation.py'

    args.output.mkdir(parents=True, exist_ok=True)
    observed = {}
    for setting, options in [('default', {}), ('multiple', {'multiple_pitch_bends': True})]:
        path = args.output / f'{setting}.mid'
        note_creation.note_events_to_midi(FIXTURE, **options).write(str(path))
        observed[setting] = read_midi(path)
        assert observed[setting] == EXPECTED[setting], (setting, observed[setting], EXPECTED[setting])

    upstream_test = runpy.run_path(str(upstream / 'tests/test_note_creation.py'))
    upstream_test['test_drop_overlapping_pitch_bends']()
    print(json.dumps({
        'revision': revision,
        'python': sys.version.split()[0],
        'packages': {pkg: version(pkg) for pkg in ['pretty-midi', 'mido', 'music21']},
        'format': 1,
        'ticks_per_quarter': 220,
        'microseconds_per_quarter': 500000,
        'matches_expected': True,
        'upstream_helper_test_passed': True,
        'observed': observed,
    }, indent=2))


if __name__ == '__main__':
    main()
