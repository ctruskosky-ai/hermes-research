# IR-04 music timing evidence pack (2026-11-29)

One fixed 4-bar expressive phrase; two timed transcription arms; deterministic scorer;
DAW (MuseScore 4.7.5 headless) renders for playback verification.

## Fixture
- `source.wav` — 11.0 s, 44.1 kHz, deterministic render of `reference-performance.mid`
  (same additive synth in both phases; pitch-bends are the only F0 modulation between
  60–84 Hz so spectral verification cannot trivially recover note labels).
- `reference-performance.mid` — 13 notes (11 melody + 2 double-bass), two 2-semitone
  portamentos (glide 3 Eb5→F5 1.10–1.34 s; glide 10 C5→D5 7.45–7.67 s), vibrato,
  syncopation, one 0.33 s rushy attack.
- `reference-ground-truth.json` — note table generated at fixture build time
  (`tools/make_fixture.py`), verified aurally + spectrally (`tools/verify_fixture.py`).

## Arms
- `raw/default/`, `raw/bends/` — unedited Basic Pitch v0.4.0 ONNX CPU exports
  (default and `--multiple-pitch-bends`), plus the model CSVs.
- `cleanup/cleaned.mid` — timed cleanup arm: raw bends-mode export edited by hand
  (dedupe fragments, octave fixes, tie merging, glide reconstruction).
- `cleanup/cleaned-merged.mid` — + a scripted fix-up (`tools/merge_channels.py`):
  collapses the 13-channel edit into 2 voices and restores valid GM RPN0 selector
  events with ±24 bend range (the worker had written CC6/CC38 without selecting RPN0).
- `manual/manual.mid` — timed from-scratch arm: entered against audio only
  (DSP `librosa.pyin` f0 tracking as pitch oracle — no AI transcriber).
- `score/*.json` — deterministic scores (`tools/score.py`, pitch-exact matching,
  onset/offset ±50 ms, tolerance-matched tie/vibration bands).
  Files labelled `*-rescored`/`ref-selftest` are lead re-runs with the RPN state-machine fix.
- `playback/*.png` — MuseScore-rendered score screenshots (raw 32-note score,
  13-channel cleanup, 2-voice merged, manual).
- `playback/*.wav` — MuseScore offline renders; audibility checked with
  `tools/playback_probe.py` (frame-wise f0): **all renders, including the perfect
  reference, show the portamentos as steps (≈75.0→77.0 MIDI, flat in between)** —
  MuseScore 4.7.5 headless MIDI import does not reproduce pitch-wheel bends.
- `cleanup/timing.log`, `cleanup/merge.log`, `manual/timing.log` — wall-clock marks.
- `cleanup/notes.md`, `manual/notes.md` — worker decision logs.

## Reproduce
Python 3.12 + `mido`, `numpy`, `soundfile`; MuseScore 4.7.5 (flatpak) for renders.

```sh
python tools/make_fixture.py .            # rebuild source.wav + reference + GT json
python tools/score.py . score candidate.mid log label   # any MIDI vs GT
python tools/merge_channels.py cleanup/cleaned.mid cleanup/cleaned-merged.mid
python tools/playback_probe.py playback/merged.wav 1.10 1.36
```

Ground-truth hygiene: the timing workers ran with `reference-ground-truth.json`
chmod-000 (moved aside during cleanup); restored afterwards. Scorer self-test against
the source MIDI: 13/13, median onset error 0.3 ms.
