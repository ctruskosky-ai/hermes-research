"""Predeclared fixture and scoring protocol for IR-04 (t_e90c00ee).

One scored overlap WAV and one isolated control; no parameter sweep. The
moving voice is identical sample-for-sample before mixing/PCM quantization.
Score exact starting MIDI pitch 69 and held pitch 84. Their exported note
intervals must have positive intersection inside the source glide in opt-in
MIDI. For each mode, look at nonzero signed wheel messages on the moving note's
own zero-based channel while it sounds inside the source glide; for the pair,
also require that the intended held note is sounding for the primary score.
Report the maximum absolute event, retaining its sign (earliest tick wins ties),
and a sign check against the positive input slope. Also report the moving-note
peak without the held constraint for diagnosis. Isolation must yield a positive
peak in both modes; identity/overlap failure, no nonzero events, and sign mismatch
are separate results. A positive peak is not evidence of tracking the full sweep.
"""
import argparse
from pathlib import Path
import wave

import numpy as np

RATE = 22050
DURATION = 2.0
MOVING = {"pitch": 69, "start_s": 0.25, "end_s": 1.31}
HELD = {"pitch": 84, "start_s": 0.55, "end_s": 1.60}
GLIDE = {"start_s": 0.95, "end_s": 1.13, "semitones": 2}


def voice(note, gain, glide=None):
    t = np.arange(round(RATE * DURATION)) / RATE
    offset = 0 if glide is None else glide["semitones"] * np.clip(
        (t - glide["start_s"]) / (glide["end_s"] - glide["start_s"]), 0, 1)
    hz = 440.0 * 2 ** ((note["pitch"] + offset - 69) / 12)
    phase = 2 * np.pi * np.cumsum(np.broadcast_to(hz, t.shape)) / RATE
    env = np.minimum(np.clip((t - note["start_s"]) / 0.018, 0, 1),
                     np.clip((note["end_s"] - t) / 0.045, 0, 1))
    return gain * env * sum(a * np.sin(h * phase)
                            for h, a in enumerate((1.0, 0.26, 0.13, 0.06), 1))


def generate(output):
    output.mkdir(parents=True, exist_ok=True)
    moving = voice(MOVING, 0.36, GLIDE)
    held = voice(HELD, 0.20)
    paths = {}
    for name, signal in (("isolated", moving), ("overlap", moving + held)):
        assert np.max(np.abs(signal)) < 1.0
        path = output / f"{name}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes(np.rint(signal * 32767).astype("<i2").tobytes())
        paths[name] = path
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
