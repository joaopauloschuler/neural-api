#!/usr/bin/env python3
"""Compares the Synth studio's saved audio (tasklist S14, POST /api/synth/studio/export) with the
original Python studio of schu-video-generator (MIT, same authors), src/vidgen/studio_app/exports.py.

The original's export_audio is run on the samples of the render's WAV (render_music_score is
replaced by a reader of that file, so only the export is compared: loops, seconds, the fade, the
level and the listening level's true-peak guard), and its 16-bit result is compared with each WAV
the server saved. Prints, per file, the largest difference in 16-bit steps and the gain of the
original's export against the render.
  ( ulimit -v 3145728; /home/bpsa/x/bin/python -I tools/synth_export_compare.py --render R.wav \\
      --loop true --save NAME-3loops-listening.wav [--save ...] )
A file's length and level come from its name (<title>-v<N>-<length>-<level>.wav, exports.file_name).
--source: the schu-video-generator checkout (default: ../schu-video-generator).
"""
import argparse
import os
import re
import sys
import wave

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCE = os.path.join(os.path.dirname(REPO), "schu-video-generator")


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getframerate() == 48000, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, w.getnchannels())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", required=True, help="the render's WAV (the output's url)")
    parser.add_argument("--loop", required=True, choices=["true", "false"])
    parser.add_argument("--save", action="append", required=True, help="a WAV the server saved")
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    args = parser.parse_args()
    sys.path.insert(0, os.path.join(args.source, "src"))
    import vidgen.studio
    from vidgen.sfx import wav_bytes
    from vidgen.studio_app import exports

    render = read_wav(args.render)
    piece = render.astype(np.float64) / 32767  # the server reads the render the same way
    vidgen.studio.render_music_score = lambda score, warnings: piece

    class Score:  # the fields export_audio reads
        loop = args.loop == "true"
        samples = len(piece)

    worst = 0
    for path in args.save:
        m = re.search(r"-(once|(\d+)loops|([\d_]+)s)-(video|listening)\.wav$", path)
        length = "once" if m.group(1) == "once" else ("loops" if m.group(2) else "seconds")
        count = None if length == "once" else (int(m.group(2)) if m.group(2) else float(m.group(3).replace("_", ".")))
        audio, facts = exports.export_audio(Score(), length, count, m.group(4))
        expected = np.frombuffer(wav_bytes(audio)[44:], dtype="<i2").reshape(-1, 2)
        saved = read_wav(path)
        diff = int(np.max(np.abs(expected.astype(np.int32) - saved.astype(np.int32)))) if len(saved) == len(expected) else None
        active = np.abs(piece[: min(len(piece), len(audio))]) > 0.01
        gain = float(np.median(audio[: len(active)][active] / piece[: len(active)][active])) if active.any() else float("nan")
        print(f"{os.path.basename(path)}: {len(saved)} samples (original {len(expected)}), largest difference {diff} steps,"
              f" original gain {20 * np.log10(gain):.4f} dB, loudness {facts['loudness']} LUFS, true peak {facts['true_peak']} dBTP")
        worst = max(worst, diff if diff is not None else 1 << 16)
    print(f"largest difference over all files: {worst} steps of 16 bits")
    return 0 if worst <= 1 else 1


if __name__ == "__main__":
    sys.exit(main())
