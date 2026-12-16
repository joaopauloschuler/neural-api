#!/usr/bin/env python3
"""Reference data for `Synth check --compare`, the check of a WAV file and the spectrogram
picture (tasklist S19) from the original Python studio of schu-video-generator (MIT, same
authors), src/vidgen/studio/check.py and the CLI's `music check` (src/vidgen/cli.py).

Writes tests/fixtures/synth/check-compare.json (--out), read by tests/TestNeuralSynthCheck.pas:
  pairs     two pairs of scores of deterministic instruments, each checked at the common hop
            (check.frame_hop of the longer, as the CLI does): compare_rows and compare_text
            (the narration demo is not made: the port has none, so the row "voice clear of
            music" is "-" on both sides), and the size of spectrogram_image of the pair.
  audio     the check of a WAV file Synth rendered (--wav; loop_check rendered by the port:
            `Synth render loop_check.json --out loop_check.wav`): its SHA-1, check_dict
            (unrounded: every digit, as tools/synth_fixture.py's check.json) and text,
            the size of its picture, and its spectrogram as the picture's colours (check._colour,
            rows from 16 kHz down, each row as hex RGB bytes).
  refusal   decode_audio of a file that is not sound: the sentence's start.
  ( ulimit -v 3145728; /home/bpsa/x/bin/python -I tools/synth_check_compare_fixture.py --wav DIR/loop_check.wav )
--source: the schu-video-generator checkout (default: ../schu-video-generator).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCE = os.path.join(os.path.dirname(REPO), "schu-video-generator")
OUT = os.path.join(REPO, "tests", "fixtures", "synth", "check-compare.json")
PINNED_COMMIT = "d809763"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="the schu-video-generator checkout")
    parser.add_argument("--wav", required=True, help="loop_check.wav as the port renders it")
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    head = subprocess.run(["git", "-C", args.source, "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if not head.startswith(PINNED_COMMIT):
        print(f"warning: the source is at {head}, the port is pinned to {PINNED_COMMIT}")
    sys.path.insert(0, os.path.join(args.source, "src"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    from vidgen.errors import VidgenError
    from vidgen.sfx import RATE, decode_audio
    from vidgen.studio import check, score_file
    from synth_fixture import LOOP_CHECK_SCORE, RENDER_CHECK_SCORE, unrounded
    from synth_check_edits_fixture import CASES

    pairs = []
    for (name_a, a), (name_b, b) in ((("render_check", RENDER_CHECK_SCORE), ("loop_check", LOOP_CHECK_SCORE)),
                                     (("voice", CASES["voice"]), ("bass", CASES["bass"]))):
        score_a, score_b = score_file.parse_music_score(a, name_a), score_file.parse_music_score(b, name_b)
        hop = check.frame_hop(max(score_a.seconds, score_b.seconds))
        reports = [check.check_music_score(score_a, hop=hop), check.check_music_score(score_b, hop=hop)]
        width, height = check.spectrogram_image(reports).size
        pairs.append({"a": {"name": name_a, "score": a}, "b": {"name": name_b, "score": b}, "hop": hop,
                      "table": check.compare_rows(*reports), "text": check.compare_text(*reports), "width": width, "height": height})
        print(f"  {name_a} vs {name_b}: {width} x {height}")

    with open(args.wav, "rb") as f:
        sha1 = hashlib.sha1(f.read()).hexdigest()
    samples = decode_audio(args.wav)
    name = os.path.splitext(os.path.basename(args.wav))[0]
    hop = check.frame_hop(len(samples) / RATE)
    report = check.check_music_audio(samples, name, hop=hop)
    width, height = check.spectrogram_image([report]).size
    colours = check._colour((report.frames.image - check.IMAGE_DB[0]) / (check.IMAGE_DB[1] - check.IMAGE_DB[0]))
    rounded_doc = check.check_dict(report)
    unrounded(check)
    report = check.check_music_audio(samples, name, hop=hop)
    doc = check.check_dict(report)
    doc.pop("timings", None)
    audio = {"wav_sha1": sha1, "score": LOOP_CHECK_SCORE, "hop": hop, "report": doc, "rounded_facts": rounded_doc["facts"],
             "text": check.music_check_text(report), "width": width, "height": height,
             "colours": ["".join(f"{v:02x}" for v in row.reshape(-1)) for row in np.asarray(colours, dtype=np.uint8)]}
    print(f"  {name}: {report.verdict}; {width} x {height}")

    with tempfile.NamedTemporaryFile("w", suffix=".wav", delete=False) as f:
        f.write("not a sound\n")
    try:
        decode_audio(f.name)
        refusal = None
    except VidgenError as exc:
        refusal = str(exc).split(f.name)[0]
    finally:
        os.unlink(f.name)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"source": head, "pairs": pairs, "audio": audio, "refusal": refusal}, f, ensure_ascii=False)
        f.write("\n")
    print(f"{args.out} written")


if __name__ == "__main__":
    main()
