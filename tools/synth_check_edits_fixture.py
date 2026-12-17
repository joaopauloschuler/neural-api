#!/usr/bin/env python3
"""Reference data for the Synth studio's check panel (tasklist S13) from the original Python
studio of schu-video-generator (MIT, same authors), src/vidgen/studio/check.py.

Writes tests/fixtures/synth/check-edits.json (--out), read by tests/TestNeuralSynthCheck.pas:
  cases        scores of deterministic instruments (they render sample for sample as the
               port does) that raise findings whose advice the original gives as edits;
               per case the score and each finding's topic, level and edits ({fix, label,
               ops}: check.py Finding.edits, which the studio's Apply button applies).
  spectrogram  the loop_check score of tools/synth_fixture.py: check.py's Frames.image of
               its mix (dB, rows from 16 kHz down to 30 Hz, a column per frame).
The fixes' words are compared by the existing check fixture (check.json); this one compares
the edits, which carry no YAML words (paths and values only).
  ( ulimit -v 3145728; /home/bpsa/x/bin/python -I tools/synth_check_edits_fixture.py )
--source: the schu-video-generator checkout (default: ../schu-video-generator).
"""
import argparse
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCE = os.path.join(os.path.dirname(REPO), "schu-video-generator")
OUT = os.path.join(REPO, "tests", "fixtures", "synth", "check-edits.json")
PINNED_COMMIT = "d809763"

SECTIONS = [{"name": "intro", "bars": 2}, {"name": "build", "bars": 2}, {"name": "lift", "bars": 2}]

#: Each score raises findings with edits; only deterministic instruments (no noise, no random draws).
CASES = {
    # a loud piano in the voice's range in the lift: lower it, or an octave up
    "voice": {"key": "A minor", "tempo": 120, "progression": "i VI III VII", "sections": SECTIONS, "tracks": {
        "keys": {"instrument": "piano", "steps": "* . . . * . . .", "volume": -12},
        "lead": {"instrument": "soft_lead", "octave": 4, "steps": "1 2 3 5 3 2 1 2", "volume": 6, "only": ["lift"]},
        "bass": {"instrument": "synth_bass", "steps": "1 . 1 . 1 . 1 .", "volume": -6}}},
    # mostly sub and bass: lower them, or a highpass
    "bass": {"key": "A minor", "tempo": 120, "progression": "i VI III VII", "sections": SECTIONS, "tracks": {
        "sub": {"instrument": "sub", "steps": "1 - - - 1 - - -", "volume": 10},
        "bass": {"instrument": "synth_bass", "steps": "1 . 1 . 1 . 1 .", "volume": 8},
        "keys": {"instrument": "piano", "steps": "* . . . * . . .", "volume": -14}}},
    # bright bells with the master's lowpass opened: the master lowpass down, lower the bells
    "highs": {"key": "A minor", "tempo": 120, "progression": "i VI III VII", "sections": SECTIONS, "master": {"lowpass": 16000},
              "tracks": {"bell": {"instrument": "bell", "octave": 7, "steps": "1 3 5 3 1 3 5 8", "volume": 12},
                         "keys": {"instrument": "piano", "steps": "* . . . * . . .", "volume": -10}}},
    # a quiet intro and build: the keys up there; the lift and build fixes
    "steady": {"key": "A minor", "tempo": 120, "progression": "i VI III VII", "sections": SECTIONS, "tracks": {
        "keys": {"instrument": "piano", "steps": "* . . . * . . .", "sections": {"intro": {"volume": -24}, "build": {"volume": -24}}},
        "lead": {"instrument": "soft_lead", "octave": 5, "steps": "1 - 3 - 5 - 3 -", "only": ["lift"], "volume": 2},
        "bass": {"instrument": "synth_bass", "steps": "1 . 1 . 1 . 1 .", "only": ["lift"], "volume": 4}}},
    # a lift quieter than its build, a flat build, a sparse loud bell
    "lift": {"key": "A minor", "tempo": 120, "progression": "i VI III VII", "sections": SECTIONS, "tracks": {
        "keys": {"instrument": "piano", "steps": "* . . . * . . .", "sections": {"lift": {"volume": -6}}},
        "pluck": {"instrument": "pluck", "steps": "1 3 5 3 1 3 5 3", "volume": -4},
        "bell": {"instrument": "bell", "octave": 5, "steps": "1 | . | . | . | . | .", "volume": 12, "only": ["build"]}}},
    # the same level throughout: the lift does not lift, the build does not build (ramp, sweep, a riser)
    "flat": {"key": "A minor", "tempo": 120, "progression": "i VI III VII", "sections": SECTIONS, "tracks": {
        "keys": {"instrument": "piano", "steps": "* . . . * . . .", "volume": -4},
        "pluck": {"instrument": "pluck", "steps": "1 3 5 3 1 3 5 3", "volume": -6}}},
    # one loud low hit in six bars over a quiet bed: the peaks
    "peaks": {"key": "A minor", "tempo": 120, "progression": "i VI III VII", "sections": SECTIONS, "tracks": {
        "pluck": {"instrument": "pluck", "steps": "1 3 5 3 1 3 5 3", "volume": -18},
        "hit": {"instrument": "analog_bass", "octave": 2, "steps": "1 | . | . | . | . | .", "volume": 12}}},
}


def finding_json(finding):
    return {"topic": finding.topic, "level": finding.level, "fixes": len(finding.fixes),
            "edits": [{"fix": e["fix"], "label": e["label"], "ops": e["ops"]} for e in finding.edits]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="the schu-video-generator checkout")
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    head = subprocess.run(["git", "-C", args.source, "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if not head.startswith(PINNED_COMMIT):
        print(f"warning: the source is at {head}, the port is pinned to {PINNED_COMMIT}")
    sys.path.insert(0, os.path.join(args.source, "src"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from vidgen.studio import check, score_file
    from synth_fixture import LOOP_CHECK_SCORE

    cases = {}
    for name, score in CASES.items():
        report = check.check_music_score(score_file.parse_music_score(score, name))
        cases[name] = {"score": score, "verdict": report.verdict, "findings": [finding_json(f) for f in report.findings]}
        edits = sum(len(f.edits) for f in report.findings)
        print(f"  {name}: {report.verdict}; {edits} edits")
    report = check.check_music_score(score_file.parse_music_score(LOOP_CHECK_SCORE, "loop_check"))
    image = report.frames.image
    spectrogram = {"score": LOOP_CHECK_SCORE, "rows": int(image.shape[0]), "columns": int(image.shape[1]),
                   "hop": int(report.frames.centres[1] - report.frames.centres[0]),
                   "db": [round(float(v), 6) for v in image.reshape(-1)]}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"source": head, "cases": cases, "spectrogram": spectrogram}, f, ensure_ascii=False)
        f.write("\n")
    print(f"{args.out} written")


if __name__ == "__main__":
    main()
