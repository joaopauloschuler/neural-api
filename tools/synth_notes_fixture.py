#!/usr/bin/env python3
"""Reference data for the Synth studio's listening notes (tasklist S15) from the original Python
studio of schu-video-generator (MIT, same authors), src/vidgen/studio_app/notes.py.

Writes tests/fixtures/synth/notes.json (--out), read by tests/TestNeuralSynthNotes.pas:
  cases  per case a score (JSON text), moments in seconds and, for each moment, the note
         notes.locate pins there on version 1 (describe_score of the score); then versions of
         the score (a section inserted before the notes, a section removed, a section shorter
         or longer, a section renamed, every section but the last removed) with
         notes.place of each note in that version (its "moved" words included).
  ( ulimit -v 3145728; /home/bpsa/x/bin/python -I tools/synth_notes_fixture.py )
--source: the schu-video-generator checkout (default: ../schu-video-generator).
"""
import argparse
import copy
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCE = os.path.join(os.path.dirname(REPO), "schu-video-generator")
OUT = os.path.join(REPO, "tests", "fixtures", "synth", "notes.json")
PINNED_COMMIT = "d809763"

SONG = {"key": "A minor", "tempo": 120, "progression": "i VI III VII",
        "sections": [{"name": "intro", "bars": 2}, {"name": "verse", "bars": 4},
                     {"name": "chorus", "bars": 4}, {"name": "outro", "bars": 2}],
        "tracks": {"kick": {"instrument": "kick", "steps": "x... x... x... x..."}}}
SIX_EIGHT = {"key": "D major", "tempo": 96, "time": "6/8", "progression": "I IV",
             "sections": [{"name": "a", "bars": 3}, {"name": "b", "bars": 2}],
             "tracks": {"kick": {"instrument": "kick", "steps": "x.. x.."}}}
NO_SECTIONS = {"key": "C major", "tempo": 100, "bars": 4, "progression": "I V",
               "tracks": {"kick": {"instrument": "kick", "steps": "x... x... x... x..."}}}


def with_sections(score, sections):
    out = copy.deepcopy(score)
    out["sections"] = sections
    return out


def song_versions():
    s = SONG["sections"]
    return [
        ("insert pre before verse", with_sections(SONG, [s[0], {"name": "pre", "bars": 2}] + s[1:])),
        ("remove verse", with_sections(SONG, [s[0], s[2], s[3]])),
        ("chorus 4 -> 2 bars", with_sections(SONG, [s[0], s[1], {"name": "chorus", "bars": 2}, s[3]])),
        ("intro 2 -> 3 bars", with_sections(SONG, [{"name": "intro", "bars": 3}] + s[1:])),
        ("rename chorus -> drop", with_sections(SONG, [s[0], s[1], {"name": "drop", "bars": 4}, s[3]])),
        ("only the outro left", with_sections(SONG, [s[3]])),
        ("verse 4 -> 1 bar", with_sections(SONG, [s[0], {"name": "verse", "bars": 1}, s[2], s[3]])),
    ]


CASES = [
    ("song", SONG, [0, 1.3, 3.999, 5.25, 9.5, 13.9, 18.5, 19.99, 23.2, 30], song_versions()),
    ("six eight", SIX_EIGHT, [0, 0.9, 2.2, 4.7, 7.4, 9.0],
     [("b first", with_sections(SIX_EIGHT, [SIX_EIGHT["sections"][1], SIX_EIGHT["sections"][0]])),
      ("a 3 -> 1 bar", with_sections(SIX_EIGHT, [{"name": "a", "bars": 1}, SIX_EIGHT["sections"][1]]))]),
    ("no sections", NO_SECTIONS, [0, 3.1, 7.7, 9.9],
     [("bars 4 -> 2", dict(NO_SECTIONS, bars=2)),
      ("sections written", {k: v for k, v in with_sections(NO_SECTIONS, [{"name": "x", "bars": 2},
                                                                       {"name": "y", "bars": 2}]).items()
                            if k != "bars"})]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="the schu-video-generator checkout")
    parser.add_argument("--out", default=OUT, help="the fixture file")
    args = parser.parse_args()
    sys.path.insert(0, os.path.join(os.path.abspath(args.source), "src"))
    commit = subprocess.run(["git", "-C", args.source, "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    if commit != PINNED_COMMIT:
        print(f"note: the source is at {commit}, the port pins {PINNED_COMMIT}", file=sys.stderr)
    from vidgen.studio_app import app, notes, song

    def outline_of(score):
        data, read, problems = app.check_text(json.dumps(score, indent=2))
        assert read is not None, problems
        return song.describe_score(read, data)

    cases = []
    for name, score, moments, versions in CASES:
        base = outline_of(score)
        pinned = [{**notes.locate(base, t), "version": 1} for t in moments]
        out = {"name": name, "score": json.dumps(score, indent=2), "moments": moments, "notes": pinned,
               "versions": []}
        for label, changed in versions:
            outline = outline_of(changed)
            out["versions"].append({"name": label, "score": json.dumps(changed, indent=2),
                                    "placed": [notes.place(outline, n) for n in pinned]})
        cases.append(out)
    doc = {"source": "schu-video-generator", "commit": commit, "tool": "tools/synth_notes_fixture.py",
           "cases": cases}
    text = json.dumps(doc, ensure_ascii=False, indent=1) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    moved = sum(1 for c in cases for v in c["versions"] for p in v["placed"] if p["moved"])
    print(f"wrote {args.out}: {len(text)} bytes, {len(cases)} cases, "
          f"{sum(len(c['versions']) for c in cases)} versions, {moved} notes moved")


if __name__ == "__main__":
    main()
