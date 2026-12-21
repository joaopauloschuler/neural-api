#!/usr/bin/env python3
"""Reference data for the Synth studio's outline and edit operations (tasklist S10)
from the original Python studio of schu-video-generator (MIT, same authors),
src/vidgen/studio_app/song.py, inspector.py, edits.py and app.py's _apply_ops.

Writes tests/fixtures/synth/edit.json (--out), read by tests/TestNeuralSynthEdit.pas:
  outlines   describe_score of the 17 templates (examples/Synth/templates, read by the
             original as YAML: JSON is YAML) without the tracks' "spec" and "settings"
             (the track as written; checked by the cases), plus "numerals": the Roman
             numeral of every chord slot of every section.
  steps      default_steps of every instrument in 4/4, 3/4 and 6/8.
  patches    studio_catalog(patch_catalog()): per instrument and effect, the fields the
             page reads (order, kind, octave, range, dynamics, slurs; each setting's
             default, low, high, choices, unit, scale, integer).
  rounding   Python's round(x, n) of 3000 doubles (formula in rounding_digest), as a SHA-1.
  cases      edit operations on two small scores (the YAML scores of the original's
             tests test_studio_song.py and test_studio_inspector.py, converted with
             tools/synth_score_to_json.py's rules) and on templates: the ops, then
             either the refusal (the original's sentence after the rewordings below)
             or the labels, the notes, the result and the places of the result's
             problems. A small score's result is stored whole; a template's as the
             SHA-1 of json.dumps(result, indent=2, ensure_ascii=False) + "\\n" (the
             layout the Pascal edit writes).
The original edits YAML text; the result is compared as parsed data, the layout of the
text is not compared. Rewordings (the original's sentence -> the Pascal one) are listed
in REWORDINGS and applied here, so the Pascal test compares sentences exactly; the label
of a set op is written with the value as JSON (json_label), not as YAML flow.
  ( ulimit -v 3145728; /home/bpsa/x/bin/python -I tools/synth_edit_fixture.py )
--source: the schu-video-generator checkout (default: ../schu-video-generator).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCE = os.path.join(os.path.dirname(REPO), "schu-video-generator")
OUT = os.path.join(REPO, "tests", "fixtures", "synth", "edit.json")
TEMPLATES = os.path.join(REPO, "examples", "Synth", "templates")
PINNED_COMMIT = "d809763"

#: The original's words that name YAML, and what the JSON port says instead.
REWORDINGS = [
    ("each edit is a mapping like {op: set, path: tempo, value: 126}",
     'each edit is an object like {"op": "set", "path": "tempo", "value": 126}'),
    ("write sections: [...] in the score file first", 'write "sections": [...] in the score first'),
    ("is not in a mapping", "is not in an object"),
    ("is not a mapping", "is not an object"),
    ("the score is not a mapping of settings", "the score is not an object of settings"),
]

#: The YAML score of test_studio_song.py.
SONG_TEXT = """\
# a score
key: A minor   # the key
tempo: 120
progression: "i VI"
sections:
  - {name: a, bars: 1}   # first
  # the second
  - name: b
    bars: 1
tracks:
  # the kick
  kick: {instrument: kick, steps: "x... x... x... x..."}
  bass:
    instrument: synth_bass
    steps: '1.1. 1.1. 1.1. 1.1.'
    only: [b]
"""

#: The YAML score of test_studio_inspector.py.
INSPECTOR_TEXT = """\
# a score
key: A minor
tempo: 120
progression: "i VI"
sections: [{name: a, bars: 1}, {name: b, bars: 1}]
tracks:
  pad:
    instrument: pad
    play: chords
    settings: {tone: 2600, air: 0.3}
    sections:
      b: {settings: {tone: 1800}, lowpass: 900}
  arp:
    instrument: fm_pluck
    octave: 3
    steps: "1 5 8 5 3 5 8 5"   # broken chords
    settings:
      index: 1.2
      tone: 5800
    accent: "3+3+2"
  kick: {instrument: kick, steps: "x... x... x... x...", rest: [a]}
"""

S, D, I, R, U = "set", "delete", "insert", "rename", "unset"


def op(kind, path, **more):
    return {"op": kind, "path": path, **more}


def change(track, instrument):
    return {"op": "change_instrument", "track": track, "instrument": instrument}


#: (score, ops); score is "song", "inspector" or a template's name.
CASES = [
    ("song", [op(S, "tempo", value=126)]),
    ("song", [op(S, "key", value="G minor")]),
    ("song", [op(S, "tracks.kick.volume", value=-3)]),
    ("song", [op(S, "tracks.bass.settings.tone", value=900)]),
    ("song", [op(S, "tracks.pad", value={"instrument": "pad", "play": "chords"})]),
    ("song", [op(S, "sections[1].bars", value=3)]),
    ("momentum", [op(S, "progression", value="i VI III VII")]),
    ("song", [op(D, "tracks.kick")]),
    ("song", [op(D, "sections[1]")]),
    ("song", [op(D, "tracks.bass.only")]),
    ("song", [op(D, "tracks.kick.steps")]),
    ("song", [op(I, "sections", index=1, value={"name": "c", "bars": 2})]),
    ("song", [op(I, "sections", index=2, value={"name": "c", "bars": 2})]),
    ("song", [op(I, "tracks.bass.only", index=0, value="a")]),
    ("song", [op(R, "tracks.kick", to="kick_2")]),
    ("tidewater", [op(R, "tracks.pad", to="pad_2")]),
    ("inspector", [op(U, "tracks.pad.settings.air")]),
    ("inspector", [op(U, "tracks.pad.sections.b.settings.tone")]),
    ("inspector", [op(U, "tracks.pad.sections.b.settings.tone"), op(U, "tracks.pad.sections.b.lowpass")]),
    ("inspector", [op(U, "tracks.arp.settings.index"), op(U, "tracks.arp.settings.tone")]),
    ("inspector", [op(U, "tracks.arp.transpose")]),
    ("inspector", [op(S, "tracks.pad.echo", value={"delay": 0.5}), op(U, "tracks.pad.echo.delay", keep=3)]),
    ("song", [{"op": "add_track", "instrument": "fm_pluck"}, {"op": "delete_track", "name": "kick"}]),
    ("song", [{"op": "add_track", "instrument": "kick"}]),
    ("song", [{"op": "add_track", "instrument": "riser"}]),
    ("song", [{"op": "add_track", "instrument": "pad", "name": "warm"}]),
    ("momentum", [{"op": "add_track", "instrument": "choir"}, {"op": "delete_track", "name": "riser"}]),
    ("song", [{"op": "rename_section", "name": "b", "to": "lift"}]),
    ("song", [{"op": "rename_section", "name": "b", "to": "lift"}, {"op": "add_section", "after": 0, "bars": 2},
              {"op": "remove_section", "name": "lift"}]),
    ("song", [{"op": "add_section", "after": 0, "bars": 2}, {"op": "remove_section", "name": "part"}]),
    ("song", [{"op": "add_section", "after": -1, "name": "intro"}]),
    ("cartoon", [{"op": "add_section"}]),
    ("tidewater", [{"op": "rename_section", "name": "lift", "to": "peak"}]),
    ("tidewater", [{"op": "remove_section", "name": "lift"}]),
    ("momentum", [{"op": "add_section", "after": 0, "name": "bridge", "bars": 4}]),
    ("inspector", [change("arp", "bell")]),
    ("inspector", [change("arp", "woodblock")]),
    ("inspector", [change("arp", "music_box")]),
    ("inspector", [change("arp", "sub")]),
    ("inspector", [change("arp", "hat")]),
    ("inspector", [change("pad", "pluck")]),
    ("inspector", [change("pad", "kick")]),
    ("inspector", [change("kick", "piano")]),
    ("inspector", [change("arp", "fm_pluck")]),
    ("momentum", [change("ostinato", "bell")]),
    ("momentum", [change("pad", "supersaw")]),
    ("momentum", [change("bass", "violins")]),
    ("tidewater", [change("pad", "taiko")]),
    ("inspector", [{"op": "play_mode", "track": "pad", "mode": "steps"}]),
    ("inspector", [{"op": "play_mode", "track": "pad", "mode": "steps"}, {"op": "play_mode", "track": "pad", "mode": "chords"}]),
    ("momentum", [{"op": "play_mode", "track": "pad", "mode": "steps"}]),
    ("inspector", [{"op": "section_plays", "track": "kick", "section": "a", "plays": True}]),
    ("inspector", [{"op": "section_plays", "track": "arp", "section": "b", "plays": False}]),
    ("inspector", [{"op": "section_plays", "track": "pad", "section": "b", "plays": False}]),
    ("inspector", [op(S, "tracks.kick.only", value=["b"]), op(D, "tracks.kick.rest"),
                   {"op": "section_plays", "track": "kick", "section": "a", "plays": True}]),
    ("momentum", [{"op": "section_plays", "track": "riser", "section": "drive", "plays": True}]),
    # results that do not read as a score (the reader's problems)
    ("inspector", [op(S, "tracks.pad.settings.tone", value=90000)]),
    ("song", [op(S, "tracks.kick.steps", value="x..q")]),
    # refusals
    ("song", [op(D, "tracks.nope")]),
    ("song", [op(R, "tracks.kick", to="bass")]),
    ("song", [op("explode", "tempo")]),
    ("inspector", [op(U, "tempo", keep=0)]),
    ("song", [op(S, "tracks..x", value=1)]),
    ("song", [op(S, "sections[5].bars", value=2)]),
    ("song", [op(S, "tracks.kick.steps.x", value=2)]),
    ("song", [op(I, "sections", index=9, value={"name": "c", "bars": 2})]),
    ("song", [op(I, "tempo", index=0, value=1)]),
    ("song", [5]),
    ("song", [{"op": "set"}]),
    ("song", [{"op": "add_track", "instrument": "plunk"}]),
    ("song", [{"op": "add_track", "instrument": "kick", "name": "bass"}]),
    ("song", [{"op": "delete_track", "name": "bass"}, {"op": "delete_track", "name": "kick"}]),
    ("song", [{"op": "delete_track", "name": "nope"}]),
    ("song", [{"op": "rename_section", "name": "a", "to": "b"}]),
    ("song", [{"op": "rename_section", "name": "a", "to": "Lift!"}]),
    ("song", [{"op": "rename_section", "name": "zz", "to": "y"}]),
    ("song", [{"op": "add_section", "bars": 0}]),
    ("song", [op(D, "tracks.bass.only"), op(D, "sections"), op(S, "bars", value=2),
              {"op": "add_section"}]),
    ("song", [op(D, "sections[0]"), {"op": "remove_section", "name": "b"}]),
    ("song", [{"op": "remove_section", "name": "b"}]),
    ("inspector", [change("arp", "bel")]),
    ("inspector", [change("nope", "bell")]),
    ("inspector", [{"op": "play_mode", "track": "arp", "mode": "chords"}]),
    ("inspector", [{"op": "play_mode", "track": "pad", "mode": "loud"}]),
    ("inspector", [op(S, "tracks.kick.only", value=["b"]), op(D, "tracks.kick.rest"),
                   {"op": "section_plays", "track": "kick", "section": "b", "plays": False}]),
    ("inspector", [{"op": "section_plays", "track": "kick", "section": "bb", "plays": True}]),
    ("song", [op(S, "tracks.kick.steps", value="x..q"), {"op": "add_track", "instrument": "hat"}]),
]


def reworded(text):
    for old, new in REWORDINGS:
        text = text.replace(old, new)
    return text


def canonical(data):
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def to_json_text(yaml_text):
    return canonical(yaml.safe_load(yaml_text))


def score_text(name):
    if name == "song":
        return to_json_text(SONG_TEXT)
    if name == "inspector":
        return to_json_text(INSPECTOR_TEXT)
    with open(os.path.join(TEMPLATES, name + ".json"), encoding="utf-8") as f:
        return f.read()


def json_label(op):
    """The label of a set op in the port: the value as one line of JSON (the original writes YAML flow)."""
    text = json.dumps(op.get("value"), ensure_ascii=False)
    return f"{op.get('path')} {text if len(text) <= 40 else text[:39] + '…'}"


def run_case(app, VidgenError, name, ops):
    text = score_text(name)
    case = {"score": name, "ops": ops}
    new_text, labels, notes = text, [], []
    try:
        for one in ops:  # one at a time, as _apply_ops does, to know which label is a set's
            new_text, more_labels, more_notes = app._apply_ops(new_text, [one])
            if isinstance(one, dict) and one.get("op") == "set":
                more_labels = [json_label(one)]
            labels += more_labels
            notes += more_notes
    except VidgenError as exc:
        case["error"] = reworded(str(exc))
        return case
    data, score, problems = app.check_text(new_text)
    case["labels"] = labels
    case["notes"] = notes
    result = yaml.safe_load(new_text)
    if name in ("song", "inspector"):
        case["result"] = result
    else:
        case["result_sha1"] = hashlib.sha1(canonical(result).encode("utf-8")).hexdigest()
    case["problem_places"] = [p["where"] for p in problems]
    return case


def slim_outline(outline):
    for track in outline["tracks"]:
        track.pop("spec", None)
        track.pop("settings", None)
    return outline


def patches_of(catalog):
    instruments = []
    for i in catalog["instruments"]:
        settings = {}
        for key, s in i["settings"].items():
            item = [s["default"], s["low"], s["high"], s["unit"], s["scale"], s["integer"]]
            if "choices" in s:
                item.append(s["choices"])
            settings[key] = item
        instruments.append({"name": i["name"], "group": i["group"], "kind": i["kind"], "octave": i["octave"],
                            "range": i.get("range"), "dynamics": i.get("dynamics", False),
                            "slurs": i.get("slurs", False), "settings": settings})
    effects = []
    for e in catalog["effects"]:
        fields = {}
        for key, f in e["fields"].items():
            fields[key] = [f["default"], f["low"], f["high"], f.get("unit"), f.get("scale"), f.get("integer")]
        effects.append({"name": e["name"], "fields": fields})
    return {"instruments": instruments, "effects": effects}


#: 3000 doubles made the same way in Python and Pascal (each step correctly rounded) and
#: rounded to 0-6 digits; the fixture keeps the SHA-1 of their reprs, one a line.
ROUNDING_COUNT = 3000
ROUNDING_SCALES = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5]


def rounding_digest():
    lines = []
    for k in range(ROUNDING_COUNT):
        x = ((k * 7919) % 100003) / 8192.0 + k / 1e6
        x = x * ROUNDING_SCALES[k % 11]
        lines.append(repr(round(x, k % 7)))
    return hashlib.sha1("\n".join(lines).encode("ascii")).hexdigest()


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
    from vidgen.errors import VidgenError
    from vidgen.studio import INSTRUMENTS, patch_catalog
    from vidgen.studio_app import app, inspector, song

    outlines, numerals = {}, {}
    for file in sorted(os.listdir(TEMPLATES)):
        name = file[: -len(".json")]
        data, score, problems = app.check_text(score_text(name))
        assert score is not None, (name, problems)
        outlines[name] = slim_outline(song.describe_score(score, data))
        numerals[name] = [[song.roman_numeral(slot.chord, s.key) for slot in s.chords] for s in score.sections]
    steps = {time: {n: song.default_steps(n, i.kind, tuple(int(x) for x in time.split("/")))
                    for n, i in INSTRUMENTS.items()} for time in ("4/4", "3/4", "6/8")}
    cases = [run_case(app, VidgenError, name, ops) for name, ops in CASES]
    doc = {"source": "schu-video-generator", "commit": commit, "tool": "tools/synth_edit_fixture.py",
           "rewordings": [list(r) for r in REWORDINGS], "scores": {"song": score_text("song"),
           "inspector": score_text("inspector")}, "outlines": outlines, "numerals": numerals, "steps": steps,
           "patches": patches_of(inspector.studio_catalog(patch_catalog())), "cases": cases,
           "rounding": {"count": ROUNDING_COUNT, "sha1": rounding_digest()}}
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {args.out}: {len(text)} bytes, {len(outlines)} outlines, {len(cases)} cases "
          f"({sum('error' in c for c in cases)} refused, {sum(bool(c.get('problem_places')) for c in cases)} with problems)")


if __name__ == "__main__":
    main()
