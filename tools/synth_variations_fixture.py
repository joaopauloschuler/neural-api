#!/usr/bin/env python3
"""Reference data for the Synth studio's variation operators (tasklist S17, first half)
from the original Python studio of schu-video-generator (MIT, same authors),
src/vidgen/studio_app/variations.py: the four kinds, every operator, _candidates and
make_variations. No rendering, no checking of sound: the operators are pure functions of
the score (no random numbers; "shuffle" is a counter that turns each kind's list).

Writes tests/fixtures/synth/variations.json (--out), read by tests/TestNeuralSynthVariations.pas:
  scores   the names of the scores varied: "vari" (the original test's VARI score as JSON, its
           text in "vari") and the 17 templates (examples/Synth/templates, read by the original
           as YAML: JSON is YAML).
  pools    per score and kind, _candidates(piece, kind, 0): each candidate's name, label,
           ops, and its result as the SHA-1 of json.dumps(result, indent=2,
           ensure_ascii=False) + "\\n" (the layout the Pascal edit writes); "vari"'s
           results are also stored whole.
  makes    per score, make_variations(text, shuffle, first) for every first (none and the
           four kinds) and shuffles 0, 1 and 7: [kind, name, label] of each; plus count 6.
  refusals make_variations' sentences for a shuffle out of range and a score with problems
           ("vari" with "replace" [old, new] applied to its text).
The original edits YAML text; the result is compared as parsed data, the layout of the text
is not compared.
  ( ulimit -v 3145728; /home/bpsa/x/bin/python -I tools/synth_variations_fixture.py )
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
OUT = os.path.join(REPO, "tests", "fixtures", "synth", "variations.json")
TEMPLATES = os.path.join(REPO, "examples", "Synth", "templates")
PINNED_COMMIT = "d809763"
SHUFFLES = (0, 1, 7)

#: The original's tests/test_studio_variations.py VARI score.
VARI = """\
title: Vari
key: A minor
tempo: 120
seed: 2
progression: "i VI III VII"
sections: [{name: intro, bars: 1}, {name: lift, bars: 2}]
tracks:
  pad: {instrument: pad, play: chords, settings: {tone: 2000}}
  kick: {instrument: kick, steps: "x... x... x... x..."}
  hat: {instrument: hat, steps: "..x. ..x. ..x. ..x."}
  arp: {instrument: pluck, steps: "1358 5315 1358 5318", accent: "3+3+2", volume: -4}
"""


def canonical(data):
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def score_text(name):
    if name == "vari":
        return canonical(yaml.safe_load(VARI))
    with open(os.path.join(TEMPLATES, name + ".json"), encoding="utf-8") as f:
        return f.read()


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
    from vidgen.studio_app import variations as var

    names = ["vari"] + sorted(f[: -len(".json")] for f in os.listdir(TEMPLATES) if f.endswith(".json"))
    scores, pools, makes = {}, {}, {}
    for name in names:
        text = score_text(name)
        scores[name] = None
        piece = var._piece(text)
        pools[name] = {}
        for kind in var.KINDS:
            items = []
            for v, new in var._candidates(piece, kind, 0):
                result = yaml.safe_load(new)
                item = {"name": v.name, "label": v.label, "ops": list(v.ops),
                        "result_sha1": hashlib.sha1(canonical(result).encode("utf-8")).hexdigest()}
                if name == "vari":
                    item["result"] = result
                items.append(item)
            pools[name][kind] = items
        made = []
        for first in (None,) + var.KINDS:
            for shuffle in SHUFFLES:
                found = var.make_variations(text, shuffle, first)
                made.append({"first": first, "shuffle": shuffle, "count": 4,
                             "chosen": [[v.kind, v.name, v.label] for v, _ in found]})
        found = var.make_variations(text, 3, "pattern", 6)
        made.append({"first": "pattern", "shuffle": 3, "count": 6, "chosen": [[v.kind, v.name, v.label] for v, _ in found]})
        makes[name] = made
    refusals = []
    for replace, shuffle in ((None, 1000), (None, -1), (['"pluck"', '"plunk"'], 0)):
        text = score_text("vari") if replace is None else score_text("vari").replace(*replace)
        try:
            var.make_variations(text, shuffle)
            refusals.append({"replace": replace, "shuffle": shuffle, "error": None})
        except VidgenError as exc:
            refusals.append({"replace": replace, "shuffle": shuffle, "error": str(exc)})
    doc = {"source": "schu-video-generator", "commit": commit, "tool": "tools/synth_variations_fixture.py",
           "kinds": list(var.KINDS), "max_shuffle": var.MAX_SHUFFLE, "vari": score_text("vari"), "scores": list(scores), "pools": pools,
           "makes": makes, "refusals": refusals}
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    count = sum(len(p) for s in pools.values() for p in s.values())
    print(f"wrote {args.out}: {len(text)} bytes, {len(scores)} scores, {count} candidates, "
          f"{sum(len(m) for m in makes.values())} make_variations calls")
    for name in names:
        print(name, {k: [i["name"] for i in pools[name][k]] for k in var.KINDS})


if __name__ == "__main__":
    main()
