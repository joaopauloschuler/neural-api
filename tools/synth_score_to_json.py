#!/usr/bin/env python3
"""Converts score files of schu-video-generator's music studio (YAML) to the JSON
score format the Pascal Synth reads (tasklist Synth, S1). The JSON holds the same
keys, sections and tracks as the YAML; anchors and aliases are resolved; comments
are dropped; a key written twice is refused. The format is defined in
tests/fixtures/synth/README.md.

One file:
  python3 -I tools/synth_score_to_json.py SCORE.yaml [-o SCORE.json]
The original's 17 templates (src/vidgen/studio/beds/*.yaml) and its example scores
(examples/**/assets/music/*.yaml), written to tests/fixtures/synth/scores/ with a
manifest.json that records the source commit, then checked; the templates go to
examples/Synth/templates/ (the program's data; the manifest still names them
beds/<name>.json):
  ( ulimit -v 3145728; /home/bpsa/x/bin/python -I tools/synth_score_to_json.py --all )
--check (implied by --all) reads the YAML and the JSON with the original's
reader (score_file.parse_music_score) and needs both to give the same score and
the same note events. --source: the schu-video-generator checkout
(default: ../schu-video-generator beside this repository). Needs PyYAML; the
check also needs numpy and the source.
"""
import argparse
import json
import os
import subprocess
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCE = os.path.join(os.path.dirname(REPO), "schu-video-generator")
DEFAULT_OUT = os.path.join(REPO, "tests", "fixtures", "synth", "scores")
# The one copy of the templates (manifest group "beds"): the Synth program's data.
TEMPLATES = os.path.join(REPO, "examples", "Synth", "templates")
PINNED_COMMIT = "d809763"


class _UniqueKeyLoader(yaml.SafeLoader):
    """PyYAML's safe loader, refusing a key written twice in one mapping (the JSON score
    format makes that an error; PyYAML would keep the last)."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if isinstance(key, str) and key in seen:
                raise yaml.constructor.ConstructorError(None, None, f"key {key!r} written twice", key_node.start_mark)
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def plain_problems(value, where="score"):
    """Places where YAML gave something JSON cannot hold unchanged (a key that is no
    text, a date, a float that is not finite)."""
    problems = []
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                problems.append(f"{where}: key {key!r} is a {type(key).__name__}, not text")
            problems += plain_problems(item, f"{where}.{key}")
    elif isinstance(value, list):
        for k, item in enumerate(value):
            problems += plain_problems(item, f"{where}[{k}]")
    elif isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            problems.append(f"{where}: {value!r} has no JSON form")
    elif not (value is None or isinstance(value, (str, bool, int))):
        problems.append(f"{where}: a {type(value).__name__} ({value!r}) has no JSON form")
    return problems


def same_tree(a, b):
    """Equal with equal types (Python's == takes 1 == 1.0 == True)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(same_tree(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    return a == b


def to_json_text(data):
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def convert_file(yaml_path, json_path):
    """Writes the JSON of one score file; returns the YAML data (raises on a problem)."""
    with open(yaml_path, encoding="utf-8") as f:
        data = yaml.load(f, Loader=_UniqueKeyLoader)
    problems = plain_problems(data)
    if problems:
        raise SystemExit(f"{yaml_path}: cannot be written as JSON unchanged:\n  " + "\n  ".join(problems))
    text = to_json_text(data)
    if not same_tree(json.loads(text), data):
        raise SystemExit(f"{yaml_path}: the JSON does not read back as the YAML data")
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(text)
    return data


def source_commit(source):
    head = subprocess.run(["git", "-C", source, "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", source, "status", "--porcelain", "--", "src", "examples"], capture_output=True, text=True, check=True).stdout.strip()
    return head, bool(dirty)


def import_source(source):
    sys.path.insert(0, os.path.join(source, "src"))
    from vidgen.studio import events, score_file
    return score_file, events


def check_pair(score_file, events, yaml_data, json_path):
    """The original's reader gives the same score and note events from the YAML data
    and from the JSON file; returns (sections, tracks, events) counts."""
    import dataclasses

    with open(json_path, encoding="utf-8") as f:
        json_data = json.load(f)
    from_yaml = score_file.parse_music_score(yaml_data, "score")
    from_json = score_file.parse_music_score(json_data, "score")
    if dataclasses.replace(from_yaml, origin="") != dataclasses.replace(from_json, origin=""):
        raise SystemExit(f"{json_path}: the original's reader gives another score from the JSON")
    ev_yaml, ev_json = events.score_events(from_yaml), events.score_events(from_json)
    if ev_yaml != ev_json:
        raise SystemExit(f"{json_path}: the original's reader gives other note events from the JSON")
    return len(from_json.sections), len(from_json.tracks), sum(len(v) for v in ev_json.values())


def original_scores(source):
    """(group, name, path) of the templates and the example scores, sorted."""
    found = []
    beds = os.path.join(source, "src", "vidgen", "studio", "beds")
    for name in sorted(os.listdir(beds)):
        if name.endswith(".yaml"):
            found.append(("beds", name[:-5], os.path.join(beds, name)))
    listed = subprocess.run(["git", "-C", source, "ls-files", "examples"], capture_output=True, text=True, check=True).stdout.split()
    for rel in sorted(listed):
        parts = rel.split("/")
        if rel.endswith(".yaml") and len(parts) >= 3 and parts[-3:-1] == ["assets", "music"]:
            found.append(("examples", parts[-1][:-5], os.path.join(source, rel)))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("score", nargs="?", help="a YAML score file")
    parser.add_argument("-o", "--output", help="the JSON file (default: the score's path with .json)")
    parser.add_argument("--all", action="store_true", help="convert the original's templates and example scores")
    parser.add_argument("--check", action="store_true", help="compare YAML and JSON through the original's reader")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="the schu-video-generator checkout")
    parser.add_argument("--out", help="the folder --all writes to (default: tests/fixtures/synth/scores, with the "
                        "templates in examples/Synth/templates; with --out the templates go to OUT/templates)")
    args = parser.parse_args()
    if args.all == bool(args.score):
        parser.error("give one SCORE.yaml or --all")
    if args.score:
        target = args.output or os.path.splitext(args.score)[0] + ".json"
        data = convert_file(args.score, target)
        print(f"wrote {target}")
        if args.check:
            score_file, events = import_source(args.source)
            print("check: %d sections, %d tracks, %d events: same" % check_pair(score_file, events, data, target))
        return
    head, dirty = source_commit(args.source)
    if not head.startswith(PINNED_COMMIT) or dirty:
        print(f"warning: the source is at {head}{' with changes' if dirty else ''}, the port is pinned to {PINNED_COMMIT}")
    score_file, events = import_source(args.source)
    # A folder given with --out holds everything, the templates too, so the repository's copies stay as they are.
    templates = os.path.join(args.out, "templates") if args.out else TEMPLATES
    args.out = args.out or DEFAULT_OUT
    manifest = {"source": "schu-video-generator", "commit": head, "changed_files": dirty, "scores": []}
    for group, name, path in original_scores(args.source):
        target = os.path.join(templates, name + ".json") if group == "beds" else os.path.join(args.out, group, name + ".json")
        data = convert_file(path, target)
        sections, tracks, count = check_pair(score_file, events, data, target)
        rel = os.path.relpath(path, args.source)
        manifest["scores"].append({"file": f"{group}/{name}.json", "from": rel})
        print(f"{group}/{name}.json  from {rel}: {sections} sections, {tracks} tracks, {count} events, the same through the reader")
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        f.write(to_json_text(manifest))
    print(f"{len(manifest['scores'])} scores converted and checked; source {head}")


if __name__ == "__main__":
    main()
