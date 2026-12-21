#!/usr/bin/env python3
"""Reference data for the Synth studio's "Ask an agent" (tasklist S16) from the original Python
studio of schu-video-generator (MIT, same authors), src/vidgen/studio_app/agent.py and checks.py.

Only pure functions are called (no agent, no provider, no network, nothing written but --out):
  replies      agent.parse_reply of a handful of replies ({score, explanations, summary}); the
               original prefers a ```yaml block, the port a ```json one, so the original reads
               each reply with "```json" written "```yaml"
  explanations agent.clean_explanations / clean_summary (the result or the error's words)
  diffs        agent.diff_summary of score pairs (difflib.unified_diff, n=1, cut at 80 lines)
  headlines    checks.headline of reports given as facts, findings and sections
  prompts      agent.prompt_text with the port's JSON fence, check heading and no empty sections
Writes tests/fixtures/synth/agent.json (--out), read by tests/TestNeuralSynthAgent.pas.
  ( ulimit -v 3145728; /home/bpsa/x/bin/python -I tools/synth_agent_fixture.py )
--source: the schu-video-generator checkout (default: ../schu-video-generator).
"""
import argparse
import json
import os
import subprocess
import sys
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCE = os.path.join(os.path.dirname(REPO), "schu-video-generator")
OUT = os.path.join(REPO, "tests", "fixtures", "synth", "agent.json")
PINNED_COMMIT = "d809763"

SCORE = {"key": "A minor", "tempo": 120, "progression": "i VI III VII",
         "sections": [{"name": "intro", "bars": 2}, {"name": "verse", "bars": 4}],
         "tracks": {"kick": {"instrument": "kick", "steps": "x... x... x... x..."},
                    "bass": {"instrument": "bass", "steps": "1 . 1 . 5 . 1 ."}}}
SCORE_TEXT = json.dumps(SCORE, indent=2)

REPLIES = [
    "summary: slower intro\n```json\n" + SCORE_TEXT + "\n```\nn1: made the intro slower\nn2: kept the bass",
    "**Summary:** **brighter kick**\n\nSome words.\n```\nnot this\n```\n```text\n" + SCORE_TEXT +
    "\n```\n- **n3**: the kick is brighter\n* `n4` - second line\n• n5 – third\n  n6) fourth   \n"
    "n7 — fifth\nn1: first\nn1: again (ignored)\nn123456: too many digits\nn0: zero\n",
    SCORE_TEXT,
    "no block here\nn2. only a line\nsummary:   \n",
    "```json\n[{\"op\": \"set\", \"path\": \"tempo\", \"value\": 100}]\n```\nsummary: tempo 100\nn1:: colons\n"
    "n9:    \n",
    "```text\nfirst: block\n```\n```json\n{\"a\": 1}\n```\n```\nlonger block here with more text\n```\n",
    "summary: one\nSUMMARY: two\n```json\n{}\n```\r\nn1: windows line\r\n",
    "``` json extra words\n{\"x\": 1}\n```",
]

EXPLANATIONS = [
    ({"n1": "  a   line\twith  spaces "}, "  a summary  "),
    ({"n2": "x" * 700}, "y" * 100),
    ({"n0": "zero"}, None),
    ({"n1": "   "}, ""),
    ({"n99999": "last"}, "   "),
]


def score_with(**changes):
    out = json.loads(SCORE_TEXT)
    out.update(changes)
    return json.dumps(out, indent=2)


def long_score(count):
    tracks = {f"t{i}": {"instrument": "kick", "steps": "x... x... x... x...", "volume": 0} for i in range(count)}
    return json.dumps(dict(SCORE, tracks=tracks), indent=2)


def changed_long(count):
    doc = json.loads(long_score(count))
    for i in range(0, count, 7):
        doc["tracks"][f"t{i}"]["volume"] = -3
    doc["tempo"] = 100
    return json.dumps(doc, indent=2)


DIFFS = [
    ("tempo", SCORE_TEXT, score_with(tempo=100), "set tempo 100"),
    ("same", SCORE_TEXT, SCORE_TEXT, "nothing"),
    ("sections", SCORE_TEXT, score_with(sections=[{"name": "intro", "bars": 2}, {"name": "drop", "bars": 2},
                                                  {"name": "verse", "bars": 4}]), "add a section"),
    ("long, popular lines", long_score(60), changed_long(60), "many volumes"),
    ("from empty", "", SCORE_TEXT, "all new"),
]

HEADLINES = [
    {"facts": {"voice_share": 0.4251, "bass_share": 0.125, "highs_db": -17.5, "lufs": -28.04, "true_peak": -9.95},
     "findings": [{"topic": "voice range", "level": "fix", "text": "too much"},
                  {"topic": "bass", "level": "note", "text": "a lot"},
                  {"topic": "sections", "level": "note", "text": "the lift is flat"},
                  {"topic": "sections", "level": "fix", "text": "the lift drops"},
                  {"topic": "sections", "level": "note", "text": "the build is weak"},
                  {"topic": "bass", "level": "ok", "text": "fine after all"}],
     "sections": [{"name": "intro"}, {"name": "build", "build_db": 2.25}, {"name": "lift", "lift_db": -0.04}]},
    {"facts": {"voice_share": 0.005, "bass_share": 0.995, "highs_db": 0.5, "lufs": -27.95, "true_peak": -1.05},
     "findings": [], "sections": []},
]


def requests(agent):
    base_note = {"id": "n1", "text": "this part drags", "bar": 3, "beat": 2, "section": "verse", "seconds": 4.25,
                 "made_on": "v1"}
    moved = dict(base_note, id="n2", text='quote "here"', seconds=9.95, moved="was bar 2 on v1; the sections changed")
    check = {"verdict": "fine", "level": "ok", "headline": [], "findings": [], "text": "line one\nline two\n\n"}
    diff = {"parent": 1, "version": 2, "label": "set tempo 100", "changed_lines": 2, "diff": "--- v1\n+++ v2\n@@ -1 +1 @@"}
    common = {"format": 1, "id": "r1", "created": "2026-12-16T12:00:00", "session": "s",
              "instruction": "Polish the rhythm.", "reply_format": agent.REPLY_FORMAT,
              "blank": False, "for_narration": False}
    return [
        dict(common, title="calm", base=2, score=SCORE_TEXT + "\n\n", notes=[base_note, moved], check=check, diff=diff),
        dict(common, title="", base=1, score=SCORE_TEXT, notes=[], check=None, diff=None),
        dict(common, title=None, base=4, score=SCORE_TEXT, notes=[base_note], check=dict(check, text=None), diff=None),
    ]


def studio_prompt(request, text):
    """Keep the original prompt layout except for the port's heading and omitted empty sections."""
    text = text.replace("```yaml", "```json")
    if not request["notes"]:
        text = text[:text.index("## Notes")] + text[text.index("## The score"):]
    header = "## The check report"
    if not (request["check"] or {}).get("text"):
        return text[:text.index(header)].rstrip("\n") + "\n"
    return text.replace(header + " (vidgen music check: how it sits under narration)", header)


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
    from vidgen.studio_app import agent, checks

    replies = []
    for text in REPLIES:
        got = agent.parse_reply(text.replace("```json", "```yaml"))
        replies.append({"text": text, "score": got["score"], "explanations": got["explanations"],
                        "summary": got["summary"]})
    explanations = []
    for given, summary in EXPLANATIONS:
        out = {"given": given, "summary_given": summary}
        try:
            out["explanations"] = agent.clean_explanations(given)
        except VidgenError as exc:
            out["error"] = str(exc)
        out["summary"] = agent.clean_summary(summary)
        explanations.append(out)
    diffs = []
    for name, before, after, label in DIFFS:
        texts = {1: before, 2: after}
        session = SimpleNamespace(versions=[SimpleNamespace(number=1, parent=None, label="start"),
                                            SimpleNamespace(number=2, parent=1, label=label)],
                                  text=lambda n: texts[n])
        diffs.append({"name": name, "before": before, "after": after, "label": label,
                      "summary": agent.diff_summary(session, 2)})
    headlines = []
    for case in HEADLINES:
        report = SimpleNamespace(facts=case["facts"], sections=case["sections"],
                                 findings=[SimpleNamespace(**f) for f in case["findings"]])
        headlines.append({"doc": case, "headline": checks.headline(report)})
    prompts = []
    for request in requests(agent):
        request["reply_format"] = request["reply_format"].replace("```yaml", "```json")
        text = studio_prompt(request, agent.prompt_text(request))
        prompts.append({"request": request, "prompt": text})
    doc = {"source": "schu-video-generator", "commit": commit, "tool": "tools/synth_agent_fixture.py",
           "replies": replies, "explanations": explanations, "diffs": diffs, "headlines": headlines,
           "prompts": prompts}
    text = json.dumps(doc, ensure_ascii=False, indent=1) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {args.out}: {len(text)} bytes, {len(replies)} replies, {len(explanations)} explanations,"
          f" {len(diffs)} diffs, {len(headlines)} headlines, {len(prompts)} prompts")


if __name__ == "__main__":
    main()
