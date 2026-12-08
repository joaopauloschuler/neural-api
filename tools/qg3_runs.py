#!/usr/bin/env python3
"""Repeated ChatTerminal runs that keep every stderr log (QG3 measurements).

Runs `BINARY MODEL -p PROMPT --max-new-tokens N --stats FLAGS` for each flag
set, RUNS rounds, interleaved (A, B, A, B, ...), with no flag added (pass
--greedy in FLAGS when wanted). Each run's stderr goes to
OUTDIR/LABEL_rROUND.err. Prints per run and per flag set: decode tok/s,
prefill tok/s, the per-step phase line; then min / median / max and the
spread (max - min) / median per flag set.

  python3 tools/qg3_runs.py --binary bin/x86_64-linux/bin/ChatTerminal \
      --model /content/models/Qwen3.5-0.8B --outdir /content/qg3 --runs 7 \
      --side "base|--int4 --gpu --greedy|" \
      --side "serial|--int4 --gpu --greedy --serial|"
  --side is "LABEL|FLAGS|NAME=VALUE ..."; --prompt-file reads the prompt.
"""
import argparse
import os
import re
import shlex
import statistics
import subprocess
import sys

DECODE_RE = re.compile(r"^\[stats\] output: .*?, decode ([0-9.]+) tok/s", re.M)
PREFILL_RE = re.compile(r"^\[stats\] input: prompt (\d+) tokens.*?, prefill ([0-9.]+) tok/s", re.M)
TTFT_RE = re.compile(r"^\[stats\] input: .*?TTFT (\d+) ms", re.M)
STEP_RE = re.compile(r"^\[stats\] per decode step \(ms\): (.*)$", re.M)


def parse_side(text):
    label, flags, env_text = (text.split("|") + ["", ""])[:3]
    env = {}
    for item in shlex.split(env_text):
        name, _, value = item.partition("=")
        env[name] = value
    return label, shlex.split(flags), env


def summary(values):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    med = statistics.median(values)
    return "min %.1f median %.1f max %.1f spread %.1f%% (n=%d)" % (
        min(values), med, max(values), 100.0 * (max(values) - min(values)) / med, len(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--side", action="append", required=True)
    parser.add_argument("--prompt", default="Write a short story about a lighthouse keeper.")
    parser.add_argument("--prompt-file")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    prompt = open(args.prompt_file).read().strip() if args.prompt_file else args.prompt
    os.makedirs(args.outdir, exist_ok=True)
    sides = [parse_side(s) for s in args.side]
    decode = {s[0]: [] for s in sides}
    prefill = {s[0]: [] for s in sides}
    ttft = {s[0]: [] for s in sides}
    for round_pos in range(1, args.runs + 1):
        for label, flags, extra_env in sides:
            cmd = [args.binary, args.model, "-p", prompt, "--max-new-tokens",
                   str(args.max_new_tokens), "--stats"] + flags
            env = dict(os.environ)
            env.update(extra_env)
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, errors="replace", timeout=args.timeout, env=env)
            log = os.path.join(args.outdir, "%s_r%d.err" % (label, round_pos))
            with open(log, "w") as handle:
                handle.write(proc.stderr)
            with open(log[:-4] + ".out", "w") as handle:
                handle.write(proc.stdout)
            dm = DECODE_RE.search(proc.stderr)
            pm = PREFILL_RE.search(proc.stderr)
            sm = STEP_RE.search(proc.stderr)
            if proc.returncode != 0 or not dm:
                print("run %d [%s]: exit %d, no stats line (%s)" % (
                    round_pos, label, proc.returncode, log), flush=True)
                continue
            decode[label].append(float(dm.group(1)))
            prefill[label].append(float(pm.group(2)) if pm else None)
            tm = TTFT_RE.search(proc.stderr)
            ttft[label].append(float(tm.group(1)) / 1000.0 if tm else None)
            print("run %d [%s]: decode %s tok/s, prefill %s tok/s (%s tokens), TTFT %s s, step %s" % (
                round_pos, label, dm.group(1), pm.group(2) if pm else "-",
                pm.group(1) if pm else "-", "%.3f" % (float(tm.group(1)) / 1000.0) if tm else "-",
                sm.group(1) if sm else "-"), flush=True)
    print()
    base = None
    for label, _, _ in sides:
        med = statistics.median(decode[label]) if decode[label] else None
        if base is None:
            base = med
        ratio = "%.3f x" % (med / base) if med and base else "-"
        print("[%s] decode: %s, %s of first; prefill: %s; TTFT: %s" % (
            label, summary(decode[label]), ratio, summary(prefill[label]),
            summary([t * 1000.0 for t in ttft[label] if t is not None]) + " (ms)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
