#!/usr/bin/env python3
"""A/B decode and prefill speed of ChatTerminal flag sets.

Runs `BINARY MODEL_DIR -p PROMPT --greedy --max-new-tokens N --stats FLAGS`
RUNS times per flag set, reads the decode tok/s from the `[stats] output:`
line and the prefill tok/s from the `[stats] input:` line on stderr, and
prints the medians per flag set and their ratios to the first flag set.

--env gives environment variables for one flag set ("NAME=VALUE ...", quoted);
the n-th --env goes with the n-th --flags, and a flag set without one runs
with the caller's environment.

  python3 tools/chat_ab_speed.py --binary examples/ChatTerminal/ChatTerminal \
      --model /content/models/Qwen3.5-0.8B \
      --flags "--int4 --gpu" --env "" \
      --flags "--int4 --gpu" --env "NEURAL_TILED_GEMM_MINCOLS=0"
"""
import argparse
import os
import re
import shlex
import statistics
import subprocess
import sys

DECODE_RE = re.compile(r"^\[stats\] output: .*?, decode ([0-9.]+) tok/s", re.M)
PREFILL_RE = re.compile(r"^\[stats\] input: .*?, prefill ([0-9.]+) tok/s", re.M)


def parse_env(env_text):
    env = {}
    for item in shlex.split(env_text):
        name, sep, value = item.partition("=")
        if not sep or not name:
            raise ValueError("--env item is not NAME=VALUE: %r" % item)
        env[name] = value
    return env


def run_once(binary, model, prompt, max_new_tokens, flags, extra_env, timeout):
    cmd = [binary, model, "-p", prompt, "--greedy", "--max-new-tokens",
           str(max_new_tokens), "--stats"] + flags
    env = dict(os.environ)
    env.update(extra_env)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, errors="replace", timeout=timeout, env=env)
    match = DECODE_RE.search(proc.stderr)
    if proc.returncode != 0 or not match:
        tail = "\n".join(proc.stderr.splitlines()[-10:])
        raise RuntimeError("exit %d, no decode tok/s line: %s\n%s" % (
            proc.returncode, " ".join(shlex.quote(c) for c in cmd), tail))
    prefill = PREFILL_RE.search(proc.stderr)
    return float(match.group(1)), float(prefill.group(1)) if prefill else None


def median_or_none(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def ratio_text(value, reference):
    if value is None or not reference:
        return "-"
    return "%.3f x" % (value / reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", required=True, help="ChatTerminal binary")
    parser.add_argument("--model", required=True, help="checkpoint folder")
    parser.add_argument("--flags", action="append", required=True,
                        help="one flag set, quoted; give it once per side")
    parser.add_argument("--env", action="append", default=[],
                        help="NAME=VALUE pairs for the flag set of the same position")
    parser.add_argument("--prompt", default="Write a short story about a lighthouse keeper.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per run")
    args = parser.parse_args()
    if len(args.env) > len(args.flags):
        parser.error("more --env than --flags")
    envs = [parse_env(text) for text in args.env]
    envs += [{}] * (len(args.flags) - len(envs))
    labels = []
    for flag_text, env in zip(args.flags, envs):
        env_text = " ".join("%s=%s" % item for item in sorted(env.items()))
        labels.append((env_text + " " + flag_text).strip())

    decode_medians = []
    prefill_medians = []
    for flag_text, env, label in zip(args.flags, envs, labels):
        flags = shlex.split(flag_text)
        decode_speeds = []
        prefill_speeds = []
        for run_pos in range(args.runs):
            decode, prefill = run_once(args.binary, args.model, args.prompt,
                                       args.max_new_tokens, flags, env, args.timeout)
            decode_speeds.append(decode)
            prefill_speeds.append(prefill)
            prefill_text = "-" if prefill is None else "%.1f" % prefill
            print("run %d [%s]: decode %.1f tok/s, prefill %s tok/s" % (
                run_pos + 1, label, decode, prefill_text), flush=True)
        decode_medians.append(statistics.median(decode_speeds))
        prefill_medians.append(median_or_none(prefill_speeds))
    print()
    for label, decode, prefill in zip(labels, decode_medians, prefill_medians):
        prefill_text = "-" if prefill is None else "%.1f" % prefill
        print("median decode %.1f tok/s (%s), prefill %s tok/s (%s) : [%s]" % (
            decode, ratio_text(decode, decode_medians[0]), prefill_text,
            ratio_text(prefill, prefill_medians[0]), label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
