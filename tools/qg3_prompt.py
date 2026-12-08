#!/usr/bin/env python3
"""Writes the QG3 long prompt: a deterministic log text of about TOKENS
tokens under the checkpoint's tokenizer (the chat template adds a few).

  python3 tools/qg3_prompt.py /content/models/Qwen3.5-0.8B 1985 /content/qg3/prompt2000.txt
"""
import sys

from transformers import AutoTokenizer


def main():
    model, target, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    tokenizer = AutoTokenizer.from_pretrained(model)
    words = ("harbor lantern storm tide gull rope cliff fog signal ship keeper "
             "island stair glass oil wick log bell rock wave").split()
    lines = []
    head = "Read the following log and then summarize it in three sentences.\n"
    day = 0
    while len(tokenizer(head + "\n".join(lines))["input_ids"]) < target:
        day += 1
        lines.append("Day %d: the keeper checked the %s, saw the %s near the %s, "
                     "and wrote %d lines about it." % (
                         day, words[day % 20], words[(day * 7) % 20],
                         words[(day * 3 + 5) % 20], day * 3 % 17 + 2))
    text = head + "\n".join(lines)
    with open(out_path, "w") as handle:
        handle.write(text)
    print("%d tokens, %d characters -> %s" % (
        len(tokenizer(text)["input_ids"]), len(text), out_path))


if __name__ == "__main__":
    main()
