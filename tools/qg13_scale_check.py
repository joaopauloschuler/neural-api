#!/usr/bin/env python3
"""For each 2-D weight of a safetensors checkpoint (directory or file), count
the Q4_0 blocks (32 along the last axis) whose scale, extreme / -8, is not a
normal half: |scale| below 2**-14 (and not 0) or above 65504. Such a tensor
makes its int4 layer keep FP32 block scales under QG13
(BlockScalesExactInHalf). Prints only the tensors with such blocks.

  python3 tools/qg13_scale_check.py /content/models/Qwen3.5-0.8B
"""
import glob
import os
import sys

import torch
from safetensors import safe_open


def main():
    path = sys.argv[1]
    files = sorted(glob.glob(os.path.join(path, "*.safetensors"))) if os.path.isdir(path) else [path]
    total = 0
    for name_file in files:
        with safe_open(name_file, "pt") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                if tensor.dim() != 2 or tensor.shape[1] % 32 != 0:
                    continue
                total += 1
                blocks = tensor.float().reshape(tensor.shape[0], -1, 32)
                extreme = blocks.abs().amax(dim=2)
                scale = extreme / 8
                bad = ((scale != 0) & (scale < 2.0 ** -14)) | (scale > 65504)
                count = int(bad.sum())
                if count:
                    print("%s %s: %d of %d blocks not a normal half (min nonzero scale %.3e)" % (
                        name, tuple(tensor.shape), count, bad.numel(),
                        float(scale[scale > 0].min())))
    print("2-D tensors checked: %d" % total)


if __name__ == "__main__":
    main()
