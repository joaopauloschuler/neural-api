#!/usr/bin/env python3
"""Reference of a real bitsandbytes 4-bit checkpoint, written by transformers
and bitsandbytes, for TestBnb4bitRealCheckpointAgainstBitsandbytes.

Coded by Claude (AI).

Needs CUDA, torch, transformers and bitsandbytes (run it on a Colab GPU VM).

    python3 tools/bnb_reference.py MODEL_DIR OUT.safetensors [--new-tokens 32]

MODEL_DIR is a checkpoint directory that a bitsandbytes 4-bit save_pretrained
wrote (e.g. unsloth/SmolLM2-135M-Instruct-bnb-4bit). The tool loads it with
transformers on CUDA as its config.json says, with FP32 compute: every
non-quantized tensor widened to FP32, and every bnb.nn.Linear4bit with
compute_dtype float32 and quant_state.dtype float32, so that each linear
multiplies by the FP32 decode of its 4-bit codes (the decode
TNNetBnb4bitReader gives; stock transformers decodes into the file's
quant_state dtype, e.g. bfloat16). TF32 is off, attention is "eager" and the
run is deterministic.

OUT.safetensors holds:
  prompt_ids   I64 [P]  CHAT_MESSAGES rendered with the checkpoint's own chat
                        template (add_generation_prompt) and tokenized; a
                        template that refuses the system role (Gemma) gets
                        CHAT_MESSAGES without it.
  greedy_ids   I64 [N]  N greedy ids after prompt_ids; each step runs the whole
                        sequence again (no KV cache), no stop at EOS.
  logit_ids    I64 [P+N] prompt_ids followed by greedy_ids.
  logits       F32 [P+N, vocab] the logits of one forward over logit_ids.
  <X>.rows     F32 [R, in] rows <X>.row_index of the bitsandbytes decode
  <X>.row_index I64 [R]  (dequantize_4bit, FP32) of the quantized linear X,
                        for all seven linears of the first and the last block
                        and q_proj and down_proj of the middle block.
and in "__metadata__" one key, "bnb_reference", a JSON object: "messages" (the
messages rendered), "quantized_linears" (count of bnb.nn.Linear4bit) and
"linears", which gives for each X its quant_type, double_quant, the
quant_state dtype the file states, shape, and the float64 sum and sum of
squares of the whole decode. Two runs write byte-identical files.
"""
import argparse
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import bitsandbytes as bnb
import bitsandbytes.functional as bnbf
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

CHAT_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "The capital of France is Paris."},
    {"role": "user", "content": "Explain in a few sentences why the sky is blue."},
]
DEFAULT_NEW_TOKENS = 32
LINEAR_SUFFIXES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                   "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                   "mlp.down_proj"]
MIDDLE_BLOCK_SUFFIXES = ["self_attn.q_proj", "mlp.down_proj"]


def chat_prompt_ids(tokenizer):
    """Prompt ids and the messages rendered: without the system message when
    the template refuses a system role (Gemma)."""
    messages = CHAT_MESSAGES
    try:
        rendered = tokenizer.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=True)
    except Exception as error:
        print("template refuses the system message:", error)
        messages = CHAT_MESSAGES[1:]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False,
                                                 add_generation_prompt=True)
    # The template writes the special tokens (BOS included) itself.
    return tokenizer(rendered, add_special_tokens=False)["input_ids"], messages


def compared_linears(block_count):
    middle = block_count // 2
    names = []
    for block in (0, middle, block_count - 1):
        suffixes = MIDDLE_BLOCK_SUFFIXES if block == middle else LINEAR_SUFFIXES
        names += [f"model.layers.{block}.{s}" for s in suffixes]
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir")
    parser.add_argument("out")
    parser.add_argument("--new-tokens", type=int, default=DEFAULT_NEW_TOKENS)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    with open(os.path.join(args.model_dir, "config.json")) as f:
        config = json.load(f)
    print("quantization_config:", json.dumps(config["quantization_config"]))
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float32, device_map="cuda",
        attn_implementation="eager")
    model.eval()
    # transformers 5.24 keeps the file's dtype (bfloat16) for a pre-quantized
    # checkpoint whatever `dtype` says, so the tool widens it here.
    for param in model.parameters():
        if not isinstance(param, bnb.nn.Params4bit) and param.is_floating_point():
            param.data = param.data.float()

    file_dtypes = {}
    for name, module in model.named_modules():
        if isinstance(module, bnb.nn.Linear4bit):
            state = module.weight.quant_state
            file_dtypes[name] = str(state.dtype).replace("torch.", "")
            module.compute_dtype = torch.float32
            state.dtype = torch.float32
    print("quantized linears:", len(file_dtypes),
          "quant_state dtypes:", sorted(set(file_dtypes.values())))

    tensors = {}
    linears = {}
    block_count = config["num_hidden_layers"]
    for name in compared_linears(block_count):
        module = model.get_submodule(name)
        state = module.weight.quant_state
        decoded = bnbf.dequantize_4bit(module.weight.data, state)
        assert decoded.dtype == torch.float32, name
        out_features = decoded.shape[0]
        rows = [0, 1, out_features // 2, out_features - 2, out_features - 1]
        key = name + ".weight"
        tensors[key + ".rows"] = decoded[rows].contiguous().cpu()
        tensors[key + ".row_index"] = torch.tensor(rows, dtype=torch.int64)
        as_double = decoded.double()
        linears[key] = {
            "quant_type": state.quant_type,
            "double_quant": bool(state.nested),
            "dtype": file_dtypes[name],
            "shape": list(decoded.shape),
            "sum": as_double.sum().item(),
            "sum_sq": (as_double * as_double).sum().item(),
        }
        print(f"  {key}: {linears[key]}")

    prompt_ids, messages = chat_prompt_ids(tokenizer)
    ids = list(prompt_ids)
    print("prompt ids:", len(prompt_ids))
    with torch.no_grad():
        for _ in range(args.new_tokens):
            step_logits = model(torch.tensor([ids], device="cuda"),
                                use_cache=False).logits[0, -1]
            assert step_logits.dtype == torch.float32
            ids.append(int(torch.argmax(step_logits)))
        logits = model(torch.tensor([ids], device="cuda"),
                       use_cache=False).logits[0].float().cpu()
    greedy_ids = ids[len(prompt_ids):]
    print("greedy ids:", greedy_ids)
    print("greedy text:", repr(tokenizer.decode(greedy_ids)))
    gaps = []
    for step, token in enumerate(greedy_ids):
        top2 = torch.topk(logits[len(prompt_ids) - 1 + step], 2)
        gaps.append((top2.values[0] - top2.values[1]).item())
        if int(top2.indices[0]) != token:
            print(f"  step {step}: the full-sequence argmax {int(top2.indices[0])}"
                  f" differs from the greedy id {token}")
    print(f"smallest top-2 logit gap over the greedy steps: {min(gaps):.6g} "
          f"at step {gaps.index(min(gaps))}")

    tensors["prompt_ids"] = torch.tensor(prompt_ids, dtype=torch.int64)
    tensors["greedy_ids"] = torch.tensor(greedy_ids, dtype=torch.int64)
    tensors["logit_ids"] = torch.tensor(ids, dtype=torch.int64)
    tensors["logits"] = logits.contiguous()
    # One metadata key: safetensors writes several in no fixed order.
    summary = {"messages": messages, "quantized_linears": len(file_dtypes),
               "linears": linears}
    save_file(tensors, args.out, metadata={"bnb_reference": json.dumps(summary)})
    print("wrote", args.out, os.path.getsize(args.out), "bytes")


if __name__ == "__main__":
    main()
