#!/usr/bin/env python3
"""Pico bitsandbytes 4-bit fixtures, written by the real bitsandbytes.

Coded by Claude (AI).

Needs CUDA, torch, bitsandbytes, transformers and peft (run it on a Colab GPU VM).
Run from the repository root:

    python3 tools/make_pico_bnb_fixture.py [--seed N] [--out DIR]

Writes flat files into tests/fixtures/pico_bnb/:
  llama_nf4_dq.safetensors, llama_nf4_dq_config.json, llama_nf4_dq_ref.safetensors
      one pico Llama (hidden 32, intermediate 33, 1 layer, 2 heads, 1 KV head,
      vocab 32, tied embeddings, 16 positions) saved by transformers
      `save_pretrained` with NF4 + double quantization; _ref holds `input_ids`
      (I64 [1, 8]) and the transformers `logits` (F32 [1, 8, 32]).
  gpt2_nf4.safetensors, gpt2_nf4_config.json, gpt2_nf4_ref.safetensors
      a pico GPT-2 (n_embd 16, 1 layer, 2 heads, vocab 32, 16 positions) in
      NF4 form; its Conv1D weights are stored transposed, as [out, in].
  variants.safetensors
      single bnb.nn.Linear4bit state dicts, each under its own prefix:
      nf4, fp4, fp4_dq, nf4_f16, nf4_dq_f16 ([5, 39]), nf4_dq_big ([131, 127],
      260 absmax blocks = 2 nested blocks of 256), plus plain_f16 (F16 [4, 8]).
  variants_ref.safetensors
      `<name>.weight`: bnb.functional.dequantize_4bit of each [5, 39] linear,
      stored as F32 (the F16 variants decode to F16 values);
      `nf4_dq_big.weight_rows` (rows `nf4_dq_big.row_index`) and
      `nf4_dq_big.absmax_decoded` (the FP32 absmax of every block).
  int8_keys.safetensors
      the state dict of one bnb.nn.Linear8bitLt under
      model.layers.0.self_attn.q_proj (weight I8, SCB, weight_format).
  llama_nf4_dq_lora/adapter_config.json, adapter_model.safetensors, ref.safetensors
      a PEFT LoRA (r 2, lora_alpha 4, q_proj and v_proj, nonzero B) over the
      pico bnb Llama, written by PEFT's save_pretrained; ref.safetensors holds
      `input_ids` and the PEFT logits (adapter unmerged, compute dtype float32).

`decode_bnb4bit` below is the format specification in numpy; the tool asserts
that it equals the bitsandbytes decode of every quantized linear it writes.
"""
import argparse
import json
import os
import tempfile

import numpy as np
import torch
import bitsandbytes as bnb
import bitsandbytes.functional as bnbf
from safetensors.numpy import load_file
from safetensors.torch import save_file
from peft import LoraConfig, get_peft_model
from transformers import (BitsAndBytesConfig, GPT2Config, GPT2LMHeadModel,
                          LlamaConfig, LlamaForCausalLM)

DEFAULT_SEED = 17          # chosen for its argmax margin (0.37) in the pico Llama
DEFAULT_OUT = "tests/fixtures/pico_bnb"
INPUT_IDS = [1, 7, 30, 12, 4, 25, 18, 9]
MIN_ARGMAX_MARGIN = 0.3     # smallest top1 - top2 logit gap of the pico Llama
QS_SUFFIX = ".quant_state.bitsandbytes__"
LORA_DIR = "llama_nf4_dq_lora"
LORA_SEED = 8               # chosen for its argmax margin (0.30) in the adapted logits
LORA_FACTOR_STD = 0.3       # A and B values; PEFT's zero B would change nothing
MIN_LORA_LOGIT_CHANGE = 0.5
MIN_LORA_ARGMAX_MARGIN = 0.25


def decode_bnb4bit(tensors, name):
    """FP32 [out, in] weight of the quantized linear `name` (e.g. 'x.weight')."""
    qs_key = [k for k in tensors if k.startswith(name + QS_SUFFIX)][0]
    qs = json.loads(tensors[qs_key].tobytes().decode("utf-8"))
    shape = qs["shape"]
    count = int(np.prod(shape))
    packed = tensors[name].reshape(-1)
    codes = np.empty(packed.size * 2, np.uint8)
    codes[0::2] = packed >> 4            # first element: high nibble
    codes[1::2] = packed & 0x0F
    codes = codes[:count]
    absmax = tensors[name + ".absmax"]
    if "nested_blocksize" in qs:         # absmax holds U8 codes of absmax - offset
        nested_scale = np.repeat(tensors[name + ".nested_absmax"],
                                 qs["nested_blocksize"])[:absmax.size]
        absmax = (tensors[name + ".nested_quant_map"][absmax] * nested_scale
                  + np.float32(qs["nested_offset"]))
    scale = np.repeat(absmax.astype(np.float32), qs["blocksize"])[:count]
    return (tensors[name + ".quant_map"][codes] * scale).reshape(shape)


def to_numpy(state_dict, prefix=""):
    return {prefix + k: v.detach().cpu().contiguous().numpy()
            for k, v in state_dict.items()}


def bnb_decode(param):
    """bitsandbytes' own decode of a Params4bit, in quant_state.dtype."""
    return bnbf.dequantize_4bit(param.data, param.quant_state)


def bnb_absmax(param):
    qs = param.quant_state
    if not qs.nested:
        return qs.absmax.float()
    return bnbf.dequantize_blockwise(qs.absmax, qs.state2) + qs.offset


def check_decode(tensors, name, reference, tolerance):
    got = decode_bnb4bit(tensors, name)
    diff = np.abs(got - reference).max()
    rel = diff / np.abs(reference).max()
    print(f"  numpy decode vs bitsandbytes {name}: max |diff| {diff:.3g}, "
          f"relative {rel:.3g}")
    assert got.shape == reference.shape and diff <= tolerance, name
    return got


def print_listing(title, tensors, name):
    print(f"[{title}] quantized linear {name}")
    for key in sorted(k for k in tensors if k == name or k.startswith(name + ".")):
        print(f"  {key}: {tensors[key].dtype} {list(tensors[key].shape)}")
        if QS_SUFFIX in key:
            print("    " + tensors[key].tobytes().decode("utf-8"))


def make_linear4bit(weight, quant_type, double_quant):
    out_features, in_features = weight.shape
    linear = bnb.nn.Linear4bit(in_features, out_features, bias=False,
                               compress_statistics=double_quant,
                               quant_type=quant_type)
    linear.weight.data = weight.clone()
    return linear.cuda()              # Params4bit quantizes on the move to CUDA


def write_variants(out_dir, gen):
    tensors, refs = {}, {}
    small = [("nf4", "nf4", False, torch.float32),
             ("fp4", "fp4", False, torch.float32),
             ("fp4_dq", "fp4", True, torch.float32),
             ("nf4_f16", "nf4", False, torch.float16),
             ("nf4_dq_f16", "nf4", True, torch.float16)]
    for prefix, quant_type, double_quant, dtype in small:
        weight = torch.randn(5, 39, generator=gen).to(dtype)
        linear = make_linear4bit(weight, quant_type, double_quant)
        part = to_numpy(linear.state_dict(), prefix + ".")
        tensors.update(part)
        name = prefix + ".weight"
        print_listing("variants", part, name)
        codebook = bnbf.get_4bit_type(quant_type, device="cpu").numpy()
        assert part[name + ".quant_map"].tobytes() == codebook.tobytes(), name
        print(f"  quant_map is bit-equal to the {quant_type} codebook; low nibble "
              f"after the last element: {part[name][-1, 0] & 0x0F}")
        ref = bnb_decode(linear.weight)
        print(f"  bitsandbytes decode dtype: {ref.dtype}")
        refs[name] = ref.float().cpu().numpy()
        if dtype == torch.float32:
            check_decode(part, name, refs[name], 1e-6)
        else:
            got = check_decode(part, name, refs[name], 1e-3)
            # The F16 reference is the FP32 decode rounded to F16.
            assert np.array_equal(got.astype(np.float16).astype(np.float32), refs[name]), name
            # The same codes decoded with quant_state.dtype set to float32.
            linear.weight.quant_state.dtype = torch.float32
            check_decode(part, name, bnb_decode(linear.weight).cpu().numpy(), 1e-6)
    weight = torch.randn(131, 127, generator=gen)
    linear = make_linear4bit(weight, "nf4", True)
    part = to_numpy(linear.state_dict(), "nf4_dq_big.")
    tensors.update(part)
    print_listing("variants", part, "nf4_dq_big.weight")
    whole = bnb_decode(linear.weight).cpu().numpy()
    check_decode(part, "nf4_dq_big.weight", whole, 1e-6)
    rows = np.array([0, 1, 128, 129, 130], np.int64)
    refs["nf4_dq_big.row_index"] = rows
    refs["nf4_dq_big.weight_rows"] = np.ascontiguousarray(whole[rows])
    refs["nf4_dq_big.absmax_decoded"] = bnb_absmax(linear.weight).cpu().numpy()
    tensors["plain_f16"] = torch.randn(4, 8, generator=gen).half().numpy()
    save_numpy(tensors, os.path.join(out_dir, "variants.safetensors"))
    save_numpy(refs, os.path.join(out_dir, "variants_ref.safetensors"))


def write_int8_keys(out_dir, gen):
    linear = bnb.nn.Linear8bitLt(8, 4, bias=False, has_fp16_weights=False)
    linear.weight.data = torch.randn(4, 8, generator=gen).half()
    linear = linear.cuda()
    part = to_numpy(linear.state_dict(), "model.layers.0.self_attn.q_proj.")
    print("[int8_keys] Linear8bitLt state dict")
    for key, value in part.items():
        print(f"  {key}: {value.dtype} {list(value.shape)}")
    save_numpy(part, os.path.join(out_dir, "int8_keys.safetensors"))


def save_numpy(tensors, path):
    save_file({k: torch.from_numpy(np.array(v, order="C"))   # keeps 0-d shapes
               for k, v in sorted(tensors.items())}, path)


def quantized_save(model, tag, out_dir, logits_check):
    """Saves `model` in float32, reloads it in bnb NF4 form, writes the files."""
    bnb_config = BitsAndBytesConfig(load_in_4bit=True,
                                    bnb_4bit_quant_type="nf4",
                                    bnb_4bit_use_double_quant=(tag == "llama_nf4_dq"),
                                    bnb_4bit_compute_dtype=torch.float32)
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(os.path.join(tmp, "float"))
        quantized = type(model).from_pretrained(
            os.path.join(tmp, "float"), quantization_config=bnb_config,
            dtype=torch.float32, device_map="cuda")
        ids = torch.tensor([INPUT_IDS])
        with torch.no_grad():
            logits = quantized(ids.cuda()).logits.float().cpu()
        logits_check(logits[0])
        quantized.save_pretrained(os.path.join(tmp, "q"))
        with open(os.path.join(tmp, "q", "model.safetensors"), "rb") as f:
            model_bytes = f.read()
        with open(os.path.join(tmp, "q", "config.json")) as f:
            config_text = f.read()
    with open(os.path.join(out_dir, tag + ".safetensors"), "wb") as f:
        f.write(model_bytes)
    with open(os.path.join(out_dir, tag + "_config.json"), "w") as f:
        f.write(config_text)
    save_file({"input_ids": ids, "logits": logits.contiguous()},
              os.path.join(out_dir, tag + "_ref.safetensors"))
    tensors = load_file(os.path.join(out_dir, tag + ".safetensors"))
    print(f"[{tag}] quantization_config: "
          f"{json.dumps(json.loads(config_text)['quantization_config'])}")
    names = quantized_names(tensors)
    for key in sorted(tensors):         # every tensor except the sibling tensors
        if not any(key.startswith(name + ".") for name in names):
            print(f"  {key}: {tensors[key].dtype} {list(tensors[key].shape)}")
    for module_name, module in quantized.named_modules():
        if isinstance(module, bnb.nn.Linear4bit):
            name = module_name + ".weight"
            print_listing(tag, tensors, name)
            check_decode(tensors, name, bnb_decode(module.weight).float().cpu().numpy(), 1e-6)
    return tensors, quantized, logits


def quantized_names(tensors):
    return [k.split(QS_SUFFIX)[0] for k in tensors if QS_SUFFIX in k]


def argmax_margin(logits):
    top2 = torch.topk(logits, 2, dim=-1).values
    return (top2[:, 0] - top2[:, 1]).min().item()


def write_llama(out_dir, seed):
    torch.manual_seed(seed)
    config = LlamaConfig(hidden_size=32, intermediate_size=33, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, vocab_size=32,
                         max_position_embeddings=16, tie_word_embeddings=True,
                         initializer_range=0.3)
    model = LlamaForCausalLM(config).eval()

    def logits_check(logits):
        margin = argmax_margin(logits)
        print(f"[llama_nf4_dq] smallest argmax margin {margin:.4f}")
        assert margin >= MIN_ARGMAX_MARGIN, "pick another --seed"
    _, quantized, logits = quantized_save(model, "llama_nf4_dq", out_dir, logits_check)
    write_llama_lora(out_dir, quantized, logits)


def write_llama_lora(out_dir, quantized, base_logits):
    """PEFT LoRA over the bnb Llama `quantized`; its files and logits."""
    lora_config = LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4,
                             lora_dropout=0.0, target_modules=["q_proj", "v_proj"])
    peft_model = get_peft_model(quantized, lora_config).eval()
    gen = torch.Generator().manual_seed(LORA_SEED)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if ".lora_A." in name or ".lora_B." in name:
                param.copy_(torch.randn(param.shape, generator=gen) * LORA_FACTOR_STD)
        ids = torch.tensor([INPUT_IDS])
        logits = peft_model(input_ids=ids.cuda()).logits.float().cpu()
    change = (logits - base_logits).abs().max().item()
    margin = argmax_margin(logits[0])
    print(f"[{LORA_DIR}] max |logit change| {change:.4f}, argmax changed at "
          f"{(logits.argmax(-1) != base_logits.argmax(-1)).sum().item()} of "
          f"{len(INPUT_IDS)} positions, smallest argmax margin {margin:.4f}")
    assert change >= MIN_LORA_LOGIT_CHANGE and margin >= MIN_LORA_ARGMAX_MARGIN, \
        "pick another LORA_SEED"
    lora_dir = os.path.join(out_dir, LORA_DIR)
    os.makedirs(lora_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        peft_model.save_pretrained(tmp)
        with open(os.path.join(tmp, "adapter_model.safetensors"), "rb") as f:
            adapter_bytes = f.read()
        with open(os.path.join(tmp, "adapter_config.json")) as f:
            adapter_config = json.load(f)
    # Deterministic: the temp path of the base and the set order of the targets.
    adapter_config["base_model_name_or_path"] = None
    adapter_config["target_modules"] = sorted(adapter_config["target_modules"])
    with open(os.path.join(lora_dir, "adapter_model.safetensors"), "wb") as f:
        f.write(adapter_bytes)
    with open(os.path.join(lora_dir, "adapter_config.json"), "w") as f:
        json.dump(adapter_config, f, indent=2, sort_keys=True)
        f.write("\n")
    save_file({"input_ids": ids, "logits": logits.contiguous()},
              os.path.join(lora_dir, "ref.safetensors"))
    for key, value in sorted(load_file(os.path.join(lora_dir,
                                                    "adapter_model.safetensors")).items()):
        print(f"  {key}: {value.dtype} {list(value.shape)}")


def write_gpt2(out_dir, seed):
    torch.manual_seed(seed)
    config = GPT2Config(n_embd=16, n_layer=1, n_head=2, vocab_size=32,
                        n_positions=16, initializer_range=0.3)
    model = GPT2LMHeadModel(config).eval()
    tensors, _, _ = quantized_save(model, "gpt2_nf4", out_dir, lambda logits: None)
    # Conv1D stores [in, out]; compare the file's decode with W and W^T.
    for module in ("transformer.h.0.attn.c_attn", "transformer.h.0.mlp.c_fc"):
        original = model.get_submodule(module).weight.detach().numpy()
        decoded = decode_bnb4bit(tensors, module + ".weight")
        print(f"[gpt2_nf4] {module}: Conv1D weight {list(original.shape)}, "
              f"decoded {list(decoded.shape)}; max |decoded - W^T| "
              f"{np.abs(decoded - original.T).max():.3g}, max |decoded - W reshaped| "
              f"{np.abs(decoded - original.reshape(decoded.shape)).max():.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "bitsandbytes 4-bit quantizes on CUDA"
    os.makedirs(args.out, exist_ok=True)
    print(f"bitsandbytes {bnb.__version__}, torch {torch.__version__}")
    gen = torch.Generator().manual_seed(args.seed)
    write_variants(args.out, gen)
    write_int8_keys(args.out, gen)
    write_llama(args.out, args.seed)
    write_gpt2(args.out, args.seed)
    print("NF4 codebook:", bnbf.get_4bit_type("nf4", device="cpu").tolist())
    print("FP4 codebook:", bnbf.get_4bit_type("fp4", device="cpu").tolist())
    for root, _, file_names in sorted(os.walk(args.out)):
        for file_name in sorted(file_names):
            path = os.path.join(root, file_name)
            print(f"{os.path.relpath(path, args.out)}: {os.path.getsize(path)} bytes")


if __name__ == "__main__":
    main()
