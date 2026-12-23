#!/usr/bin/env python3
"""Generate a tiny RANDOM Mamba-2 parity fixture with n_groups = 2 for
tests/TestNeuralPretrained.pas (the model is randomly initialized from a pico
config, never downloaded).

The mamba-ssm package gives each of the n_groups channel spans of the gated
RMSNorm its own RMS. Hugging Face's mamba2 class (MambaRMSNormGated) takes one
RMS over the full d_inner for any n_groups. The fixture holds one checkpoint
and the reference logits of both norms:

  _logits.json            mixer.norm of every block replaced by transformers'
                          Zamba2RMSNormGated with group_size d_inner // n_groups
                          and the same weight and eps; nothing else is patched
  _full_width_logits.json Hugging Face's mamba2 class as it is

The logits come from HF transformers 5.17.0 on the CPU without the mamba_ssm
kernels. The projections run in float64, but the reference casts the scan and
the gated norm to float32: compare the logits at 1e-4, not tighter.

Coded by Claude (AI).

Usage (from the repo root, with transformers==5.17.0 and torch installed):
  python3 tools/make_pico_mamba2_groups_fixture.py
writes tests/fixtures/tiny_mamba2_groups{.safetensors,_config.json,
_logits.json,_full_width_logits.json}.
"""
import importlib.util
import json

import torch
from safetensors.torch import save_file
from transformers import Mamba2Config, Mamba2ForCausalLM
from transformers.models.zamba2.modeling_zamba2 import Zamba2RMSNormGated

HIDDEN = 8
LAYERS = 2
VOCAB = 13
STATE = 4
NUM_HEADS = 4
HEAD_DIM = 4             # d_inner = expand*hidden = 4*4 = 16
N_GROUPS = 2             # 2 heads share B/C; the norm spans 8 channels
D_INNER = NUM_HEADS * HEAD_DIM
SEQ_LEN = 8
N_SEQUENCES = 3
FIXTURE = 'tests/fixtures/tiny_mamba2_groups'

torch.manual_seed(20261223)

cfg_dict = {
    'architectures': ['Mamba2ForCausalLM'],
    'model_type': 'mamba2',
    'vocab_size': VOCAB,
    'hidden_size': HIDDEN,
    'num_hidden_layers': LAYERS,
    'state_size': STATE,
    'num_heads': NUM_HEADS,
    'head_dim': HEAD_DIM,
    'n_groups': N_GROUPS,
    'expand': 2,
    'conv_kernel': 4,
    'chunk_size': 8,
    'use_bias': False,
    'use_conv_bias': True,
    'layer_norm_epsilon': 1e-5,
    'rms_norm': True,
    'tie_word_embeddings': False,
    'use_cache': True,
    'bos_token_id': 0,
    'eos_token_id': 0,
    'pad_token_id': 0,
}
assert importlib.util.find_spec('mamba_ssm') is None, \
    'mamba_ssm is installed: the logits would come from its kernels'
model = Mamba2ForCausalLM(Mamba2Config(**cfg_dict))

# Pinned inputs (3+ rows: the Pascal parity helper requires it).
sequences = [[(5 * i + 3 * s + s * s) % (VOCAB - 1) + 1
              for i in range(SEQ_LEN)] for s in range(N_SEQUENCES)]

# O(1) weights: with the default init every block is almost a no-op at this
# width and the logits would not show the norm.
with torch.no_grad():
    model.backbone.embeddings.weight.normal_(0.0, 0.8)
    model.backbone.norm_f.weight.normal_(1.0, 0.25)
    model.lm_head.weight.normal_(0.0, 0.5)
    for layer in model.backbone.layers:
        layer.norm.weight.normal_(1.0, 0.25)
        mx = layer.mixer
        mx.A_log.uniform_(-1.0, 1.5)
        mx.D.normal_(0.0, 0.8)
        mx.dt_bias.normal_(0.0, 0.8)
        mx.conv1d.weight.normal_(0.0, 0.5)
        mx.conv1d.bias.normal_(0.0, 0.4)
        mx.in_proj.weight.normal_(0.0, 0.5)
        mx.norm.weight.normal_(1.0, 0.25)
        mx.out_proj.weight.normal_(0.0, 0.5)

model = model.double().eval()


def write_logits(suffix):
    with torch.no_grad():
        logits = torch.stack([
            model(input_ids=torch.tensor([s]), use_cache=False).logits[0]
            for s in sequences])
    with open(FIXTURE + suffix, 'w') as f:
        json.dump({'sequences': sequences, 'logits': logits.tolist()}, f)
    return logits


sd = {k: v.to(torch.float32).clone().contiguous()
      for k, v in model.state_dict().items()}
save_file(sd, FIXTURE + '.safetensors')
with open(FIXTURE + '_config.json', 'w') as f:
    json.dump(cfg_dict, f, indent=1)

full_width_logits = write_logits('_full_width_logits.json')
for layer in model.backbone.layers:
    grouped_norm = Zamba2RMSNormGated(D_INNER, D_INNER // N_GROUPS,
                                      eps=layer.mixer.norm.variance_epsilon)
    grouped_norm.weight = layer.mixer.norm.weight
    layer.mixer.norm = grouped_norm
grouped_logits = write_logits('_logits.json')

# The two norms must give other logits, else the fixture cannot tell them apart.
d = (grouped_logits - full_width_logits).abs().max().item()
assert d > 1e-2, f'the norm group size had no effect ({d})'
print(f'norm group size {D_INNER // N_GROUPS} vs {D_INNER}: '
      f'max |logit diff| = {d:.4f}')
print(f'wrote {FIXTURE}.safetensors ({len(sd)} tensors) + config + logits')
