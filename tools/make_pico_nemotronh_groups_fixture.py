#!/usr/bin/env python3
"""Generate a tiny RANDOM Nemotron-H parity fixture with n_groups = 2 for
tests/TestNeuralPretrained.pas (the model is randomly initialized from a pico
config, never downloaded).

Nemotron-H builds its Mamba-2 mixer norm as Zamba2RMSNormGated with
group_size = d_inner // n_groups: each span of group_size channels is divided
by its own RMS. The tiny_nemotronh fixture has n_groups = 1, where that equals
one RMS over the full d_inner, so only this fixture tells the two apart. The
schedule is "MM": two Mamba-2 blocks and nothing else.

The reference logits come from HF transformers 5.17.0 on the CPU without the
mamba_ssm kernels. The projections run in float64, but the reference casts the
scan (A, B, C, x) and the gated norm to float32, so the logits carry float32
rounding; compare them at 1e-4, not tighter.

Coded by Claude (AI).

Usage (from the repo root, with transformers==5.17.0 and torch installed):
  python3 tools/make_pico_nemotronh_groups_fixture.py
writes tests/fixtures/tiny_nemotronh_groups{.safetensors,_config.json,_logits.json}.
"""
import copy
import importlib.util
import json

import torch
from safetensors.torch import save_file
from transformers import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import (
    NemotronHForCausalLM,
)

HIDDEN = 8
VOCAB = 13
PATTERN = "MM"
STATE = 4
MAMBA_HEADS = 4
MAMBA_HEAD_DIM = 4       # d_inner = 4*4 = 16
N_GROUPS = 2             # 2 heads share B/C; the norm spans 8 channels
D_INNER = MAMBA_HEADS * MAMBA_HEAD_DIM
SEQ_LEN = 7
N_SEQUENCES = 3
FIXTURE = 'tests/fixtures/tiny_nemotronh_groups'

torch.manual_seed(20261222)

cfg_dict = {
    'architectures': ['NemotronHForCausalLM'],
    'model_type': 'nemotron_h',
    'vocab_size': VOCAB,
    'hidden_size': HIDDEN,
    'hybrid_override_pattern': PATTERN,
    'num_attention_heads': 4,
    'num_key_value_heads': 2,
    'head_dim': 3,
    'attention_bias': False,
    'intermediate_size': 12,
    'mlp_hidden_act': 'relu2',
    'mlp_bias': False,
    'ssm_state_size': STATE,
    'mamba_num_heads': MAMBA_HEADS,
    'mamba_head_dim': MAMBA_HEAD_DIM,
    'n_groups': N_GROUPS,
    'conv_kernel': 4,
    'chunk_size': 8,
    'use_bias': False,
    'use_conv_bias': True,
    'mamba_proj_bias': False,
    'layer_norm_epsilon': 1e-5,
    'tie_word_embeddings': False,
    'use_cache': True,
    'bos_token_id': 1,
    'eos_token_id': 2,
    'pad_token_id': 0,
}
config = NemotronHConfig(**cfg_dict)
assert config.layers_block_type == ['linear_attention'] * len(PATTERN), \
    config.layers_block_type
assert importlib.util.find_spec('mamba_ssm') is None, \
    'mamba_ssm is installed: the logits would come from its kernels'
model = NemotronHForCausalLM(config)
for layer in model.model.layers:
    assert layer.mixer.norm.group_size == D_INNER // N_GROUPS, \
        layer.mixer.norm.group_size

# Pinned inputs (3+ rows: the Pascal parity helper requires it).
sequences = [[(5 * i + 3 * s + s * s) % (VOCAB - 1) + 1
              for i in range(SEQ_LEN)] for s in range(N_SEQUENCES)]

# O(1) weights: with the std-0.02 init every block is almost a no-op at this
# width and the logits would not show the norm.
with torch.no_grad():
    model.model.embeddings.weight.normal_(0.0, 0.8)
    model.model.norm_f.weight.normal_(1.0, 0.25)
    model.lm_head.weight.normal_(0.0, 0.5)
    for layer in model.model.layers:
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


# use_cache=False: the transformers cache cannot report a length on a schedule
# without an attention block.
def run(m):
    with torch.no_grad():
        return torch.stack([
            m(input_ids=torch.tensor([s]), use_cache=False).logits[0]
            for s in sequences])


# The reference clamps dt to at least config.time_step_min and TNNetMamba2 does
# not: no dt of this fixture may reach that bound.
min_dt = []


def record_min_dt(mixer, args, output):
    dt = output[..., -MAMBA_HEADS:] + mixer.dt_bias
    min_dt.append(torch.nn.functional.softplus(dt).min().item())


hooks = [layer.mixer.in_proj.register_forward_hook(
    lambda _, args, output, mixer=layer.mixer:
    record_min_dt(mixer, args, output)) for layer in model.model.layers]
logits = run(model)
for hook in hooks:
    hook.remove()
assert min(min_dt) > 2 * config.time_step_min, min(min_dt)
print(f'smallest dt = {min(min_dt):.4f}, clamp = {config.time_step_min}')

# One RMS over the full d_inner must give other logits, else this fixture
# cannot see a norm that ignores n_groups.
full_width = copy.deepcopy(model)
for layer in full_width.model.layers:
    layer.mixer.norm.group_size = D_INNER
d = (run(full_width) - logits).abs().max().item()
assert d > 1e-2, f'the norm group size had no effect ({d})'
print(f'norm group size {D_INNER // N_GROUPS} vs {D_INNER}: '
      f'max |logit diff| = {d:.4f}')

sd = {k: v.to(torch.float32).clone().contiguous()
      for k, v in model.state_dict().items()}
save_file(sd, FIXTURE + '.safetensors')
with open(FIXTURE + '_config.json', 'w') as f:
    json.dump(cfg_dict, f, indent=1)
with open(FIXTURE + '_logits.json', 'w') as f:
    json.dump({'sequences': sequences, 'logits': logits.tolist()}, f)
print(f'wrote {FIXTURE}.safetensors ({len(sd)} tensors) + config + logits')
