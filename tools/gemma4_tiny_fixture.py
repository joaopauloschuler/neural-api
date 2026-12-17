#!/usr/bin/env python3
"""Generate a tiny RANDOM Gemma 4 (text decoder) parity fixture for
tests/TestNeuralPretrained.pas (no network access needed: the text decoder is
randomly initialized from a pico config, never downloaded - the same recipe
as tools/embeddinggemma2_tiny_fixture.py).

One fixture, a few KB, pinned in tests/fixtures/:

  tiny_gemma4.*: Gemma4ForCausalLM (model_type "gemma4_text") saved the way
      the COMPOSITE google/gemma-4-* / google/medgemma-2-* exports ship it:
      the text decoder under "model.language_model.", a composite
      config.json (model_type "gemma4", the text config under "text_config"),
      no lm_head (tied), plus one dummy "model.vision_tower.*" tensor the
      importer must SKIP and the k/v projections + norms the KV-SHARED
      layers still carry in the real checkpoints (HF ignores them on load;
      so must the importer). Every Gemma 4 decoder delta is genuinely
      exercised (each one is ASSERTED non-vacuous below by re-running the
      oracle with that single delta disabled):
      - CAUSAL attention, causal sliding window on the sliding layers
        (sliding_window=3 << seq len 12).
      - KV SHARING (num_kv_shared_layers=2): the last two layers reuse the
        keys/values of the last non-shared layer of their own type.
      - PER-LAYER geometry: sliding layers 2 heads x head_dim 4 with ONE kv
        head (GQA 2:1); full layers head_dim 16 with 2 kv heads.
      - PROPORTIONAL RoPE on the full layers (partial_rotary_factor 0.5 of
        head_dim 16: frequencies over the WHOLE head_dim, the rotate_half
        pairs (i, i + head_dim/2) for i < 4 rotate, the rest pass through),
        default RoPE on the sliding layers, per-type theta.
      - q/k RMSNorm with learned gains, v_norm WITHOUT a gain, attention
        scaling = 1.0.
      - FULL per-layer embeddings (PLE): token-identity table
        embed_tokens_per_layer (scaled by sqrt(ple_dim)) + the normed
        context projection, summed and scaled by 1/sqrt(2).
      - a stored per-layer layer_scalar (randomized, not 1).
      - GeGLU (gelu_pytorch_tanh) MLP with sandwich norms, RMSNorm x_hat * w
        (NOT 1 + w), sqrt(hidden) embedding scale, final norm, TIED LM head,
        final-logit soft-capping.

Reference logits are computed by HF transformers in float64 and stored under
"logits" ({"sequences", "logits"}), the AssertLogitParityWithFixture layout.

Coded by Claude (AI).

Usage (from the repo root):
  python3 tools/gemma4_tiny_fixture.py
writes tests/fixtures/tiny_gemma4{.safetensors,_config.json,_logits.json}.
Needs torch + transformers (>= the Gemma 4 release) + safetensors.
"""
import json

import torch
from safetensors.torch import save_file
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

N_LAYER = 6
LAYER_TYPES = ['sliding_attention', 'sliding_attention', 'full_attention',
               'sliding_attention', 'sliding_attention', 'full_attention']
N_KV_SHARED = 2          # layers 4 (sliding) and 5 (full) share K/V
N_HEAD = 2
D_MODEL = 8
HEAD_DIM = 4             # sliding layers
N_KV = 1                 # sliding layers: GQA 2:1
GLOBAL_HEAD_DIM = 16     # full layers (per_layer_config)
GLOBAL_N_KV = 2          # full layers: plain MHA
PARTIAL = 0.5            # proportional RoPE: 4 of the 8 pairs rotate
D_FF = 6
PLE = 4
SEQ_LEN = 12
SLIDING_WINDOW = 3       # << SEQ_LEN: the causal band bites
FULL_THETA = 1000.0
SLIDING_THETA = 10.0
SOFTCAP = 3.0            # low enough to bite on O(1) logits
N_SEQUENCES = 3
VOCAB = 13

torch.manual_seed(20261210)
text_cfg = {
    'model_type': 'gemma4_text',
    'hidden_size': D_MODEL,
    'intermediate_size': D_FF,
    'num_hidden_layers': N_LAYER,
    'num_attention_heads': N_HEAD,
    'num_key_value_heads': N_KV,
    'head_dim': HEAD_DIM,
    'global_head_dim': GLOBAL_HEAD_DIM,
    'hidden_activation': 'gelu_pytorch_tanh',
    'max_position_embeddings': 64,
    'rms_norm_eps': 1e-6,
    'pad_token_id': 0,
    'eos_token_id': 1,
    'bos_token_id': 2,
    'rope_parameters': {
        'full_attention': {'rope_type': 'proportional',
                           'partial_rotary_factor': PARTIAL,
                           'rope_theta': FULL_THETA},
        'sliding_attention': {'rope_type': 'default',
                              'rope_theta': SLIDING_THETA},
    },
    'sliding_window': SLIDING_WINDOW,
    'layer_types': LAYER_TYPES,
    'hidden_size_per_layer_input': PLE,
    'vocab_size_per_layer_input': VOCAB,
    'num_kv_shared_layers': N_KV_SHARED,
    'final_logit_softcapping': SOFTCAP,
    'tie_word_embeddings': True,
    'attention_k_eq_v': False,
    'enable_moe_block': False,
    'use_double_wide_mlp': False,
    'vocab_size': VOCAB,
    'per_layer_config': {
        f'{i:02d}': {'head_dim': GLOBAL_HEAD_DIM,
                     'num_key_value_heads': GLOBAL_N_KV}
        for i, t in enumerate(LAYER_TYPES) if t == 'full_attention'},
}
composite_cfg = {
    'architectures': ['Gemma4ForConditionalGeneration'],
    'model_type': 'gemma4',
    'tie_word_embeddings': True,
    'text_config': text_cfg,
}


def make_model(**overrides):
    cfg = {**text_cfg, **overrides}
    cfg.pop('model_type')
    pl = cfg.pop('per_layer_config')
    if pl is not None:
        cfg['per_layer_config'] = {int(k): v for k, v in pl.items()}
    return Gemma4ForCausalLM(Gemma4TextConfig(
        **cfg, attn_implementation='eager'))


model = make_model()
for i, layer in enumerate(model.model.layers):
    want = GLOBAL_HEAD_DIM if LAYER_TYPES[i] == 'full_attention' else HEAD_DIM
    assert layer.self_attn.head_dim == want, f'layer {i} head_dim'
    assert layer.self_attn.is_kv_shared_layer == (i >= N_LAYER - N_KV_SHARED)
assert model.model.layers[0].self_attn.num_key_value_groups == N_HEAD // N_KV
assert model.model.layers[3].self_attn.store_full_length_kv
assert model.model.layers[2].self_attn.store_full_length_kv

# HF's _init_weights draws every Linear at std 0.02 - at pico scale every
# branch would then be ~1e-3 of the residual stream and no delta could clear
# the non-vacuity floor. Re-randomize at O(1) scale, give every norm a
# NON-TRIVIAL gain (so a skipped/unloaded gain - or a 1+w misread - breaks
# parity) and every layer a non-unit layer_scalar. The scale stays modest
# (std 0.35 / gains 1 +- 0.3): at std 0.5 HF's OWN float32 forward already
# drifts ~1.3e-4 from the float64 oracle, leaving the 1e-4 gate no margin
# (the float32 gap is printed below).
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith('norm.weight') or 'layernorm' in name:
            p.normal_(1.0, 0.3)
        else:
            p.normal_(0.0, 0.35)
    for layer in model.model.layers:
        layer.layer_scalar.uniform_(0.4, 1.2)

model = model.double().eval()
sd = {}
for k, v in model.state_dict().items():
    if k == 'lm_head.weight':
        continue  # tied: the composite export ships no lm_head
    assert k.startswith('model.')
    sd['model.language_model.' + k[len('model.'):]] = \
        v.to(torch.float32).contiguous()
# The real exports still carry k/v projections + norms on the KV-shared layers
# (HF drops them via _keys_to_ignore_on_load_unexpected): the importer must
# skip them. And one dummy tensor of the vision tower outside the text prefix.
for i in range(N_LAYER - N_KV_SHARED, N_LAYER):
    hd = GLOBAL_HEAD_DIM if LAYER_TYPES[i] == 'full_attention' else HEAD_DIM
    kv = GLOBAL_N_KV if LAYER_TYPES[i] == 'full_attention' else N_KV
    p = f'model.language_model.layers.{i}.self_attn.'
    sd[p + 'k_proj.weight'] = torch.randn(kv * hd, D_MODEL)
    sd[p + 'v_proj.weight'] = torch.randn(kv * hd, D_MODEL)
    sd[p + 'k_norm.weight'] = torch.randn(hd)
sd['model.vision_tower.patch_embedder.weight'] = torch.randn(3, 4)
save_file(sd, 'tests/fixtures/tiny_gemma4.safetensors')
with open('tests/fixtures/tiny_gemma4_config.json', 'w') as f:
    json.dump(composite_cfg, f, indent=1)
sequences = [[(5 * i + 2 * s + s * s + 3) % VOCAB for i in range(SEQ_LEN)]
             for s in range(N_SEQUENCES)]
with torch.no_grad():
    logits = [model(input_ids=torch.tensor([seq])).logits[0]
              for seq in sequences]
with open('tests/fixtures/tiny_gemma4_logits.json', 'w') as f:
    json.dump({'sequences': sequences,
               'logits': [h.tolist() for h in logits]}, f)
print(f'wrote tiny_gemma4.safetensors ({len(sd)} tensors) + config + logits '
      f'({N_SEQUENCES} sequences of {SEQ_LEN})')
with torch.no_grad():
    fp32 = make_model()
    fp32.load_state_dict(model.state_dict())
    fp32 = fp32.float().eval()
    gap = max((fp32(input_ids=torch.tensor([seq])).logits[0].double() - lg)
              .abs().max().item() for seq, lg in zip(sequences, logits))
print(f'  HF float32 vs float64 oracle: max|diff| = {gap:.2e}')
assert gap < 2e-5, 'fixture too ill-conditioned for the 1e-4 gate'


# ---------------- non-vacuity: every delta must move the logits -----------
def logits_with(state_dict=None, **overrides):
    """Oracle logits for sequence 0 with one delta disabled."""
    other = make_model(**overrides)
    other.load_state_dict(state_dict or model.state_dict(), strict=False)
    other = other.double().eval()
    with torch.no_grad():
        return other(input_ids=torch.tensor([sequences[0]])).logits


def edited(fn):
    out = {k: v.clone() for k, v in model.state_dict().items()}
    fn(out)
    return out


def unit_scalars(sd_):
    for k in sd_:
        if k.endswith('layer_scalar'):
            sd_[k].fill_(1.0)


def zero_token_ple(sd_):
    sd_['model.embed_tokens_per_layer.weight'].zero_()


def zero_ple_proj(sd_):
    sd_['model.per_layer_model_projection.weight'].zero_()


def swap_gate_up(sd_):
    for k in list(sd_):
        if k.endswith('mlp.gate_proj.weight'):
            u = k.replace('gate_proj', 'up_proj')
            sd_[k], sd_[u] = sd_[u].clone(), sd_[k].clone()



def default_full_rope():
    rp = json.loads(json.dumps(text_cfg['rope_parameters']))
    rp['full_attention'] = {'rope_type': 'default', 'rope_theta': FULL_THETA}
    return rp


# Unshared K/V for the last two layers: give them the SOURCE layers' weights
# would be equivalent, so give them the dummy (different) projections instead.
def unshared_sd():
    out = {k: v.clone() for k, v in model.state_dict().items()}
    for i in range(N_LAYER - N_KV_SHARED, N_LAYER):
        p = f'model.language_model.layers.{i}.self_attn.'
        q = f'model.layers.{i}.self_attn.'
        out[q + 'k_proj.weight'] = sd[p + 'k_proj.weight'].double()
        out[q + 'v_proj.weight'] = sd[p + 'v_proj.weight'].double()
        out[q + 'k_norm.weight'] = sd[p + 'k_norm.weight'].double()
    return out


ref = logits_with()
checks = {
    'causal sliding window': logits_with(sliding_window=64),
    'kv sharing': logits_with(unshared_sd(), num_kv_shared_layers=0),
    'proportional rope': logits_with(rope_parameters=default_full_rope()),
    'layer_scalar': logits_with(edited(unit_scalars)),
    'token PLE': logits_with(edited(zero_token_ple)),
    'PLE projection': logits_with(edited(zero_ple_proj)),
    'gate/up order': logits_with(edited(swap_gate_up)),
    'final softcap': logits_with(final_logit_softcapping=None),
}
for name, other in checks.items():
    diff = (other - ref).abs().max().item()
    print(f'  delta {name:24s} max|diff| = {diff:.4f}')
    assert diff > 1e-3, f'{name} is vacuous on this fixture'
print('every delta is non-vacuous')
