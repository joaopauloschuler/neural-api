#!/usr/bin/env python3
"""Generate a tiny RANDOM Gemma 4 MULTIMODAL (image + audio + text) parity
fixture for tests/TestNeuralPretrained.pas (no network access: the composite
Gemma4ForConditionalGeneration is randomly initialized from a pico config, the
same recipe as tools/gemma4_tiny_fixture.py).

  tiny_gemma4mm.safetensors / _config.json: the composite checkpoint
      (model.language_model.*, model.vision_tower.*, model.audio_tower.*,
      model.embed_vision.*, model.embed_audio.*) and config (text_config,
      vision_config, audio_config, the special token ids).
  tiny_gemma4mm_ref.json: the HF float64 oracle for every stage:
      - "image": a 30x20 RGB uint8 picture; "pixel_values" / "positions": the
        Gemma4ImageProcessorPil output for it (patch 4, pooling 3,
        max_soft_tokens 70: aspect-preserving PIL bicubic resize, rescale,
        patchify, (x, y) positions), padding rows stripped;
      - "vision_tokens": embed_vision(vision_tower(...)) (the soft tokens the
        image placeholders receive);
      - "wave": a 0.37 s 16 kHz waveform; "mel" / "mel_mask": the
        Gemma4AudioFeatureExtractor output (128 log-mel bins, semicausal
        framing, the sample-padding mask);
      - "audio_tokens": embed_audio(audio_tower(...)) with the padding rows
        stripped;
      - "ids" / "logits": a mixed prompt (text, <boi> image soft tokens <eoi>,
        text, <boa> audio soft tokens <eoa>, text) through the whole model.

Every multimodal delta is exercised and ASSERTED non-vacuous below: the
clippable-linear clamps (finite bounds on the vision tower and on part of the
audio tower), the vision 2-D RoPE, the q/k gains, the pooler, the audio
relative-position term, per_dim_scale, the attention logit cap, the light
conv, the subsampling LayerNorm.

Coded by Claude (AI).

Usage (from the repo root):
  python3 tools/gemma4_mm_tiny_fixture.py
Needs torch + transformers (>= the Gemma 4 release) + safetensors + Pillow.
"""
import json
import math

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import (Gemma4AudioFeatureExtractor, Gemma4Config,
                          Gemma4ForConditionalGeneration)
from transformers.models.gemma4.image_processing_pil_gemma4 import \
    Gemma4ImageProcessorPil

# HF's audio attention forces float32 (`.float()` on q/k/v), which breaks a
# float64 oracle (the softplus(per_dim_scale) term promotes q to float64, k
# stays float32). Re-define the forward with the casts going to the input's
# dtype instead: identical math, float64 end to end.
import inspect
import textwrap

from transformers.models.gemma4 import modeling_gemma4 as _mg4
_src = textwrap.dedent(inspect.getsource(_mg4.Gemma4AudioAttention.forward))
_src = _src.replace('.float()', '.to(hidden_states.dtype)')
_ns = {}
exec(compile(_src, '<gemma4_audio_attn_f64>', 'exec'), _mg4.__dict__, _ns)
_mg4.Gemma4AudioAttention.forward = _ns['forward']

VOCAB = 24
IMAGE_ID, AUDIO_ID, BOI_ID, EOI_ID, BOA_ID, EOA_ID, VIDEO_ID = \
    13, 14, 15, 16, 17, 18, 19
D_MODEL = 8
LAYER_TYPES = ['sliding_attention', 'full_attention',
               'sliding_attention', 'full_attention']
PATCH, POOL, MAX_SOFT = 4, 3, 70

SEED = int(__import__("os").environ.get("G4MM_SEED", "4"))
torch.manual_seed(SEED)
np.random.seed(SEED)

text_cfg = {
    'model_type': 'gemma4_text',
    'hidden_size': D_MODEL, 'intermediate_size': 6,
    'num_hidden_layers': len(LAYER_TYPES), 'num_attention_heads': 2,
    'num_key_value_heads': 1, 'head_dim': 4, 'global_head_dim': 8,
    'hidden_activation': 'gelu_pytorch_tanh',
    'max_position_embeddings': 512, 'rms_norm_eps': 1e-6,
    'pad_token_id': 0, 'eos_token_id': 1, 'bos_token_id': 2,
    'rope_parameters': {
        'full_attention': {'rope_type': 'proportional',
                           'partial_rotary_factor': 0.5,
                           'rope_theta': 1000.0},
        'sliding_attention': {'rope_type': 'default', 'rope_theta': 10.0},
    },
    'sliding_window': 5, 'layer_types': LAYER_TYPES,
    'hidden_size_per_layer_input': 4, 'vocab_size_per_layer_input': VOCAB,
    'num_kv_shared_layers': 0, 'final_logit_softcapping': 3.0,
    'tie_word_embeddings': True, 'attention_k_eq_v': False,
    'enable_moe_block': False, 'use_double_wide_mlp': False,
    'vocab_size': VOCAB, 'use_bidirectional_attention': None,
}
vision_cfg = {
    'model_type': 'gemma4_vision',
    'hidden_size': 16, 'intermediate_size': 24, 'num_hidden_layers': 2,
    'num_attention_heads': 2, 'num_key_value_heads': 2, 'head_dim': 8,
    'global_head_dim': 8, 'hidden_activation': 'gelu_pytorch_tanh',
    'patch_size': PATCH, 'pooling_kernel_size': POOL,
    'position_embedding_size': 40, 'rms_norm_eps': 1e-6,
    'rope_parameters': {'rope_type': 'axial', 'rope_theta': 100.0},
    'standardize': False, 'use_clipped_linears': True,
    'default_output_length': MAX_SOFT,
}
audio_cfg = {
    'model_type': 'gemma4_audio',
    'hidden_size': 16, 'num_hidden_layers': 2, 'num_attention_heads': 2,
    'hidden_act': 'silu', 'conv_kernel_size': 5,
    'subsampling_conv_channels': [128, 4], 'output_proj_dims': 12,
    'residual_weight': 0.5, 'attention_chunk_size': 4,
    'attention_context_left': 5, 'attention_context_right': 0,
    'attention_logit_cap': 2.0, 'attention_invalid_logits_value': -1e9,
    'rms_norm_eps': 1e-6, 'gradient_clipping': 1e10,
    'use_clipped_linears': True,
}
composite_cfg = {
    'architectures': ['Gemma4ForConditionalGeneration'],
    'model_type': 'gemma4', 'tie_word_embeddings': True,
    'image_token_id': IMAGE_ID, 'audio_token_id': AUDIO_ID,
    'video_token_id': VIDEO_ID, 'boi_token_id': BOI_ID,
    'eoi_token_id': EOI_ID, 'boa_token_id': BOA_ID,
    'eoa_token_id': EOA_ID, 'eoa_token_index': EOA_ID,
    'vision_soft_tokens_per_image': MAX_SOFT,
    'text_config': text_cfg, 'vision_config': vision_cfg,
    'audio_config': audio_cfg,
}


# The audio tower runs under sdpa: under eager, transformers 5.17.0 hands
# Gemma4AudioAttention an additive float mask that its masked_fill(
# mask.logical_not()) inverts (future and padding keys attended).
ATTN_IMPL = {'text_config': 'eager', 'vision_config': 'eager',
             'audio_config': 'sdpa'}


def make_model(cfg=None):
    cfg = json.loads(json.dumps(cfg or composite_cfg))
    return Gemma4ForConditionalGeneration(
        Gemma4Config(**cfg, attn_implementation=ATTN_IMPL))


model = make_model()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith('norm.weight') or 'layernorm' in name:
            p.normal_(1.0, 0.2 if "language_model" in name else 0.3)
        elif name.endswith('per_dim_scale'):
            p.normal_(0.0, 0.5)
        else:
            p.normal_(0.0, 0.25 if "language_model" in name else 0.35)
    for layer in model.model.language_model.layers:
        layer.layer_scalar.uniform_(0.4, 1.2)
    # Clippable linears: finite bounds that bite on the vision tower (as in
    # the real checkpoint) and on the audio attention; the audio
    # feed-forward / light-conv linears keep +-inf (the real audio tower).
    for name, buf in model.named_buffers():
        if not name.endswith(('input_min', 'input_max', 'output_min',
                              'output_max')):
            continue
        if 'vision_tower' in name or 'self_attn' in name:
            bound = float(np.random.uniform(0.6, 1.6))
            buf.fill_(-bound if name.endswith('min') else bound)

model = model.double().eval()
sd = {k: v.to(torch.float32).contiguous()
      for k, v in model.state_dict().items() if k != 'lm_head.weight'}
save_file(sd, 'tests/fixtures/tiny_gemma4mm.safetensors')
with open('tests/fixtures/tiny_gemma4mm_config.json', 'w') as f:
    json.dump(composite_cfg, f, indent=1)

# ---------------------------------------------------------------- image ---
yy, xx = np.mgrid[0:20, 0:30]
image = np.stack([(xx * 8 + yy * 3) % 256, (yy * 12 + 40) % 256,
                  ((xx * yy) * 5 + 17) % 256], axis=-1).astype(np.uint8)
improc = Gemma4ImageProcessorPil(patch_size=PATCH, max_soft_tokens=MAX_SOFT,
                                 pooling_kernel_size=POOL)
img_in = improc(images=[Image.fromarray(image)], return_tensors='pt')
pos = img_in['image_position_ids']
real = (pos[0] != -1).all(-1)
n_img = int(img_in['num_soft_tokens_per_image'][0])

# ---------------------------------------------------------------- audio ---
t = np.arange(5920) / 16000.0
wave = (0.4 * np.sin(2 * math.pi * 440 * t) + 0.2 * np.sin(2 * math.pi * 97 * t)
        + 0.05 * np.random.randn(t.size)).astype(np.float32)
# The model run uses padding_side "right" (the class default: the tail
# pad-to-128 frame is masked); the shipped processor_config.json says "left"
# (the pad zeros lead), stored as "mel_left" for the extractor check only.
fe = Gemma4AudioFeatureExtractor(padding_side='right')
au_in = fe([wave], return_tensors='pt')
au_left = Gemma4AudioFeatureExtractor(padding_side='left')([wave],
                                                           return_tensors='pt')
mel = au_in['input_features']
mel_mask = au_in['input_features_mask']
m = mel_mask[0].clone()
for _ in range(2):
    m = m[::2]
n_aud = int(m.sum())

ids = ([2, 5, 7, BOI_ID] + [IMAGE_ID] * n_img + [EOI_ID, 9, BOA_ID]
       + [AUDIO_ID] * n_aud + [EOA_ID, 4, 11, 6])


def run(mdl):
    with torch.no_grad():
        out = mdl(input_ids=torch.tensor([ids]),
                  pixel_values=img_in['pixel_values'].double(),
                  image_position_ids=pos,
                  input_features=mel.double(),
                  input_features_mask=mel_mask)
        vis = mdl.model.get_image_features(
            img_in['pixel_values'].double(), pos).pooler_output[0]
        aud = mdl.model.get_audio_features(mel.double(), mel_mask)
        aud_tok = aud.pooler_output[0][aud.attention_mask[0]]
    return out.logits[0], vis, aud_tok


logits, vis_tok, aud_tok = run(model)
assert vis_tok.shape[0] == n_img and aud_tok.shape[0] == n_aud
# The audio attention looks left only: soft token 0 (mel frames 0..3) must
# not see later frames.
with torch.no_grad():
    mel_late = mel.double().clone()
    mel_late[0, 8:] += 1.0
    late = model.model.get_audio_features(mel_late, mel_mask)
    gap0 = (late.pooler_output[0][0] - aud_tok[0]).abs().max().item()
assert gap0 < 1e-12, f'audio soft token 0 sees later frames ({gap0:.2e})'
ref = {
    'image': image.tolist(),
    'pixel_values': img_in['pixel_values'][0][real].tolist(),
    'positions': pos[0][real].tolist(),
    'vision_tokens': vis_tok.tolist(),
    'wave': wave.tolist(),
    'mel': mel[0].tolist(),
    'mel_mask': [int(v) for v in mel_mask[0]],
    'mel_left': au_left['input_features'][0].tolist(),
    'mel_left_mask': [int(v) for v in au_left['input_features_mask'][0]],
    'audio_tokens': aud_tok.tolist(),
    'ids': ids,
    'logits': logits.tolist(),
}
with open('tests/fixtures/tiny_gemma4mm_ref.json', 'w') as f:
    json.dump(ref, f)
print(f'wrote tiny_gemma4mm ({len(sd)} tensors): {int(real.sum())} patches '
      f'-> {n_img} image tokens, {mel.shape[1]} mel frames -> {n_aud} audio '
      f'tokens, prompt of {len(ids)}')

with torch.no_grad():
    fp32 = make_model()
    fp32.load_state_dict(model.state_dict())
    fp32 = fp32.float().eval()
    out32 = fp32(input_ids=torch.tensor([ids]),
                 pixel_values=img_in['pixel_values'],
                 image_position_ids=pos, input_features=mel,
                 input_features_mask=mel_mask).logits[0]
gap = (out32.double() - logits).abs().max().item()
print(f'  HF float32 vs float64 oracle: max|diff| = {gap:.2e}')
assert gap < 5e-5, "fixture too ill-conditioned for the 1e-4 gate"


# ------------------------------------------- non-vacuity of every delta ---
def variant(edit):
    other = make_model()
    sd_ = {k: v.clone() for k, v in model.state_dict().items()}
    edit(sd_)
    other.load_state_dict(sd_)
    other = other.double().eval()
    lg, v, a = run(other)
    return max((lg - logits).abs().max().item(),
               (v - vis_tok).abs().max().item(),
               (a - aud_tok).abs().max().item())


def unclamp(part):
    def f(sd_):
        for k in sd_:
            if part in k and k.endswith(('min', 'max')) and \
                    k.split('.')[-1] in ('input_min', 'input_max',
                                         'output_min', 'output_max'):
                sd_[k].fill_(-math.inf if k.endswith('min') else math.inf)
    return f


def zero(suffix):
    def f(sd_):
        for k in sd_:
            if k.endswith(suffix):
                sd_[k].zero_()
    return f


def ones(suffix, part=''):
    def f(sd_):
        for k in sd_:
            if part in k and k.endswith(suffix):
                sd_[k].fill_(1.0)
    return f


def flip_pos_table(sd_):
    k = 'model.vision_tower.patch_embedder.position_embedding_table'
    sd_[k] = sd_[k].flip(0).clone()


checks = {
    'vision clamps': unclamp('vision_tower'),
    'audio attn clamps': unclamp('audio_tower'),
    'vision q/k gains': ones('self_attn.q_norm.weight', 'vision_tower'),
    'vision x/y tables': flip_pos_table,
    'audio relative position': zero('relative_k_proj.weight'),
    'audio per_dim_scale': zero('per_dim_scale'),
    'audio light conv': zero('depthwise_conv1d.weight'),
    'audio subsample norm': ones('subsample_conv_projection.layer0.norm.weight'),
}
for name, edit in checks.items():
    diff = variant(edit)
    print(f'  delta {name:24s} max|diff| = {diff:.4f}')
    assert diff > 1e-3, f'{name} is vacuous on this fixture'
cap_cfg = json.loads(json.dumps(composite_cfg))
cap_cfg['audio_config']['attention_logit_cap'] = 1e6
capless = make_model(cap_cfg)
capless.load_state_dict(model.state_dict())
diff = (run(capless.double().eval())[2] - aud_tok).abs().max().item()
print(f'  delta {"audio logit cap":24s} max|diff| = {diff:.4f}')
assert diff > 1e-3, 'audio logit cap is vacuous on this fixture'
print('every delta is non-vacuous')
