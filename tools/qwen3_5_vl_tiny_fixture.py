#!/usr/bin/env python3
"""Generate a tiny RANDOM multimodal Qwen3.5 (model_type qwen3_5,
Qwen3_5ForConditionalGeneration) fixture for the image-input chat work
(tasklist VI1, VI2). Nothing is downloaded: the model is randomly initialized
from a pico config, the images are synthetic.

Writes tests/fixtures/:
  tiny_qwen3_5_vl.safetensors     the composite checkpoint in the real layout:
      model.language_model.* (the hybrid text decoder, (L L L F) layers),
      model.visual.* (Qwen3_5VisionModel: depth 2, hidden 16, 2 heads,
      patch 16, merge 2, NO DeepStack mergers), lm_head.weight; float32.
  tiny_qwen3_5_vl_config.json     top-level model_type qwen3_5 with
      text_config (head_dim 32, partial_rotary_factor 0.25 -> 8 rotary dims
      = 4 frequency pairs, rope_parameters.mrope_section [2, 1, 1]) and
      vision_config (out_hidden_size = text hidden).
  tiny_qwen3_5_vl_preprocessor_config.json   what Qwen2VLImageProcessorPil
      writes (to_json_string), min_pixels 2048, max_pixels 6144.
  tiny_qwen3_5_vl_tokenizer.json  tiny_bpe_split_qwen35_tokenizer.json plus
      the added tokens 400 <|im_start|>, 401 <think>, 402 </think> (the chat
      template emits them) and the specials 403 <|vision_start|>,
      404 <|vision_end|>, 405 <|image_pad|>.
  tiny_qwen3_5_vl_io.json         the transformers oracle, see the "note" key:
      model cases "one_image", "two_images", "text_only" (prompt rendered by
      qwen3_5_chat_template.jinja, expanded ids, (3, L) rope positions, image
      rows = pooler_output, logits, 8 greedy ids from generate) and processor
      resize cases (below min_pixels, above max_pixels, sides not multiples of
      32, RGBA).

The oracle runs in float64: the reference's float32 casts (RMSNorm, gated
RMSNorm, gated-delta rule, eager softmax, text M-RoPE, vision RoPE) are
re-defined with float64 casts (same math); the HF float32 forward is checked
against it.

Coded by Claude (AI).

Usage (from the repo root, inside the ~/x venv, torch CPU build):
  ( ulimit -v 3145728; python3 tools/qwen3_5_vl_tiny_fixture.py )
Needs torch + transformers (>= 5.17, with qwen3_5) + safetensors + Pillow +
tokenizers.
"""
import hashlib
import importlib.util
import inspect
import json
import os
import textwrap

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer
import transformers
from transformers import (GenerationConfig, PreTrainedTokenizerFast,
                          Qwen3_5Config, Qwen3_5ForConditionalGeneration,
                          Qwen3VLProcessor)
from transformers.processing_utils import ProcessorMixin
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import \
    Qwen2VLImageProcessorPil
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen3_5_module
from transformers.models.qwen3_vl.video_processing_qwen3_vl import \
    Qwen3VLVideoProcessor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
FIXTURES = os.path.join('tests', 'fixtures')
STEM = 'tiny_qwen3_5_vl'
BASE_TOKENIZER = os.path.join(FIXTURES, 'tiny_bpe_split_qwen35_tokenizer.json')
CHAT_TEMPLATE = os.path.join(FIXTURES, 'qwen3_5_chat_template.jinja')
SEED = 20261220

FIRST_ADDED_ID = 400
# (content, special) in id order from FIRST_ADDED_ID; the relative order of the
# three vision tokens is the real one (248053, 248054, 248056).
ADDED = [('<|im_start|>', True), ('<think>', False), ('</think>', False),
         ('<|vision_start|>', True), ('<|vision_end|>', True),
         ('<|image_pad|>', True)]
IM_START, VISION_START, VISION_END, IMAGE_PAD = 400, 403, 404, 405
VOCAB = FIRST_ADDED_ID + len(ADDED)
IM_END = 1

D_MODEL = 16
HEAD_DIM = 32
PARTIAL_ROTARY_FACTOR = 0.25
ROTARY_DIM = int(HEAD_DIM * PARTIAL_ROTARY_FACTOR)   # 8 -> 4 frequency pairs
MROPE_SECTION = [2, 1, 1]
PATCH, MERGE, TEMPORAL = 16, 2, 2
MIN_PIXELS, MAX_PIXELS = 2048, 6144
GREEDY_STEPS = 8
LOGIT_DECIMALS = 7

TEXT_CONFIG = {
    'model_type': 'qwen3_5_text',
    'hidden_size': D_MODEL,
    'intermediate_size': 24,
    'num_hidden_layers': 4,
    'num_attention_heads': 2,
    'num_key_value_heads': 1,
    'head_dim': HEAD_DIM,
    'vocab_size': VOCAB,
    'max_position_embeddings': 4096,
    'rms_norm_eps': 1e-6,
    'attention_bias': False,
    'tie_word_embeddings': False,
    'hidden_act': 'silu',
    'layer_types': ['linear_attention', 'linear_attention', 'linear_attention',
                    'full_attention'],
    'linear_num_key_heads': 2,
    'linear_num_value_heads': 4,
    'linear_key_head_dim': 8,
    'linear_value_head_dim': 8,
    'linear_conv_kernel_dim': 4,
    'eos_token_id': IM_END,
    'rope_parameters': {
        'rope_type': 'default',
        'rope_theta': 10000.0,
        'partial_rotary_factor': PARTIAL_ROTARY_FACTOR,
        'mrope_section': MROPE_SECTION,
        'mrope_interleaved': True,
    },
}
VISION_CONFIG = {
    'model_type': 'qwen3_5_vision',
    'depth': 2,
    'hidden_size': 16,
    'hidden_act': 'gelu_pytorch_tanh',
    'intermediate_size': 32,
    'num_heads': 2,
    'in_channels': 3,
    'patch_size': PATCH,
    'spatial_merge_size': MERGE,
    'temporal_patch_size': TEMPORAL,
    'out_hidden_size': D_MODEL,
    'num_position_embeddings': 9,   # a 3x3 table: every grid interpolates
}
MODEL_CONFIG = {
    'architectures': ['Qwen3_5ForConditionalGeneration'],
    'model_type': 'qwen3_5',
    'tie_word_embeddings': False,
    'image_token_id': IMAGE_PAD,
    'video_token_id': VOCAB,       # no video token in this vocabulary
    'vision_start_token_id': VISION_START,
    'vision_end_token_id': VISION_END,
    'text_config': TEXT_CONFIG,
    'vision_config': VISION_CONFIG,
}
PROCESSOR_ARGS = {
    'size': {'shortest_edge': MIN_PIXELS, 'longest_edge': MAX_PIXELS},
    'patch_size': PATCH, 'merge_size': MERGE, 'temporal_patch_size': TEMPORAL,
    'image_mean': [0.5, 0.45, 0.4], 'image_std': [0.25, 0.3, 0.35],
}

# name -> (width, height, mode); A and B fit the processor without a resize.
MODEL_IMAGES = {'A': (96, 64, 'RGB'), 'B': (32, 64, 'RGB')}
MODEL_CASES = [
    ('one_image', [{'role': 'user', 'content': [
        {'type': 'image', 'image': 'A'},
        {'type': 'text', 'text': 'What is in the picture?'}]}]),
    ('two_images', [{'role': 'user', 'content': [
        {'type': 'image', 'image': 'A'},
        {'type': 'text', 'text': 'and'},
        {'type': 'image', 'image': 'B'},
        {'type': 'text', 'text': 'Which one is red?'}]}]),
    ('text_only', [{'role': 'user', 'content': 'Say hi.'}]),
]
RESIZE_CASES = [('below_min_pixels', (24, 20, 'RGB')),
                ('above_max_pixels', (120, 90, 'RGB')),
                ('sides_not_multiple_of_32', (70, 45, 'RGB')),
                ('rgba', (52, 44, 'RGBA'))]

# ---------------- float64 versions of the reference's float32 casts ----------------
SHIM_TARGETS = [
    (qwen3_5_module, 'apply_rotary_pos_emb_vision'),
    (qwen3_5_module, 'eager_attention_forward'),
    (qwen3_5_module, 'torch_chunk_gated_delta_rule'),
    (qwen3_5_module, 'torch_recurrent_gated_delta_rule'),
    (qwen3_5_module.Qwen3_5RMSNorm, 'forward'),
    (qwen3_5_module.Qwen3_5RMSNormGated, 'forward'),
    (qwen3_5_module.Qwen3_5TextRotaryEmbedding, 'forward'),
    (qwen3_5_module.Qwen3_5VisionRotaryEmbedding, 'forward'),
    (qwen3_5_module.Qwen3_5GatedDeltaNet, 'forward'),
]
ORIGINALS = {(owner, name): getattr(owner, name) for owner, name in SHIM_TARGETS}


def float64_version(function, name):
    """The reference source of function with every float32 cast turned into float64."""
    source = textwrap.dedent(inspect.getsource(function))
    changed = source.replace('torch.float32', 'torch.float64').replace('.float()', '.double()')
    assert changed != source, f'{name} has no float32 cast'
    namespace = {}
    exec(compile(changed, f'<{name}_f64>', 'exec'), qwen3_5_module.__dict__, namespace)
    return namespace[name]


SHIMS = {(owner, name): float64_version(ORIGINALS[(owner, name)], name)
         for owner, name in SHIM_TARGETS}


def install_float64_shims(enabled):
    for owner, name in SHIM_TARGETS:
        setattr(owner, name, SHIMS[(owner, name)] if enabled else ORIGINALS[(owner, name)])


def set_float64_inverse_frequencies(model):
    """__init__ computes inv_freq from a float32 arange; recompute it in float64."""
    text = model.model.language_model.rotary_emb
    base = TEXT_CONFIG['rope_parameters']['rope_theta']
    text.inv_freq = 1.0 / (base ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float64) / ROTARY_DIM))
    vision = model.model.visual.rotary_pos_emb
    base = vision.config.rope_parameters['rope_theta']
    spatial_dim = (VISION_CONFIG['hidden_size'] // VISION_CONFIG['num_heads']) // 2
    vision.inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float64) / spatial_dim))


# ---------------- JSON helpers ----------------
def rounded(values, decimals):
    return [round(float(v), decimals) for v in np.asarray(values, dtype=np.float64).reshape(-1)]


def tensor_json(x, decimals=None):
    x = torch.as_tensor(x).detach()
    if not x.is_floating_point():
        return {'shape': list(x.shape), 'data': x.reshape(-1).to(torch.int64).tolist()}
    data = x.to(torch.float64).reshape(-1)
    return {'shape': list(x.shape),
            'data': data.tolist() if decimals is None else rounded(data, decimals)}


def pixel_values_summary(pixel_values):
    values = np.asarray(pixel_values, dtype=np.float64)
    return {'shape': list(values.shape), 'sum': float(values.sum()),
            'abs_sum': float(np.abs(values).sum()),
            'first_row': values[0].tolist()}


def write_json(name, payload, indent=None):
    path = os.path.join(FIXTURES, name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=indent, ensure_ascii=False)
        f.write('\n')
    return path


# ---------------- inputs ----------------
def synthetic_image(width, height, mode, rng):
    """A smooth formula picture plus seeded noise (uint8, HWC)."""
    yy, xx = np.mgrid[0:height, 0:width]
    channels = [(xx * 7 + yy * 3) % 256, (yy * 11 + 40 + xx) % 256, ((xx * yy) * 5 + 17) % 256]
    if mode == 'RGBA':
        channels.append((xx * 255 // max(width - 1, 1) + yy * 2) % 256)
    pixels = np.stack(channels, axis=-1).astype(np.int64)
    pixels = pixels + rng.integers(-20, 21, size=pixels.shape)
    return np.clip(pixels, 0, 255).astype(np.uint8)


def image_json(pixels):
    height, width, channels = pixels.shape
    return {'width': width, 'height': height, 'channels': channels,
            'pixels': pixels.reshape(-1).tolist()}


def write_tokenizer():
    with open(BASE_TOKENIZER, encoding='utf-8') as f:
        tok = json.load(f)
    assert max(tok['model']['vocab'].values()) == FIRST_ADDED_ID - 1
    tok['added_tokens'] += [{'id': FIRST_ADDED_ID + i, 'content': content, 'single_word': False,
                             'lstrip': False, 'rstrip': False, 'normalized': False,
                             'special': special}
                            for i, (content, special) in enumerate(ADDED)]
    return write_json(f'{STEM}_tokenizer.json', tok)


def make_processor(tokenizer_path):
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_file(tokenizer_path),
                                        eos_token='<|im_end|>', pad_token='<|endoftext|>')
    for i, (content, _) in enumerate(ADDED):
        assert tokenizer.convert_tokens_to_ids(content) == FIRST_ADDED_ID + i, content
    with open(CHAT_TEMPLATE, encoding='utf-8') as f:
        chat_template = f.read()
    image_processor = Qwen2VLImageProcessorPil(**PROCESSOR_ARGS)
    # Qwen3VLProcessor requires a video processor; no case uses it. Without
    # torchvision Qwen3VLVideoProcessor is a placeholder class that the
    # processor's class check rejects, so the check skips that one argument.
    video_processor = Qwen3VLVideoProcessor(patch_size=PATCH, merge_size=MERGE,
                                            temporal_patch_size=TEMPORAL)
    class_check = ProcessorMixin.check_argument_for_proper_class

    def check_except_video(self, argument_name, argument):
        if argument_name == 'video_processor':
            return type(argument)
        return class_check(self, argument_name, argument)

    ProcessorMixin.check_argument_for_proper_class = check_except_video
    try:
        processor = Qwen3VLProcessor(image_processor=image_processor, tokenizer=tokenizer,
                                     video_processor=video_processor, chat_template=chat_template)
    finally:
        ProcessorMixin.check_argument_for_proper_class = class_check
    assert processor.image_token_id == IMAGE_PAD
    return processor


# ---------------- model ----------------
def build_model():
    torch.manual_seed(SEED)
    config = Qwen3_5Config(**json.loads(json.dumps(MODEL_CONFIG)))
    config.text_config._attn_implementation = 'eager'
    config.vision_config._attn_implementation = 'eager'
    model = Qwen3_5ForConditionalGeneration(config)
    # Projections at a fan-in scaled std; zero-centered RMSNorm offsets
    # ~N(0, 0.3) and the plain gated-norm / LayerNorm gains ~N(1, 0.3), so a
    # misplaced +1 breaks parity; biases and the position table non-zero.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith('linear_attn.norm.weight') or (
                    'visual' in name and 'norm' in name and name.endswith('weight')):
                p.normal_(1.0, 0.3)
            elif 'norm' in name and name.endswith('weight'):
                p.normal_(0.0, 0.3)
            elif name.endswith('A_log'):
                p.uniform_(-2.0, 1.0)
            elif name.endswith('dt_bias') or name.endswith('bias'):
                p.normal_(0.0, 0.3)
            elif name.endswith('pos_embed.weight') or name.endswith('embed_tokens.weight'):
                p.normal_(0.0, 0.8)
            else:
                fan_in = p[0].numel()
                p.normal_(0.0, 0.8 / fan_in ** 0.5)
    return config, model


def make_variant(config, state, dtype):
    model = Qwen3_5ForConditionalGeneration(config)
    model.load_state_dict(state)
    return model.to(dtype).eval()


def expected_positions(ids, grids):
    """The plan's rule: text +1 on all axes; image row (r, c) at (p, p + r, p + c); next at p + max(h, w)."""
    rows, position, index, grid_iter = [], 0, 0, iter(grids)
    while index < len(ids):
        if ids[index] != IMAGE_PAD:
            rows.append((position, position, position))
            position += 1
            index += 1
            continue
        _, grid_h, grid_w = next(grid_iter)
        h, w = grid_h // MERGE, grid_w // MERGE
        rows += [(position, position + r, position + c) for r in range(h) for c in range(w)]
        index += h * w
        position += max(h, w)
    return [list(axis) for axis in zip(*rows)]


def forward_inputs(inputs, ids=None):
    """The processor's tensors for a model call; ids replaces input_ids (text tail appended)."""
    if ids is None:
        ids = inputs['input_ids']
    call = {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}
    if 'pixel_values' in inputs:
        call.update(pixel_values=inputs['pixel_values'].to(torch.float64),
                    image_grid_thw=inputs['image_grid_thw'],
                    mm_token_type_ids=(ids == IMAGE_PAD).to(torch.int64))
    return call


def run_model_case(model, processor, label, messages, images):
    names = [item['image'] for m in messages if isinstance(m['content'], list)
             for item in m['content'] if item['type'] == 'image']
    pil_images = [Image.fromarray(images[n]) for n in names]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=pil_images or None, return_tensors='pt')
    ids = inputs['input_ids']
    id_list = ids[0].tolist()
    if pil_images:
        assert inputs['mm_token_type_ids'].tolist() == (ids == IMAGE_PAD).to(torch.int64).tolist()
    grids = inputs['image_grid_thw'].tolist() if pil_images else []
    model.model.rope_deltas = None
    with torch.no_grad():
        if pil_images:
            positions, rope_delta = model.model.get_rope_index(
                ids, inputs['mm_token_type_ids'], image_grid_thw=inputs['image_grid_thw'])
            positions, rope_delta = positions[:, 0], int(rope_delta[0, 0])
        else:
            positions, rope_delta = torch.arange(len(id_list)).expand(3, -1), 0
        assert positions.tolist() == expected_positions(id_list, grids), label
        logits = model(**forward_inputs(inputs), use_cache=False).logits[0]
        image_rows = []
        if pil_images:
            pooled = model.model.get_image_features(inputs['pixel_values'].to(torch.float64),
                                                    inputs['image_grid_thw']).pooler_output
            image_rows = [rows for rows in pooled]
            assert sum(r.shape[0] for r in image_rows) == id_list.count(IMAGE_PAD)
            # The rope positions must matter: plain 1-D positions move the logits.
            plain = torch.arange(len(id_list)).view(1, 1, -1).expand(3, 1, -1)
            model.model.rope_deltas = None
            plain_logits = model(**forward_inputs(inputs), position_ids=plain,
                                 use_cache=False).logits[0]
            mrope_effect = (plain_logits - logits).abs().max().item()
            assert mrope_effect > 1e-3, f'{label}: M-RoPE positions have no effect ({mrope_effect})'
        generation = GenerationConfig(do_sample=False, max_new_tokens=GREEDY_STEPS,
                                      eos_token_id=None, pad_token_id=0)
        greedy = []
        for _ in range(2):
            model.model.rope_deltas = None
            out = model.generate(**forward_inputs(inputs), generation_config=generation)
            greedy.append(out[0, len(id_list):].tolist())
        assert greedy[0] == greedy[1] and len(greedy[0]) == GREEDY_STEPS, greedy
        # generate (cache, rope_deltas on the decode steps) = argmax of full re-runs.
        sequence = ids
        for step in range(GREEDY_STEPS):
            model.model.rope_deltas = None
            step_logits = model(**forward_inputs(inputs, sequence), use_cache=False).logits[0, -1]
            if step == 0:
                assert torch.equal(step_logits, logits[-1])
            sequence = torch.cat([sequence, step_logits.argmax().view(1, 1)], dim=1)
        assert sequence[0, len(id_list):].tolist() == greedy[0], label
    case = {
        'label': label,
        'messages': messages,
        'image_names': names,
        'prompt': prompt,
        'input_ids': id_list,
        'image_grid_thw': grids,
        'positions': positions.tolist(),
        'rope_delta': rope_delta,
        'pixel_values': pixel_values_summary(inputs['pixel_values']) if pil_images else None,
        'image_rows': [tensor_json(rows) for rows in image_rows],
        'logits': tensor_json(logits, LOGIT_DECIMALS),
        'last_logits': logits[-1].tolist(),
        'greedy_ids': greedy[0],
    }
    print(f'{label}: {len(id_list)} ids, grids {grids}, rope_delta {rope_delta}, '
          f'greedy {greedy[0]}')
    return case, forward_inputs(inputs)


def run_resize_case(image_processor, label, spec, rng):
    width, height, mode = spec
    pixels = synthetic_image(width, height, mode, rng)
    image = Image.fromarray(pixels, mode)
    out = image_processor(images=[image], return_tensors='np')
    _, grid_h, grid_w = out['image_grid_thw'][0].tolist()
    resized_size = (grid_w * PATCH, grid_h * PATCH)
    # The processor's resize = PIL bicubic on the 8-bit RGB image: the resized
    # bytes reproduce its pixel_values exactly when fed back at that size.
    rgb = image.convert('RGB')
    resized = rgb.resize(resized_size, Image.BICUBIC) if rgb.size != resized_size else rgb
    again = image_processor(images=[resized], return_tensors='np')
    assert np.array_equal(again['pixel_values'], out['pixel_values']), label
    case = {'label': label, 'image': image_json(pixels),
            'resized_width': resized_size[0], 'resized_height': resized_size[1],
            'image_grid_thw': out['image_grid_thw'].tolist(),
            'resized_pixels': np.asarray(resized).reshape(-1).tolist(),
            'pixel_values': pixel_values_summary(out['pixel_values'])}
    if mode == 'RGBA':
        # Alpha is dropped (PIL convert('RGB')), not composited over white.
        white = Image.new('RGB', image.size, (255, 255, 255))
        white.paste(image, mask=image.getchannel('A'))
        composited = image_processor(images=[white], return_tensors='np')
        assert not np.array_equal(composited['pixel_values'], out['pixel_values'])
        assert np.array_equal(image_processor(images=[Image.fromarray(pixels[..., :3])],
                                              return_tensors='np')['pixel_values'],
                              out['pixel_values'])
    print(f'{label}: {width}x{height} {mode} -> {resized_size[0]}x{resized_size[1]}, '
          f'grid {out["image_grid_thw"][0].tolist()}')
    return case


def main():
    os.chdir(ROOT)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    tokenizer_path = write_tokenizer()
    processor = make_processor(tokenizer_path)
    preprocessor_path = os.path.join(FIXTURES, f'{STEM}_preprocessor_config.json')
    with open(preprocessor_path, 'w', encoding='utf-8') as f:
        f.write(processor.image_processor.to_json_string())

    config, model = build_model()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    assert not any('deepstack' in k for k in state), 'qwen3_5 tower has DeepStack mergers'
    assert sorted({k.split('.')[0] + '.' + k.split('.')[1] for k in state}) == \
        ['lm_head.weight', 'model.language_model', 'model.visual'], sorted(state)
    save_file({k: v.to(torch.float32).contiguous() for k, v in state.items()},
              os.path.join(FIXTURES, f'{STEM}.safetensors'), metadata={'format': 'pt'})
    write_json(f'{STEM}_config.json', MODEL_CONFIG, indent=1)

    install_float64_shims(True)
    model = model.double().eval()
    set_float64_inverse_frequencies(model)
    rope = model.model.language_model.rotary_emb
    assert rope.mrope_section == MROPE_SECTION and rope.inv_freq.numel() == sum(MROPE_SECTION)
    pairs = sum(MROPE_SECTION)
    axis = torch.arange(3, dtype=torch.float64)[:, None, None, None].expand(3, 1, 1, pairs).clone()
    axis_of_pair = rope.recomposition_frequencies(axis)[0, 0, :pairs].to(torch.int64).tolist()

    images = {name: synthetic_image(w, h, mode, rng) for name, (w, h, mode) in MODEL_IMAGES.items()}
    model_cases, oracle_inputs = [], []
    for label, messages in MODEL_CASES:
        case, call = run_model_case(model, processor, label, messages, images)
        model_cases.append(case)
        oracle_inputs.append((call, case))

    # HF's own float32 forward (float32 casts restored) must track the oracle.
    install_float64_shims(False)
    model32 = make_variant(config, state, torch.float32)
    drift = 0.0
    with torch.no_grad():
        for call, case in oracle_inputs:
            model32.model.rope_deltas = None
            call32 = {k: (v.to(torch.float32) if v.is_floating_point() else v) for k, v in call.items()}
            logits32 = model32(**call32, use_cache=False).logits[0].double()
            reference = torch.tensor(case['logits']['data']).view(logits32.shape)
            drift = max(drift, (logits32 - reference).abs().max().item())
    install_float64_shims(True)
    assert drift < 3e-5, f'fixture too hot: HF float32 drifts {drift} from the float64 oracle'
    print(f'HF float32 vs float64 oracle logits: max |diff| = {drift:.2e}')

    resize_cases = [run_resize_case(processor.image_processor, label, spec, rng)
                    for label, spec in RESIZE_CASES]
    write_json(f'{STEM}_io.json', {
        'seed': SEED,
        'transformers_version': transformers.__version__,
        'torch_version': torch.__version__.split('+')[0],
        'token_ids': {content: FIRST_ADDED_ID + i for i, (content, _) in enumerate(ADDED)},
        'image_token_id': IMAGE_PAD, 'vision_start_token_id': VISION_START,
        'vision_end_token_id': VISION_END, 'im_end_token_id': IM_END,
        'vocab_size': VOCAB,
        'rotary_dim': ROTARY_DIM, 'mrope_section': MROPE_SECTION,
        'mrope_axis_of_pair': axis_of_pair,
        'image_processor': {
            'class': type(processor.image_processor).__name__,
            'backend': processor.image_processor.backend,
            'torchvision_installed': importlib.util.find_spec('torchvision') is not None,
            'min_pixels': MIN_PIXELS, 'max_pixels': MAX_PIXELS,
            'alpha': 'dropped: convert_to_rgb calls PIL Image.convert("RGB"), no white composite',
        },
        'images': {name: image_json(pixels) for name, pixels in images.items()},
        'model_cases': model_cases,
        'resize_cases': resize_cases,
        'note': 'Qwen3_5ForConditionalGeneration (eager attention) in float64 with float64 '
                'replacements of the reference float32 casts. prompt = the processor\'s '
                'apply_chat_template(add_generation_prompt=True) with '
                'qwen3_5_chat_template.jinja; input_ids = Qwen3VLProcessor output (one '
                '<|image_pad|> per image row). positions = model.model.get_rope_index rows '
                'T/H/W (text_only: arange on all three); rope_delta = the decode offset HF '
                'keeps (row index + rope_delta = rope position after the prompt). image_rows '
                '= get_image_features(...).pooler_output per image (merged rows, out_hidden_size '
                'wide). logits = (L, vocab) rounded to 7 decimals; last_logits = the last row '
                'unrounded. greedy_ids = generate(do_sample False, 8 new tokens, no EOS stop), '
                'asserted equal to argmax over full re-runs. images / image / resized_pixels: '
                'uint8, HWC, row-major. pixel_values: shape, sum, abs_sum and row 0 of the '
                'processor output (float32 values). mrope_axis_of_pair[j] = the axis (0 T, '
                '1 H, 2 W) recomposition_frequencies gives frequency pair j.',
    })

    print('files:')
    for suffix in ('.safetensors', '_config.json', '_preprocessor_config.json',
                   '_tokenizer.json', '_io.json'):
        path = os.path.join(FIXTURES, STEM + suffix)
        with open(path, 'rb') as f:
            digest = hashlib.sha256(f.read()).hexdigest()[:16]
        print(f'  {STEM + suffix}: {os.path.getsize(path)} bytes, sha256 {digest}')


if __name__ == '__main__':
    main()
