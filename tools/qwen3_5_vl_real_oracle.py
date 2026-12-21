#!/usr/bin/env python3
"""transformers oracle for image chat on a REAL multimodal Qwen3.5 checkpoint
(tasklist VI10), the reference that the Pascal TChatEngine is compared with.

For one case (an image list and a prompt) it runs the checkpoint's own
processor and Qwen3_5ForConditionalGeneration in float32 on the CPU, greedy,
and writes OUT.json: the rendered prompt, input_ids, the image processor class
and backend, the resized size and grid of each image, the (3, L) rope
positions, the top logits of the last prompt row, the generated ids and their
text. OUT.logits.npy keeps the whole last-row logits; with --dump-image-rows,
OUT.rows.npy keeps the tower's merged rows (pooler_output, all images).
With --compare-pil, the PIL backend (Qwen2VLImageProcessorPil, which the
Pascal resize reproduces) also processes the images: the JSON records the max
|difference| of pixel_values, and --backend pil runs the model on its output.

--make-images DIR writes the synthetic test PNG files (PNG is lossless; the
Pascal side reads the same bytes) and exits.

Coded by Claude (AI).

Usage (on the VM, from the repo root):
  python3 tools/qwen3_5_vl_real_oracle.py --make-images /content/vi10
  python3 tools/qwen3_5_vl_real_oracle.py --model /content/models/Qwen3.5-0.8B \
    --image /content/vi10/photo.png --prompt "Describe the picture." \
    --image-tokens 256 --new-tokens 16 --out /content/vi10/photo
Needs torch, torchvision (for the Fast processor), transformers (>= 5.17, with
qwen3_5) and Pillow.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
import transformers
from transformers import (AutoProcessor, GenerationConfig,
                          Qwen3_5ForConditionalGeneration)
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import \
    Qwen2VLImageProcessorPil

TOP_LOGITS = 20


def make_images(out_dir):
    """photo.png: 640x480 (above a 256-row budget, so it is resized), smooth
    gradients, shapes and noise; tiny.png: 24x16, below min_pixels."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(20261220)
    height, width = 480, 640
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    pixels = np.stack([255 * x / width, 255 * y / height,
                       128 + 100 * np.sin(x / 37.0) * np.cos(y / 23.0)], axis=-1)
    pixels += rng.normal(0, 6, pixels.shape)
    photo = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(photo)
    draw.ellipse((80, 60, 300, 280), fill=(220, 30, 30))
    draw.rectangle((360, 200, 600, 430), fill=(20, 40, 200))
    draw.polygon([(150, 450), (300, 320), (330, 460)], fill=(250, 230, 20))
    photo.save(os.path.join(out_dir, 'photo.png'))
    tiny = np.zeros((16, 24, 3), np.uint8)
    tiny[:, :12] = (0, 160, 40)
    tiny[:, 12:] = (240, 240, 240)
    tiny[5:11, 9:15] = (200, 0, 0)
    Image.fromarray(tiny).save(os.path.join(out_dir, 'tiny.png'))


def tensor_max_abs_diff(a, b):
    return float((a.to(torch.float64) - b.to(torch.float64)).abs().max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--make-images')
    parser.add_argument('--model')
    parser.add_argument('--image', action='append', default=[])
    parser.add_argument('--prompt', default='Describe the picture in one sentence.')
    parser.add_argument('--image-tokens', type=int, default=0,
                        help='at most N image rows (max_pixels = N * (patch*merge)^2)')
    parser.add_argument('--new-tokens', type=int, default=16)
    parser.add_argument('--thinking', action='store_true', help='enable_thinking=True')
    parser.add_argument('--backend', choices=['auto', 'pil'], default='auto')
    parser.add_argument('--compare-pil', action='store_true')
    parser.add_argument('--dump-image-rows', action='store_true')
    parser.add_argument('--threads', type=int, default=0)
    parser.add_argument('--out')
    args = parser.parse_args()
    if args.make_images:
        make_images(args.make_images)
        return
    if args.threads:
        torch.set_num_threads(args.threads)

    processor = AutoProcessor.from_pretrained(args.model)
    image_processor = processor.image_processor
    pil_processor = None
    if args.compare_pil or args.backend == 'pil':
        pil_processor = Qwen2VLImageProcessorPil.from_pretrained(args.model)
    if args.backend == 'pil':
        processor.image_processor = pil_processor
    unit = image_processor.patch_size * image_processor.merge_size
    size = dict(image_processor.size)
    if args.image_tokens:
        size['longest_edge'] = min(size['longest_edge'], args.image_tokens * unit * unit)

    images = [Image.open(path).convert('RGB') for path in args.image]
    content = [{'type': 'image', 'image': path} for path in args.image]
    content.append({'type': 'text', 'text': args.prompt})
    messages = [{'role': 'user', 'content': content}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=args.thinking)
    inputs = processor(text=[prompt], images=images or None, size=size, return_tensors='pt')
    ids = inputs['input_ids']
    id_list = ids[0].tolist()
    image_pad = processor.image_token_id
    result = {
        'transformers': transformers.__version__,
        'torch': torch.__version__,
        'image_processor_class': type(processor.image_processor).__name__,
        'image_processor_backend': getattr(processor.image_processor, 'backend', None),
        'size': size,
        'images': args.image,
        'prompt': prompt,
        'input_ids': id_list,
        'image_pad_id': image_pad,
        'image_rows': id_list.count(image_pad),
    }
    if images:
        grids = inputs['image_grid_thw'].tolist()
        result['image_grid_thw'] = grids
        result['resized_hw'] = [[g[1] * image_processor.patch_size, g[2] * image_processor.patch_size]
                                for g in grids]
        if pil_processor is not None:
            other = pil_processor if args.backend == 'auto' else image_processor
            other_out = other(images=images, size=size, return_tensors='pt')
            same_grid = other_out['image_grid_thw'].tolist() == grids
            result['pil_vs_fast'] = {
                'other_class': type(other).__name__,
                'grid_equal': same_grid,
                'pixel_values_max_abs_diff': tensor_max_abs_diff(
                    other_out['pixel_values'], inputs['pixel_values']) if same_grid else None,
            }

    model = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    call = {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}
    if images:
        call.update(pixel_values=inputs['pixel_values'], image_grid_thw=inputs['image_grid_thw'],
                    mm_token_type_ids=inputs['mm_token_type_ids'])
    with torch.no_grad():
        if images:
            model.model.rope_deltas = None
            positions, rope_delta = model.model.get_rope_index(
                ids, inputs['mm_token_type_ids'], image_grid_thw=inputs['image_grid_thw'])
            result['positions'] = positions[:, 0].tolist()
            result['rope_delta'] = int(rope_delta[0, 0])
            if args.dump_image_rows:
                pooled = model.model.get_image_features(
                    inputs['pixel_values'], inputs['image_grid_thw']).pooler_output
                np.save(args.out + '.rows.npy', torch.cat(list(pooled)).numpy())
        model.model.rope_deltas = None
        last_logits = model(**call, use_cache=False).logits[0, -1]
        np.save(args.out + '.logits.npy', last_logits.numpy())
        top = torch.topk(last_logits, TOP_LOGITS)
        result['top_logits'] = [[int(i), float(v)] for v, i in zip(top.values, top.indices)]
        generation = GenerationConfig(do_sample=False, max_new_tokens=args.new_tokens,
                                      eos_token_id=None, pad_token_id=0)
        model.model.rope_deltas = None
        start = time.time()
        out = model.generate(**call, generation_config=generation)
        result['generate_seconds'] = round(time.time() - start, 2)
    generated = out[0, len(id_list):].tolist()
    result['generated_ids'] = generated
    result['generated_text'] = processor.tokenizer.decode(generated)
    with open(args.out + '.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: result[k] for k in ('image_processor_class', 'image_rows',
                                             'generated_ids', 'generated_text')}))


if __name__ == '__main__':
    main()
