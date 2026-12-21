#!/usr/bin/env python3
"""diffusers StableDiffusionXLPipeline reference values of a real SDXL folder
(stabilityai/stable-diffusion-xl-base-1.0 or stabilityai/sdxl-turbo, F32
safetensors) for the opt-in test
TestStableDiffusionXLRealCheckpointAgainstDiffusers.

float32 on the CPU, add_watermarker=False, the folder's scheduler (base: Euler;
Turbo: Euler a, "trailing"), the unit-noise latents drawn from
torch.Generator(seed) and passed in. Writes to --out:

  reference.json                arguments, scheduler config, timesteps,
                                seconds per stage, array shapes
  ids_slot0.npy, ids_slot1.npy  tokenizer / tokenizer_2 input_ids (77,)
  prompt_embeds.npy             encode_prompt prompt_embeds (77, 2048)
  pooled_prompt_embeds.npy      its pooled vector (1280,)
  negative_prompt_embeds.npy, negative_pooled_prompt_embeds.npy
  latents.npy                   unit noise (H/8, W/8, 4), before init_noise_sigma
  noise_pred_0.npy              step-0 guided noise (H/8, W/8, 4)
  latents_after.npy             after each step, divided by sqrt(sigma_next^2 + 1)
                                (the XL1 scale), (steps, H/8, W/8, 4)
  image.npy                     the decoded image in [0, 1], (H, W, 3)
  step_noise.npy                with --step-noise: the unit noise the scheduler's
                                step drew (Euler a), (steps, H/8, W/8, 4)

Latents and images are channel-last, the TNNetVolume order.

Coded by Claude (AI).

Usage (needs diffusers, transformers, torch):
  python tools/sdxl_diffusers_reference.py --model /content/models/sdxl-base \\
    --out /content/sdxl-ref --prompt "a photo of an astronaut riding a horse on mars" \\
    --width 512 --height 512 --steps 10 --guidance 5.0 --seed 42
  python tools/sdxl_diffusers_reference.py --model /content/models/sdxl-turbo \\
    --out /content/turbo-ref-4 --prompt "a photo of an astronaut riding a horse on mars" \\
    --width 128 --height 128 --steps 4 --guidance 0 --seed 42 --step-noise
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from diffusers import StableDiffusionXLPipeline


def channel_last(latents):
    return latents[0].permute(1, 2, 0).contiguous().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative", default="")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--guidance", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--step-noise", action="store_true",
                        help="record the noise each scheduler step draws")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    seconds = {}

    def save(name, array):
        np.save(os.path.join(args.out, name + ".npy"), np.ascontiguousarray(array))

    started = time.time()
    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model, torch_dtype=torch.float32, add_watermarker=False)
    pipe.set_progress_bar_config(disable=True)
    step_noise = []
    if args.step_noise:
        # The scheduler's step draws through its module's randn_tensor.
        scheduler_module = sys.modules[type(pipe.scheduler).__module__]
        draw = scheduler_module.randn_tensor

        def recording_draw(*draw_args, **draw_kwargs):
            noise = draw(*draw_args, **draw_kwargs)
            step_noise.append(channel_last(noise.detach().clone()))
            return noise

        scheduler_module.randn_tensor = recording_draw
    seconds["load"] = time.time() - started

    for slot, tokenizer in enumerate((pipe.tokenizer, pipe.tokenizer_2)):
        ids = tokenizer(args.prompt, padding="max_length", max_length=77,
                        truncation=True, return_tensors="pt").input_ids
        save("ids_slot%d" % slot, ids[0].numpy().astype(np.int32))

    started = time.time()
    with torch.no_grad():
        prompt_embeds, negative_embeds, pooled, negative_pooled = pipe.encode_prompt(
            args.prompt, device="cpu", num_images_per_prompt=1,
            do_classifier_free_guidance=args.guidance > 1,
            negative_prompt=args.negative or None)
    seconds["encode_prompt"] = time.time() - started
    save("prompt_embeds", prompt_embeds[0].numpy())
    save("pooled_prompt_embeds", pooled[0].numpy())
    if negative_embeds is not None:
        save("negative_prompt_embeds", negative_embeds[0].numpy())
        save("negative_pooled_prompt_embeds", negative_pooled[0].numpy())

    factor = pipe.vae_scale_factor
    latents = torch.randn((1, 4, args.height // factor, args.width // factor),
                          generator=torch.Generator().manual_seed(args.seed),
                          dtype=torch.float32)
    save("latents", channel_last(latents))
    scheduler = pipe.scheduler
    unet_outputs, unet_seconds, after = [], [], []
    pass_started = [0.0]

    def unet_pre_hook(_module, _args, _kwargs):
        pass_started[0] = time.time()

    def unet_hook(_module, _args, _kwargs, output):
        unet_seconds.append(time.time() - pass_started[0])
        if not unet_outputs:
            unet_outputs.append(output[0].detach().clone())

    def on_step_end(_pipe, _step, _t, kwargs):
        sigma = float(scheduler.sigmas[scheduler.step_index])
        after.append(channel_last(kwargs["latents"] / (sigma ** 2 + 1) ** 0.5))
        return kwargs

    hooks = [pipe.unet.register_forward_pre_hook(unet_pre_hook, with_kwargs=True),
             pipe.unet.register_forward_hook(unet_hook, with_kwargs=True)]
    started = time.time()
    with torch.no_grad():
        result = pipe(args.prompt, negative_prompt=args.negative or None,
                      width=args.width, height=args.height,
                      num_inference_steps=args.steps, guidance_scale=args.guidance,
                      latents=latents.clone(), output_type="np",
                      callback_on_step_end=on_step_end)
    seconds["pipeline_call"] = time.time() - started
    for hook in hooks:
        hook.remove()
    if args.step_noise:
        scheduler_module.randn_tensor = draw
    first = unet_outputs[0]
    if args.guidance > 1:
        uncond, cond = first.chunk(2)
        first = uncond + args.guidance * (cond - uncond)
    save("noise_pred_0", channel_last(first))
    save("latents_after", np.stack(after))
    save("image", result.images[0].astype(np.float32))
    if args.step_noise:
        if len(step_noise) != args.steps:
            raise SystemExit("--step-noise: %d draws for %d steps (%s)" % (
                len(step_noise), args.steps, type(scheduler).__name__))
        save("step_noise", np.stack(step_noise))
    seconds["unet_call_mean"] = sum(unet_seconds) / len(unet_seconds)
    reference = {
        "arguments": {"prompt": args.prompt, "negative_prompt": args.negative,
                      "width": args.width, "height": args.height,
                      "steps": args.steps, "guidance_scale": args.guidance,
                      "seed": args.seed},
        "unet_batch": 2 if args.guidance > 1 else 1,
        "timesteps": [float(t) for t in scheduler.timesteps],
        "sigmas": [float(s) for s in scheduler.sigmas],
        "scheduler_config": dict(scheduler.config),
        "seconds": seconds,
        "versions": {"torch": torch.__version__,
                     "diffusers": __import__("diffusers").__version__,
                     "transformers": __import__("transformers").__version__},
    }
    with open(os.path.join(args.out, "reference.json"), "w") as stream:
        json.dump(reference, stream, indent=1, default=str)
    print(json.dumps(reference["seconds"]), reference["timesteps"])


if __name__ == "__main__":
    main()
