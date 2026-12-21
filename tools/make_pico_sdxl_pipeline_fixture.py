#!/usr/bin/env python3
"""Generate the pico SDXL pipeline fixture for TStableDiffusionPipeline: a tiny
RANDOM-weight folder shaped like stabilityai/stable-diffusion-xl-base-1.0
(nothing downloaded) and its diffusers StableDiffusionXLPipeline oracle.

  tests/fixtures/tiny_sdxl/
    model_index.json                     StableDiffusionXLPipeline,
                                         force_zeros_for_empty_prompt true,
                                         add_watermarker null
    scheduler/scheduler_config.json      EulerDiscreteScheduler, SD betas,
                                         leading, steps_offset 1, epsilon
    text_encoder/                        CLIPTextModel, 3 blocks, hidden 16,
                                         quick_gelu, keys under text_model.
    text_encoder_2/                      CLIPTextModelWithProjection, 3 blocks,
                                         hidden 24, gelu, projection_dim 20,
                                         keys text_model.* and text_projection.weight
    tokenizer/, tokenizer_2/             tiny_sd15's BPE (vocab.json, merges.txt);
                                         pad <|endoftext|> in tokenizer/, "!" in
                                         tokenizer_2/ (both files)
    unet/                                DownBlock2D then CrossAttnDownBlock2D,
                                         use_linear_projection, transformer layers
                                         [1, 2], heads [2, 4], cross_attention_dim
                                         40 (16 + 24), "text_time", add time dim 8,
                                         projection_class_embeddings_input_dim 68
    vae/                                 2 blocks (factor 2), scaling_factor 0.13025,
                                         force_upcast
  tests/fixtures/tiny_sdxl_pipeline_io.json   (float64, 10 significant digits)
    tokens          per slot ("tokenizer", "tokenizer_2") per TOKEN_PROMPTS
                    entry: input_ids (77, padded), hidden_state_n1 and
                    hidden_state_n2 (HF hidden_states[N-1], [N-2], (77, width));
                    slot 1 also text_embeds (projection_dim)
    embeds          per EMBED_PROMPTS entry: encode_prompt's prompt_embeds
                    (77, 40) and pooled_prompt_embeds (20), clip_skip None
    unet_check      one unet(...) call: sample (C,H,W), timestep,
                    encoder_hidden_states (77, 40), text_embeds [1][20],
                    time_ids [1][6], output (C,H,W)
    runs            per RUNS entry, guidance GUIDANCE, STEPS Euler steps: its
                    pipeline arguments, latents (C,H,W, before init_noise_sigma),
                    timesteps, add_time_ids, negative_add_time_ids, prompt_embeds
                    and pooled_prompt_embeds (the UNet's conditional inputs),
                    noise_pred_0,
                    latents_after (divided by sqrt(sigma_next^2 + 1), the
                    tiny_sd15_samplers_io.json convention) and image (H,W,3)
  tests/fixtures/tiny_sdxl_img2img_io.json
    StableDiffusionXLImg2ImgPipeline (six time ids: no aesthetic score) on a
    16x12 init_image, STRENGTH_STEPS Euler steps at strength STRENGTH, the
    layout of tiny_sd15_img2img_io.json with one case at the top level: the
    noise ("latents") and the unit noise of the image latent sample are
    injected; timesteps run, add_time_ids, latents_after, image
  tests/fixtures/tiny_sdxl_lora/{peft.safetensors,kohya.safetensors}
    two random LoRAs on the unet and BOTH text encoders (the modules and
    alphas of tiny_sd15_lora): peft.safetensors as save_lora_weights writes
    it (unet./text_encoder./text_encoder_2. keys, lora_adapter_metadata),
    kohya.safetensors with lora_unet_/lora_te1_/lora_te2_ keys and alphas
  tests/fixtures/tiny_sdxl_lora_io.json
    load_lora_weights + fuse_lora on tiny_sdxl, one case per file at its own
    scale: the run_oracle entry of the default 16x16 run (latents at the top)

The pipeline is reloaded from the saved folder and run in float64, latents
passed explicitly (or injected) so torch's RNG does not matter.

Coded by Claude (AI).

Usage (from the repo root, inside the `x` venv):
  python tools/make_pico_sdxl_pipeline_fixture.py
  python tools/make_pico_sdxl_pipeline_fixture.py --img2img-only
  python tools/make_pico_sdxl_pipeline_fixture.py --lora-only
(--img2img-only keeps the committed folder and writes only the img2img file;
--lora-only keeps it and writes only the LoRA folder and its file.)
"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file
from diffusers import (AutoencoderKL, EulerDiscreteScheduler,
                       StableDiffusionXLImg2ImgPipeline,
                       StableDiffusionXLPipeline, UNet2DConditionModel)
import diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_img2img as xl_img2img_module
from transformers import (CLIPTextConfig, CLIPTextModel,
                          CLIPTextModelWithProjection, CLIPTokenizer)

from make_pico_sd_pipeline_fixture import (FIXTURES, PROMPT, chw, perturb,
                                           rounded, train_clip_bpe,
                                           write_tokenizer)
from make_pico_sd_conditioning_fixtures import (IMG2IMG_HEIGHT, IMG2IMG_WIDTH,
                                                KOHYA_ALPHA, LORA_TEXT_MODULES,
                                                LORA_UNET_MODULES, STRENGTH,
                                                STRENGTH_STEPS, adapter_metadata,
                                                byte_image, hwc, kohya_layers,
                                                random_lora_layers)

PICO_DIR = os.path.join(FIXTURES, "tiny_sdxl")
IO_FILE = os.path.join(FIXTURES, "tiny_sdxl_pipeline_io.json")
IMG2IMG_IO = os.path.join(FIXTURES, "tiny_sdxl_img2img_io.json")
LORA_DIR = os.path.join(FIXTURES, "tiny_sdxl_lora")
LORA_IO = os.path.join(FIXTURES, "tiny_sdxl_lora_io.json")
LORA_CASES = (("peft", "peft.safetensors", 0.8), ("kohya", "kohya.safetensors", 0.7))
SEED = 20261221
SAMPLE_SIZE = 8          # latent grid; the default image is 8 * 2 = 16
STEPS = 3
GUIDANCE = 5.0
UNET_CHECK_TIMESTEP = 499
UNET_CHECK_TIME_IDS = [24, 40, 2, 4, 16, 16]
TOKEN_PROMPTS = [PROMPT, "hello world! it's a beautiful day!", ""]
EMBED_PROMPTS = [PROMPT, ""]
# name, extra StableDiffusionXLPipeline arguments (height and width default to 16).
RUNS = [
    ("zero_negative", {}),
    ("negative_blurry", {"negative_prompt": "blurry"}),
    ("micro_conditioning", {"original_size": (24, 40), "crops_coords_top_left": (2, 4),
                            "target_size": (16, 16), "negative_original_size": (8, 8),
                            "negative_target_size": (16, 16)}),
    ("clip_skip_1", {"clip_skip": 1}),
    ("size_32x16", {"width": 32, "height": 16}),
]


def write_pad_token(folder, pad_token):
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        path = os.path.join(folder, name)
        with open(path) as f:
            config = json.load(f)
        config["pad_token"] = pad_token
        with open(path, "w") as f:
            json.dump(config, f, indent=2)


def write_tokenizers(vocab, merges):
    for name, pad_token in (("tokenizer", "<|endoftext|>"), ("tokenizer_2", "!")):
        folder = os.path.join(PICO_DIR, name)
        if os.path.isdir(folder):
            shutil.rmtree(folder)
        write_tokenizer(folder, vocab, merges)
        write_pad_token(folder, pad_token)


def text_config(vocab_size, hidden, heads, act, projection_dim):
    return CLIPTextConfig(
        vocab_size=vocab_size, hidden_size=hidden, intermediate_size=2 * hidden,
        num_hidden_layers=3, num_attention_heads=heads,
        max_position_embeddings=77, hidden_act=act, layer_norm_eps=1e-5,
        projection_dim=projection_dim, bos_token_id=0, eos_token_id=2, pad_token_id=1)


def add_text_model_prefix(folder):
    """transformers 5 saves the keys without the text_model. prefix the SDXL
    checkpoint (and our loader) use; text_projection stays at the top."""
    path = os.path.join(PICO_DIR, folder, "model.safetensors")
    tensors = load_file(path)
    tensors = {(k if k.startswith(("text_model.", "text_projection.")) else
                "text_model." + k): v for k, v in tensors.items()}
    save_file(tensors, path, metadata={"format": "pt"})


def build_folder():
    torch.manual_seed(SEED)
    vocab, merges = train_clip_bpe()
    text_encoder = CLIPTextModel(text_config(len(vocab), 16, 2, "quick_gelu", 16))
    perturb(text_encoder)
    text_encoder_2 = CLIPTextModelWithProjection(text_config(len(vocab), 24, 3, "gelu", 20))
    perturb(text_encoder_2)
    unet = UNet2DConditionModel(
        sample_size=SAMPLE_SIZE, in_channels=4, out_channels=4,
        block_out_channels=(8, 16),
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        layers_per_block=1, cross_attention_dim=40, attention_head_dim=(2, 4),
        use_linear_projection=True, transformer_layers_per_block=(1, 2),
        addition_embed_type="text_time", addition_time_embed_dim=8,
        projection_class_embeddings_input_dim=68, norm_num_groups=4)
    perturb(unet)
    vae = AutoencoderKL(
        in_channels=3, out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(8, 16), layers_per_block=1, latent_channels=4,
        norm_num_groups=4, sample_size=SAMPLE_SIZE * 2, scaling_factor=0.13025,
        force_upcast=True)
    perturb(vae)
    # stable-diffusion-xl-base-1.0 scheduler/scheduler_config.json.
    scheduler = EulerDiscreteScheduler(
        num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
        beta_schedule="scaled_linear", prediction_type="epsilon",
        interpolation_type="linear", use_karras_sigmas=False,
        timestep_spacing="leading", steps_offset=1)
    if os.path.isdir(PICO_DIR):
        shutil.rmtree(PICO_DIR)
    write_tokenizers(vocab, merges)
    tokenizer = CLIPTokenizer.from_pretrained(os.path.join(PICO_DIR, "tokenizer"))
    tokenizer_2 = CLIPTokenizer.from_pretrained(os.path.join(PICO_DIR, "tokenizer_2"))
    pipe = StableDiffusionXLPipeline(
        vae=vae, text_encoder=text_encoder, text_encoder_2=text_encoder_2,
        tokenizer=tokenizer, tokenizer_2=tokenizer_2, unet=unet, scheduler=scheduler,
        force_zeros_for_empty_prompt=True, add_watermarker=False)
    pipe.save_pretrained(PICO_DIR, safe_serialization=True)
    # The checkpoint ships the slow-tokenizer files only.
    write_tokenizers(vocab, merges)
    for folder in ("text_encoder", "text_encoder_2"):
        add_text_model_prefix(folder)
    index_file = os.path.join(PICO_DIR, "model_index.json")
    with open(index_file) as f:
        index = json.load(f)
    index["add_watermarker"] = None
    with open(index_file, "w") as f:
        json.dump(index, f, indent=2)


def load_pipeline():
    pipe = StableDiffusionXLPipeline.from_pretrained(
        PICO_DIR, torch_dtype=torch.float64, add_watermarker=False)
    pipe.set_progress_bar_config(disable=True)
    assert pipe.tokenizer.pad_token_id != 0 and pipe.tokenizer_2.pad_token_id == 0
    assert pipe.watermark is None
    for folder, model in (("text_encoder", pipe.text_encoder),
                          ("text_encoder_2", pipe.text_encoder_2)):
        saved = load_file(os.path.join(PICO_DIR, folder, "model.safetensors"))
        for key, value in model.state_dict().items():
            stored = saved.get(key, saved.get("text_model." + key))
            assert stored is not None and torch.equal(stored.double(), value), key
    return pipe


def token_oracle(pipe):
    slots = {}
    for name, tokenizer, encoder in (("tokenizer", pipe.tokenizer, pipe.text_encoder),
                                     ("tokenizer_2", pipe.tokenizer_2, pipe.text_encoder_2)):
        entries = []
        for prompt in TOKEN_PROMPTS:
            ids = tokenizer(prompt, padding="max_length", max_length=77,
                            truncation=True, return_tensors="pt").input_ids
            with torch.no_grad():
                output = encoder(ids, output_hidden_states=True)
            entry = {"prompt": prompt, "input_ids": ids[0].tolist(),
                     "hidden_state_n1": rounded(output.hidden_states[-2][0].tolist()),
                     "hidden_state_n2": rounded(output.hidden_states[-3][0].tolist())}
            if name == "tokenizer_2":
                entry["text_embeds"] = rounded(output.text_embeds[0].tolist())
            entries.append(entry)
        slots[name] = entries
    return slots


def embeds_oracle(pipe):
    entries = []
    for prompt in EMBED_PROMPTS:
        prompt_embeds, _, pooled, _ = pipe.encode_prompt(
            prompt, device="cpu", num_images_per_prompt=1,
            do_classifier_free_guidance=False)
        entries.append({"prompt": prompt,
                        "prompt_embeds": rounded(prompt_embeds[0].tolist()),
                        "pooled_prompt_embeds": rounded(pooled[0].tolist())})
    return entries


def unet_check_oracle(pipe):
    generator = torch.Generator().manual_seed(SEED + 1)
    sample = torch.randn((1, 4, SAMPLE_SIZE, SAMPLE_SIZE), generator=generator,
                         dtype=torch.float64)
    prompt_embeds, _, pooled, _ = pipe.encode_prompt(
        PROMPT, device="cpu", num_images_per_prompt=1, do_classifier_free_guidance=False)
    time_ids = torch.tensor([UNET_CHECK_TIME_IDS], dtype=torch.float64)
    with torch.no_grad():
        output = pipe.unet(sample, UNET_CHECK_TIMESTEP, encoder_hidden_states=prompt_embeds,
                           added_cond_kwargs={"text_embeds": pooled,
                                              "time_ids": time_ids}).sample
        plain = pipe.unet(sample, UNET_CHECK_TIMESTEP, encoder_hidden_states=prompt_embeds,
                          added_cond_kwargs={"text_embeds": pooled * 0,
                                             "time_ids": time_ids * 0}).sample
    print("added conditioning moves the UNet output by",
          float((output - plain).abs().max()))
    return {"sample": rounded(chw(sample[0])), "timestep": UNET_CHECK_TIMESTEP,
            "encoder_hidden_states": rounded(prompt_embeds[0].tolist()),
            "text_embeds": rounded(pooled.tolist()),
            "time_ids": time_ids.tolist(), "output": rounded(chw(output[0]))}


def run_oracle(pipe, name, arguments):
    width = arguments.get("width", SAMPLE_SIZE * 2)
    height = arguments.get("height", SAMPLE_SIZE * 2)
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    scheduler = pipe.scheduler
    generator = torch.Generator().manual_seed(SEED)
    factor = pipe.vae_scale_factor
    latents = torch.randn((1, 4, height // factor, width // factor),
                          generator=generator, dtype=torch.float64)
    captured, added, conditional = [], [], []

    def unet_hook(_module, args, kwargs, output):
        if not captured:
            added.append(kwargs["added_cond_kwargs"]["time_ids"].tolist())
            conditional.append((kwargs["encoder_hidden_states"][1],
                                kwargs["added_cond_kwargs"]["text_embeds"][1]))
        captured.append(output[0].detach().clone())
    hook = pipe.unet.register_forward_hook(unet_hook, with_kwargs=True)
    after = []

    def on_step_end(_pipe, _step, _t, kwargs):
        sigma = float(scheduler.sigmas[scheduler.step_index])
        after.append(rounded(chw(kwargs["latents"][0] / (sigma ** 2 + 1) ** 0.5)))
        return kwargs
    call_arguments = dict(arguments)
    call_arguments.update(width=width, height=height)
    result = pipe(PROMPT, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                  latents=latents.clone(), output_type="np",
                  callback_on_step_end=on_step_end, **call_arguments)
    hook.remove()
    uncond, cond = captured[0].chunk(2)
    time_ids = added[0]
    print(name, [int(t) for t in scheduler.timesteps], "time ids", time_ids)
    return {"name": name,
            "arguments": {key: list(value) if isinstance(value, tuple) else value
                          for key, value in call_arguments.items()},
            "latents": rounded(chw(latents[0])),
            "timesteps": [int(t) for t in scheduler.timesteps],
            "negative_add_time_ids": time_ids[0], "add_time_ids": time_ids[1],
            "prompt_embeds": rounded(conditional[0][0].tolist()),
            "pooled_prompt_embeds": rounded(conditional[0][1].tolist()),
            "noise_pred_0": rounded(chw((uncond + GUIDANCE * (cond - uncond))[0])),
            "latents_after": after,
            "image": rounded(result.images[0].tolist())}


def make_oracle():
    pipe = load_pipeline()
    payload = {"prompt": PROMPT, "steps": STEPS, "guidance_scale": GUIDANCE,
               "image_size": SAMPLE_SIZE * 2,
               "tokens": token_oracle(pipe), "embeds": embeds_oracle(pipe),
               "unet_check": unet_check_oracle(pipe),
               "runs": [run_oracle(pipe, name, arguments) for name, arguments in RUNS]}
    with open(IO_FILE, "w") as f:
        json.dump(payload, f)


def make_img2img_oracle():
    image = byte_image(torch.Generator().manual_seed(SEED + 30), 3,
                       IMG2IMG_WIDTH, IMG2IMG_HEIGHT)
    generator = torch.Generator().manual_seed(SEED + 31)
    shape = (1, 4, IMG2IMG_HEIGHT // 2, IMG2IMG_WIDTH // 2)
    noise = torch.randn(shape, generator=generator, dtype=torch.float64)
    image_noise = torch.randn(shape, generator=generator, dtype=torch.float64)
    xl_img2img_module.retrieve_latents = (
        lambda output, generator=None, sample_mode="sample":
        output.latent_dist.mean + output.latent_dist.std * image_noise)
    xl_img2img_module.randn_tensor = lambda *args, **kwargs: noise.clone()
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        PICO_DIR, torch_dtype=torch.float64, add_watermarker=False)
    pipe.set_progress_bar_config(disable=True)
    assert not pipe.config.requires_aesthetics_score
    scheduler = pipe.scheduler
    added, after = [], []

    def unet_hook(_module, _args, kwargs, _output):
        if not added:
            added.append(kwargs["added_cond_kwargs"]["time_ids"].tolist())
    hook = pipe.unet.register_forward_hook(unet_hook, with_kwargs=True)

    def on_step_end(_pipe, _step, _t, kwargs):
        sigma = float(scheduler.sigmas[scheduler.step_index])
        after.append(rounded(chw(kwargs["latents"][0] / (sigma ** 2 + 1) ** 0.5)))
        return kwargs
    result = pipe(PROMPT, image=image, strength=STRENGTH,
                  num_inference_steps=STRENGTH_STEPS, guidance_scale=GUIDANCE,
                  output_type="np", callback_on_step_end=on_step_end)
    hook.remove()
    # get_timesteps keeps the last steps.
    timesteps = [int(t) for t in scheduler.timesteps][-len(after):]
    print("img2img", timesteps, "time ids", added[0][1])
    payload = {"width": IMG2IMG_WIDTH, "height": IMG2IMG_HEIGHT,
               "steps": STRENGTH_STEPS, "guidance_scale": GUIDANCE,
               "strength": STRENGTH, "prompt": PROMPT, "init_image": hwc(image),
               "latents": rounded(chw(noise[0])),
               "image_sample_noise": rounded(chw(image_noise[0])),
               "timesteps": timesteps, "add_time_ids": added[0][1],
               "latents_after": after, "image": rounded(result.images[0].tolist())}
    with open(IMG2IMG_IO, "w") as f:
        json.dump(payload, f)


def lora_layers(seed):
    """Random LoRA layers on the unet and both text encoders of a fresh
    float32 tiny_sdxl (seeds seed, seed + 1, seed + 2)."""
    pipe = StableDiffusionXLPipeline.from_pretrained(
        PICO_DIR, torch_dtype=torch.float32, add_watermarker=False)
    unet_config, unet = random_lora_layers(pipe.unet, LORA_UNET_MODULES, seed)
    text_config, text = random_lora_layers(pipe.text_encoder, LORA_TEXT_MODULES,
                                           seed + 1)
    text_2_config, text_2 = random_lora_layers(pipe.text_encoder_2,
                                               LORA_TEXT_MODULES, seed + 2)
    return (unet_config, unet), (text_config, text), (text_2_config, text_2)


def sorted_metadata(config):
    """adapter_metadata with target_modules sorted (a set: its order follows
    the string hash seed), so the file bytes repeat."""
    metadata = adapter_metadata(config)
    metadata["target_modules"] = sorted(metadata["target_modules"])
    return metadata


def make_lora_oracle():
    os.makedirs(LORA_DIR, exist_ok=True)
    for _, file_name, _ in LORA_CASES:
        if os.path.exists(os.path.join(LORA_DIR, file_name)):
            os.remove(os.path.join(LORA_DIR, file_name))
    unet, text, text_2 = lora_layers(SEED + 50)
    StableDiffusionXLPipeline.save_lora_weights(
        LORA_DIR, unet_lora_layers=unet[1], text_encoder_lora_layers=text[1],
        text_encoder_2_lora_layers=text_2[1], weight_name="peft.safetensors",
        unet_lora_adapter_metadata=sorted_metadata(unet[0]),
        text_encoder_lora_adapter_metadata=sorted_metadata(text[0]),
        text_encoder_2_lora_adapter_metadata=sorted_metadata(text_2[0]))
    unet, text, text_2 = lora_layers(SEED + 53)
    kohya = kohya_layers(unet[1], "lora_unet_", KOHYA_ALPHA)
    kohya.update(kohya_layers(text[1], "lora_te1_", KOHYA_ALPHA))
    kohya.update(kohya_layers(text_2[1], "lora_te2_", KOHYA_ALPHA))
    save_file(kohya, os.path.join(LORA_DIR, "kohya.safetensors"))
    plain = run_oracle(load_pipeline(), "plain", {})
    cases = []
    for name, file_name, scale in LORA_CASES:
        pipe = load_pipeline()
        pipe.load_lora_weights(LORA_DIR, weight_name=file_name, adapter_name=name)
        pipe.set_adapters([name], [scale])
        pipe.fuse_lora(adapter_names=[name])
        pipe.unload_lora_weights()
        out = run_oracle(pipe, name, {})
        latents = out.pop("latents")
        out.update(files=[file_name], scales=[scale])
        cases.append(out)
        embeds, plain_embeds = (torch.tensor(out["prompt_embeds"]),
                                torch.tensor(plain["prompt_embeds"]))
        print(name, "moves slot 0 embeds by",
              float((embeds[:, :16] - plain_embeds[:, :16]).abs().max()),
              "slot 1 embeds by", float((embeds[:, 16:] - plain_embeds[:, 16:]).abs().max()),
              "pooled by", float((torch.tensor(out["pooled_prompt_embeds"]) -
                                  torch.tensor(plain["pooled_prompt_embeds"])).abs().max()))
    payload = {"prompt": PROMPT, "steps": STEPS, "guidance_scale": GUIDANCE,
               "image_size": SAMPLE_SIZE * 2, "latents": latents, "cases": cases}
    with open(LORA_IO, "w") as f:
        json.dump(payload, f)


if __name__ == "__main__":
    if "--lora-only" in sys.argv:
        make_lora_oracle()
        sys.exit(0)
    if "--img2img-only" not in sys.argv:
        build_folder()
        make_oracle()
    make_img2img_oracle()
    if "--img2img-only" not in sys.argv:
        make_lora_oracle()
