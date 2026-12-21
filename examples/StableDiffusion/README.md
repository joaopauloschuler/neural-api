# StableDiffusion

Text-to-image, image-to-image, depth-to-image, InstructPix2Pix image
editing and x4 upscaling with a diffusers Stable Diffusion 1.x or 2.x folder, through `TStableDiffusionPipeline` in `neural/neuralpretrained.pas`.
Text-to-image and image-to-image also run on an SDXL folder (see
[SDXL](#sdxl)).

One `Generate` call:

1. tokenizes the prompt and the negative prompt with the CLIP tokenizer in
   `tokenizer/` (`tokenizer.json` when present, else `vocab.json` +
   `merges.txt`): `[bos] ids [eos]`, padded to 77
   tokens with the pad token (`special_tokens_map.json` wins over
   `tokenizer_config.json`, as in transformers; SD 2.x pads with `!`),
2. encodes both with the CLIP text encoder in `text_encoder/` (last hidden
   state),
3. runs the denoising steps with the UNet in `unet/`: per step one pass on the
   prompt and one on the negative prompt (empty by default), mixed by
   classifier-free guidance,
4. decodes the latents with the VAE decoder in `vae/`.

The pipeline builds the text encoder, the UNet and the VAE decoder one at a
time and frees each one after its stage. Peak memory is therefore the UNet, not
the sum of all components.

With `--repeat N` (N > 1) the example calls `LoadComponents` instead: the
three nets are built once and stay in memory for all N images, and the prompt
is encoded once. A kept UNet or VAE decoder is rebuilt only when the latent
grid changes (a new image size), and a kept text encoder only when the token
count changes. A rebuild for a new size reads no weights file: the new net
borrows the weights that the first build read (`TestStableDiffusionPipelineSizeChangeBorrows`,
`WeightFileLoadCount`). In the library, `TStableDiffusionPipeline.LoadComponents` /
`UnloadComponents` do the same for any sequence of calls; the images are
bit-identical to the build-per-stage path
(`TestStableDiffusionPipelineKeepLoaded`).

`--int8` stores the UNet and text encoder weights in int8
(`TNNet.QuantizeWeightsInt8`, the `TMarigoldPipeline` path; properties
`UNetInt8` and `TextEncoderInt8`). The VAE decoder stays FP32. On the pico
folder the int8 image is within 0.0092 of the FP32 one (pixels in [0, 1]) and
the prompt embeds within 0.045 (`TestStableDiffusionPipelineInt8`); the
quality on a real checkpoint is not measured yet.

`--embedding FILE[:TOKEN]` (repeatable) loads a textual inversion concept, as
diffusers `load_textual_inversion` does
(`TStableDiffusionPipeline.LoadTextualInversion`). FILE is a diffusers
`learned_embeds.safetensors` / `.bin` (one `{token: [N, hidden]}` tensor) or an
AUTOMATIC1111 `.pt` (`string_to_param['*']`, token from its `name`). TOKEN
replaces the file's token. The concept's N vectors become N new tokens (TOKEN,
TOKEN_1, ..., TOKEN_{N-1}) after the CLIP vocab, and a prompt that names TOKEN
gets all N, as diffusers' `maybe_convert_prompt`. Put the token in `--prompt`
or `--negative`:

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 \
  --embedding ~/embeddings/cat-toy/learned_embeds.safetensors \
  --prompt "a <cat-toy> on a beach"
```

The vector width must equal the text encoder's hidden size (768 for SD 1.x,
1024 for SD 2.x; an embedding made for the other family is rejected). As in diffusers, the token
matches in any case, but only an all-lowercase token expands to its N vectors:
a mixed-case token such as `EasyNegative` uses its first vector only. Pass a
lowercase TOKEN (`file.pt:easynegative`) to get all of them. Tested against
diffusers float64 on the pico folder (`TestStableDiffusionTextualInversion*`);
no real embedding has been run yet.

### Long prompts and prompt weighting

A prompt longer than 75 tokens is not cut at 75. As diffusers'
`lpw_stable_diffusion` community pipeline and AUTOMATIC1111 do,
`TStableDiffusionPipeline.EncodePrompt` splits the token ids into chunks of 75,
wraps each chunk in `<|startoftext|>` ... `<|endoftext|>` padded to 77, encodes
every chunk through the text encoder and concatenates the chunk states, so the
UNet sees 77, 154 or 231 text tokens. The negative prompt is padded to the
same chunk count (`EncodePrompts`). `--max-prompt-chunks N` (property
`MaxPromptChunkCount`, default 3 as lpw's `max_embeddings_multiples`; 0 for no
limit) caps the chunk count; a longer prompt is cut and the program prints a
`Notice:` line saying how many tokens were dropped (`PromptNotice`).

Prompts take the AUTOMATIC1111 weighting syntax (property `PromptWeighting`,
on by default; `--no-prompt-weighting` reads the brackets and `BREAK` as plain
text):

| Syntax | Weight |
| --- | --- |
| `(word:1.3)` | 1.3 |
| `(word)`, `((word))` | 1.1, 1.21 |
| `[word]` | 1 / 1.1 |
| `\(`, `\)`, `\[`, `\]`, `\\` | the literal character |
| `BREAK` | ends the current chunk (see below) |

Each token's text-encoder output row is multiplied by its weight, then the
whole prompt's states are rescaled to their unweighted mean, as lpw's
`get_weighted_text_embeddings` does. A textual inversion token works inside a
weighted span: `(<cat-toy>:1.3)` weights all of its vectors.

`BREAK` (uppercase, a whole word) works as in AUTOMATIC1111: it closes the
current chunk, which is padded as `<|startoftext|>` ids `<|endoftext|>` pads,
and the text after it starts the next chunk. A `BREAK` at the start of the
prompt or straight after another `BREAK` gives an empty chunk; a `BREAK` right
after a full chunk of 75 tokens, or at the end of the prompt, adds nothing.
The chunks still count toward `--max-prompt-chunks`, and the `Notice:` line
reports chunks cut that way. Lowercase `break` is a word. Unlike A1111, a
`BREAK` inside brackets still breaks (A1111 turns it into the word with a
negative weight).

```
StableDiffusion --prompt "a castle on a hill, sunset BREAK red flags, stone walls"
```

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 \
  --prompt "a (photo:1.2) of an ((astronaut)) riding a [horse] on mars" \
  --negative "(blurry:1.3), low quality"
```

Tested against a reimplementation of lpw's `get_weighted_text_embeddings` in
float64 on the pico folder (`tools/make_pico_sd_prompt_weighting_fixture.py`;
the community pipeline is not packaged with diffusers): token ids and weights
match exactly, and 2-chunk weighted prompts are within 1.7e-6
(`TestStableDiffusionLongPrompt*`, `TestSDPromptWeightParser`). `BREAK` has no
lpw counterpart; `TestSDPromptBreakParser` and
`TestStableDiffusionPromptBreakTokens` check the A1111 chunk layout above.

`--clip-skip N` (property `ClipSkip`, diffusers `clip_skip`) takes the text
encoder's hidden state N layers before the last, through its final layer norm:
`TStableDiffusionPipeline` builds the text encoder with only its first
`num_hidden_layers - N` layers. diffusers' `clip_skip=1` is AUTOMATIC1111's
"Clip skip: 2". As A1111 does, the skip applies to the negative prompt too;
diffusers' `encode_prompt` encodes the negative prompt with every layer. Tested
against diffusers `encode_prompt(clip_skip=1)` on the pico folder within 1e-4
(`TestStableDiffusionClipSkipParity`, `tools/make_pico_sd_clip_skip_fixture.py`).

`--lora FILE[:SCALE]` (repeatable) merges a LoRA `.safetensors` into the
weights as they load, as diffusers `load_lora_weights` + `fuse_lora` do
(`TStableDiffusionPipeline.AddLoRA`, `TNNetLoRAMergeReader`). Every adapted
weight reads as W + SCALE * (alpha / r) * B @ A; nothing is added to the net,
so the UNet and text encoder run at plain speed. Several `--lora` files add
their deltas. The reader takes these key layouts:

* diffusers / PEFT: `unet.<module>.lora_A.weight` / `lora_B`, and
  `text_encoder.<module>...`. alpha / r comes from the file's
  `lora_adapter_metadata` header when it has one, else it is 1.
* older diffusers files: `<module>.lora.down.weight` / `lora.up`,
  `<module>.lora_linear_layer.down.weight`, and attention-processor keys
  (`attn1.processor.to_q_lora.down.weight`); alpha / r is 1, as in diffusers.
* kohya / AUTOMATIC1111: `lora_unet_<module with _>.lora_down.weight` /
  `lora_up` / `alpha`, and `lora_te_` (or `lora_te1_`) for the text encoder;
  the scale is alpha / r (1 without an alpha).

Linear and convolution modules both merge: a 1x1 `proj_in` / `proj_out` and a
3x3 resnet conv (kohya LoCon: down [r, in, 3, 3], up [out, r, 1, 1]). Text
encoder module names with and without `text_model.` both match. A LoRA whose
module matches no tensor, DoRA, LyCORIS LoHa / LoKr and LoRA biases are
refused: a module that matches nothing raises, and a tensor that is not part
of a down/up pair raises. On an SDXL folder, `text_encoder_2.` and `lora_te2_`
keys merge into `text_encoder_2/`; a one-text-encoder folder leaves them out.
`--lora ~/loras/style.safetensors:0.7` sets SCALE 0.7.

The merge is tested against diffusers float64 `load_lora_weights` +
`fuse_lora` on the pico folder (`TestStableDiffusionPipelineLoRA`: a PEFT file
with metadata alpha, a kohya file with alphas, both stacked; linear and conv
modules of the UNet and the text encoder), and per key layout against
W + scale * B @ A (`TestLoRAMergeSDUNetLayouts`, `TestLoRAMergeSDTextEncoder`).
No community LoRA has been run on a real checkpoint yet.

`--ip-adapter FILE --ip-image PNG [--ip-scale S]` adds an image prompt, as
diffusers `load_ip_adapter` + `set_ip_adapter_scale` do with
`h94/IP-Adapter` `models/ip-adapter_sd15.safetensors` (or `.bin`)
(`TStableDiffusionIPAdapter`). The CLIP image encoder
(`CLIPVisionModelWithProjection`) is read from the `image_encoder/` folder
beside FILE. Once per image, the encoder turns the CLIP-preprocessed image into
`image_embeds`, and the adapter's `image_proj` turns those into 4 image tokens.
Every cross-attention of the UNet gets a second attention over those tokens
(`to_k_ip` / `to_v_ip`), added to the text attention times S before
`to_out.0`. The unguided half of CFG uses the tokens of a zero embedding, as
diffusers does. S = 0 gives the plain pipeline's image. The image preprocessing
reads `feature_extractor/preprocessor_config.json` from the model folder when
it exists, else uses `CLIPImageProcessor` defaults at the encoder's image size:

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 \
  --ip-adapter ~/models/IP-Adapter/models/ip-adapter_sd15.safetensors \
  --ip-image style.png --ip-scale 0.6 --prompt "a cat, best quality"
```

Tested against diffusers float64 on the pico folder with a random
ip-adapter_sd15 and CLIP vision tower (`TestStableDiffusionIPAdapterParity`,
`TestStableDiffusionIPAdapterScaleZero`). No real IP-Adapter has been run yet.
IP-Adapter-Plus, FaceID and SDXL adapters are not supported.

`--gligen FILE --box "PHRASE:X0,Y0,X1,Y1"` (repeatable, at most 30 boxes)
places each phrase inside its box, as diffusers
`StableDiffusionGLIGENPipeline` does with
`masterful/gligen-1-4-generation-text-box` (GLIGEN, Li et al. CVPR 2023;
`TStableDiffusionGLIGEN`). The box is normalized xyxy (0..1, origin top-left).
FILE is a GLIGEN text-box UNet `.safetensors`: its `position_net.*` and
`fuser.*` tensors are read, the rest of the UNet comes from `--model`. That
checkpoint ships a whole pipeline folder whose UNet file holds both, so FILE is
its own `unet/diffusion_pytorch_model.safetensors`:

```
StableDiffusion --model ~/models/gligen-1-4-generation-text-box \
  --gligen ~/models/gligen-1-4-generation-text-box/unet/diffusion_pytorch_model.safetensors \
  --prompt "a waterfall and a modern high speed train in a beautiful forest" \
  --box "a waterfall:0.1387,0.2051,0.4277,0.7090" \
  --box "a modern high speed train:0.4980,0.4355,0.8516,0.7266"
```

Each phrase's CLIP `pooler_output` and a sin/cos embedding of its box go
through `position_net` and become one object token. Every UNet transformer
block gets a gated self-attention (`fuser`) right after its self-attention:
the visual tokens attend over themselves plus the object tokens, and a GEGLU
feed-forward follows; both are added through `tanh(alpha)` gates.
`--gligen-beta B` (default 0.3, diffusers `gligen_scheduled_sampling_beta`)
runs the fusers for the first `int(B * steps)` steps only; after that the
forward skips every fuser layer (`TNNetLayer.ForwardSkipped`), so the
remaining steps cost what the plain UNet costs. The unguided
half of CFG fills every object slot with the learned null features, as
diffusers does.

Tested against diffusers float64 on the pico folder with random fuser and
position_net tensors (`TestStableDiffusionGLIGENPositionNetParity`,
`TestStableDiffusionGLIGENUNetParity`, `TestStableDiffusionGLIGENPipelineParity`:
CFG with beta 0.5 and no CFG with beta 0.3, max |diff| below 2e-5). No real
GLIGEN checkpoint has been run yet. The text-image variant
(`gligen-1-4-generation-text-image-box`) is not supported.

`--gligen-inpaint-image PNG` with the GLIGEN inpainting checkpoint
(`masterful/gligen-1-4-inpainting-text-box`, a 9-channel UNet) regenerates
only the boxes of the image, as diffusers `StableDiffusionGLIGENPipeline`
with `gligen_inpaint_image` (`TStableDiffusionGLIGENInpainter`, added beside
`TStableDiffusionGLIGEN` in a `TStableDiffusionMultiConditioner`). The image
is center-cropped to the output aspect and Lanczos-resized to the output size
(512x512 by default, diffusers' only size), then VAE-encoded (sampled). The
keep mask is 0 on the latent cells inside any box and 1 elsewhere. The UNet
sees `latents | image latents * mask | mask`, and before every step the kept
region is replaced by the image latents noised to that step's timestep (fresh
noise each step). The run starts from pure noise, and the kept region is not
pasted back after the last step, as in diffusers:

```
StableDiffusion --model ~/models/gligen-1-4-inpainting-text-box \
  --gligen ~/models/gligen-1-4-inpainting-text-box/unet/diffusion_pytorch_model.safetensors \
  --prompt "a birthday cake" --box "a birthday cake:0.2,0.4,0.8,0.9" \
  --gligen-inpaint-image table.png
```

Tested against diffusers float64 on a pico 9-channel UNet
(`TestStableDiffusionGLIGENInpaintParity`: a 25x20 image cropped and resized
to 16x16, injected VAE sample and step noise, CFG with beta 0.5 and no CFG
with beta 1, max |diff| below 1e-4). No real checkpoint has been run yet.

`--init-image PNG [--strength S]` turns the run into image-to-image, as
diffusers `StableDiffusionImg2ImgPipeline` (`TStableDiffusionImg2Img`). The
image is VAE-encoded (the latents are sampled: mean + std * noise), noised to
the first timestep that runs, and denoised with the prompt. S (default 0.8)
sets how much of the image is repainted: only the last `int(steps * S)` steps
run, so `--steps 25 --strength 0.6` runs 15 UNet steps. S = 1 still starts
from the noised image, not from pure noise. The output takes the image's size,
rounded down to a multiple of the VAE factor; `--width` / `--height` resize
the image instead. With `--ip-adapter` too, the image prompt joins the
img2img run (`TStableDiffusionMultiConditioner`, as `load_ip_adapter` on
`StableDiffusionImg2ImgPipeline`; not compared with diffusers):

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 \
  --init-image sketch.png --strength 0.75 \
  --prompt "a fantasy landscape, trending on artstation"
```

Tested against diffusers float64 on the pico folder at strength 0.6 with DDIM,
PNDM, DPM-Solver++ 2M, Euler and Euler a (replayed step noise), and with DDIM
at strength 1 (`TestStableDiffusionImg2ImgParity`). No real checkpoint has
been run yet.

### Differential Diffusion (`--change-map`)

`--change-map PNG` with `--init-image` gives every pixel its own strength
instead of one global `--strength`: Differential Diffusion (Levin & Fried
2024, arXiv:2306.00950), as `StableDiffusionDiffImg2ImgPipeline` of
[exx8/differential-diffusion](https://github.com/exx8/differential-diffusion)
(`TStableDiffusionDifferentialImg2Img`). The change map is read as gray (PIL
'L'), resized to the image and then (torch bilinear) to the latent grid, and
kept continuous: it is not cut at 0.5 as an inpainting mask is. Before each
step i of the N steps that run (i >= 1), the latent cells whose change is
below 1 - i / N are replaced by the image latents noised to that step, with
the same noise the run started from. So a white pixel (change 1) is plain
image-to-image, a black one (change 0) keeps the image, and a mid-gray one
follows the image for the first half of the steps and is free for the rest:
soft edges, gradients and depth-derived falloffs blend without a seam.
`--strength` (default 1 with a change map) still truncates the schedule; the
thresholds are spread over the steps that run. It runs with every
image-to-image sampler, on the integer timesteps and on the continuous
sigmas of `--karras-sigmas` (tested: DDIM, Euler, DPM++ 2M Karras, Euler
Karras).

White means change most here, as the white = regenerate inpainting masks of
`examples/DiffusionInpainting`. The reference code and the maps of its paper
and demo use the opposite convention (white = keep); `--invert-change-map`
reads a map that way. `--mask` is refused: there is no binary inpainting
option in this example. A horizontal gradient that keeps the left of the
photo and repaints the right more and more (ImageMagick makes the map):

```
convert -size 512x512 gradient: -rotate 90 gradient.png
StableDiffusion --model ~/models/stable-diffusion-v1-5 \
  --init-image photo_512.png --change-map gradient.png \
  --prompt "a city skyline above the clouds, matte painting" --steps 30
```

Tested on the pico folder against the reference loop (diffusers float64
schedulers, its map = 1 - the change map): DDIM at strength 0.6 and 1, Euler
at 0.6, DPM++ 2M Karras at 0.6 and Euler Karras at 1 on a ramp map, final
latents below 1e-4 (`TestStableDiffusionDifferentialImg2ImgParity`); an
all-white map equals plain image-to-image bit for bit and an all-black map
replaces the latents by the noised image after every step but the last
(`TestStableDiffusionDifferentialImg2ImgInvariants`). No real checkpoint has
been run yet.

`--init-image PNG` on a depth folder such as
`stabilityai/stable-diffusion-2-depth` (whose UNet takes 5 channels: the
latents and the depth) runs depth-to-image, as diffusers
`StableDiffusionDepth2ImgPipeline` (`TStableDiffusionDepth2Img`). The run is
image-to-image (same `--strength`) with the depth map added to every UNet
pass. By default the folder's own `depth_estimator/` (DPT-Hybrid: a BiT
ResNet + ViT, `BuildDPT`) estimates the depth from the init image, after the
`feature_extractor/` `DPTImageProcessor` resize (bilinear to 384x384, mean and
std 0.5), as diffusers does with `depth_map=None`. `--depth-image PNG`
supplies the depth map instead: it is read as its luma (brighter = nearer, as
the relative inverse depth of DPT / MiDaS; a 16-bit PNG keeps all 16 bits), for example the grayscale PGM of
`examples/DepthAnythingV2` saved as PNG (`examples/MarigoldDepth` writes 0 =
near: invert it first). Either map is resized to the latent grid with torch
bicubic interpolation and normalized to [-1, 1] by its minimum and maximum;
any size works. A depth UNet without `--init-image` stops with an error.

```
StableDiffusion --model ~/models/stable-diffusion-2-depth \
  --init-image photo.png --strength 0.7 \
  --prompt "a marble statue in a museum"
StableDiffusion --model ~/models/stable-diffusion-2-depth \
  --init-image photo.png --depth-image photo_depth.png --strength 0.7 \
  --prompt "a marble statue in a museum"
```

Tested against diffusers float64 on a pico 5-channel SD 2.x folder
(`tests/fixtures/tiny_sd2_depth`) at strength 0.6 with DDIM and Euler a
(replayed step noise), with a depth map smaller and one larger than the
latent grid (`TestStableDiffusion2Depth2ImgParity`, and on OpenCL
`TestStableDiffusion2Depth2ImgOpenCL`), and with the depth estimated by a
pico DPT-Hybrid (`tests/fixtures/tiny_sd2_depth_estimator`,
`TestStableDiffusion2Depth2ImgEstimatorParity` / `...EstimatorOpenCL`). No
real checkpoint has been run yet. The estimator runs at the size its
`feature_extractor` resizes the image to (`keep_aspect_ratio` and
`ensure_multiple_of` included), with the position table interpolated when that
is not `image_size`; the stock processor resizes to `image_size`. With `--repeat N`
(`LoadComponents`) it is built once and kept with the other components; it
still estimates the depth for every image
(`TestStableDiffusion2Depth2ImgEstimatorKept`).

`--edit-image PNG [--image-guidance S]` edits the image as the prompt
instructs ("make it winter"), as diffusers
`StableDiffusionInstructPix2PixPipeline` (`TStableDiffusionInstructPix2Pix`).
It needs an InstructPix2Pix folder such as `timbrooks/instruct-pix2pix`,
whose UNet takes 8 channels: the latents and the VAE latent mean of the
image. Every step runs three UNet passes (prompt + image, image only, neither)
and combines them as
`uncond + guidance * (text - image) + image_guidance * (image - uncond)`.
S (default 1.5) sets how closely the output keeps the image. Guidance is on
when `--guidance` > 1 and S >= 1; otherwise each step runs one pass. All steps
run from pure noise. The output takes the image's size, rounded down to a
multiple of the VAE factor. `--edit-image` cannot be combined with
`--init-image`. With `--ip-adapter`, the image prompt goes with the prompt
pass only, as diffusers' `[image, zero, zero]` embeds
(`TestStableDiffusionIPAdapterInstructPix2PixParity`):

```
StableDiffusion --model ~/models/instruct-pix2pix \
  --edit-image photo.png --image-guidance 1.5 --steps 20 \
  --prompt "turn him into a statue"
```

Tested against diffusers float64 on a pico 8-channel folder
(`tests/fixtures/tiny_sd15_ip2p`) with Euler a (the checkpoint's scheduler,
replayed step noise) and DDIM at guidance 7.5 / image guidance 1.5, and at
1 / 1 (`TestStableDiffusionInstructPix2PixParity`). No real checkpoint has
been run yet.

## x4 upscaler (`--upscale-image`)

`--upscale-image PNG [--noise-level N]` upscales an image 4x with an x4
upscaler folder such as `stabilityai/stable-diffusion-x4-upscaler`, as
diffusers `StableDiffusionUpscalePipeline` (`TStableDiffusionUpscaler`). The
prompt describes the image; it steers the detail the UNet adds.

* The VAE has 3 blocks (factor 4, `scaling_factor` 0.08333), so the latents
  have the size of the low-res image and the decoded image is 4 times larger.
  The image sides are first rounded down to a multiple of 4 with PIL bicubic,
  as diffusers' `VaeImageProcessor(resample="bicubic")`; a 128x128 image
  gives 512x512.
* `low_res_scheduler/` (a DDPM schedule) noises the low-res image to
  `--noise-level` N (default 20, at most the `max_noise_level` 350 of
  `model_index.json`). More noise lets the UNet invent more detail and keep
  less of the input.
* The UNet takes 7 channels: the latents and the noised RGB image. N is also
  its class label: `num_class_embeds` 1000 adds one learned row per noise
  level into the timestep embedding (`BuildSDUNet` reads `num_class_embeds`).
  A block with `only_cross_attention` in the UNet config builds its first
  attention over the text tokens instead of over every pixel.
* Both passes of classifier-free guidance see the same noised image. The
  defaults follow diffusers: 75 steps and guidance 9.0; the sampler and the
  prediction type come from `scheduler/` as usual. `--width`, `--height` and `--size`
  are refused (the image sets the size); `--init-image` and `--edit-image`
  cannot be combined with it.

```
StableDiffusion --model ~/models/stable-diffusion-x4-upscaler \
  --upscale-image cat_128.png --prompt "a white cat" --output cat_512.png
StableDiffusion --model ~/models/stable-diffusion-x4-upscaler \
  --upscale-image cat_128.png --prompt "a white cat" --noise-level 50 \
  --steps 30 --gpu
```

Tested against diffusers float64 on the pico folder
`tests/fixtures/tiny_sd_x4_upscaler` (`tools/make_pico_sd_upscale_fixture.py`:
a 7-channel UNet with `num_class_embeds` and `only_cross_attention`, a 3-block
VAE, the `tiny_sd2` text encoder): DDIM on a 12x8 image at noise level 20,
Euler on a 13x10 image (resized to 12x8) at noise level 150, and the first
case again with the components kept; the latents after each step match to
1e-5 and the 48x32 image to 4e-6 (`TestStableDiffusionUpscalerParity`; the
UNet alone in `TestSDUNetClassEmbedOnlyCrossParity`). With OpenCL enabled the
same cases match within 1e-4 (`TestStableDiffusionUpscalerOpenCL`; the
class-label embedding runs on the CPU). No real checkpoint has
been run yet. The UNet runs at the low-res size: a 128x128 input is a
128x128 latent grid (SD 1.5 at 512x512 runs 64x64), so plan on a GPU.

The betas, the timestep spacing (`leading`, `trailing` or `linspace`, with
`steps_offset`) and the prediction type come from
`scheduler/scheduler_config.json`. Its `_class_name` picks the sampler:

| `_class_name`                     | sampler    | `--sampler` |
|-----------------------------------|------------|-------------|
| `DDIMScheduler`                   | DDIM, eta 0 | `ddim`     |
| `PNDMScheduler` (SD 1.5 default)  | PLMS (`skip_prk_steps`) | `pndm` |
| `EulerDiscreteScheduler`          | Euler      | `euler`     |
| `EulerAncestralDiscreteScheduler` | Euler a    | `euler-a`   |
| `DPMSolverMultistepScheduler`     | DPM-Solver++ 2M | `dpm++2m` |
| `DPMSolverMultistepScheduler`, `algorithm_type: sde-dpmsolver++` | DPM-Solver++ 2M SDE | `dpm++2m-sde` |
| `LCMScheduler`                    | LCM (see below) | `lcm`   |

Any other class runs DDIM and prints a `Notice:` line. The notice also lists
config options that are not implemented and are ignored, e.g. `solver_order`
other than 2, or `skip_prk_steps: false` (the Runge-Kutta warm-up).
`--sampler` overrides the config's choice. PNDM runs one more UNet step than
`--steps`, as diffusers does.

`dpm++2m-sde` is the stochastic variant of the same order-2 midpoint step
(diffusers `algorithm_type: "sde-dpmsolver++"`, the sampler IC-Light uses): each
step shrinks the sample by `exp(-h)` and adds fresh Gaussian noise, so the image
depends on the step noise as well as on `--seed`'s initial latents. The step
noise comes from the global RNG (or `OnAncestralNoise`, as for Euler a). It
pairs with `--karras-sigmas`. Scheduler parity `< 1e-4` against diffusers with
injected noise, Karras sigmas on and off (`TestSDEDPMSolverVsDiffusers`).

Euler, Euler a and DPM-Solver++ 2M follow `use_karras_sigmas` as diffusers
does: the sigmas follow the Karras rho = 7 ramp and stay continuous, and each
sigma maps back to a timestep by log-sigma interpolation. Euler takes the
sigma range from its spacing's first and last timesteps and gives the UNet the
fractional timestep; DPM-Solver++ 2M spans the whole training schedule and
rounds the timestep. Euler and Euler a with `linspace` spacing also give the
UNet fractional timesteps (e.g. 749.25 at 5 steps). `--karras-sigmas` turns
Karras sigmas on for any config (Euler a too, which diffusers does not offer),
and `--no-karras-sigmas` turns them off. Pico parity `< 1e-4` against diffusers
float64 (`TestStableDiffusionPipelineKarrasSigmas`). Image-to-image starts
(and 9-channel inpainting below strength 1) cut the continuous schedule at the
strength's start step, as diffusers' `get_timesteps`; the 4-channel inpainting
blend still runs these samplers at integer timesteps.

## Latent Consistency Models (`--sampler lcm`)

An LCM-LoRA turns a plain SD 1.5 checkpoint into a 2-8 step sampler: about
6-10x fewer UNet passes than 25-50 step sampling. Merge the LoRA with `--lora`
and pick the LCM sampler:

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 \
  --lora ~/models/lcm-lora-sdv1-5/pytorch_lora_weights.safetensors \
  --sampler lcm --prompt "a watercolor painting of a lighthouse at dawn"
```

`--sampler lcm` runs diffusers `LCMScheduler` (a `scheduler_config.json` with
that `_class_name` selects it too). With it, `--steps` defaults to 4 and
`--guidance` to 1.0. Guidance 1.0 runs one UNet pass per step. Guidance above 1
runs the usual two-pass classifier-free guidance; LCM-LoRA works best at
1.0-2.0. The betas come from the scheduler config. The timesteps come from
the LCM origin grid of `original_inference_steps` (50) points, k*i - 1 with
k = 1000 / 50; 4 steps run at t = 999, 759, 499 and 259. Each step maps the
latents to a clean estimate and re-noises it to the next timestep with fresh
noise. The last step returns the clean estimate.

With `--init-image`, the strength shrinks the origin grid to its first
int(50 * strength) points, and all `--steps` steps run on it (strength 0.5,
4 steps: t = 499, 379, 259, 139). This is the schedule of diffusers
`LatentConsistencyModelImg2ImgPipeline`. diffusers
`StableDiffusionImg2ImgPipeline` with an `LCMScheduler` instead keeps the last
int(steps * strength) entries of the full grid (t = 499, 259).

### LCM-distilled UNets

An LCM-distilled folder such as `SimianLuo/LCM_Dreamshaper_v7` needs no LoRA.
Its `scheduler_config.json` already names `LCMScheduler`, so `--sampler lcm` is
optional:

```
StableDiffusion --model ~/models/LCM_Dreamshaper_v7 \
  --prompt "a watercolor painting of a lighthouse at dawn"
```

Its `unet/config.json` sets `time_cond_proj_dim` (256): the UNet takes the
guidance scale as an input instead of running classifier-free guidance. The
pipeline feeds the sinusoidal embedding of (w - 1) * 1000 (w = `--guidance`)
through `time_embedding.cond_proj` and adds it to the timestep embedding,
as diffusers `LatentConsistencyModelPipeline` does. Every step runs one UNet
pass at any guidance, and no negative prompt is encoded (`--negative` has no
effect). `--guidance` defaults to 8.5 for such a UNet, the diffusers default.
`--init-image` works the same way as above
(`LatentConsistencyModelImg2ImgPipeline`).

Tested against diffusers float64 on the pico folder (an `LCMScheduler` from the
DDIM config, replayed step noise): with the base UNet, 4 steps at guidance 1.5
and 1.0 and img2img at strength 0.5 (`TestStableDiffusionLCMParity`); with a
pico LCM-distilled UNet, 4 steps at guidance 8.5 and 1.0 and img2img at
strength 0.5 (`TestStableDiffusionLCMDistilledParity`), plus one UNet call
with the guidance embedding (`TestSDUNetTimeCondProjDimParity`). No real
LCM-LoRA or LCM-distilled checkpoint has been run yet.

## Checkpoints

| Checkpoint | Status |
| --- | --- |
| Stable Diffusion 1.x (e.g. `runwayml/stable-diffusion-v1-5`) | coded; pico parity against diffusers; no real checkpoint run yet |
| Stable Diffusion 2.x (e.g. `stabilityai/stable-diffusion-2-1`, 768x768, `v_prediction`) | coded; pico parity against diffusers only; no real checkpoint run yet, so not supported |
| Stable Diffusion x4 upscaler (`stabilityai/stable-diffusion-x4-upscaler`) | coded; pico parity against diffusers only; no real checkpoint run yet, so not supported |
| SDXL base (`stabilityai/stable-diffusion-xl-base-1.0`, 1024x1024) | coded; pico parity against diffusers (`TestStableDiffusionXL*`); the real checkpoint matches diffusers at 128x128 in the opt-in `TestStableDiffusionXLRealCheckpointAgainstDiffusers`; the example generates the prompt's picture at 1024x1024 with `--gpu`; see [SDXL](#sdxl) |
| SDXL-Turbo (`stabilityai/sdxl-turbo`, 512x512, 1-4 steps, guidance 0) | the real checkpoint matches diffusers at 128x128, 1 and 4 steps of Euler a, in the opt-in `TestStableDiffusionXLRealCheckpointAgainstDiffusers`; the example generates the prompt's picture at 512x512 with `--gpu`; see [SDXL-Turbo](#sdxl-turbo) |
| SDXL refiner (`stabilityai/stable-diffusion-xl-refiner-1.0`) | refused (its folder has no `text_encoder/`) |

What SD 2.x changes, and how the pipeline reads it from the folder:

* `scheduler_config.json` `prediction_type` `v_prediction`: every sampler
  (DDIM, PNDM, Euler, Euler a, DPM++ 2M, LCM) converts the UNet's v output,
  in text-to-image, img2img and inpainting.
* The text encoder is OpenCLIP ViT-H as a `CLIPTextModel`: `hidden_act`
  `gelu` (exact erf), hidden size 1024, and `num_hidden_layers` 23 of the
  original 24, so its last hidden state is OpenCLIP's penultimate layer.
* The UNet config has `use_linear_projection` and a head count per block
  (`attention_head_dim` `[5, 10, 20, 20]`; diffusers reads it as head counts).
* `special_tokens_map.json` sets the pad token to `!`. transformers also
  treats it as a special token, so each `!` in a prompt becomes its own token
  (id 0); the pipeline does the same.
* The default size is the UNet `sample_size` times the VAE factor:
  96 x 8 = 768 for SD 2.1, 64 x 8 = 512 for SD 2.1-base and SD 1.5.

The pico SD 2.x folder `tests/fixtures/tiny_sd2`
(`tools/make_pico_sd2_pipeline_fixture.py`) has all of the above at random
weights. `TestStableDiffusion2*` match diffusers float64 below 1e-4 on the
tokens, the prompt embeds, the latents after each step and the decoded image,
with CFG, for DDIM, PNDM, Euler, DPM++ 2M and LCM, and for img2img with DDIM,
PNDM, DPM++ 2M, Euler and Euler a. Inpainting with `v_prediction` is not
tested separately: it noises the image latents with the same scheduler call
as img2img, which does not depend on the prediction type.

## SDXL

An SDXL folder (`model_index.json` names `StableDiffusionXLPipeline`) has two
tokenizers and two text encoders: `tokenizer/` + `text_encoder/` (CLIP ViT-L)
and `tokenizer_2/` + `text_encoder_2/` (OpenCLIP bigG with a projection).
`TStableDiffusionPipeline` encodes each prompt with both, joins the two hidden
states along the width, and takes the pooled vector from `text_encoder_2`. Each
UNet pass gets the pooled vector and six size values (the time ids) through the
UNet's `add_embedding`, as diffusers `StableDiffusionXLPipeline` does. Long
prompts, A1111 weights, `BREAK` and `--clip-skip` apply to both text encoders.
The start-up lines name both text encoders and the size conditioning.

```
StableDiffusion --model ~/models/stable-diffusion-xl-base-1.0 \
  --prompt "a photo of an astronaut riding a horse on mars" --steps 30 --int8
```

The defaults: guidance 5.0 (diffusers' SDXL default), the image size from the
UNet `sample_size` (1024 for the base), the sampler from the scheduler config
(Euler for the base). An empty `--negative`
gives zero negative embeds and a zero pooled vector (`model_index.json`
`force_zeros_for_empty_prompt`, property `ForceZerosForEmptyPrompt`);
`--encode-empty-negative` encodes "" instead.

The size conditioning (diffusers `original_size`, `crops_coords_top_left`,
`target_size`; properties `SizeConditioning` and `NegativeSizeConditioning`):

| Flag | Tells the UNet | Default |
| --- | --- | --- |
| `--original-size WxH` | the size of the source image | the image size |
| `--crop TOP,LEFT` | the crop offset into it, in pixels | 0,0 |
| `--target-size WxH` | the size of the result | the image size |
| `--negative-original-size WxH`, `--negative-crop TOP,LEFT`, `--negative-target-size WxH` | the same, for the negative passes | the three above; once one is given, the others are the image size and 0,0 |

"The image size" is the size of each denoising pass: the whole canvas with
`--panorama`, the larger size in the highres pass. On a folder with one text
encoder these flags and `--encode-empty-negative` stop the program with an
error.

Text-to-image, `--init-image`, `--repeat`, `--int8`, `--gpu`, `--panorama`,
`--highres-scale`, `--invert-image` without `--null-text`, and `--lora`
(diffusers/PEFT files and kohya files with diffusers module names) run on
SDXL. `--freeu sdxl` is the diffusers SDXL preset (0.6,0.4,1.1,1.2).

The pipeline refuses `--embedding` (textual inversion), `--edit-prompt`
(Prompt-to-Prompt), `--null-text` and `--controlnet` on SDXL: the program
prints the pipeline's `Error:` line and exits with code 1. IP-Adapter
(`--ip-adapter`), GLIGEN (`--gligen`) and IC-Light (`--relight`) are not
supported on SDXL. A refiner folder (no
`text_encoder/`) and a VAE with `latents_mean` are refused when the folder
opens.

### Time and memory at 1024x1024

`stable-diffusion-xl-base-1.0`, prompt "a photo of an astronaut riding a horse
on mars", seed 42, Euler, guidance 5.0, 1024x1024, 20 steps, `--stats`, built
with `-dOpenCL`. MB is 1024 x 1024 bytes (the MiB of `nvidia-smi`).

| Flags | Machine | s/step | Total s | Peak host MB | Peak GPU MB | VAE decode s |
| --- | --- | --- | --- | --- | --- | --- |
| `--gpu` | Colab A100 40 GB | 6.80 | 272.6 | 31587 | 18754 | 1.03 |
| `--gpu --int8` | Colab A100 40 GB | 6.52 | 174.0 | 4752 | 16366 | 1.03 |
| `--gpu --int8` | Colab L4 | 6.50 | 212.8 | 4924 | 15920 | 1.89 |
| `--gpu --int8 --vae-tile 512` | Colab L4 | 6.53 | 171.5 | 4702 | 15920 | 3.83 |
| `--gpu --int8 --vae-tile 256` | Colab L4 | 6.56 | 168.6 | 4702 | 15920 | 2.52 |

s/step is the denoise stage over 20 (two UNet passes per step); with `--int8`
it is 6.5 s on both the A100 and the L4. Peak host MB on the A100 rows is the
whole-run peak, the maximum resident size of `/usr/bin/time -v`. On the L4 rows
it is the largest `peak MB` stage row (load UNet), which leaves out PNG save
and the time between stages; an L4 `--gpu --int8` run without `--stats` had a
whole-run peak of 4702 MB. Peak GPU MB is the largest `nvidia-smi` memory.used
sample (one per second), reached in the denoise in every run. On the A100 the
UNet loads in 22.1 s with `--int8` and in 101.8 s without. Tiled decode
against `--vae-tile 0`: PSNR 40.96 dB at 512, 36.82 dB at 256. The L4
`--vae-tile 0` total holds a 46.0 s load text encoder stage; that stage took
8.1 s and 8.0 s in the L4 512 and 256 runs. Without `--gpu` the pipeline
computes on one thread (99% CPU in `/usr/bin/time -v`).

### SDXL-Turbo

`stabilityai/sdxl-turbo` is an SDXL folder whose scheduler config names
`EulerAncestralDiscreteScheduler` with "trailing" spacing and whose UNet has
`sample_size` 64, so the example picks Euler a and 512x512 by itself. It is
distilled for 1 to 4 steps without CFG: give `--steps` and `--guidance 0`
(the SDXL default 5.0 runs two UNet passes per step). At guidance 1 or below
the pipeline runs one UNet pass per step, on the prompt alone, as diffusers
does; `--negative` then has no effect and the program says so.

```
StableDiffusion --model ~/models/sdxl-turbo \
  --prompt "a photo of an astronaut riding a horse on mars" \
  --steps 4 --guidance 0 --gpu --int8
```

Colab L4, built with `-dOpenCL`, that prompt, seed 42, 512x512, `--stats`;
every picture shows an astronaut in a white suit riding a brown horse over red
Mars ground, dust behind the horse:

| Flags | Steps | s/step | Total s | Peak host MB | Peak GPU MB |
| --- | --- | --- | --- | --- | --- |
| `--gpu` | 1 | 9.09 | 236.2 | 31000 | 11014 |
| `--gpu` | 4 | 3.36 | 212.8 | 30807 | 12492 |
| `--gpu --int8` | 1 | 1.68 | 33.8 | 3946 | 5860 |
| `--gpu --int8` | 4 | 1.21 | 37.0 | 3946 | 6204 |

s/step is the denoise stage over the steps; the first UNet pass uploads the
weights (FP32: 10231 MB), so the 1-step rows are slower per step. Peak host MB
is the largest `peak MB` stage row (denoise for FP32, load UNet for `--int8`).
The FP32 UNet load takes 162 s to 171 s of the total. The `--int8` PNG
against the FP32 one: 29.1 dB at 1 step, 31.1 dB at 4 steps.

## FreeU (`--freeu`)

FreeU (Si et al. 2023, arXiv:2309.11497) reweights the two inputs of the first
two UNet up blocks with no extra UNet pass and no new weights.
`--freeu s1,s2,b1,b2` does what diffusers `pipe.enable_freeu(s1, s2, b1, b2)`
does. At each skip connection of up block 0 (and 1), before the concat:

* the first half of the backbone channels is multiplied by `b1` (`b2`);
* the skip is filtered: per channel, the low-frequency box of its `fftshift`ed
  2-D spectrum (the DC, `(-1,0)`, `(0,-1)` and `(-1,-1)` bins) is scaled by
  `s1` (`s2`), as diffusers `fourier_filter(threshold=1)`.

The presets of the FreeU paper are `--freeu sd15` (0.9,0.2,1.5,1.6) and
`--freeu sd21` (0.9,0.2,1.4,1.6); `--freeu sdxl` (0.6,0.4,1.1,1.2) is the one
the diffusers FreeU docs give for SDXL. A zero factor turns FreeU off, as in
diffusers.

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 --freeu sd15 \
  --prompt "a watercolor painting of a lighthouse at dawn" --gpu
```

`BuildSDUNet` adds the layers only when `TSDUNetConfig.UseFreeU` is set
(`SDUNetSetFreeU`; `TStableDiffusionPipeline.EnableFreeU` / `DisableFreeU`).
The skip filter is `TNNetFreeUFourierFilter`: it projects the few cosine/sine
components of the box out of each channel in O(H*W), without an FFT, and has
an OpenCL forward, so a `--gpu` UNet keeps its activations in OpenCL memory.
The backbone scale reuses `TNNetSplitChannels`, `TNNetMulByConstant` and
`TNNetDeepConcat`. All of these layers are weightless, so a kept UNet still
borrows the weights it read once.

Tested against diffusers float64 with `enable_freeu(0.9, 0.2, 1.5, 1.6)` on
the pico folder: the filter alone on odd, even and 1-wide sides
(`TestFreeUFourierFilterTorchParity`), and the step-0 UNet output, every DDIM
step and the image at 32x16 and 14x10
(`TestStableDiffusionPipelineFreeUNonSquare`,
`TestStableDiffusionPipelineFreeUOddSize`; OpenCL:
`TestStableDiffusionPipelineFreeUOpenCL`), all < 1e-4. No real checkpoint has
been run with FreeU yet.

## DeepCache (`--deepcache`)

DeepCache (Ma et al. 2023, arXiv:2312.00858; reference code
horseee/DeepCache `DeepCacheSDHelper`) skips most of the UNet on most steps.
The deep features of the UNet change little from one step to the next, so
`--deepcache N` runs the whole UNet on steps 0, N, 2N, ... of each image and,
on the steps between, only the shallow branch: `conv_in`, the time embedding,
the first resnets of down block 0, the last resnets of the last up block and
`conv_out`. The input of those last up-block resnets comes from the last
whole run instead of from the deep layers. This is DeepCache's uniform mode;
it needs no new weights and changes the image (it is an approximation).

`--deepcache-branch B` (DeepCache `cache_branch_id`, 0..`layers_per_block`)
sets the size of the shallow branch: B resnets of down block 0 and B + 1
resnets of the last up block run (with their attention). The default is
`layers_per_block` (2 on SD 1.5): down block 0 and the last up block run
whole. `--deepcache-branch 0` runs the fewest layers and is DeepCache's own
default (`set_params(cache_interval=3, cache_branch_id=0)`).

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 --steps 50 \
  --sampler ddim --deepcache 3 --prompt "a watercolor painting of a lighthouse" --gpu --stats
```

Each kind of UNet pass keeps its own deep features: the prompt and the
unconditional pass of classifier-free guidance, and the three passes of
InstructPix2Pix. img2img and inpainting count the steps from the first step
they run. A ControlNet still runs every step, but on a shallow-only step only
its residuals for the shallow skips reach the UNet; T2I-Adapter features of
deep blocks are likewise those of the last whole run. `--stats` shows how many
passes ran only the shallow branch.

`TStableDiffusionPipeline.DeepCacheInterval` (1 = off) and `DeepCacheBranch`
are the API. `BuildSDUNet` records the split of every branch
(`TSDUNetDeepCacheLayout`) and checks that no shallow layer reads a deep one;
`SDUNetDenoise` with a `TDiTFirstBlockCache` (`Interval`) runs layers up to
the split, writes back the kept output of the cache point and runs the rest.
diffusers has no DeepCache, so the tests compare with a hand-written loop on
the pico folder instead: interval 1 bit-identical to the plain loop, interval
3 bit-identical to a loop that runs the whole UNet and then reruns the tail
from the kept output, on every branch, with CFG
(`TestStableDiffusionDeepCacheReference`); img2img
(`TestStableDiffusionDeepCacheImg2Img`); OpenCL against the CPU < 1e-4
(`TestStableDiffusionDeepCacheOpenCL`). Speed and image quality on a real
SD 1.5 checkpoint have not been measured yet.

## Perturbed-Attention Guidance (`--pag-scale`)

Perturbed-Attention Guidance (PAG; Ahn et al. 2024, arXiv:2403.17377) runs
one more UNet pass per step, on the prompt, with the self-attention (`attn1`)
of the chosen transformer blocks replaced by identity attention: each token
keeps its own value row, so the attention output is `to_out(to_v(x))`. The
step's noise moves away from that perturbed prediction:

* with CFG: `uncond + guidance * (cond - uncond) + pag * (cond - perturbed)`
* without CFG (`--guidance 1`): `cond + pag * (cond - perturbed)`

This is diffusers' `StableDiffusionPAGPipeline` (`PAGMixin`). It runs on
every step; diffusers' default `pag_scale` is 3.0 and the default layers are
`mid` (the self-attention of the mid block).

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 --steps 25 \
  --pag-scale 3 --prompt "a watercolor painting of a lighthouse" --gpu
```

`--pag-layers L1,L2,...` takes diffusers' `pag_applied_layers` patterns. Each
one is a regular expression searched in the module name of every UNet
self-attention, for example
`down_blocks.1.attentions.0.transformer_blocks.0.attn1`,
`mid_block.attentions.0.transformer_blocks.0.attn1` or
`up_blocks.2.attentions.1.transformer_blocks.0.attn1`. So `mid` takes the mid
block, `down_blocks.2` every self-attention of down block 2, and
`up_blocks\.1\.attentions\.0` one transformer of up block 1. A pattern that
matches nothing is an error, as in diffusers. The example prints the
self-attentions it perturbs. `--pag-adaptive-scale A` lowers the scale to
`max(0, pag - A * (1000 - t))` at timestep t (diffusers `pag_adaptive_scale`).

PAG combines with img2img, inpainting, depth2img, ControlNet, T2I-Adapter,
IP-Adapter, LoRA, FreeU and DeepCache (the perturbed pass keeps its own deep
features). It does not combine with `--edit-image` (diffusers has no
InstructPix2Pix PAG pipeline).

`TStableDiffusionPipeline.PerturbedGuidance` (a `TNNetPerturbedGuidance`, the
settings class of the Qwen-Image `--pag-scale`; `PerturbedScale`,
`AdaptiveScale`, `SetPerturbedLayers`) is the API. `SDUNetSelfAttentionNames`
lists the diffusers names in index order and `SDUNetPAGLayerIndices` turns
patterns into the indices `SetPerturbedLayers` takes (empty: `mid`). The
perturbed pass sets `TNNetScaledDotProductAttention.SkipAttentionScores` on
the attention heads of those self-attentions; it allocates nothing and does
not rebuild the UNet. Tests on the pico folder: `--pag-scale 0` bit-identical
to no PAG (`TestStableDiffusionPAGScaleZero`); the perturbed UNet
bit-identical to a forward that writes each head's V rows by hand
(`TestStableDiffusionPAGIdentityReference`); diffusers float64
`StableDiffusionPAGPipeline` with DDIM, with CFG on `mid`, without CFG on two
patterns, and with an adaptive scale on every self-attention, step latents
within 2.2e-5 and images within 1.6e-6 (`TestStableDiffusionPAGParity`);
DeepCache (`TestStableDiffusionPAGDeepCache`); OpenCL against the CPU < 1e-4
(`TestStableDiffusionPAGOpenCL`). A real checkpoint has not been run with PAG
yet.

## Self-Attention Guidance (`--sag-scale`)

Self-Attention Guidance (SAG; Hong et al. 2023, arXiv:2210.00939) blurs the
regions the UNet attends to and steers each step away from what the UNet
predicts for the blurred latents. Per step, after the CFG passes:

1. The mask comes from the self-attention (`attn1`) of the mid block in the
   unconditional pass (the conditional pass without CFG). The attention each
   key receives, averaged over the heads and summed over the queries, is
   compared with 1; the keys above 1 form the mask on the mid-block grid. The
   mask is nearest-upsampled to the latent size.
2. x0 and eps are predicted from that pass's noise (epsilon or
   `v_prediction`, as the scheduler config says) at the step's
   `alphas_cumprod`. x0 is Gaussian-blurred (kernel 9, sigma 1, reflect
   padding) inside the mask and re-noised to the step's timestep with the
   same eps.
3. One more UNet pass runs on the degraded latents, with the negative prompt
   (the prompt without CFG). The step's noise gets
   `sag * (source - degraded)`, where source is the unconditional
   prediction (the conditional one without CFG).

This is diffusers' `StableDiffusionSAGPipeline`; its default `sag_scale` is
0.75.

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 --steps 25 \
  --sag-scale 0.75 --prompt "a watercolor painting of a lighthouse" --gpu
```

diffusers indexes `alphas_cumprod` with integer timesteps only. Here the
fractional timesteps of the sigma schedules (Euler / Euler a with linspace
spacing, Karras sigmas) read `alpha_bar = 1 / (1 + sigma^2)` of the
interpolated sigma. The pipeline keeps the latents in the model-input scale,
so SAG's x0 and re-noise formulas hold for every sampler. SAG combines with
PAG (the SAG term is added after the PAG mix), img2img, inpainting,
depth2img, ControlNet, T2I-Adapter, IP-Adapter, LoRA, FreeU and DeepCache.
Under DeepCache the degraded pass keeps its own deep features, and the steps
that skip the mid block reuse the last mask. SAG does not combine with
`--edit-image`.

`TStableDiffusionPipeline.SAGScale` (0 = off) is the API;
`SelfAttentionMask` holds the last mask (mid-block grid, 0/1). The pieces are
reusable: `SDSelfAttentionGuidanceMask`, `SDSelfAttentionDegrade`,
`TNNetDiffusionScheduler.AlphaBarRootsAt` / `SplitPrediction`, and the
torchvision-style `GaussianBlurImage(Source, Dest, Sigma, KernelSize)` in
`neuralimageresize.pas`. During the denoise loop the mid `attn1` heads set
`KeepAttentionWeights`, so on OpenCL those heads skip the fused flash kernel.
Tests on the pico folder: `--sag-scale 0` (and < 0) bit-identical to no SAG
(`TestStableDiffusionSAGScaleZero`); DeepCache (`TestStableDiffusionSAGDeepCache`);
diffusers float64 `StableDiffusionSAGPipeline` with DDIM, with and without
CFG, the last mask bit for bit and sampled final latents within 5e-5 (about
2e-6 measured; `TestStableDiffusionSAGParity`); a 32x16 image, whose mask is
the 8x4 mid-block grid (`TestStableDiffusionSAGNonSquareMask`); the blur taps
against torchvision's kernel (`TestGaussianBlurImageTorchvisionKernel`). The
reference numbers come from an ad hoc diffusers run and are hardcoded in the
tests, because the committed fixture generator has no SAG mode. A real
checkpoint has not been run with SAG yet.

## DDIM inversion (`--invert-image`)

DDIM inversion (Song et al. 2020, eta 0; diffusers `DDIMInverseScheduler`)
runs the deterministic DDIM update backwards: the image's VAE latents (the
latent mean, encoded as img2img does) walk from x0 up to x_T with the prompt.
Sampling from that x_T with plain DDIM and the same prompt runs the walk back
and returns close to the image. This is the starting point of
Prompt-to-Prompt and null-text inversion edits.

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 --steps 50 \
  --invert-image photo.png --prompt "a photo of a cat on a sofa" --gpu
```

`--invert-steps N` sets the inversion steps (default `--steps`) and
`--invert-guidance G` its CFG weight (default 1.0). Both directions default to
guidance 1: with CFG the walk drifts and the round trip no longer returns the
image, which is what null-text inversion corrects. The sampler is always
DDIM; `--invert-image` does not combine with `--init-image`, `--edit-image`,
`--upscale-image`, `--gligen-inpaint-image` or `--repeat`.

The timesteps follow diffusers `DDIMInverseScheduler`: ascending, `leading`
spacing `k * (T div N) + steps_offset` (SD 1.5: 1, 21, 41, ... for 50 steps)
or `trailing`. Each step moves from `t - T div N` to `t` with the UNet
evaluated at `t`; the first step starts from `alphas_cumprod[0]`, or from 1
when the scheduler config sets `set_alpha_to_one`.

`TStableDiffusionPipeline.InvertImage` (image to inverted latents) and
`InvertLatents` (latents in place) are the API, on top of
`TNNetDiffusionScheduler.BuildInversionSchedule` and `InverseDDIMStep`. Tests:
the scheduler against diffusers `DDIMInverseScheduler` (timesteps, two steps
with epsilon and `v_prediction`, both `set_alpha_to_one`;
`TestInverseDDIMVsDiffusers`), and on the pico folder the inverted latents of a
16x12 image at guidance 1 and 3 against diffusers float64, within 5e-5 (mean
absolute value about 1e-7 off), plus DDIM sampling back from them
(`TestStableDiffusionDDIMInversionParity`). The reference numbers come from an
ad hoc diffusers run and are hardcoded in the tests. The pico folder has
random weights, so its round trip does not reconstruct the image; a real
checkpoint has not been run with inversion yet.

### Null-text inversion (`--null-text`)

Null-text inversion (Mokady et al. 2022, arXiv:2211.09794) makes the round trip
work under CFG. The image is DDIM-inverted at guidance 1 as above; then, for
each sampling step from x_T, Adam fits the unconditional embeds (starting from
the negative prompt's, `""` by default) so that the guided DDIM step lands on
the inverted latent of the next timestep. Each step keeps its own embeds, and
sampling back with them at `--guidance` (default 7.5 in this mode) retraces
the inversion. This follows `null_optimization` of google/prompt-to-prompt
`null_text_w_ptp.ipynb`: MSE loss, a fresh Adam per step at learning rate
`1e-2 * (1 - i / 100)`, at most `--null-text-inner N` steps (default 10),
stopping early when the loss is below `1e-5 + i * 2e-5`.

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 --steps 50 \
  --invert-image photo.png --prompt "a photo of a cat on a sofa" --null-text
```

With `--edit-prompt` both prompts sample with the per-step embeds, which is
the reference's real-image Prompt-to-Prompt edit. `--null-text` inverts over
`--steps`, so it does not combine with `--invert-steps` or
`--invert-guidance`.

The optimization backpropagates through the UNet to its text input. It runs on
the sampling UNet (int8 with `--int8`) in error-only backprop
(`TNNet.SetErrorOnlyBackprop`): the input errors flow through every layer and
no weight gradient, delta or inertia buffer is made. The UNet then holds its
error buffers and backward caches on top of the weights; the saving against
the trainable FP32 UNet used before (about three times its FP32 weight bytes,
roughly 10 GB estimated for SD 1.5) has not been measured on a real
checkpoint. `--null-text` keeps the text encoder, UNet and VAE decoder loaded,
so the inversion and the sampling back share one UNet and read its weights
once. With `--gpu` the inversion still builds a trainable FP32 UNet on the
CPU. Each inner step is one forward and one backward pass: with 50 steps and
10 inner steps that is up to 500 backward passes.

`TStableDiffusionPipeline.NullTextInversion` returns the inverted latents and
one embeds volume per step; `Denoise`, `DenoiseEdit`, `GenerateFromEmbeds` and
`GenerateEditFromEmbeds` take that list (DDIM only). The gradient reaches the
text input through `TNNet.EnableInputGradient(InputLayer)`
(`TestSDUNetTextStatesGradient` checks it against central differences on the
pico UNet). `TestStableDiffusionNullTextInversionParity` runs 4 steps, 3 inner
steps, guidance 7.5 on the pico folder against an ad hoc float64 torch run of
the reference loop (numbers hardcoded): the per-step embeds within 1e-4, the
early stop, and the latents sampled back with them within 1e-4. A real
checkpoint has not been run with null-text inversion yet.

## Prompt-to-Prompt (`--edit-prompt`)

Prompt-to-Prompt (Hertz et al. 2022, arXiv:2208.01626) edits an image by
editing its prompt while the layout stays: `--prompt` and `--edit-prompt`
sample together from the same initial latent with DDIM, and during the first
steps the edit's UNet pass takes the cross-attention maps (attn2, which text
token each pixel reads) and the self-attention maps (attn1, the layout) of the
prompt's pass. This port follows the google/prompt-to-prompt controllers
(`AttentionReplace`, `AttentionRefine`, `AttentionReweight`; `LocalBlend` is not
ported). As there, only the guided (text) pass of each step is edited; the
unconditional pass of CFG runs as usual.

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 --steps 50 --seed 7 \
  --prompt "a photo of a cat riding a bicycle" \
  --edit-prompt "a photo of a dog riding a bicycle" --edit-mode swap --gpu
```

writes `stable_diffusion.png` (the prompt) and `stable_diffusion_edit.png`
(the edit). The modes:

* `swap`: word swap. Both prompts must have the same number of words (split
  at spaces); the changed words' maps move through a token mapper
  (`seq_aligner.get_replacement_mapper`), spread evenly when the new word has
  more or fewer tokens.
* `refine` (the default): a global alignment of the two token sequences
  (`seq_aligner.get_mapper`, gap 0); tokens the edit adds keep their own maps,
  the others take the prompt's. Use it to add or change words.
* `reweight`: `refine` plus `--reweight WORD=SCALE[,WORD=SCALE]`, which scales
  the edit's cross-attention to those words of `--edit-prompt` (the
  reference's `get_equalizer` with `AttentionRefine` as `prev_controller`).
  With the same text in both prompts it only reweights. `--reweight` also
  works on top of `swap` or `refine`.

`--cross-replace F` (default 0.8): the cross-attention maps are replaced while
the step index is below `int(F * (steps + 1))`, as the reference's
`cross_replace_steps`. `--self-replace F` (default 0.4): the self-attention
maps are replaced while the step index is below `int(F * steps)`, only in the
attentions of at most 256 query tokens (the reference's `16 ** 2`: the 16x16
and 8x8 latent levels of a 512x512 SD 1.x image; every level of the 16x16
pico folder). Lower values let the edit move further from the prompt's
layout.

With `--invert-image PNG` both prompts start from the image's DDIM-inverted
latents (inverted with `--prompt`), which edits a real image. Plain DDIM
inversion only returns close to the image at guidance 1, so that mode defaults
to guidance 1; at higher guidance the edit drifts, which `--null-text`
corrects (see [Null-text inversion](#null-text-inversion---null-text)).

The sampler is always DDIM. `--edit-prompt` does not combine with
`--init-image`, `--edit-image`, `--upscale-image`, `--gligen`,
`--ip-adapter`, `--deepcache`, `--pag-scale`, `--sag-scale` or `--repeat`, and
each prompt must fit one chunk of 75 tokens.

`TStableDiffusionPipeline.CreatePromptToPromptEdit` builds a
`TSDPromptToPromptEdit` from the two prompts, and `DenoiseEdit` /
`GenerateEditFromEmbeds` run it. The edit reads the maps through
`KeepAttentionWeights` and writes them through the
`OnAttentionProbabilities` hook of `TNNetScaledDotProductAttention` and
`TNNetCrossAttention` (the hooked heads run off the fused flash OpenCL
kernel). Tests: the mappers against the reference algorithm on hand-made
token lists (`TestSDPromptWordTokenPositions`, `TestSDPromptWordSwapMapper`,
`TestSDPromptRefinementMapper`); swap, refine and reweight on the pico folder
(4 DDIM steps, guidance 7.5) against a diffusers float64 run with an attention
processor implementing the controller, within 2e-5 on latents of magnitude
about 7 (`TestStableDiffusionPromptToPromptParity`; the numbers come from an
ad hoc run and are hardcoded); with both replace fractions 0 each image equals
a plain generation of its prompt bit for bit
(`TestStableDiffusionPromptToPromptNoReplace`). A real checkpoint has not been
run with Prompt-to-Prompt yet.

## IC-Light relighting (`--relight`)

`--relight PNG --iclight FILE` relights a cut-out subject with IC-Light
(Zhang et al., ICLR 2025, `lllyasviel/IC-Light`), as its `gradio_demo.py`
does (`TStableDiffusionICLight.Relight`). The prompt describes the light
("sunset over the sea, warm rim light"). `--model` is any SD 1.5 folder; the
reference uses `stablediffusionapi/realistic-vision-v51`.

* `--iclight` is `iclight_sd15_fc.safetensors` (or `iclight_sd15_fbc` with
  `--relight-background`). `TStableDiffusionPipeline.UNetOffsetFile` adds it to
  the UNet weights as they load: `conv_in` grows from 4 to 8 (fc) or 12 (fbc)
  input channels with zero weights for the new ones, then every tensor reads
  as base + offset, as `gradio_demo.py` merges `sd_origin[k] + sd_offset[k]`.
  `--int8` and `--lora` apply to the merged weights.
* The subject is matted on gray 127 (the reference's `run_rmbg` composite).
  The reference mattes with `briaai/RMBG-1.4` (IS-Net), which is not ported.
  This port takes the alpha of an RGBA `--relight` file, or runs BiRefNet /
  RMBG-2.0 with `--birefnet model.safetensors` (its `config.json` beside it,
  or `--birefnet-config FILE` when the config is elsewhere; see
  `examples/BackgroundRemoval`). An RGB file without `--birefnet` is used as
  it is, so it should already be on gray.
* The subject is resized to cover the output size and centre-cropped, then its
  VAE latent mode (times `scaling_factor`) joins the latents on every UNet
  pass, the unconditional pass included, as the reference's UNet hook does.
  With `--relight-background PNG` the background's latents follow it (fbc).
* `--light left|right|top|bottom` starts from a 255 -> 0 gradient lit from
  that side, at `--strength` (default 0.9) over `round(steps / strength)`
  scheduled steps, as the reference; without `--light` the steps start from
  noise.
* The highres pass decodes, resizes by `--highres-scale` (default 1.5) to
  sides rounded to multiples of 64, re-encodes, and runs image-to-image at
  `--highres-strength` (default 0.5) with the subject re-encoded at the new
  size. `--highres-scale 0` skips it. The output has the highres size.
* Defaults follow `gradio_demo.py`: 25 steps, guidance 2.0, DPM++ 2M SDE with
  Karras sigmas (`--sampler` overrides it), ", best quality" appended to the
  prompt (`--relight-added-prompt`) and the negative prompt "lowres, bad
  anatomy, bad hands, cropped, worst quality" unless `--negative` is given.
  The reference's default size is 512x640 (`--width 512 --height 640`).
* A prompt longer than 75 tokens (or split by `BREAK`) takes several chunks.
  As in the reference's `encode_prompt_pair`, the prompt with fewer chunks
  repeats its own chunks up to the other's count instead of being padded with
  empty chunks (the plain text-to-image path pads, as A1111 does).
* The light start and the highres pass are image-to-image runs on the
  truncated Karras schedule, as diffusers' img2img cuts it.

```
StableDiffusion --model ~/models/realistic-vision-v51 \
  --relight subject_rgba.png --iclight iclight_sd15_fc.safetensors \
  --prompt "sunset over the sea, warm rim light" --light left \
  --width 512 --height 640 --gpu
StableDiffusion --model ~/models/realistic-vision-v51 \
  --relight subject.png --birefnet ~/models/RMBG-2.0/model.safetensors \
  --iclight iclight_sd15_fbc.safetensors --relight-background beach.png \
  --prompt "beach, golden hour"
```

Tested against diffusers float64 with the reference merge and UNet hook on the
pico folder `tests/fixtures/tiny_sd15` and formula offsets (numbers hardcoded,
`< 1e-4`): the merged 8-channel UNet (`TestICLightOffsetMerge`), the subject
latents from a 20x14 RGBA-matted image, the left-light start latents and the
first DDIM step at strength 0.9, the first text-to-image step
(`TestStableDiffusionICLightParity`), the fbc background latents and first
step (`TestStableDiffusionICLightBackgroundParity`), and the highres re-encode
(`TestStableDiffusionICLightHighRes`). No real IC-Light checkpoint has been
run yet.

## Panoramas (`--panorama`)

`--panorama WxH` runs MultiDiffusion (Bar-Tal et al. 2023), as diffusers
`StableDiffusionPanoramaPipeline`: the latents of a WxH canvas are denoised by
the UNet in overlapping windows of `--width` x `--height` pixels (default the
checkpoint's size, 512x512 on SD 1.5), so the attention cost stays that of
one window and every region of the canvas is drawn at the size the UNet was
trained on. Each step runs every window's UNet passes with its own
classifier-free guidance (and PAG / SAG passes when set); each latent cell
takes the mean prediction of the windows over it; then the sampler steps the
whole canvas once.

* `--panorama-stride N` is the window step in pixels (default 64, diffusers'
  8 latent cells). A 2048x512 canvas on SD 1.5 has 25 windows of 512x512, so
  a step costs 25 times a 512x512 step; a larger stride (e.g. 256) trades
  seam smoothness for speed.
* `--panorama-wrap` wraps the windows past the right edge to the left edge
  (diffusers `circular_padding`), for 360-degree panoramas whose two ends
  meet.
* `--vae-tile N` decodes the canvas in overlapping N x N tiles (diffusers
  `enable_vae_tiling`, overlap 0.25, `TiledVaeDecode`), and the image-to-image
  `--init-image` is encoded the same way (`TiledVaeEncode`, the encoder built
  at the tile size, the tiles blended in latent space), so the VAE memory is
  that of one tile; without it the canvas is decoded and encoded at once.
  Only an image wider or taller than N is tiled. As in diffusers, the
  encoder's moments (mean and log-variance) are blended and the latent is
  sampled once from the blended result; unlike diffusers, the last tile of a
  row or column is moved back inside the image rather than encoded smaller,
  and the seam ramp is (i + 1) / (overlap + 1) rather than i / overlap. A
  tiled pass is an approximation of the whole-image pass (each tile has its
  own GroupNorm statistics and mid-block attention).
* `--init-image` runs image-to-image over the windows (the image is resized to
  the canvas). `--ip-adapter`, `--pag-scale`, `--sag-scale`, `--freeu`,
  `--lora` and every sampler combine with it. `--edit-prompt`,
  `--invert-image`, `--gligen`, `--deepcache`, `--upscale-image` and
  `--relight` are refused.

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 \
  --prompt "a photo of the dolomites" --panorama 2048x512 --gpu
StableDiffusion --model ~/models/stable-diffusion-v1-5 \
  --prompt "a city street at night, 360 view" --panorama 2048x512 \
  --panorama-stride 128 --panorama-wrap --vae-tile 512 --gpu
```

The windows are planned by `TMultiDiffusionWindows` (neuraldiffusion.pas),
the same planner and averaging as examples/QwenImage `--panorama`. Where it
differs from diffusers:

* diffusers places `(side - window) // stride + 1` windows per axis and leaves
  the cells past the last one uncovered (their latents become zero) when the
  stride does not divide `side - window`; here the last window is moved back
  to end at the edge, so every cell is covered. With the default stride and
  sides that are multiples of 64 the windows are the same.
* diffusers steps the scheduler once per window (keeping each window's
  scheduler state) and averages the stepped latents; here the predictions are
  averaged and the sampler steps once. DDIM, PNDM, Euler and DPM-Solver++ 2M
  steps are linear in the prediction and its history, so both give the same
  latents.
  Euler a, DPM-Solver++ 2M SDE and LCM add their step noise once to the whole
  canvas; diffusers draws it per window, which averages several independent
  draws in the overlaps.

Tested on the pico folder: a canvas of one window is bit for bit the plain
run under DDIM with guidance, Euler a, DeepCache, ControlNet, T2I-Adapter and
img2img (`TestStableDiffusionPanoramaOneWindowParity`); on a 24x16 canvas of
two 16x16 windows one guided DDIM step equals each window run alone where one
window covers a cell and their mean where both do
(`TestStableDiffusionPanoramaTwoWindows`, which also runs circular windows
and Euler a and checks the refusals). No diffusers panorama oracle and no
real checkpoint run yet.

## Tile upscaling (`--tile-upscale`)

`--tile-upscale N --init-image PNG` makes an N times larger image with an
ordinary SD 1.x / 2.x folder, the MultiDiffusion + ControlNet Tile upscaling
recipe (as in A1111's Tiled Diffusion extension):

1. the image is resized to N times its size with PIL bicubic
   (`ResizeImagePIL`, sides rounded down to the VAE factor);
2. image-to-image runs on it at a low `--strength` (default 0.35: the last
   35% of the steps) over MultiDiffusion windows of `--width` x `--height`
   (default the checkpoint's size) every half window (`--panorama-stride`
   overrides it; diffusers' panorama default of 64 pixels would make 625
   windows of 512x512 on a 2048x2048 canvas), so the UNet repaints the detail
   at the size it was trained on and the windows agree on the seams;
3. the upscaled image is encoded with `TiledVaeEncode` and the result
   decoded with `TiledVaeDecode`, both in window-size tiles (`--vae-tile`
   overrides it), so neither VAE pass bounds the canvas size.

`--controlnet DIR` with a tile ControlNet such as
`lllyasviel/control_v11f1e_sd15_tile` (a normal diffusers ControlNet folder,
`TStableDiffusionControlNet`) takes the upscaled image itself as its hint:
each window's passes see that window's crop of it, which keeps the repainted
detail on the image's content, so `--strength` can go higher before the
picture changes. `--controlnet-scale` sets its conditioning
scale. The prompt describes the image; a generic one ("best quality, highly
detailed") also works.

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 \
  --init-image photo_512.png --tile-upscale 2 \
  --controlnet ~/models/control_v11f1e_sd15_tile --strength 0.5 \
  --prompt "a photo of a harbour at sunset, highly detailed" --gpu
```

`--controlnet DIR --control-image PNG` also adds a ControlNet (canny, depth,
pose, ...) to the other runs, panoramas included: the hint is resized to the
output size and each window sees its crop.

Tested on the pico folder (`TestStableDiffusionPanoramaHintCrop`): on a 24x16
canvas of two 16x16 windows, one guided DDIM step with a ControlNet, then
with a T2I-Adapter, equals each window run alone with its crop of the hint as
the hint (the mean where the windows overlap), and img2img with a ControlNet
whose hint is the image runs over the windows. No real checkpoint run yet.
The upscaled image is encoded in tiles too (`TiledVaeEncode`, at
`--vae-tile`, by default the window size), so the encoder does not bound
the canvas size.

## Highres fix (`--highres-scale`)

`--highres-scale S [--highres-strength D]` makes a text-to-image picture
larger than the size the checkpoint was trained on without the repeated
subjects a direct large run gives (A1111's "Hires. fix"):

1. the picture is made at `--width` x `--height` (for SD 1.5 at most 512);
2. it is decoded to bytes, enlarged S times with PIL Lanczos rounded to
   bytes (sides rounded to the VAE factor, 8; the same enlargement as the
   IC-Light highres pass) and encoded again (the VAE latent mean) before the
   larger UNet is built;
3. image-to-image refines it at the larger size with the same prompt,
   negative prompt, guidance and sampler: the last `int(steps * D)` steps
   (default D 0.5), from noise drawn from seed + 1. The step noise of Euler a,
   DPM++ 2M SDE and LCM goes on from pass 1's random stream.

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 --size 256 \
  --highres-scale 2 --steps 20 --seed 42 --int8 --gpu \
  --prompt "a photo of an astronaut riding a horse on mars"
```

writes a 512x512 picture. In the library it is
`TStableDiffusionPipeline.HighResScale` and `HighResStrength`, read by
`Generate` and `GenerateFromEmbeds`; `GeneratePassIndex`,
`GeneratePassCount`, `GenerateStepCount` and `GenerateStepOffset` tell an
`OnStep` handler which pass runs and the step out of both passes;
`ImageStats` (`--stats`) adds both passes (the VAE encode between them is
in no stage). It runs plain text to image only: a `Conditioner`
(ControlNet, adapters, image inputs) is refused, and so are null-text
inversion and a size whose largest VAE activation would pass the
2147483647 values a volume holds (set `--vae-tile`). `--vae-tile` applies to
every VAE pass; DeepCache, PAG, SAG, FreeU, LoRAs and `--panorama` apply to
both passes. `--tile-upscale` stays the route for an existing picture and
for sizes whose whole-image pass does not fit in memory.

Tested on the pico folder (`TestStableDiffusionHighResFix`,
`TestStableDiffusionHighResFixCancel`). Run once each with Stable Diffusion
1.5 (Colab L4, `--int8 --gpu`, 20 PNDM steps, seed 42, one image, so every
stage reads its weights file): 256 -> 512 in 74.6 s at a peak RSS of
11.84 GB; 512 -> 768 in 126.6 s at 26.81 GB (32.06 GB before the encode
moved ahead of the larger UNet and the encoder shared its outputs); both
gave the asked picture.

## Usage

```
StableDiffusion [--model DIR] [options]
  --model DIR       diffusers StableDiffusionPipeline or StableDiffusionXLPipeline
                    folder (default: the pico fixture)
  --prompt TEXT     prompt (default "a photo of an astronaut riding a horse on mars")
  --negative TEXT   negative prompt (default empty)
                    Both take A1111 weights: (word:1.3), (word) = x1.1, [word] = /1.1,
                    \( \) \[ \] for literal brackets; prompts longer than 75 tokens
                    are encoded in chunks of 75 (lpw_stable_diffusion);
                    a standalone BREAK starts a new chunk (A1111)
  --no-prompt-weighting  read brackets and BREAK in the prompts as plain text
  --max-prompt-chunks N  keep at most N chunks of 75 prompt tokens (default 3;
                    0: no limit); longer prompts are cut with a notice
  --clip-skip N     skip the last N text encoder layers (diffusers clip_skip;
                    A1111 "Clip skip" N+1; default 0)
  --steps N         denoising steps (default 25; 4 with lcm)
  --guidance G      classifier-free guidance scale (default 7.5, 5.0 on SDXL,
                    1.0 with lcm; <= 1 turns it off); an LCM-distilled UNet
                    embeds it (default 8.5)
  --width N         image width (default: the checkpoint's, 512 for SD 1.5,
                    768 for SD 2.1)
  --height N        image height (default: the checkpoint's)
  --size N          sets both --width and --height
  --seed N          noise seed (default 0)
  --original-size WxH  SDXL size conditioning (diffusers original_size; default
                    the image size)
  --target-size WxH SDXL target_size (default the image size)
  --crop TOP,LEFT   SDXL crops_coords_top_left in pixels (default 0,0)
  --negative-original-size WxH, --negative-target-size WxH, --negative-crop TOP,LEFT
                    the same for the negative passes (default: the values above;
                    once one is given, the others default to the image size and 0,0)
  --encode-empty-negative  SDXL: encode an empty --negative as "" instead of zeros
                    (force_zeros_for_empty_prompt false)
  --sampler NAME    auto (default: from the scheduler config), ddim, pndm,
                    euler, euler-a, dpm++2m, dpm++2m-sde (diffusers
                    sde-dpmsolver++) or lcm (Latent Consistency; an
                    LCM-LoRA via --lora or an LCM-distilled UNet, 2-8 steps)
  --karras-sigmas   Karras sigmas for euler, euler-a and dpm++2m* (diffusers
                    use_karras_sigmas); --no-karras-sigmas turns them off
                    (default: the scheduler config's)
  --output PNG      output file (default stable_diffusion.png)
  --repeat N        N images, seeds --seed, --seed+1, ...; the prompt is encoded
                    once. N > 1 keeps the components loaded and numbers the files
                    (stable_diffusion_0001.png, ...; default 1)
  --embedding F[:T] textual inversion embedding (diffusers learned_embeds
                    .safetensors/.bin or A1111 .pt) under token T (default: the
                    file's); use the token in the prompts; repeatable
  --lora FILE[:SCALE] merge a LoRA .safetensors (diffusers/PEFT or kohya/A1111
                    keys; UNet and text encoder) at SCALE (default 1.0);
                    repeatable
  --ip-adapter FILE IP-Adapter ip-adapter_sd15 (.safetensors/.bin) with its
                    image_encoder/ folder beside it; needs --ip-image
  --ip-image PNG    the image prompt of --ip-adapter
  --ip-scale S      IP-Adapter scale (default 1.0; 0 ignores the image)
  --gligen FILE     GLIGEN text-box UNet .safetensors (fuser.* and
                    position_net.*); needs --box
  --box "PHRASE:X0,Y0,X1,Y1" a --gligen phrase and its normalized box (0..1,
                    origin top-left); repeatable, at most 30
  --gligen-beta B   ground the first int(B * steps) steps (default 0.3)
  --gligen-inpaint-image PNG  regenerate only the --box regions of this image
                    (a GLIGEN inpainting folder, 9-channel UNet); the image is
                    center-cropped and resized to the output size
  --init-image PNG  image-to-image from this image; the output takes its size
                    (rounded down to the VAE factor) unless --width/--height
  --strength S      how much of --init-image to repaint, (0, 1] (default 0.8;
                    --relight --light: 0.9);
                    runs the last int(steps * S) steps (lcm: all steps over the
                    first int(50 * S) LCM timesteps)
  --change-map PNG  Differential Diffusion: a gray map of how much to change each
                    pixel of --init-image (white = change most, black = keep;
                    any size), instead of one global strength; --strength (default
                    1) still truncates the schedule
  --invert-change-map  read --change-map as white = keep (the reference's maps)
  --depth-image PNG depth-to-image: the depth map of --init-image (luma,
                    brighter = nearer; any size) for a 5-channel depth UNet
                    folder, e.g. stabilityai/stable-diffusion-2-depth; without
                    it the folder's depth_estimator/ estimates the depth
  --edit-image PNG  InstructPix2Pix: edit this image as the prompt says (needs an
                    8-channel UNet folder, e.g. timbrooks/instruct-pix2pix); the
                    output takes its size (rounded down to the VAE factor)
  --image-guidance S how closely --edit-image is kept (default 1.5; < 1 turns all
                    guidance off)
  --upscale-image PNG x4 upscaler: upscale this image (needs a 7-channel UNet
                    folder, e.g. stabilityai/stable-diffusion-x4-upscaler); the
                    output is VAE factor x its size (sides rounded down to the
                    factor); default 75 steps, guidance 9.0
  --noise-level N   noise added to --upscale-image, 0..max_noise_level (350;
                    default 20); more noise lets the UNet invent more detail
  --relight PNG     IC-Light: relight this subject as the prompt describes; the
                    alpha of an RGBA file (or --birefnet) mattes it on gray
  --iclight FILE    iclight_sd15_fc.safetensors (or _fbc with
                    --relight-background), added to the UNet weights; any
                    SD 1.5 folder as --model
  --light DIR       left, right, top or bottom: start from that light gradient
                    at --strength (default 0.9); none (default) starts from noise
  --relight-background PNG the background of an fbc offset
  --birefnet FILE   BiRefNet / RMBG-2.0 model.safetensors: matte the --relight
                    image with it instead of its alpha
  --birefnet-config FILE the BiRefNet config.json (default: the one beside the
                    --birefnet file, else the BiRefNet defaults)
  --relight-added-prompt TEXT appended to the prompt after ", " (default
                    "best quality"; "" adds nothing)
  --highres-scale S text to image: the highres fix, 1..4 (default 1 = off): the
                    image is made at --width x --height, enlarged S times (PIL
                    Lanczos, sides rounded to the VAE factor) and refined by
                    image-to-image; --relight: its highres pass, sides rounded
                    to multiples of 64 (default 1.5; 0 skips it)
  --highres-strength S the highres strength (default 0.5): text to image runs the
                    last int(steps * S) steps at the larger size
  --invert-image PNG DDIM inversion: walk this image's latents to noise with the
                    prompt, then sample them back with DDIM; the output takes
                    its size (rounded down to the VAE factor); guidance
                    default 1.0
  --invert-steps N  inversion steps (default: --steps)
  --invert-guidance G CFG weight of the inversion (default 1.0)
  --null-text       with --invert-image: null-text inversion, per-step
                    unconditional embeds fitted so DDIM at --guidance (default
                    7.5) retraces the inversion; also for --edit-prompt
  --null-text-inner N Adam steps per sampling step (default 10)
  --edit-prompt TEXT Prompt-to-Prompt: also sample this prompt from the same
                    latent (DDIM), its attention steered by --prompt's; writes
                    --output and its _edit twin; with --invert-image both start
                    from the inverted image
  --edit-mode M     swap (word swap, equal word counts), refine (added or
                    changed words keep their own maps; default) or reweight
                    (refine plus --reweight)
  --cross-replace F the edit takes --prompt's cross-attention for the first
                    int(F * (steps + 1)) steps (default 0.8)
  --self-replace F  ... and its self-attention (maps of <= 16x16 tokens) for
                    the first int(F * steps) steps (default 0.4)
  --reweight W=S[,W=S] scale the edit's cross-attention to the words W of
                    --edit-prompt by S (any mode)
  --freeu S1,S2,B1,B2 FreeU (diffusers enable_freeu): skip scales S1, S2 and
                    backbone scales B1, B2 of the first two up blocks; presets
                    sd15 (0.9,0.2,1.5,1.6), sd21 (0.9,0.2,1.4,1.6) and sdxl
                    (0.6,0.4,1.1,1.2)
  --deepcache N     DeepCache: the whole UNet every N-th step, only its shallow
                    branch in between (default 1 = off; DeepCache's SD example uses 3)
  --deepcache-branch B shallow branch size, 0..layers_per_block: B resnets of
                    down block 0 and B + 1 of the last up block run (default
                    layers_per_block: both blocks whole; 0 is the fastest)
  --pag-scale S     Perturbed-Attention Guidance scale (default 0 = off; diffusers
                    uses 3.0): one more UNet pass per step
  --pag-layers L1,L2 the self-attentions PAG perturbs, diffusers pag_applied_layers
                    patterns (regular expressions over names such as
                    mid_block.attentions.0.transformer_blocks.0.attn1; default mid)
  --pag-adaptive-scale A lowers the PAG scale by A per timestep below 1000
                    (diffusers pag_adaptive_scale, default 0)
  --sag-scale S     Self-Attention Guidance scale (default 0 = off; diffusers
                    uses 0.75): one more UNet pass per step
  --panorama WxH    MultiDiffusion: a WxH canvas (multiples of the VAE factor)
                    denoised in --width x --height windows (default the checkpoint's
                    size), each with its own CFG, averaged where they overlap
  --panorama-stride N window step in pixels, a multiple of the VAE factor no larger
                    than a window side (default 64 = diffusers' 8 latent cells)
  --panorama-wrap   wrap the windows past the right edge to the left edge (360-degree
                    panorama, diffusers circular_padding)
  --vae-tile N      VAE-decode and -encode images larger than N pixels in overlapping
                    N x N tiles (diffusers enable_vae_tiling; default 0 = one pass)
  --tile-upscale N  upscale --init-image N times (PIL bicubic), then image-to-image
                    over --width x --height windows every half window (--panorama-stride)
                    at --strength (default 0.35), VAE-encoded and -decoded in
                    window-size tiles (--vae-tile)
  --controlnet DIR  a diffusers ControlNet folder; under --tile-upscale (e.g.
                    lllyasviel/control_v11f1e_sd15_tile) its hint is the upscaled image,
                    each window seeing its own crop; else give --control-image
  --control-image PNG the --controlnet hint (resized to the output size)
  --controlnet-scale S ControlNet conditioning scale (default 1.0)
  --int8            UNet and text encoder weights in int8 (default FP32)
  --stats           after each image, a stage table (wall ms; with --gpu also
                    the host<->OpenCL MB of each stage; on Linux the peak resident MB)
  --gpu             run the nets on OpenCL (build with -dOpenCL)
  --gpu-platform N  OpenCL platform index (default 0)
  --gpu-device N    OpenCL device index (default 0)
```

Environment: `NEURAL_SHARE_HOST_OUTPUTS=0` turns off `ShareHostOutputs` (the
UNet and VAE decoder layers reuse dead layers' output memory; default on).
`NEURAL_OPENCL_SHARE_OUTPUTS=0` turns off `ShareOpenCLOutputs` (with `--gpu`,
the UNet and VAE layers reuse dead layers' OpenCL output buffers; default on).

```
StableDiffusion --model ~/models/stable-diffusion-v1-5 \
  --prompt "a watercolor painting of a lighthouse at dawn" --gpu
```

With no `--model` the example runs the committed random pico folder
`tests/fixtures/tiny_sd15` (16x16, random weights): it checks wiring and I/O
only.

## Stage table (`--stats`)

After each image, `--stats` prints the wall time of every stage that ran, from
`TStableDiffusionPipeline.ImageStats`. A load row appears only when that net
was built for this image; with `--repeat` the prompt rows appear only for
image 1, which encoded the prompt. The denoise row gives the UNet passes (two
per step with guidance). With `--gpu` the table also gives the host<->OpenCL
megabytes moved in each stage. On Linux the `peak MB` column is the peak
resident memory of the process during the stage, so it includes what earlier
stages still hold (MB: 1024 x 1024 bytes): at each stage start the example
writes `5` to `/proc/self/clear_refs` and at its end reads `VmHWM`; elsewhere
the column is absent. The reset also lowers the maximum resident size that
`/usr/bin/time -v` reports, so measure the whole-run peak with
`/usr/bin/time -v` on a run without `--stats`. Pico folder, `--repeat 2 --stats --steps 2`,
image 2:

```
Stages of image 2 (wall time; peak MB: peak resident memory of the process in the stage):
  Stage                      ms      %  peak MB
  encode prompt               -      -        -  encoded once, before image 1
  denoise                  24.0   80.0       14  4 UNet passes x 6.0 ms
  VAE decode                4.0   13.3       14
  PNG save                  2.0    6.7
  sum of stages            30.0  100.0
```

## Limits

* Stable Diffusion 1.x and 2.x are covered by pico tests only (parity against
  diffusers in `TestStableDiffusionPipelineParity` for DDIM and
  `TestStableDiffusionPipelineSamplers` for PNDM, Euler and DPM-Solver++ 2M,
  `TestStableDiffusion2*` for SD 2.x; Euler a against diffusers with replayed
  noise in `TestNeuralDiffusion`). No real checkpoint has been run yet.
* SDXL runs text-to-image and the options listed in [SDXL](#sdxl); textual
  inversion, Prompt-to-Prompt, null-text inversion, ControlNet, IP-Adapter,
  GLIGEN and IC-Light are refused on it, and so is the SDXL refiner.
* Euler with `linspace` spacing rounds the timesteps to integers; diffusers
  keeps fractional ones when `T - 1` is not a multiple of `steps - 1`.
* Width and height must each be a multiple of the VAE factor (8 for SD 1.5;
  2 for the pico folder). When a latent side is not a multiple of the UNet
  down factor (a 520-pixel side on SD 1.5), `BuildSDUNet` crops each nearest
  2x upsample to the size of its skip, as diffusers does with `upsample_size`.
  Non-square sizes are tested against diffusers at 32x16 on the pico folder
  (`TestStableDiffusionPipelineNonSquare`), odd latent grids at 14x10, a 7x5
  latent grid (`TestStableDiffusionPipelineOddSize`).
* The weights must be F32 `*.safetensors`; the `*.fp16.safetensors` variant
  files are untested.
* The noise (the initial latents, the Euler a and LCM step noise and the
  img2img VAE sample) comes from the Free Pascal RNG, so a seed does not reproduce a diffusers image.
* Long prompts split at every 75th token, as lpw_stable_diffusion does;
  AUTOMATIC1111 also moves a split back to a nearby comma and reads `BREAK`.
  The weighted states are rescaled to the mean of the whole prompt (lpw), not
  of each chunk (A1111). On SD 2.x (pad token `!`) each chunk is
  `<|startoftext|>` ids `<|endoftext|>` then pads, as A1111 and the diffusers
  pipeline lay out one chunk; lpw puts a single `<|endoftext|>` at the end of
  each chunk instead, so its pad rows differ there.
* `--panorama` and `--vae-tile` are pico-tested against the plain pipeline
  only (see the panorama section). On the untrained pico encoder a tiled
  encode is only loosely close to the whole encode (about 0.24 x the largest
  latent away from the seams on a periodic image); on a real checkpoint the
  gap is unmeasured.
* With `--gpu`, a VAE decode or encode during which any OpenCL call fails
  (out of memory or another error) runs again in smaller tiles before the
  error is raised: after one pass the tile is half the longer side, fitted
  to the shorter side; after a tiled pass (`--vae-tile`) it is half the
  tile; down to a chosen floor of `VaeScaleFactor` latent cells (64 pixels
  for SD 1.5). Such a picture is the tiled approximation; `--vae-tile`
  keeps its value.
* Every UNet pass recomputes the cross-attention K/V of the text states,
  which do not change across steps. This costs about 0.4% of a 512x512 SD 1.5
  pass, so the K/V are not cached.

## Build

```
lazbuild StableDiffusion.lpi
```
