# CLIPSegPrompt: text-prompted zero-shot segmentation

The demo for `BuildCLIPSegFromSafeTensors` (`neural/neuralpretrained.pas`), a
**free-text prompt → dense single-channel mask** importer. CLIPSeg (Lüddecke &
Ecker 2022, *Image Segmentation Using Text and Image Prompts*,
[arXiv:2112.10003](https://arxiv.org/abs/2112.10003); `CIDAS/clipseg-rd64-refined`)
runs an image through a **frozen CLIP ViT**, taps a few intermediate encoder
layers (`config.extract_layers`), **FiLM-modulates** them with the CLIP **text**
embedding of an arbitrary prompt, refines through a small post-norm transformer
decoder and upsamples (one or two ConvTranspose2d) to an `H×W` logit map: the mask
for "whatever the prompt names", with **no fixed label set**.

Heavy reuse: the frozen CLIP vision and text towers are the same pre-LN CLIP
encoder blocks as `BuildClipFromSafeTensors`; the new code is only the
FiLM-conditioned decoder (`TNNetFiLM` + a post-norm CLIP-style block + a
DepthToSpace transposed-conv upsample).

## Build / run

```
cd examples/CLIPSegPrompt
lazbuild CLIPSegPrompt.lpi --build-mode=Release
B=../../bin/x86_64-linux/bin/CLIPSegPrompt
( ulimit -v 3145728; $B model_folder ../../docs/park.jpg "trees" park )  # real checkpoint
$B                                                                       # wiring check
```

## Segment a picture

`model_folder` holds the files of `CIDAS/clipseg-rd64-refined`:
`model.safetensors`, `config.json`, `vocab.json`, `merges.txt` and
`preprocessor_config.json`. The words are English, at most 77 tokens. The last
argument is the prefix of the output files:

- `park_mask.png`: the probability per pixel (0..255), at the size of the picture;
- `park_overlay.png`: the picture with the mask in red.

The checkpoint's `config.json` says 224x224, but its preprocessor asks for
352x352, so the example passes `pImageSize` and the importer resizes the position
table. The logits match transformers within 1e-4. One run takes about 1.5 GB of
memory and, on one CPU core, about 11 seconds.

What to expect: large regions and clear single objects come out well with soft
edges. Good thresholds are 0.3 to 0.5. Small objects need a crop around them.
Words for something absent usually stay below 0.01, but can select a similar
object: "a red car" selects a child in a red top when the crop shows one.

## Wiring check

Without words the program runs a deterministic synthetic image and hand-typed
token ids through the random pico fixture (`tests/fixtures/tiny_clipseg.*`) or
through the checkpoint file given as the first argument. It writes
`clipseg_image.ppm` and `clipseg_mask.ppm` (logit > 0) and prints an ASCII preview.
