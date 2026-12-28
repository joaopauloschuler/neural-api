# LaMaInpaint: big-lama large-mask inpainting

Removes the masked part of a photo in one forward pass. There is no prompt and no
denoising loop. The generator is big-lama (Suvorov et al. 2021,
[*Resolution-robust Large Mask Inpainting with Fourier Convolutions*](https://arxiv.org/abs/2109.07161)),
imported by `BuildLaMa` / `BuildLaMaFromSafeTensors` in `neural/neuralpretrained.pas`.

**Status: runs the real checkpoint** at up to 240x240 within 3 GB of address
space; 512x512 needs a machine with more memory. `TestLaMaParity` checks the importer
to < 1e-4 against a PyTorch re-implementation of the generator on a pico
random-weight checkpoint with big-lama's key names
(`tests/fixtures/tiny_lama.safetensors`).

## Getting the checkpoint

Download `big-lama.safetensors` (about 0.5 GB of F32 weights, 124M parameters
in the generator) from the Hugging Face repository
[anyisalin/big-lama](https://huggingface.co/anyisalin/big-lama). The importer
reads the `generator.model.*` tensors. It ignores the `val_evaluator.*` /
`test_evaluator.*` tensors and `num_batches_tracked`.

## Usage

```
cd examples/LaMaInpaint
lazbuild -B LaMaInpaint.lpi
../../bin/x86_64-linux/bin/LaMaInpaint --model big-lama.safetensors \
  --image photo.png --mask mask.png --out result.png
```

- `--image`: any format `LoadImageFromFileIntoVolume` reads (PNG, JPEG, BMP, ...).
- `--mask`: same size as the image. Like lama's `predict.py`, any non-zero pixel
  is a hole, so draw the region to remove in white on a black background.
- `--out`: written as PNG.

The program follows lama's prediction pipeline:
1. It scales the image to [0, 1].
2. It pads the image and the mask on the bottom and right edges by symmetric
   mirroring (`numpy.pad(mode='symmetric')`) to a multiple of 8.
3. It feeds `image*(1-mask) | mask` (4 channels) to the generator.
4. It composites `mask*prediction + (1-mask)*image`, crops the padding away and
   saves the result.

## Outpainting

`--outpaint L,T,R,B` replaces `--mask` and extends the image beyond its borders
by L, T, R and B pixels on the left, top, right and bottom:

```
../../bin/x86_64-linux/bin/LaMaInpaint --model big-lama.safetensors \
  --image photo.png --outpaint 0,0,128,0 --out wider.png
```

`BuildOutpaintCanvas` (`neural/neuralimageresize.pas`) places the image on the
larger canvas and fills the new border by repeating the edge pixels. Its mask
covers that border plus `--outpaint-overlap N` pixels (default 8) into the image
on each extended side, so the generator also redraws the seam. The composite
then keeps every other original pixel exactly. LaMa fits small extensions
(aspect-ratio fixes); for large ones use `examples/QwenImage --outpaint`.
`TestLaMaOutpaintKeepsOriginal` runs it on the pico checkpoint.

`BuildLaMa` builds the net for one fixed input size. The program builds it for
the padded image size, so each run builds a new net.

## Memory

Measured with `big-lama.safetensors` on 4 CPU cores, with
`ulimit -v 3145728; ulimit -s 1024` and `MALLOC_ARENA_MAX=1`:

| Input | Peak memory | Forward pass |
| --- | --- | --- |
| 192x192 | 1953 MB | 5 s |
| 224x224 | 2566 MB | 6-8 s |
| 232x232 | 2731 MB | 7-8 s |
| 240x240 | 2907 MB | 8 s |
| 248x248, 256x256 | over the 3 GB cap | - |

The weights take about 0.5 GB. Most of the rest is the im2col column matrix
that every convolution keeps after the forward pass; it grows with the pixel
count. At 512x512 the column matrices alone are estimated at 7.2 GB: 3.3 GB for
the 7x7 output conv, 3.4 GB for the 3x3 convs of the 36 FFC units and 0.5 GB for
the input and downsampling convs. An inference-only net
(`pTrainable = false`) lets layer outputs share memory
(`ShareHostOutputsByLiveness`), so only the last layer's `Output` is valid
after `Compute`.

## Notes

- CPU only. The 3x3 and 1x1 convolutions have OpenCL paths, but the
  `TNNetRealFFT2D` / `TNNetInverseRealFFT2D` pair runs on the host, and this
  example does not enable OpenCL.
- Smoke run without the real checkpoint: pass the pico fixture with
  `--model ../../tests/fixtures/tiny_lama.safetensors`. Its weights are random,
  so the filled region is noise. The run still exercises the full pipeline.
  Images smaller than 16x16 are padded up to 16x16.
