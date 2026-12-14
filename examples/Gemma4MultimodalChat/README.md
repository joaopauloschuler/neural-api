# Gemma 4 / MedGemma 2 — image + audio question answering

Ask **Gemma 4** (`google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`) or
**MedGemma 2** (`google/medgemma-2-E4B-it`) about an image and/or a sound
clip, in pure Pascal:

```
image  -> Gemma4PreprocessImage (PIL bicubic, aspect-preserving, 16x16 patches)
       -> TGemma4VisionTower    (ViT, 2-D RoPE, 3x3 pooling, embed_vision)
audio  -> Gemma4AudioLogMel     (128-bin log-mel, 10 ms hop)
       -> TGemma4AudioTower     (conv subsampling + Conformer, embed_audio)
soft tokens -> written over the <|image|> / <|audio|> placeholders
       -> int8 Gemma 4 text decoder, streamed (KV cache), greedy answer
```

All of it lives in `neural/neuralgemma4mm.pas` (towers, preprocessing,
injection) on top of the text importer `BuildGemma4FromSafeTensorsEx`
(`neural/neuralpretrained.pas`).

## Running

```
# pico smoke test on the committed random fixture (ids are noise):
Gemma4MultimodalChat

# real checkpoint (model.safetensors + config.json + tokenizer.json):
Gemma4MultimodalChat D:\models\medgemma-2-E4B-it --image xray.png \
  --audio note.wav "Describe the image, then transcribe the audio."
```

Options: `--max-soft 70|140|280|560|1120` (image soft-token budget, default
the config's `vision_soft_tokens_per_image`: 1120 for MedGemma 2 E4B, 280 when
the config omits it), `--max-new N` (default 128), `--prefill-window N`
(default 16, the same default as ChatTerminal and ChatServer:
`csDefaultPrefillWindow` in `neural/neuraldecode.pas`; 0 = one token at a
time, else at least 2), `--prefill-tail-window T` (width of the tail twin:
0 = auto, which is 16 when the window is above 16 and none otherwise, the
chat engine's rule `DefaultPrefillTailWindow`; 1 = none; else from 2 to below
the window), `--fp32` (float32 decoder weights instead of int8). Images: any format FPImage reads; audio:
16-bit PCM WAV, any rate (resampled to 16 kHz mono), 129 samples to 30 s.
Either may be left out.

The prompt is prefilled in windows of `--prefill-window` tokens through a
twin of the decoder that shares its weights (built with `pWeightOwner`, so it
costs activations only), what is left in windows of `--prefill-tail-window`
tokens through a second twin (none at the default window 16), and the last
token through the SeqLen-1 decode
session, which then generates (`Gemma4StreamPrefill`; the KV cache moves
between them by snapshot). A twin is built only when the ids before the last
one fill at least one of its windows. A smaller `--max-soft` (280 is usually
enough for a photo) still shortens the prefill several times over.

Measured on Linux on a Ryzen AI MAX+ 395 (16 threads, MedGemma 2 E4B int8,
greedy answers token for token identical to the one-token-at-a-time prefill)
when the example's default was window 64 and every window above 8 came with
a width-8 tail twin; `--prefill-window N --prefill-tail-window 8` builds the
same pair today. The default window 16 has not been timed on this model.

| prefill of a 1161-token image prompt | time | peak RSS |
|---|---|---|
| one token at a time, serial layer loop | ~250 s | 9.4 GB |
| one token at a time, parallel scheduler | 159 s | 9.4 GB |
| `--prefill-window 32`, width-8 tail twin | 44 s | 10.8 GB |
| `--prefill-window 64`, width-8 tail twin | 33 s | 11.6 GB |
| `--prefill-window 128`, width-8 tail twin | 26 s | 13.4 GB |
| `--prefill-window 256`, width-8 tail twin | 26 s | 16.9 GB |

A 1537-token image + audio prompt prefills in 44 s at window 64 with the
width-8 tail twin, and 200 tokens then decode in 28 s.

## Verification

* Pico fixture (`tools/gemma4_mm_tiny_fixture.py`, HF `transformers` in
  float64, finite clipping bounds so every clamp binds):
  `TestGemma4MultimodalPreprocess` (pixel values exact, log-mel and masks for
  both padding sides), `TestGemma4MultimodalLogitParity` (vision tokens,
  audio tokens, logits < 1e-4) and `TestGemma4MultimodalStreamed` (the same
  logits token by token through `TNNetStreamingDecoder`).
* Real MedGemma 2 E4B (`google/medgemma-2-E4B-it`, against HF
  `transformers` with the towers in float32): a 3840x2400 photo at
  `--max-soft 280` (2457 patches, 273 soft tokens) and a 6.8 s speech clip
  (678 mel frames, 170 soft tokens). Pixel values are exact, patch
  positions 2457/2457, mel mask 678/678; vision soft tokens rel 2e-5, log-mel
  rel 7e-8, audio soft tokens rel 4e-6, all with cosine 1.0000000. Through
  the int8 streaming decoder on the 468-token chat prompt: Pascal's top-1 is
  in HF's top-5 at 31/31 checked positions, and equals HF's top-1 at 27/31.
  The other 4 are near ties (the two candidates within 0.07 probability),
  and the worst KL is 0.07, the same level as the text-only int8 check.
* End to end with this example (int8, default 1120 budget: 1092 + 170 soft
  tokens, 1291-token prompt), asked to describe the image, transcribe the
  audio and name the condition: "The image shows a bright, glowing circle
  with a purple hue, set against a dark background. The audio describes a
  patient experiencing chest pain radiating to the left arm, accompanied by
  sweating and shortness of breath. This suggests a possible heart attack."
  Towers 215 s, prefill 29 min, 49 new tokens in 42 s on a desktop CPU
  (Windows); the same answer on Linux on a Ryzen AI MAX+ 395 (16 threads):
  towers 56 s, prefill 4.6 min, 49 tokens in 10.6 s. Both prefills fed one
  token at a time (the example had no prefill window then). There the 468-token
  parity run gives the same top-1 / KL figures as on Windows (logits within
  7e-5 of the Windows build).

Coded by Claude (AI).
