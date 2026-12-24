# ChatTerminal: interactive chat REPL over any imported instruct checkpoint

A terminal chat program over the shared chat engine (`TChatEngine` in
`neural/neuralchatengine.pas`). The supported model families, the build
line and every sampling/memory/GPU flag are documented once in
[README.md](README.md); this page covers what is specific to the REPL.

```
lazbuild neural-api/examples/ChatTerminal/ChatTerminal.lpi
git clone https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct q2
neural-api/bin/x86_64-linux/bin/ChatTerminal q2/ --gpu
```

The conversation is kept as a multi-turn history rendered through the
chat-template engine (`neural/neuralchat.pas`): the chat format is
auto-detected by fingerprinting `tokenizer_config.json`'s `chat_template`
(`DetectChatFormatFromConfigFile`; for a `.gguf` checkpoint file, its
`tokenizer.chat_template` metadata through `DetectChatFormat`) and each turn re-renders the whole
history (system prompt + user/assistant turns + generation prompt) and
encodes it with the HF tokenizer (`EncodeChat`). The assistant reply
**streams** to stdout as it decodes (delta printing with a BPE/UTF-8 prefix
guard, flushed per token so piped output streams too).

**`--format raw` — completion mode for base models.** BASE (non-instruct)
checkpoints such as `gpt2`, `mamba-130m` or the pythias have no chat
template; wrapping them in ChatML markup makes greedy decoding parrot the
markup back (the model has never seen it). `--format raw` drops templates
entirely: the REPL becomes a completion notebook over one running
transcript — each typed line is appended verbatim (no roles, no markup, no
BOS) and the model continues it; the continuation is appended back, so the
next turn extends the same document (and reuses the KV cache, since each
turn's token ids strictly extend the previous turn's). There is no
end-of-turn marker: generation stops on the tokenizer's EOS id or at
`--max-new-tokens` only, and base models rarely emit EOS — pass a small
cap (e.g. `--max-new-tokens 128`). `/reset` clears the transcript;
`/system` is ignored with a notice (there is no system role). Raw is never
autodetected — explicit flag only.

```
ChatTerminal gpt2/ --format raw --greedy --max-new-tokens 25
> Hello, I'm a language model,
 not a programming language. I'm a language model. ...
```

### Multilingual generation (Cohere Command-R / Aya)

The Cohere family (`BuildCohereFromSafeTensors`, model_type `cohere` /
`cohere2`) is the leading **open multilingual** instruct family
(C4AI Command-R, Aya-Expanse-8B, Command-R7B). The same REPL drives it -
the importer handles Cohere's parallel residual, mean-subtracting bias-free
LayerNorm, interleaved RoPE, tied embeddings with `logit_scale` folded into
the LM head, and (cohere2) the alternating sliding/global attention with
NoPE on the global layers:

```
ChatTerminal /path/to/aya-expanse-8b --temperature 0.3
> Traduce al espanol: "The cat sits on the windowsill."
El gato esta sentado en el alfeizar de la ventana.
> Continue en francais.
Le chat est assis sur le rebord de la fenetre.
```

Aya / Command-R are tuned for cross-lingual instruction following, so a
single session can switch languages turn to turn. The chat format is
fingerprinted from the Cohere `tokenizer_config.json` like every other
family; the default int8 weights save memory *and* run faster than fp32
(and combine with `--gpu`).

## Terminal-only flag

| Flag | Meaning | Default |
| --- | --- | --- |
| `-p "prompt"` | one-shot: answer this single prompt, print the reply and exit without opening the REPL (see below) | interactive REPL |
| `--image F` / `--audio F` | attach a picture (png/jpeg/bmp) or a clip (`.wav`, resampled to 16 kHz, up to 30 s) to the first message (the `-p` prompt or the first REPL line); repeatable, in order. Gemma 4 checkpoints with the towers, and multimodal Qwen3.5 checkpoints (pictures only; see *Attachments* below) | none |

**`-p "prompt"` — one-shot mode.** With `-p` the program answers that single
prompt and exits instead of opening the REPL: stdin is never read, so it
composes with scripts, pipes and benchmark harnesses. The reply streams to
stdout exactly as in interactive use (same token sink), `--system` still
applies, and under `--format raw` the prompt *is* the document and the model
completes it verbatim. There is no history and no second turn, so the KV
cache is filled once and never reused. The exit code is 0, or 1 when the
chat template rejects the turn (e.g. `--system` on a format without a system
role, such as gemma/mistral).

```
$ ChatTerminal q2/ --gpu --greedy -p "What is the capital of France?"
...
The capital of France is Paris.
$ ChatTerminal q2/ --greedy --stats -p "Hi!" > /dev/null   # timings only
```

## REPL commands

```
/exit            quit (EOF / Ctrl-D also exits cleanly)
/reset           clear the conversation history (the transcript in raw mode)
/system <msg>    set the system prompt (formats without a system role,
                 e.g. gemma/mistral, raise a template error - the turn is
                 dropped and the history stays consistent; ignored with a
                 notice in --format raw)
/image <file>    attach a picture to the next message
/audio <file>    attach a .wav clip to the next message
```

**Attachments (Gemma 4 / MedGemma 2).** On a `gemma4` checkpoint with a
vision and/or audio tower the engine takes pictures and clips with a
message: `TChatEngine.ChatReply(Msgs, Attachments, GenOpt)`, the message
text carrying one `ChatAttachmentMarker` (`<|image|>` / `<|audio|>`) per
attachment where it goes. Each marker expands to the model's begin
marker, one placeholder row per soft token and the end marker; the
towers load at first use and stay loaded, and an attachment is encoded
only when a prefill window reaches its rows. The prompt cache keys those
rows by the attachment's content, so a next turn with the same pictures
resumes after them and a changed picture re-prefills from its first row.
`--image-tokens N` picks the soft tokens per image (70, 140, 280, 560 or
1120; default the checkpoint's). With MedGemma 2 E4B int8 on teras
(`--prefill-window 64`), a 718x545 dermoscopy picture is 1102 soft tokens
in 49 s and a spoken history clip 399 in 3 s; the replies to the image, audio and
image+audio cases are identical to those of the standalone driver.

```
$ ChatTerminal medgemma-2-E4B-it/ --greedy --image derm.jpg -p "Describe the lesion."
```

**Attachments (multimodal Qwen3.5).** A `qwen3_5` / `qwen3_5_moe`
checkpoint with a `vision_config` and a `preprocessor_config.json` takes
pictures the same way (no audio). The engine resizes each picture to the
processor's `min_pixels`..`max_pixels` and expands its marker to
`<|vision_start|>`, one row per merged patch and `<|vision_end|>`. The
vision tower runs FP32 on OpenCL with `--gpu`, in the text model's OpenCL
context, and on the CPU without it; an image whose OpenCL forward fails (for
example OpenCL memory running out on a large image) is encoded again on the
CPU, with a notice. `--image-tokens N` caps the rows per image: the
engine lowers `max_pixels` to N x (patch_size x merge_size)^2, never above the
checkpoint's own; an N below the checkpoint's minimum rows is an error; 0
keeps the checkpoint's limits. A message that spells `<|image_pad|>`,
`<|video_pad|>`, `<|vision_start|>`, `<|vision_end|>` or `<|vision_pad|>`,
or holds a different number of `<|image|>` markers than attached pictures, is
refused, and the engine stays usable.

```
$ ChatTerminal Qwen3.5-0.8B/ --greedy --reasoning-effort off --image-tokens 256 \
    --max-new-tokens 32 --image photo.png -p "Describe the picture in detail."
...
[image photo.png 640x480 attached to the next message]
[vision tower loaded in 2.8s, kept for the next attachments]
[image attachment: 234 soft tokens in 9.9s]
This is a colorful, abstract digital artwork featuring three geometric shapes set against a vibrant, blurred background.
...
```

That run is CPU, int8 weights; `--fp32`, and `--gpu` with int8 or `--fp32`,
print the same reply (`--int4` differs in a few words). In the REPL, `/image photo.png`, the question, then a
follow-up question without an image: the second turn resumes from a cache
checkpoint (`--stats`: 247 of 309 prompt tokens reused) instead of encoding
the picture again. What is verified on which checkpoint, and the measured
tower times and memory, are under *Qwen3.5 image input* in
[README.md](README.md).

## Sample session

```
$ ChatTerminal /path/to/model --temperature 0.7 --top-p 0.9 --seed 42
Loading /path/to/model ...
Model: qwen2, 494032768 params, vocab 151936, context 1024, chat format chatml, int8 weights.
Type your message; /exit quits, /reset clears the history,
/system <msg> sets the system prompt.
> /system You are a terse assistant.
[system prompt set]
> Hi! What is the capital of France?
The capital of France is Paris.
> /exit
Bye.
```

Decoding streams through a `TNNetStreamingDecoder` KV cache: the model is
built at input width 1 and each token costs one width-1 forward over the
cached past (cache memory grows O(ctx), not the O(ctx²) score buffers of a
full-recompute decode). Expect it to be CPU-slow on multi-billion-parameter
checkpoints; small instruct models (0.5B-1B, `--ctx 512`) are the
comfortable range.

## Testing

`--selftest` runs 39 offline checks (argument parsing, prompt assembly
against the byte-exact ChatML render, end-of-turn markers, REPL command
parsing, the KV-cache-reuse prefix diff) without needing any model files. For an end-to-end plumbing check,
any directory with a pico-sized random checkpoint plus a tokenizer works —
output is gibberish by construction, but loading, templating, streaming and
the stop paths are real.
