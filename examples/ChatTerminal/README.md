# ChatTerminal and ChatServer: two front ends over one chat engine

This folder holds two programs that run an imported instruct checkpoint
through the same shared engine (`TChatEngine` in
`neural/neuralchatengine.pas`):

- [**ChatTerminal**](ChatTerminal.md) — an interactive chat REPL in the
  terminal, with a one-shot `-p "prompt"` mode for scripts.
- [**ChatServer**](ChatServer.md) — a minimal OpenAI-style HTTP server
  (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, SSE streaming),
  plus `/v1/systemone` for TypeSafe/Jev typed decisions through the AnyJev
  L0 readout, or through a Kev / Open-Jev checkpoint with
  `--decision-adapter`. Open-Jev-2B is supported (user-tested on its
  `Qwen/Qwen3.5-2B` base with `--int4 --gpu`); AnyJev L0, Kev and
  Open-Jev-9B/27B are planned (coded): parity-tested on pico fixtures only.

Both take the same command line: a model directory followed by the flags
listed on this page (`ParseArgs` in `neural/neuralchatengine.pas` parses them
for both). ChatTerminal adds `-p`; ChatServer adds `--host`, `--port` and the
`--decision-*` flags.
Each program's page documents only what is specific to it.

`DecisionClient` (FCL only, no neural-api units) calls ChatServer's
`/v1/systemone` from the command line, and `decision_examples/` holds five
request files for it (see *Calling it* in [ChatServer.md](ChatServer.md)).
To check that a decision model reads the state, send the urgent and the calm
ticket (see *Sanity check: does the model read the state?* in [ChatServer.md](ChatServer.md)).

Both programs drive the generic model importer dispatch
(`BuildFromPretrained` in `neural/neuralpretrained.pas`). It supports: qwen2, qwen2.5, qwen3,
qwen3_moe, qwen3_5, mamba, gpt2, llama, mistral, phi3, olmoe, nemotron_h (see
the tested-models list below; for the 30B-A3B mixture-of-experts checkpoints,
the loader and the real weights of nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
were checked on its first four layers only, against transformers 5.17.0 in
float32 on the GPU with transformers' clamp of the Mamba-2 time step at
`time_step_min` removed, as NVIDIA's own model code has no clamp: logits within
3.6e-4, the same top-1 token at 19 of 19 positions; the full model was not
run).
It is planned (coded) to support: mixtral,
gemma/2/3, recurrent_gemma, phi, gpt_oss, gpt_neo(x), gptj,
gpt_bigcode, starcoder2, opt, cohere/cohere2, olmo2,
granite/granitemoe, glm4, minicpm, bitnet, internlm2, falcon, rwkv,
falcon_mamba, mamba2, jamba, bloom and llama4/llama4_text
(Llama 4 text-only — iRoPE + MoE, e.g. Llama-4-Scout; the vision tower is
out of scope). Point it at a
HuggingFace-style model directory (`config.json` + `model.safetensors` [or
sharded index / pytorch_model.bin] + `tokenizer.json`
[+ `tokenizer_config.json`]) and run either program:

```
lazbuild neural-api/examples/ChatTerminal/ChatTerminal.lpi
lazbuild neural-api/examples/ChatTerminal/ChatServer.lpi
git clone https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct q2
neural-api/bin/x86_64-linux/bin/ChatTerminal q2/ --gpu
neural-api/bin/x86_64-linux/bin/ChatServer q2/ --gpu --port 5000
```

The safetensors file may be a bitsandbytes 4-bit one (NF4 or FP4, with or
without double quantization): `TNNetBnb4bitReader` decodes its quantized
linears to FP32 at load, and a startup notice counts them. ChatTerminal has
loaded three such checkpoints, each NF4 with double quantization:
unsloth/SmolLM2-135M-Instruct-bnb-4bit (210 quantized linears),
unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit (168) and
unsloth/gemma-2-2b-it-bnb-4bit (182).
`TestBnb4bitRealCheckpointAgainstBitsandbytes` (set `NEURAL_BNB_DIR` to the
checkpoint directory and `NEURAL_BNB_REFERENCE` to the file
`tools/bnb_reference.py` writes) passes on all three. Its reference is
transformers computing in FP32 on the FP32 bitsandbytes decode (stock
transformers decodes these checkpoints to bfloat16): decoded rows are
bit-equal to bitsandbytes' `dequantize_4bit`, the prompt ids and the first
16 ids of `TChatEngine` with `--greedy --fp32` are equal, and the FP32
logits of `BuildFromPretrained` differ by less than 0.001 with the same
argmax at every position. With `--greedy --stats -p "Explain in one short
paragraph why the sky is blue." --max-new-tokens 24`, each cell gives the
quality of the answer, then on an NVIDIA L4 with `--gpu` the load time
(model load plus GPU upload), the decode speed and the peak RSS:

| Checkpoint | `--fp32` | `--int8` | `--int4` |
|---|---|---|---|
| unsloth/SmolLM2-135M-Instruct-bnb-4bit | coherent; 3.0 s, 157 tok/s, 2.4 GB | coherent; 1.1 s, 177 tok/s, 0.4 GB | degenerate, also with `--kv-fp32` and from the same weights saved as plain FP32 safetensors; 1.2 s, 192 tok/s, 0.5 GB |
| unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit | coherent; 10.5 s, 79 tok/s, 8.5 GB | coherent; 2.8 s, 184 tok/s, 1.2 GB | coherent; 3.3 s, 197 tok/s, 1.0 GB |
| Qwen/Qwen2.5-0.5B-Instruct (for comparison) | coherent; 10.3 s, 79 tok/s, 8.5 GB | coherent; 2.7 s, 184 tok/s, 1.2 GB | coherent; 3.3 s, 205 tok/s, 0.9 GB |
| unsloth/gemma-2-2b-it-bnb-4bit | coherent on `--cpu`; `--gpu` fails with OpenCL error -4 | coherent; 10.8 s, 56 tok/s, 4.4 GB | coherent; 12.0 s, 79 tok/s, 3.9 GB |

`--cpu` and `--gpu` gave the same text in every coherent cell but Gemma
`--int4`, where they differ in one space token. The `--int8` and `--int4`
texts leave the `--fp32` text after a few words, as on the original
Qwen/Qwen2.5-0.5B-Instruct. ChatServer on the Qwen2.5 bnb 4-bit checkpoint
answered a `POST /v1/chat/completions`.

The model path may also be a `.gguf` checkpoint file (the llama.cpp
format), or a directory that holds exactly one `.gguf` and no
`config.json`. `TChatEngine.LoadModel` loads a `.gguf` checkpoint file whose
`general.architecture` is `llama`, `qwen2`, `qwen3`, `gemma`, `gemma2`,
`gemma3`, `olmo2`, `phi3` or `granite`, and refuses every other architecture. The `.gguf` checkpoint
file replaces the JSON files of a model directory:
`TNeuralHFTokenizer.LoadFromGGUF` reads the tokenizer from the
`tokenizer.ggml.*` metadata (`tokenizer.ggml.model` `gpt2`: byte-level
BPE; `llama`: SentencePiece BPE; `t5`: SentencePiece Unigram; any other
value is refused), `tokenizer.chat_template` selects the chat format,
`<arch>.context_length` takes the place of `max_position_embeddings` for
the default `--ctx` (same 32768 cap), and
`general.sampling.temp`, `top_k`, `top_p` and `penalty_repeat` supply the
sampling defaults that `generation_config.json` supplies for a model
directory. `TNNetGGUFReader` decodes the ggml dtypes F32, F16, BF16, Q4_0,
Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K, and the load fails on
a tensor of any other dtype. `TChatEngine.LoadModel` prints a startup notice
that lists the 2-D tensors of the `.gguf` checkpoint file by ggml dtype and what the
weight mode (`--fp32`, `--int8`, `--int4`) does to each dtype. The `.gguf`
tests read only fixture files that `TNNetGGUFWriter`,
`tools/make_pico_gguf_fixture.py` or `tools/make_kquant_gguf_fixture.py`
wrote (the two tools write some of them with the `gguf` Python package of
llama.cpp). On Colab, ChatTerminal has run two `.gguf` checkpoint files
that the llama.cpp converter and quantizer wrote:
`qwen2.5-0.5b-instruct-q4_k_m.gguf` and `qwen2.5-0.5b-instruct-q4_0.gguf`
from the repository Qwen/Qwen2.5-0.5B-Instruct-GGUF (`general.architecture`
`qwen2`, `tokenizer.ggml.model` `gpt2`). With `--cpu --greedy -p "What is
the capital of France? Answer in two sentences." --max-new-tokens 128`,
each of the two `.gguf` checkpoint files under each of `--fp32`, `--int8`
and `--int4` printed "The capital of France is Paris." (six runs). Under
`--int4`, `LoadLlamaLinearWeights` loads 120 of the 145 int4 layers of the
Q4_0 `.gguf` checkpoint file directly from its Q4_0 blocks (q, k, v, o and
down of the 24 blocks) and quantizes 25 from the rows (the 24 fused
gate|up layers, which two calls fill, and the LM head, stored as Q8_0);
it loads 0 int4 layers of the Q4_K_M `.gguf` checkpoint file directly. On
an NVIDIA L4 with the Q4_K_M `.gguf` checkpoint file and `--greedy -p
"Explain in one short paragraph why the sky is blue." --max-new-tokens
128`, the `--gpu` text and the `--cpu` text are identical under `--int8`
(67 tokens when re-encoded with the checkpoint's tokenizer.json;
ChatTerminal prints no token ids, so the comparison is on the re-encoded
text). Under `--int4` the `--gpu` text and the `--cpu` text are equal for
the first 16 tokens and differ from token 17; both texts are readable.
On the CPU the int4 layers multiply an int8 copy of their input
(`TNNetLayerConcatedWeights.EnableInt8Input`), and on the GPU
`cai_dot_product_int4_splitk` multiplies the FP32 input, so the two paths
do different arithmetic. "Checked" in these runs means two things
only: the text is readable, and the `--gpu` text
equals the `--cpu` text. The qwen2 runs above did not compare against
the safetensors original.

On a Colab CPU High-RAM VM, `TestGGUFRealCheckpointAgainstSafeTensors`
(tests/TestNeuralPretrained.pas; set `NEURAL_GGUF_FILE` to the `.gguf`
checkpoint file and `NEURAL_GGUF_REFERENCE_DIR` to the safetensors
directory) has run on the `.gguf` checkpoint files below. It compares the
`TLlamaConfig` of the two builds, the ids of `LoadFromGGUF` with those of
the directory's tokenizer.json on six texts (ASCII, digits, non-ASCII
with emoji, whitespace and code, the France question, and that question
rendered through the chat template), and the FP32 logits of both builds
on three prompts of up to 32 tokens. "Cosine" is the cosine of a logit
row of the `.gguf` build with the safetensors row at the same position:
an F32, F16 or BF16 file passes when every row has cosine >= 0.9999; a
quantized file passes when the mean after position 0 is >= 0.95. "Top-1"
counts the positions where both builds give the same most likely next
token. The answer column is ChatTerminal with `--cpu --greedy -p "What is
the capital of France? Answer in one sentence." --max-new-tokens 48` on
the Q4 file (int8 weights, the default).

| Architecture | `.gguf` repo and files | Safetensors directory | Config | Tokenizer ids | Logits | ChatTerminal answer |
|---|---|---|---|---|---|---|
| qwen3 | unsloth/Qwen3-0.6B-GGUF: `Qwen3-0.6B-BF16.gguf`, `Qwen3-0.6B-Q4_K_M.gguf` | unsloth/Qwen3-0.6B | equal | equal | BF16: max abs diff 0, top-1 61/61. Q4_K_M: mean cosine 0.983, min 0.928, top-1 49/61 | `<think>` "Okay, the user is asking for the capital of France. ... France's capital is Paris. ..." (48 tokens end inside the thinking block; chat format chatml) |
| gemma3 | unsloth/gemma-3-1b-it-GGUF: `gemma-3-1b-it-BF16.gguf`, `gemma-3-1b-it-Q4_K_M.gguf` | unsloth/gemma-3-1b-it | equal | equal | BF16: max abs diff 0, top-1 59/59. Q4_K_M: mean 0.985, min 0.919, top-1 50/59 | "The capital of France is Paris." |
| gemma2 | bartowski/gemma-2-2b-it-GGUF: `gemma-2-2b-it-f32.gguf`, `gemma-2-2b-it-Q8_0.gguf`, `gemma-2-2b-it-Q4_K_M.gguf` | unsloth/gemma-2-2b-it | equal | equal | f32: max abs diff 0, top-1 56/56. Q8_0: mean 0.99995, min 0.99985, top-1 56/56. Q4_K_M: mean 0.996, min 0.984, top-1 49/56 | "The capital of France is Paris." |
| gemma | bartowski/gemma-1.1-2b-it-GGUF: `gemma-1.1-2b-it-Q8_0.gguf`, `gemma-1.1-2b-it-Q4_K_M.gguf` (`gemma-1.1-2b-it-f32.gguf` does not load: duplicate metadata key `tokenizer.chat_template`) | unsloth/gemma-1.1-2b-it | equal | equal on the five plain texts; the chat prompt differs after `<bos>`, 38 ids against 21: the files tag `<start_of_turn>` and `<end_of_turn>` as NORMAL tokens, so `LoadFromGGUF` encodes each as several pieces; the test fails | Q8_0: mean 0.99996, min 0.99985, top-1 53/56. Q4_K_M: mean 0.998, min 0.983, top-1 54/56 | "The capital of France is Paris." (Q4_K_M and Q8_0) |
| phi3 | microsoft/Phi-3-mini-4k-instruct-gguf: `Phi-3-mini-4k-instruct-fp16.gguf`, `Phi-3-mini-4k-instruct-q4.gguf` | microsoft/Phi-3-mini-4k-instruct at revision ff07dc01615f8113924aed013115ab2abd32115b (April 2024; the later weights differ from these files) | equal except the sliding window: the files have no `phi3.attention.sliding_window`, so the `.gguf` build has full attention where the safetensors build has 2047 tokens | equal | fp16: max abs diff 0, top-1 62/62. q4 (Q4_K, Q5_K, Q6_K), run before `DetectChatFormat` gave the file `cfPhi3`, so its chat prompt was rendered as phi4mini: mean 0.988, min 0.822, top-1 53/56 | "The capital of France is Paris.", then an invented "Instruction 2 ..." until the token limit (chat format phi3) |
| granite | ibm-granite/granite-3.3-2b-instruct-GGUF: `granite-3.3-2b-instruct-f16.gguf`, `granite-3.3-2b-instruct-Q4_K_M.gguf` | ibm-granite/granite-3.3-2b-instruct | equal | equal | f16: max abs diff 0.00014, cosine 1.000000, top-1 73/73. Q4_K_M: mean 0.969, min 0.834, top-1 59/73 | "The capital of France is Paris. <\|im_end\|>", then an invented second turn (the Granite template is not detected; ChatML fallback) |
| olmo2 | allenai/OLMo-2-0425-1B-GGUF: `OLMo-2-0425-1B-F16.gguf`, `OLMo-2-0425-1B-Q4_K_M.gguf` | allenai/OLMo-2-0425-1B | equal | not compared: `TNeuralHFTokenizer` refuses the directory's tokenizer.json (Split behavior "Removed"); the `.gguf` ids equal those of transformers on five texts; the test fails | F16: max abs diff 0.062 (max abs logit 45.9), min cosine 0.999999, top-1 61/61. Q4_K_M: mean 0.995, min 0.885, top-1 52/61 | base model, no template (ChatML fallback): "What is the capital of France? Answer in one sentence. Paris", repeated |

The Gemma and Phi-3 files use the `llama` (SentencePiece) tokenizer path,
the others the `gpt2` path. Not run on a real file: the `llama`
architecture, the `t5` tokenizer path, a Phi-3
128k (LongRoPE) file, any comparison with llama.cpp's own output, and
`--gpu`. A quantized file is judged by the mean cosine after position 0
because the first row has no context: Qwen3-0.6B Q4_K_M gives 0.26 there,
and transformers loading the same `.gguf` gives the same figure. None of
the tested models below is a `.gguf` checkpoint file.

### Tested models

These models have been run/verified through ChatTerminal (the Open-Jev
row: through ChatServer's `POST /v1/systemone`):

| Model | model_type |
|---|---|
| Qwen/Qwen2.5-{0.5B,1.5B,3B,7B,14B,32B}-Instruct | qwen2 |
| Qwen/Qwen3-0.6B | qwen3 |
| Qwen/Qwen3-30B-A3B-Thinking-2507 | qwen3_moe |
| Qwen/Qwen3.5-0.8B (also with an image: `--image`, ChatServer `image_url`; see *Qwen3.5 image input* below) | qwen3_5 |
| Qwen/Qwen3.5-4B | qwen3_5 |
| Qwen/Qwen3.6-27B | qwen3_5 |
| Qwen/Qwen3.8-27B | qwen3_5 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | llama |
| mistralai/Mistral-7B-Instruct-v0.3 | mistral |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | llama |
| microsoft/Phi-3-mini-4k-instruct | phi3 |
| allenai/OLMoE-1B-7B-0125-Instruct | olmoe |
| nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 (`--gpu`) | nemotron_h |
| state-spaces/mamba-130m-hf | mamba |
| openai-community/gpt2 | gpt2 |
| ZefanCai/Open-Jev-2B on Qwen/Qwen3.5-2B (`--decision-adapter`, `--int4 --gpu`) | qwen3_5 |

## From your own code

```
git clone https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct q
lazbuild -B neural-api/examples/ChatTerminal/SimpleChat.lpi
neural-api/bin/x86_64-linux/bin/SimpleChat
```

Run these in the folder that holds `neural-api`. The weights are stored with
Git LFS, so `git lfs` must be installed before the clone. `SimpleChat` looks
for the model in `q`, so run it from the folder that holds `q`.

```pascal
program SimpleChat;
{$mode objfpc}{$H+}
uses
  {$IFDEF UNIX} cthreads, {$ENDIF}
  neuralchat, neuralchatengine;

var
  Options: TChatOptions;
  Engine: TChatEngine;
  ErrorMsg: string;
  History: TChatMessages;
begin
  Options := DefaultChatOptions();          // int8 weights, model's sampling defaults
  Options.ModelDir := 'q';                  // git clone of Qwen/Qwen2.5-0.5B-Instruct
  Options.CtxLen := 2048;                   // keeps the KV cache small
  Engine := TChatEngine.Create();
  try
    if Engine.LoadModel(Options, ErrorMsg) then
    begin
      History := [ChatMessage('user', 'Name three colours.')];
      WriteLn(Engine.ChatReply(History, Engine.Opt));
    end
    else
      WriteLn('Error: ', ErrorMsg);
  finally
    Engine.Free;
  end;
end.
```

This is `SimpleChat.lpr` in this folder.

* `LoadModel` loads the tokenizer and the model once. It returns `false` and
  sets `ErrorMsg` when it cannot load them. In the default build (`-dOpenCL`)
  it uses OpenCL and falls back to the CPU when it finds no OpenCL device;
  set `Options.Gpu := false` to skip OpenCL.
* `ChatReply` renders the chat template, generates and returns the whole
  reply as a string.
* `Engine.Opt` holds the options after loading: your `Options` plus the
  sampling defaults from the model's `generation_config.json`.
* For a conversation, append `ChatMessage('assistant', Reply)` and the next
  `ChatMessage('user', ...)` to `History` and call `ChatReply` again. The
  engine reuses the KV cache for the part of the prompt it has already seen.
* For a system prompt, pass `AssembleMessages('You are ...', History)` to
  `ChatReply` instead of `History`.
* For streaming, assign `Engine.OnToken` (a `procedure(const S: string) of
  object`, so a method of a class) before calling `ChatReply`; it receives
  the reply text piece by piece.

## Common flags

Sampling defaults resolve **per parameter** as: explicit flag >
the model's `generation_config.json` (the checkpoint author's recommended
`temperature`/`top_p`/`top_k`/`repetition_penalty`; `do_sample: false` is
honored as greedy) > the built-in fallback **top-p 0.2 +
repetition-penalty 1.05**. A config `top_k` maps to the **weighted** top-k
(and `top_p` is preferred over `top_k`) because this library's plain top-k
draws uniformly. `--greedy` hard-overrides everything.

| Flag | Meaning | Default |
| --- | --- | --- |
| `--greedy` | deterministic argmax: no sampler, no temperature, no penalties — overrides all sampling flags **and** `generation_config.json` (the CPU/GPU parity + debugging mode) | off |
| `--temperature X` | sampling temperature (probability-domain `TNNetTemperatureProcessor`) | config, else 1.0 (off) |
| `--top-k N` | `TNNetSamplerTopK` — NOTE: draws **uniformly** among the top K | off |
| `--weighted-top-k N` | `TNNetSamplerWeightedTopK` — HF semantics: draws **proportionally** to the renormalized top-K probabilities | config `top_k`, else off |
| `--top-p X` | `TNNetSamplerTopP` nucleus sampling (weighted draw) | config `top_p`, else 0.2 |
| `--min-p X` | `TNNetSamplerMinP` (weighted draw) | off |
| `--repetition-penalty X` | CTRL repetition penalty (`TNNetTokenHistoryPenalty`) | config, else 1.05 |
| `--frequency-penalty X` | frequency penalty | 0 (off) |
| `--presence-penalty X` | presence penalty | 0 (off) |
| `--max-new-tokens N` | reply length cap | 8192 |
| `--seed N` | RNG seed (reproducible sampling) | randomize |
| `--ctx N` | context window to build (`pSeqLen`) — KV-cache memory grows ~O(ctx), and the cache is allocated in full when the session opens | model max, capped at 32768 (the startup banner says so; go past the cap, or below it to save RAM, with `--ctx`) |
| `--format NAME` | `chatml`/`llama2`/`llama3`/`zephyr`/`gemma`/`phi3`/`mistral` override, or `raw` (no template: each program's page says what raw means for it) | autodetect |
| `--system "msg"` | initial system prompt | none |
| `--int8` | int8 weight-only quantized inference (`pQuantizeInt8`) — less RAM **and** faster than fp32 on both CPU (fused AVX2 int8 kernels) and GPU: the quantized codes stay resident on the device (see below) | **on** |
| `--fp32` | full-precision fp32 weights — more RAM, slower. Also switches the KV-cache default to fp32 | off |
| `--int4` | int4 (Q4_0, blocks of 32) weights on the convolution/projection layers, int8 elsewhere — half the weight RAM of `--int8`. A Q4_0 tensor of a `.gguf` checkpoint loads straight into the int4 rows (same codes, same block scales, no FP32 and no int8 row in between) whenever one call fills the whole layer; the loader quantizes every other row-streamable tensor of an int4 layer (F32/F16/BF16 safetensors, row-streamable `.gguf` types) straight from its rows to Q4_0, one rounding instead of int8 then int4; `TNNet.QuantizeWeightsInt4` requantizes the layers left int8 (e.g. a tensor that cannot stream rows) after the load. For a `.gguf` checkpoint file the startup notice of each load states the count of 2-D tensors per ggml dtype, and the `--int4` notice counts the int4 layers by route (loaded directly from the Q4_0 blocks, quantized from the rows by the loader, requantized from int8). On `--gpu` the packed codes stay resident on the device (`cai_dot_product_int4_splitk`, FP32 activations), and a layer whose block scales are all exact in half (zero or a normal half; on Qwen3.5-4B 169 of 169 int4 layers, on Qwen3.5-0.8B 126 of 127) holds them as half there, 18 instead of 20 bytes per 32 weights, with the same results (the `_hs` kernels; the startup notice counts those layers; `NEURAL_INT4_HALF_SCALES=0` keeps FP32 scales). Output quality below `--int8` | off |
| `--kv-int8` | int8-quantized KV cache (per-row scale = max\|row\|/127): ~1/4 the KV RAM at long context, identical on CPU and GPU. Slightly lossy logits (drift on the order of e-2, greedy argmax stable); the FP32 K/V buffers are never allocated | **on** whenever the weights are int8 |
| `--kv-fp32` | keep the bit-exact FP32 KV cache while the weights stay int8 | off |
| `--low-memory` | drop each conv/linear layer's concatenated weight cache (`FConcatedWeights`) and compute per-neuron straight from the weights — less RAM, somewhat slower forward (`pLowMemory`). With `--gpu`, FP32 weights leave host memory once uploaded (see below) | **on** |
| `--max-fast-memory` | keep the concatenated weight cache for a faster forward at the cost of more RAM; with `--gpu`, also keep the FP32 weights in host memory | off |
| `--gpu` | OpenCL offload of the conv/linear matmuls (only when built with `-dOpenCL`) | **on** when built with `-dOpenCL`, else off |
| `--cpu` | force CPU even when built with `-dOpenCL` | — |
| `--gpu-platform N` | OpenCL platform index | 0 |
| `--gpu-device N` | OpenCL device index within the platform | 0 |
| `--experimental-fp16` | The OpenCL matmuls of the linears and MoE expert banks read their activations as `half` (16-bit floats) instead of FP32; weights, sums and results keep their type. Logits are not bit-exact. Needs `--gpu`; `--cpu` ignores it. A layer whose half kernel the OpenCL device rejects keeps FP32 activations. The speed effect depends on the device: compare `--stats` with and without the flag. On an NVIDIA L4, speed with the flag against without it: decode 0.96x (Qwen2.5-7B `--int8`), 0.98x (Qwen2.5-7B `--int4`), 0.95x (Qwen2.5-3B `--fp32`), 1.00x (OLMoE-1B-7B `--int8`); prefill 0.99x to 1.01x (`--prefill-window 64`). Same top token on Qwen2.5-0.5B: 31 of 32 positions (`--int8`), 30 (`--int4`), 32 (`--fp32`) | off |
| `--int8-input` | With `--cpu`, the linears and MoE expert banks with int8 weights multiply int8 input codes (one scale per token) instead of FP32 inputs. Logits are not bit-exact. A layer that runs on OpenCL ignores it, and so does `--fp32`. `--int4` on the CPU uses int8 inputs for its linears without the option. On a 6-core / 12-thread AVX2 Xeon, `--cpu --int8` with the option against without it: prefill of a 39-token prompt about 1.4x faster and decode no clear change (Qwen2.5-1.5B); same top token at 30 of 32 positions and largest relative logit change 9.5e-2 (Qwen2.5-0.5B; int8 weights alone against FP32: 9.1e-2). Alias: `--experimental-int8-input` | off |
| `--no-gpu-shared-kernel` | give every layer its own OpenCL kernel handles and command queue instead of the net-wide shared ones (see below) | shared on |
| `--stats` | per-turn timing to **stderr**. `input:` prompt tokens, `(reused K, prefix P of C cached)` — K tokens resumed from the live KV cache, a cache checkpoint or a conversation slot, P the length of the token-id prefix the prompt shares with the C ids cached from the previous turn (a small K next to a large P says the divergence fell below every checkpoint; K can exceed P on a pure recurrent net, because a checkpoint of an earlier conversation resumes past the ids shared with the cache, and after a conversation-slot resume, because the slot carries its own K/V), TTFT (prefill + first token) and `prefill X tok/s`; `output:` reply tokens, their time from the end of prefill, and the steady-state decode tok/s; a per-decode-step phase split; and `total input` / `total output` lines accumulated for as long as the process runs (`cached` = prompt tokens the reuse skipped). A `resumed from:` line names where the prompt resumed (`none`, `live cache`, `checkpoint` or `conversation slot`); with `--kv-slots` it also prints the memory the conversation slots hold, in host RAM and in OpenCL memory. On a hybrid/recurrent net a `checkpoints:` line shows the cache-checkpoint store now: capacity, stored, free, the memory the whole store holds, and the stored checkpoints per capture kind (`System`, `FirstHalf`, `AllButLastTwo`, `LastUser`, `PromptEnd`, `ReplyEnd`; a checkpoint that serves several boundaries counts once, under the later kind in that list, so the kinds add up to `stored`); a `checkpoint resumes:` line counts, for as long as the process runs, the turns that resumed from a checkpoint of each kind | off |
| `--profile` | per-layer-class forward timing to **stderr** after each turn, one `[profile] prefill:` report (one table per net that ran: the windows on the `--prefill-window` twin, the windows on the tail twin, the single steps on the main net, each under a header line with its window count) and one for the decode steps, each followed by a `[sched]` line with the layer-graph scheduler stats (graph width, parallel vs serial passes, peak in-flight) | off |
| `--no-cache-reuse` | re-prefill the whole prompt every turn instead of reusing the shared KV-cache prefix (A/B + debugging) | reuse on |
| `--cache-checkpoints N` | hybrid/recurrent nets only (`qwen3_5`, `qwen3_8`, mamba, ...): keep up to N **cache checkpoints** of the recurrent state (see *cache checkpoints* below), captured at the end of the system prompt, of the messages before the last two (`Msgs[0..High-2]`), of the first half of the messages (`Msgs[0..High div 2]`), of the last user message, of the prompt and of the reply; a full store frees the checkpoint unused for the most turns; a prompt resumes from the deepest checkpoint whose tokens it starts with and prefills only the tail. 0 turns the route off (full re-prefill every turn); 1 and values above 2048 stop the program with an error before loading. Inert with a notice on pure-attention nets, whose KV cache is truncated to the prefix instead | 16 with `--gpu`, 8 on the CPU |
| `--kv-slots N` | keep up to N other conversations whole in **conversation slots** (see *conversation slots* below): when a prompt leaves the cached conversation, the engine saves that conversation to a slot; a later prompt that starts with a saved conversation resumes from it and prefills only the tail. A full set frees the slot unused for the most turns. Each slot costs one KV cache at its conversation's length (host RAM); on hybrid/recurrent nets also one recurrent state (host RAM) and one recurrent state at the last user message (OpenCL memory under `--gpu`), plus one more such copy held by the engine. Works on pure-attention, hybrid and recurrent nets; ignored with a notice under `--no-cache-reuse` and on an architecture without cache reuse. N is 0 to 64, else the program stops with an error before loading | 0 (off); ChatServer: 4 |
| `--prefill-window N` | prefill the prompt N tokens per forward on a width-N twin of the net (`TChatEngine.WindowNN`); the state crosses to the width-1 net with a session snapshot before the tail and the decode loop. The tail that does not fill a window is fed one token at a time — nothing is padded. The twin borrows the loaded net's weights (`BuildFromPretrained` with `pWeightOwner`: the int8/int4 tables in RAM and the resident codes on the device are shared, the checkpoint is read once, and the twin allocates no weight storage). The twin holds its own activations and a second KV cache sized for the whole context (`--ctx`), and `TChatEngine.SwitchTo` keeps one copy of the live state, also sized for the whole context, for the crossing between the nets; the startup notice "the twins hold ... MB of activations and caches in host memory" gives the twins' host bytes (618.7 MB on Qwen3.5-0.8B, `--int4 --gpu`, default context). Model families without a weight-sharing twin (`PretrainedModelTypeCanBuildWeightTwin` accepts the Llama builder's llama, mistral, qwen*, gemma*, phi3, olmo*, mixtral, glm4, granite*, minicpm, bitnet, and gemma4) fall back to a full second build — checkpoint read twice, weights held twice — and the startup notice says so. N must be 0 or at least 2, and below the context length (`--ctx`), otherwise the program stops with an error before loading. The default 16 is not below the default tail width, so it builds no tail twin: whole windows of 16, then fewer than 16 tokens one at a time. When the flag is not typed, `TChatEngine.LoadModel` turns the default off without an error or a notice where a typed value would fail or cost a second copy of the weights: a `--ctx` of 16 or less, and a model family without a weight-sharing twin. `--prefill-window 0` keeps one token per forward | 16 (0 = one token per forward) |
| `--prefill-tail-window T` | width of a second, width-T twin (`TChatEngine.TailNN`) that feeds what the width-N windows leave over T tokens per forward, so at most T-1 tokens go one at a time: the prompt runs down a ladder of widths N, then T, then 1. On a 7880-token prompt with N=256 the 199-token leftover cost 199 single steps, about a fifth of the time-to-first-token; with T=16 it costs 12 tail windows and 7 single steps. The tail twin borrows the weights like the width-N twin (it holds its own activations and a KV cache for the whole context) and is not built on the full-second-build fallback. T must be below N, the typed or the default window (otherwise the program stops with an error before loading); with no `--prefill-window` typed, T from 2 to 15 runs under the default window of 16. 0 picks 16 when that is below N, else no tail twin (a notice says so when `--prefill-window` was typed); 1 builds none | 0 (auto) |
| `--serial` | classic in-order serial layer loop, fully single-threaded, instead of the layer-graph parallel forward that also threads large conv/linear layers internally (see below) | parallel on |
| `--max-threads N` | cap the parallel forward at N worker threads (the pool becomes `Min(N, cpu threads)`, and per-layer chunk counts follow it); ignored with `--serial` | all CPU threads |
| `--mamba2-full-width-norm` | `mamba2` checkpoints only (any other model type is refused): the gated norm of each Mamba-2 block takes one RMS over the full inner width, as Hugging Face's `mamba2` class does at inference. By default each of the `n_groups` channel spans has its own RMS, as in the `mamba-ssm` package, so with `n_groups` > 1 the default logits differ from the inference logits of Hugging Face's class. Use it for a checkpoint trained with one RMS over the full inner width; `config.json` does not say which norm a checkpoint was trained with | off |
| `--selftest` | run the program's own offline unit checks and exit (see the program's page) | — |
| `--image-tokens N` | soft tokens per attached image. Gemma 4 / MedGemma 2: exactly 70, 140, 280, 560 or 1120. Qwen3.5: at most N rows per image — the engine lowers the processor's `max_pixels` to N x (patch_size x merge_size)^2, never above the checkpoint's own; an N below the checkpoint's minimum rows stops the program with an error naming the legal range. Other values for Gemma 4 also stop the program before the model loads | 0 (the checkpoint's own setting) |
| `--no-vision` | load a Gemma 4 or Qwen3.5 checkpoint with a vision tower text-only: no image attachments | off |

**Image input.** Gemma 4 / MedGemma 2 checkpoints with their towers take
pictures and `.wav` clips; multimodal Qwen3.5 checkpoints (`qwen3_5` /
`qwen3_5_moe` with a `vision_config` and a `preprocessor_config.json`) take
pictures. The Qwen3.5 vision tower runs FP32 on OpenCL with `--gpu`, in the
text model's OpenCL context, and on the CPU without it. Its weights leave host
memory once uploaded, unless `--max-fast-memory` keeps them. An image whose
OpenCL forward fails (for example OpenCL memory running out on a large image) is
encoded again on the CPU, with a notice and the weights read back from the GPU,
or from the checkpoint when the GPU cannot return them.
ChatTerminal attaches files with `--image F` and `/image F`; ChatServer takes
`image_url` content parts whose URL is a `data:image/...;base64,` URI only (it
fetches no URL and reads no path). On Qwen3.5 the engine refuses a message
that spells a reserved vision token (`<|image_pad|>`, `<|video_pad|>`,
`<|vision_start|>`, `<|vision_end|>`, `<|vision_pad|>`) or whose `<|image|>`
markers do not match the attached pictures; ChatServer joins the text parts of
one content array with nothing (the Qwen3.5 chat template does the same; a
line break for every other checkpoint) and refuses an image in a system
message.

**Qwen3.5 image input: what is verified.** On Qwen/Qwen3.5-0.8B the engine's
greedy ids for image prompts equal those of Hugging Face transformers (CPU,
FP32), and under `--gpu` they equal the CPU's. ChatTerminal (`--image`,
`/image`) and ChatServer (`image_url` with a `data:` URI) have run on that
checkpoint on the CPU and under `--gpu`: with a 640x480 photo, `--greedy
--reasoning-effort off --image-tokens 256` and 32 new tokens, ChatServer's
reply text equals ChatTerminal's (`--fp32`, CPU and `--gpu`), ChatServer answers
an `https://` image URL and an image in a system message with a 400 that says
why, and a second REPL turn without the image resumes from a cache checkpoint
(247 of 309 prompt tokens reused). Not verified: larger Qwen3.5 checkpoints,
the `qwen3_5_moe` variant, video, and the web UI. Remote image URLs are
refused by design (the 400 above).

Measured on Qwen/Qwen3.5-0.8B with ChatTerminal, `--greedy --reasoning-effort
off`, default weights (int8) unless the row says otherwise. Measurement
conditions: a Colab VM with an Intel Xeon at 2.20 GHz (12 CPU threads, all used
by the default parallel forward) and an NVIDIA L4 for `--gpu`. Times are the
program's own notices and `--stats` lines, three runs each; peak RSS is
`/usr/bin/time -v`, one run.

| What | CPU | `--gpu` |
| --- | --- | --- |
| vision tower load (`[vision tower loaded in ...]`) | 2.8 s, 2.8 s, 2.8 s | 2.8 s, 2.8 s, 2.8 s |
| 448x448 picture: 196 image rows; tower time as the first image of the process | 8.2 s, 8.7 s, 9.0 s | 5.6 s, 5.6 s, 5.6 s |
| 1024x768 picture at the checkpoint's limits (`--image-tokens 0`): 768 image rows; tower time as the second image | 25.5 s, 26.1 s, 25.7 s | 5.1 s, 5.1 s, 5.1 s |
| 640x480 photo with `--image-tokens 256`: 234 image rows; tower time as the only image | 9.4 s (`--fp32`), 9.9 s (int8), 10.2 s (`--int4`), one run each | 5.9 s in each weight mode, one run each |
| peak RSS, text-only one-shot ("Describe the picture in detail.", 32 new tokens) | 2.43 GB; with `--no-vision` 2.43 GB (the tower loads at the first image only) | not measured |
| peak RSS, one-shot with a 1600x1000 picture (1550 image rows, 60 new tokens) | 3.4 GB | 2.8 GB |
| text-only prefill, 1733-token prompt, multimodal build (M-RoPE, no image) vs `--no-vision` | 68.8, 68.8, 68.8 vs 70.8, 69.4, 69.2 tokens/s | not repeated here (decode 160.1 vs 160.4 tokens/s, measured for commit 0d4f7b65) |
| text-only decode, same runs (32 new tokens) | 40.1, 40.6, 39.7 vs 20.8 (one-run outlier, not repeated), 41.7, 39.8 tokens/s | |
| greedy ids of the photo prompt equal to `--fp32` (CPU, 32 new tokens) | int8 32 of 32; `--int4` 24 of 32 (the first 22 equal) | |

Under `--gpu`, 196 rows as the first image take 5.6 s and 768 rows as the
second 5.1 s, so most of the first image's time is not per-row work; how it
splits was not measured. The `--int4` reply under `--gpu` differs from the
CPU `--int4` reply in one word ("shapes against" for "shapes set against");
the `--fp32` and int8 replies are equal on both.

The model is always built with `pTrainable=false` — neither program trains,
so the per-layer error buffers and each neuron's optimizer-state volumes
(delta/inertia) are freed outright, not just shrunk (on a multi-billion-
parameter model the per-neuron object overhead alone is gigabytes).
**Memory vs. speed** is controlled by two orthogonal axes on top of that:
trainability gates the backprop buffers, while
`--low-memory`/`--max-fast-memory` toggles the *forward* weight cache.
Low memory is the default — each conv/linear layer drops its persistent
concatenated weight cache and computes per-neuron from the raw weights
(less resident RAM, a somewhat slower forward); `--max-fast-memory` keeps
the cache for a faster forward at the cost of more RAM. Orthogonally, the
weight storage is int8 by default — quantized at construction time (no FP32
weight copy is ever allocated; large checkpoints stream row-by-row straight
into the int8 codes, so loading never spikes to the FP32 size) and run
through fused int8 kernels that are both smaller *and* faster than fp32 on
CPU and GPU; `--fp32` opts back into full-precision storage, and `--int4`
quantizes the convolution/projection layers one step further (Q4_0 blocks of
32, half the weight RAM of int8 on CPU and GPU, lower output quality).

The decode-time KV cache follows the weight mode: with int8 weights (the
default) each attention layer's K/V rows are quantized to int8 with a
per-row scale as they are appended — ~1/4 the KV RAM, the full-size FP32
K/V buffers are never allocated, and the fused int8 kernels read the codes
directly. The drift is small (logits within ~e-2, greedy argmax stable —
see `TestKVCacheInt8DriftWithinTolerance`) but decode is not bit-exact vs
the FP32 cache; `--kv-fp32` opts back into the exact cache, and `--fp32`
weights default to it. The KV cache behaves identically on CPU and GPU
(the cached decode path is the same code).

**OpenCL / GPU offload.** When the binary is built with `-dOpenCL` (the
default compilation), the conv/linear matmuls are offloaded to the GPU by
default; `--cpu` forces CPU, and `--gpu-platform N` / `--gpu-device N`
select the OpenCL device. A binary built without `-dOpenCL` is CPU-only and
ignores the `--gpu*` flags.

Every accelerated layer shares one net-wide OpenCL program and kernel cache
(`TNNet.EnableOpenCL`'s `pHasSharedKernel`), so a kernel is compiled once and
the layers submit to a shared command queue. `--no-gpu-shared-kernel` opts
out: each layer builds its own kernel handles and gets its own queue. That is
measurably *slower* on the devices tested here (it also switches the scheduler
off worker-0 routing) — it exists as a performance A/B knob, an escape hatch
for drivers that mishandle sharing, and a profiling mode.

The profiling use follows from the queues. On the shared queue, a layer that
enqueues a kernel returns before the kernel runs, so `--profile` charges it the
enqueue only and every kernel's real cost lands in the `OpenCL queue drain`
line under the table. With private queues, a consumer whose source sits on
another queue calls `TNNetLayer.OpenCLWaitOutputIfAnotherQueue`, which blocks
until that source is done — so the GPU time moves out of the drain and into the
per-layer rows, charged to the layer that waited rather than the layer that
computed. Read the ranking, not the total: the private-queue run is a slower
program than the one you are profiling.

With `--fp32 --gpu`, `--low-memory` (the default) frees the host weights of the
embedding table and the linear layers once they are uploaded, so GPU memory
holds the only copy. The Llama-type models without experts (Llama, Mistral,
Qwen, Gemma up to 3, Phi-3 and others) are read and uploaded in parts: the
table, the LM head, then block after block. Host memory then peaks at about the
largest part (vocabulary x hidden size x 4 bytes for the table or the head) plus
what the program needs anyway. For other models it peaks at about one copy of
the weights. A layer that runs on the CPU, such as the embedding of a
prompt with pictures, reads its weights back from the GPU first and keeps them.
`--max-fast-memory` keeps every host copy: about three times the weights.

When the GPU cannot hold the model or run its first step, for example because
GPU memory runs out, a notice says so and the model is loaded again to run on
the CPU, as with `--cpu`. When an OpenCL call fails later, during a reply, the
reply stops with an error and the program must be started again. `--int8`,
`--int4` and a smaller `--ctx` need less GPU memory.

**int8 + `--gpu`** (both defaults) run together: quantized layers use a
dedicated int8 device forward (`cai_dot_product_int8`) instead of the fp32
cache. The interleaved int8 codes and per-row scales are uploaded **once** as
resident immutable device buffers (quantized layers are inference-only, so
there is no re-upload) and only each step's input travels to the GPU — 1/4 of
the fp32 weight traffic, with the same fused bias/activation tail. So int8
wins on both paths: less host RAM and a faster forward on CPU, less host
*and* device memory plus less weight traffic on GPU.

**Parallel execution (CPU).** One switch, `--serial`, selects between two
forward paths; each path drives *both* levels of parallelism together:

- **Parallel (the default; `--serial` opts out)** runs each token step through
  `TNNet.ComputeParallel`, the dependency-graph scheduler: independent layers —
  e.g. the q/k/v projections off one RMSNorm, or an MHA block's sibling
  attention heads — are computed concurrently by a worker pool, while dependent
  layers still wait for their inputs. The same path also turns on **intra-layer
  threading**: each *large* conv/linear layer (above the ~4M-MAC work
  threshold) additionally splits its own forward across the pool via worker 0;
  smaller layers stay serial because the pool dispatch costs more than it saves.
  Output is bit-identical to the serial loop (only the order *between
  independent layers* changes, and the intra-layer range split preserves the
  per-neuron reduction order). Straight-line graph regions and graphs whose
  parallel gain cannot repay the scheduler overhead fall back to the serial
  loop automatically; `--profile`'s `[sched]` line shows the parallel/serial
  pass split actually achieved. Intra-layer threading is what helps on
  multi-billion-parameter checkpoints whose big projections dominate; on sub-1B
  models no layer crosses the threshold, so it costs nothing.
- **Serial (`--serial`)** runs the classic in-order layer loop through
  `TNNet.ComputeSerial`, fully single-threaded — both layer-graph parallelism
  and intra-layer threading are off.

`--max-threads N` caps the worker pool on the parallel path (`TNNet.MaxThreadNum`,
the inference twin of `TNeuralFit.MaxThreadNum`): the pool is sized
`Min(N, cpu threads)` and each threaded layer splits into that many chunks.
Useful when the machine is shared, or with `--gpu`, where fewer host workers
leave more cores to the OpenCL driver.

Temperature and the penalties run through a
`TNNetLogitsProcessorChain` in the `TGenerationConfig` pipeline order
(penalty -> temperature -> sampler); the effective settings come from the
flag > `generation_config.json` > fallback resolution above (the startup
banner prints what was resolved), and `--greedy` forces plain argmax.
Generation stops on the tokenizer's EOS id, on the chat
format's end-of-turn marker (`<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`,
`<|end|>`, `</s>`, `<｜end▁of▁sentence｜>` — matched as a token-id stop
sequence in the generated region and trimmed from the reply), or at
`--max-new-tokens`.

**KV-cache reuse across turns.** Each turn (a REPL turn, or an HTTP request
that re-sends the conversation) re-renders the whole history, but
its token prefix is almost always identical to what is already resident in
the KV cache (last turn's prompt + reply). The session keeps the cache,
diffs the new prompt against its token ids (`CommonPrefixLen`, or
`MatchPromptAgainstCache` when checkpoints or slots are on), `TruncateTo`s the
divergent tail and prefills only the new tokens — so time-to-first-token
stays roughly flat instead of growing with the transcript. This is correct
regardless of tokenizer round-tripping (the diff always finds the true
shared prefix; `/system` and `/reset` simply diverge earlier and re-prefill
more), and it works the same with the int8 KV cache (truncation only
rewinds the cache length). The live KV cache holds one conversation: a
prompt from another conversation shares only the ids up to where the two
differ (often just the system prompt), and *conversation slots* below keep
other conversations. Truncation applies to pure-attention models
only: a recurrent (SSM/Mamba/RWKV) state cannot be truncated by position.

**Cache checkpoints (hybrid/recurrent models).** A net with recurrent
layers (`qwen3_5`, `qwen3_8`, mamba, ...) splits its state in two halves:
the attention K/V, which `TruncateTo` rewinds by position like on a
pure-attention net, and the recurrent state, a fixed-size summary with no
per-position history. `TChatEngine` therefore keeps a store of up to N
**cache checkpoints** (`--cache-checkpoints N`; `TNNetDecoderStateCheckpoint`:
one copy of every recurrent layer's state and step count, no K/V), each
tagged with the number of tokens fed when it was captured. Captures happen
at the end of the system prompt, of the messages before the last two
(`Msgs[0..High-2]`), of the first half of the messages
(`Msgs[0..High div 2]`), of the last user message, of the prompt and of the
reply, so one turn adds at most six; under `--prefill-window` the
message-boundary captures land on the last window end at or below each
boundary. The `Msgs[0..High-2]` capture covers a client that inserts a
message right before the last one every turn (an agent's knowledge note):
the next prompt diverges where that message was, before the last-user,
prompt-end and reply-end captures. On a thinking template, which renders a
trailing assistant message differently, these two captures land where the
prefix rendered alone stops matching the prompt. The store is sized once at load and a capture allocates
nothing. Each checkpoint also records which token sequence
it belongs to: a 64-bit hash of the ids before its position plus their last
64 ids. One pass over the next prompt finds its common prefix with the cached
ids and every checkpoint whose ids the prompt starts with; the deepest one
that can be resumed is picked (on a net with attention layers it must also
lie within the cached prefix, because a checkpoint holds no K/V), the K/V is
truncated to its position, its recurrent state is put back
(`RestoreStateFrom`) and only the tokens after it are prefilled —
bit-identical to a fresh prefill. So a client that echoes the reply resumes
at the end of the reply, and one that re-renders the assistant turn resumes
at the end of the prompt, or, on a thinking template (Qwen3.5/3.6, which
drops the previous turn's `<think>` block while the generation prompt opened
one), at the end of the previous last user message; a new conversation
with the same system prompt resumes at the end of the system prompt. An edit
deep inside the history resumes at the deepest turn-boundary checkpoint
before the edit.

Retention: a prompt that diverges never frees a checkpoint, so the
checkpoints of another conversation stay in the store. A checkpoint counts as
used in a turn (one request) when that turn captures it or resumes from it; a
checkpoint the prompt merely starts with is not refreshed, so one that is
never resumed ages out. When a capture finds the store full, the checkpoint
unused for the most turns is freed (the shallowest one on a tie). This is
the only eviction rule, and conversation slots follow it too. Each
checkpoint costs the recurrent state only (about 4 MB per GatedDeltaNet
layer on a 27B Qwen3.8, so about 190 MB per checkpoint, 3 GB for N = 16),
held in OpenCL memory under `--gpu` (a capture is a copy between resident
buffers) and in host RAM otherwise; the load notice prints the figure. A
cache checkpoint never copies the attention K/V. `--no-cache-reuse` turns
every route off (use `--stats` to compare: watch `prompt N (reused K, prefix
P of C cached)`, the `resumed from:` line and TTFT).

**Conversation slots (`--kv-slots N`; off by default in ChatTerminal, 4 in
ChatServer).** The live KV cache
and the cache checkpoints serve the conversation the last request belonged
to. When requests alternate between conversations (two clients of
ChatServer, or `/reset` and back), each switch would otherwise re-prefill
everything after the ids the two conversations share. With `--kv-slots N`,
`TChatEngine` keeps up to N other conversations in **conversation slots**:

- *Save.* When a prompt leaves the cached conversation before its end,
  `TChatEngine` first saves that conversation to a slot
  (`SaveLiveConversation`): a session snapshot of its K/V rows and recurrent
  state at the end of its reply (only the rows in use are copied), plus its
  resume points: the end of the system prompt, the end of its last user
  message and the end of its reply (each a position, a 64-bit token-prefix
  hash and the last 64 ids). On a hybrid/recurrent net the slot also keeps
  the recurrent state at the last-user point, captured at the same position
  as the last-user cache checkpoint (under `--prefill-window`, the last
  window end at or below the message end), also with
  `--cache-checkpoints 0`. On such a net the system-prompt point is left out
  (the cache checkpoints cover it), and the last-user point is kept only
  when its recurrent state was captured. `TChatEngine` never saves a
  conversation that keeps growing. If the save fails (out of memory),
  `TChatEngine` prints a notice, the slot stays free, and the request
  continues.
- *Resume.* The same one pass over the prompt that matches the cache
  checkpoints also matches every slot's resume points. A slot point wins
  only when it is deeper than the position the live cache or the matching
  checkpoint would resume from. `TChatEngine` then restores the snapshot,
  truncates the K/V to that point and puts back the recurrent state there,
  and prefills only the tokens after it; at the reply-end point the
  snapshot is used as is (no truncation, no separate recurrent restore). On a
  thinking template the point that matches is the end of the last user
  message, for the reason given under *cache checkpoints* above.
- *Eviction.* When every slot is taken, the slot unused for the most turns
  is freed (the shallowest on a tie); a slot counts as used when a request
  resumes from it or saves it. This is the same rule as the cache
  checkpoints.
- *Memory.* A slot holds one KV cache at its conversation's length (int8
  under `--kv-int8`) in host RAM. On a hybrid/recurrent net it also holds
  one recurrent state (host RAM) and one recurrent state at the last user
  message; the engine holds one more such copy, so N+1 copies in OpenCL
  memory under `--gpu` (about 190 MB each on a 27B Qwen3.8), in host RAM
  otherwise. The
  load notice prints the per-copy size, and `--stats` prints the slots' total
  in host RAM and in OpenCL memory after each turn; size N from those
  figures and the number of conversations you expect to alternate.

Requests still run one at a time; slots change what a request resumes from,
not how many run at once. The slots are covered by the test suite on small
test nets (pure-attention, hybrid and Mamba, with and without
`--prefill-window`, and an OpenCL run). They have not yet been timed on a
real model, and restoring into a prefill twin that runs in its own OpenCL
context is untested.
