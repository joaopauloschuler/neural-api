# Task List — Feature & Enhancement Ideas

## Authorship convention (AI-coded classes)

Every class that was newly added to `neural/neuralnetwork.pas` by Claude
(i.e. not present in the upstream `../neural-master` baseline) carries an
attribution comment as the **last comment line directly above the class
declaration**, written exactly as:

```
  // Coded by Claude (AI).
```

Rules:
- One attribution per **class** (not per method), placed immediately above
  the `TNNet... = class(...)` line, after any `///`/`//` doc comment.
- Use the literal text `// Coded by Claude (AI).` (plain `//`, not `///`,
  trailing period) so it can be audited with
  `grep -c "Coded by Claude" neural/neuralnetwork.pas`.
- Applies only to genuinely **new** classes. Do NOT retrofit it onto
  pre-existing upstream classes that were merely edited.
- Human-authored hand-coding of new classes is no longer the norm here;
  new classes are Claude-authored and should be marked as such.

### Example programs (`examples/**/*.lpr`)

Every example program newly added by Claude (i.e. not present in the
`../neural-master` baseline) carries the attribution `Coded by Claude (AI).`
inserted with a blank-line separator immediately **before the closing `*)`**
of the file's header `(* ... *)` license comment block.

Rules:
- One attribution per file, inside the header comment block (so it never
  affects compilation).
- Applies only to genuinely **new** example `.lpr` files; skip stray
  `backup/` copies. Identify "new" by diffing `find examples -name '*.lpr'`
  against the `../neural-master` baseline.
- Audit with `grep -rl "Coded by Claude" examples --include='*.lpr' | wc -l`.

## DO NOT REINTRODUCE — removed by intent

The following layer types were intentionally removed because they
duplicated the forward pass of existing layers:

- `TNNetBias` — duplicate of `TNNetChannelBias` (forward pass).
- `TNNetLayerScale` (and its alias `TNNetLearnableScale`) — duplicate of
  `TNNetChannelMul` (forward pass).
- `TNNetNeg` — duplicate of `TNNetNegate` (which is itself just
  `TNNetMulByConstant.Create(-1)`). Use `TNNetNegate` for `y = -x`.
- `TNNetGlobalAvgPool` — empty-body subclass of `TNNetAvgChannel`. Use
  `TNNetAvgChannel` for global average pooling.
- `TNNetGlobalMaxPool` — overlapped `TNNetMaxChannel`. Use
  `TNNetMaxChannel` for global max pooling. `TNNetMaxChannel` now does a
  true (x, y)-over-all-positions reduction per depth channel, so it is
  correct on RECTANGULAR (`SizeX <> SizeY`) inputs too — no reason to
  reintroduce this class.
- `TNNetGlobalMinPool` — overlapped `TNNetMinChannel`. Use
  `TNNetMinChannel` for global min pooling. `TNNetMinChannel` is now
  rectangular-correct as well (see `TNNetMaxChannel` above).
- `TNNetThresholdedReLU` — strict subset of `TNNetThreshold`.
  `ThresholdedReLU(x; θ)` is `TNNetThreshold.Create(theta=θ, value=0)`.
  Use `TNNetThreshold` directly.

Do NOT add them back under any name. The minor differences they had
(true-sum vs spatial-mean weight-gradient scaling; constructor-
configurable initial scale) are not worth the code duplication. If a
true-sum gradient or a configurable initial multiplier is genuinely
needed, extend `TNNetChannelBias` / `TNNetChannelMul` with an option
flag instead of forking a new layer class. Any task entry below that
references these removed layers is obsolete and should be ignored
rather than acted on.


## High priority tasks

Entries the owner selected on 2026-11-30, in the owner's order of value to
users (human developers and AI agents). Each subtask is sized for one Opus
agent in one session: it compiles on its own and ends with a named test or a
named Colab measurement passing. Work that needs a GPU, more than 3 GB of RAM
or a real checkpoint runs on Google Colab through `../schu-colab`; the
"Colab procedure" paragraph of GGUF Feature A gives the commands. Python
tools under `tools/` need no approval when they help the Pascal coding.

- [ ] GGUF Feature A — ChatTerminal / ChatServer load a `.gguf` checkpoint
      (plan written 2026-11-30; replaces the old "GGUF import beyond Llama"
      entry together with Feature B below). In this entry "checkpoint file"
      means the `.gguf` on disk and "net" means the loaded `TNNet`; "llama"
      in quotes is a metadata string, Llama builder is
      `BuildLlamaFromTensorReaderWithConfig` (neuralpretrained.pas:24006).
      State of the code, read on branch a20:
      - `TNNetGGUFReader` (neuralgguf.pas:168) decodes F32, F16, Q4_0, Q4_1,
        Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K. It does not decode BF16.
      - `BuildFromGGUFEx` (neuralpretrained.pas:25590) builds `general.
        architecture` "llama", "qwen2", "gemma2". Its only callers are in
        `tests/TestNeuralPretrained.pas`. It has no `pWeightOwner`,
        `pLoRAAdapterDir` or `pOmitLMHead` parameter, and it repeats the
        metadata read and the rename loop of `BuildLlamaFromGGUFEx` (25428).
      - `BuildFromPretrained` (118629) raises without a `config.json`;
        `CreatePretrainedTensorReader` (19064) opens a `.gguf` with
        `TNNetSafeTensorsReader`.
      - `TChatEngine.LoadModel` (neuralchatengine.pas:2099) reads five files
        from `Opt.ModelDir`: `tokenizer.json` (2123, required),
        `tokenizer_config.json` (2164, chat template through
        `DetectChatFormatFromConfigFile`), `config.json` (2189
        `max_position_embeddings`, 2333 `model_type`), `generation_config.json`
        (2755). It calls `BuildFromPretrained` four times (2351, 2376, 2430,
        2439); the last two pass `pWeightOwner` for the prefill twins. EOS is
        `Tokenizer.EosId` (3581); the end-of-turn stop is
        `Tokenizer.Encode(EndOfTurnMarker(ChatFormat))` (2782).
      - GGUF carries the same facts as metadata: `tokenizer.ggml.*`,
        `tokenizer.chat_template`, `<arch>.context_length`,
        `general.architecture`, `general.sampling.{temp,top_k,top_p,min_p,
        penalty_repeat}` (newer files only).
      - Weight modes need no new code path: with `pQuantizeInt8` the Llama
        builder asks the reader for FP32 rows (`LoadTensorRowsFlat`) and
        quantizes each row to int8, whatever the ggml dtype; under `--int4`
        `LoadLlamaLinearWeights` copies Q4_0 tensors as they are
        (`NeuralImportInt4FromQ4_0`) and quantizes the rows of every other
        dtype (`NeuralImportInt4FromRows`). `--kv-int8` acts on the KV cache
        only. So a Q4_K_M checkpoint file under the default `--int8` is
        quantized twice (Q4_K, then int8 per row); GA8 measures what that costs.
      - Never run against a file llama.cpp wrote: every GGUF test reads a file
        from `TNNetGGUFWriter` or from `tools/make_pico_gguf_fixture.py`.
        Suspected defect to settle in GA5: `BuildFromGGUFEx` (25797) calls
        `RegisterRowDeinterleave` on the q/k rows and biases of "qwen2", and
        `SaveLlamaToGGUFEx` permutes them on write, so
        `TestBuildFromGGUFQwen2RoundTrip` passes either way. llama.cpp's
        converter permutes q/k rows only for its `LlamaModel` class
        ("llama"); if that holds for "qwen2", a real Qwen2.5 `.gguf` loads
        with scrambled q/k rows.
      Colab procedure for GA5, GA8, GA9 and every GB subtask (the local box
      has a 3 GB cap and a nearly full disk, so real checkpoints are not
      downloaded to it; `schu-colab guide` prints the rules):
      `schu-colab new NAME --gpu CPU --high-mem` (GA9: `--gpu L4`);
      `schu-colab setup NAME --preset lazarus RECIPE.yaml`, where the subtask
      writes RECIPE.yaml with one `hf:` item per file, e.g. `{repo:
      Qwen/Qwen2.5-0.5B-Instruct-GGUF, file: qwen2.5-0.5b-instruct-q4_0.gguf,
      dest: /content/models/}` (ungated repos only; if a file name below is
      wrong, list the repo and take the same quant type);
      `schu-colab push NAME /home/bpsa/app/neural-api /content/neural-api`;
      build with `schu-colab run NAME --cwd /content/neural-api -- lazbuild -B
      examples/ChatTerminal/ChatTerminal.lpi` and the lazbuild line of
      `tests/run_suite_capped.sh`; long runs through `schu-colab job start` /
      `job wait`; `schu-colab pull` the logs; `schu-colab stop NAME`;
      `schu-colab cost NAME` goes in the report. Subtasks run in this order;
      each ends with lazbuild -B and the default and -dAVX2 suites passing.
  - [ ] GA1. One GGUF-to-Llama-config routine, and the GGUF builders take the
        twin, LoRA and no-head parameters. Build
        `CreateLlamaGGUFReader(FileName; out Config: TLlamaConfig):
        TNNetGGUFReader` in neuralpretrained.pas: it opens the checkpoint
        file, fills `Config` from `<arch>.*`, renames the ggml tensor names to
        the HF names and registers the q/k de-interleave. Move into it the
        bodies of `BuildLlamaFromGGUFEx` (25461-25570) and `BuildFromGGUFEx`
        (25647-25813), which are near copies; "llama" becomes one more
        `Arch` case (default `rms_norm_eps` 1e-5, `rope.scaling.type`
        handling kept). Both builders then call it and
        `BuildLlamaFromTensorReaderWithConfig`. Add `pWeightOwner`,
        `pLoRAAdapterDir`, `pOmitLMHead` to `BuildFromGGUFEx`, with the
        meaning they have in `BuildFromPretrained` (118901-118908): a
        borrowing build passes a nil reader, a LoRA build wraps the reader in
        `TNNetLoRAMergeReader`. Tests in TestNeuralPretrained.pas: the
        existing GGUF tests unchanged; new `TestBuildFromGGUFWeightOwnerTwin`
        (width-4 net borrowing from a width-1 net of `tiny_llama_q8.gguf`
        gives logits bit-equal to a width-4 net built alone, and
        `CountWeights` of the twin is what the safetensors twin test expects)
        and `TestBuildFromGGUFOmitLMHead` (output depth = hidden size, equal
        to the final-norm output of the full net). Depends on: nothing.
  - [ ] GA2. `BuildFromPretrained` and `CreatePretrainedTensorReader` accept a
        `.gguf`. Add `ResolvePretrainedGGUFFile(const Path: string; out
        GGUFFile: string): boolean` (true for a `.gguf` file, and for a
        directory that holds no `config.json` and exactly one `*.gguf`; a
        directory with several raises `EPretrainedImportError` listing them).
        `BuildFromPretrained` (118667) calls it before the `config.json`
        check and returns `BuildFromGGUFEx(GGUFFile, ...)` with all its
        parameters; `ConfigFileName` given with a `.gguf` raises.
        `CreatePretrainedTensorReader` (19064) returns a `TNNetGGUFReader` for
        the `.gguf` extension (ggml tensor names, no renaming). Update the
        `BuildFromPretrained` declaration comment (18460). Tests:
        `TestBuildFromPretrainedGGUFRoute` (file path and one-file directory
        give logits bit-equal to `BuildFromGGUFEx`; `pWeightOwner` reaches the
        GGUF builder) and `TestBuildFromPretrainedGGUFAmbiguousDir`. Depends
        on GA1.
  - [ ] GA3. `LoadFromGGUF` "gpt2" path reads `tokenizer.ggml.pre`.
        neuralhftokenizer.pas:3130-3172 sets `FSplitPreTok` with
        `FSplitDigitsMax := 3` for every file. Map the string onto the
        fields the `tokenizer.json` loader already sets (1980-2125):
        "qwen2" -> Split with `FSplitDigitsMax := 1`; "llama-bpe" (also
        "llama3", "llama-v3") -> Split with 3; "smollm" -> `FDigitsPreTok` +
        `FDigitsIndividual` + ByteLevel regex; "default" and "gpt-2" ->
        ByteLevel regex only; absent key -> today's behaviour; any other
        value raises EHFTokenizerError naming it. Token types: 3 (CONTROL)
        stays `Special := true`; 4 (USER_DEFINED) becomes an added token with
        `Special := false`, because `GenerateFromIds` decodes with
        `SkipSpecialTokens=true` (3601) and would drop e.g. Qwen3's `<think>`.
        `SaveTokenizerToGGUF` (3183) writes the matching `tokenizer.ggml.pre`.
        Tests in TestNeuralHFTokenizer.pas: `TestLoadFromGGUFGpt2PreTokNames`
        writes `tiny_bpe_split_qwen2_tokenizer.json`,
        `tiny_bpe_split_cl100k_tokenizer.json` and
        `tiny_bpe_digits_bytelevel_tokenizer.json` through
        `WriteTokenizerGGUFFromJSON` (1791, extended with the `pre` string)
        and asserts ids equal to `LoadFromFile` on the texts of
        `hf_tokenizer_cases.json`; `TestLoadFromGGUFUnknownPreTokRaises`.
        Depends on: nothing.
  - [ ] GA4. `LoadFromGGUF` "llama" path tokenizes as SentencePiece BPE.
        neuralhftokenizer.pas:3083 sets `FUnigram := true` for every "llama"
        file. llama.cpp writes "llama" for SentencePiece vocabularies and
        tokenizes them by merging the highest-score adjacent pair; TinyLlama,
        Mistral and Gemma `.model` files are BPE-type. llama.cpp names Unigram
        vocabularies "t5". Change: "llama" calls `ReconstructBPEMerges` (the
        routine `LoadSentencePieceModel` uses for `model_type = 2`, line
        2984) and keeps metaspace + byte fallback; "t5" takes today's Unigram
        code; `SaveTokenizerToGGUF` writes "t5" for a Unigram tokenizer. Read
        `tokenizer.ggml.add_space_prefix` (false -> `FMSPrependScheme` not
        'always'). Tests: `TestLoadFromGGUFLlamaRoundTrip` (1905) moves to
        "t5"; new `TestLoadFromGGUFLlamaSentencePieceBPE` writes
        `tiny_bpe_metaspace_tokenizer.json` as "llama" with scores and asserts
        ids equal to `LoadFromFile` on the `metaspace` group of
        `hf_tokenizer_cases.json`.
        Open question the Colab run of GA5 answers: whether the
        `ReconstructBPEMerges` order equals llama.cpp's score order on a real
        vocabulary. The "t5" branch made here does not apply a charsmap;
        PC7 of the "SentencePiece `precompiled_charsmap`" entry (under
        Bugs) adds that. Depends on: nothing.
  - [ ] GA5. Real checkpoint files against their safetensors original (Colab,
        CPU High-RAM). Add to TestNeuralPretrained.pas one opt-in test,
        `TestGGUFRealCheckpointAgainstSafeTensors`, skipped unless
        `NEURAL_GGUF_FILE` and `NEURAL_GGUF_REFERENCE_DIR` are set (the
        `NEURAL_KOKORO82M_DIR` pattern, line 26464). It asserts: (a) every
        field of the `TLlamaConfig` from `CreateLlamaGGUFReader` equals the one
        from `ReadLlamaConfigFromJSONFile`, except `MaxPositions` when the
        file states another context; (b) `LoadFromGGUF` ids equal
        `LoadFromFile(tokenizer.json)` ids on every text of
        `hf_tokenizer_cases.json`; (c) `BuildFromPretrained` on both, FP32,
        64 fixed ids: for an F32/F16 file the argmax is equal at all 64
        positions and max |logit difference| < 0.05; for a quantized file the
        argmax is equal at >= 58 of 64 positions. Run it on: Qwen/Qwen2.5-
        0.5B-Instruct-GGUF `qwen2.5-0.5b-instruct-{fp16,q8_0,q4_0,q4_k_m}.gguf`
        vs Qwen/Qwen2.5-0.5B-Instruct; bartowski/SmolLM2-135M-Instruct-GGUF
        `SmolLM2-135M-Instruct-{f16,Q4_K_M}.gguf` vs HuggingFaceTB/SmolLM2-
        135M-Instruct ("llama" architecture, "smollm" pre-tokenizer);
        TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF
        `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` vs TinyLlama/TinyLlama-1.1B-
        Chat-v1.0 (SentencePiece "llama" tokenizer); bartowski/gemma-2-2b-it-
        GGUF `gemma-2-2b-it-Q4_K_M.gguf` vs unsloth/gemma-2-2b-it (closes the
        old "cross-tool gemma2 parity" item). Fix what fails, in this order
        of likelihood: the "qwen2" de-interleave (remove it in
        `CreateLlamaGGUFReader` and the permutation in `SaveLlamaToGGUFEx`'s
        `WriteQKMatrix`/`WriteQKBias` for "qwen2" together, so
        `TestBuildFromGGUFQwen2RoundTrip` still passes); metadata keys the
        gemma2 branch guesses (`attention.query_pre_attn_scalar`, 25734); a
        BF16 tensor (add `GGML_TYPE_BF16 = 30` to `DecodeGGMLSpan` through
        `TNNetVolume.DecodeBF16`). The subtask ends when all eight files pass
        (a)-(c). Depends on GA1-GA4.
  - [ ] GA6. `TChatEngine.LoadModel` loads a `.gguf`. Add to
        neuralchatengine.pas `ReadGGUFChatSettings(const GGUFFile: string):
        TGGUFChatSettings` (architecture, context length, chat template text,
        `TGenConfigDefaults`), one `TNNetGGUFReader` open. In `LoadModel`
        call `ResolvePretrainedGGUFFile(Opt.ModelDir, ...)` first; when it
        returns true: `Tokenizer.LoadFromGGUF` replaces the `tokenizer.json`
        requirement (2123-2134); `ChatFormat := DetectChatFormat(template)`
        (neuralchat.pas:467) replaces `DetectChatFormatFromConfigFile`;
        `<arch>.context_length` replaces `ReadConfigInt` (2189); `ModelType`
        comes from the `Config.ModelType` the builder returns, so
        `PretrainedModelTypeCanBuildWeightTwin(ModelType)` (2362) stays true and
        the prefill twins borrow. The four `BuildFromPretrained` calls stay as
        they are (GA2 routes them). `ReadModelType` and `ReadConfigInt` keep
        their JSON-only job; do not add a second code path inside them. Also
        ChatServer.lpr:1178 reads `config.json` for the decision-adapter width
        check: use `CreateLlamaGGUFReader` there for a `.gguf`. Fixture:
        extend `tools/make_pico_gguf_fixture.py` to write
        `tests/fixtures/tiny_llama_chat.gguf` (the `tiny_llama_q8` weights as
        Q8_0, a "gpt2" tokenizer block from
        `tiny_bpe_split_qwen2_tokenizer.json`, a ChatML
        `tokenizer.chat_template`, `llama.context_length` 64). Test
        `TestChatEngineLoadsGGUF` (next to `TestLlamaChatInt4RowImport`,
        8749): `LoadModel` succeeds with the file path as `ModelDir`;
        `ChatFormat = cfChatML`; `Opt.CtxLen = 64`; `--greedy --fp32` ids
        equal those of the same weights loaded from a `MakeChatModelDir`
        directory; `--prefill-window 4` gives the same ids and the notice
        "sharing the loaded weights"; `--int4` on a Q4_0 copy of the fixture
        reports direct-loaded layers. Depends on GA1-GA4.
  - [ ] GA7. Sampling defaults, notices and docs for a `.gguf`. `GenCfg` (2755)
        comes from `ReadGGUFChatSettings`: `general.sampling.temp`, `top_k`,
        `top_p`, `penalty_repeat` fill `TGenConfigDefaults`; a file without
        them leaves `Found = false` and `ApplySamplingDefaults` uses the
        built-in fallback; the sampling notice (2774-2777) names
        "GGUF metadata" instead of `generation_config.json`. One notice per
        load states the ggml dtype counts of the weight tensors and what the
        chosen weight mode does to them (e.g. "Q4_K x 168: dequantized, then
        int8 per row"). Rewrite examples/ChatTerminal/README.md:28-41 (move
        `.gguf` out of "planned (coded)", list the three architectures and
        the tested files of GA5), the `--int4` row (README.md:165), and the
        ChatTerminal.md / ChatServer.md model-path text; `PrintChatOptionsHelp`
        (617) says `<model-dir>` may be a `.gguf` file. Tests:
        `TestChatEngineGGUFSamplingDefaults` (fixture variant with
        `general.sampling.top_k = 7`: `Opt.TopK = 7` without a flag, flag
        wins when given) and the dtype notice text in
        `TestChatEngineLoadsGGUF`. Depends on GA6.
  - [ ] GA8. ChatTerminal against llama.cpp on the same checkpoint file
        (Colab, CPU High-RAM). On the VM `pip install llama-cpp-python`; a
        short Python script (new, `tools/gguf_llamacpp_reference.py`) loads
        the `.gguf`, renders one fixed two-message chat with the file's own
        template, and writes prompt ids and 32 greedy ids as JSON. New opt-in
        test `TestGGUFChatAgainstLlamaCpp` (`NEURAL_GGUF_FILE`,
        `NEURAL_GGUF_LLAMACPP_REF`): `TChatEngine` with `--greedy --fp32`
        produces the same prompt ids, and the same first 16 generated ids.
        Files: the Q4_K_M files of GA5 for Qwen2.5-0.5B, SmolLM2-135M,
        TinyLlama-1.1B, gemma-2-2b-it. Then measure with `ChatTerminal
        FILE.gguf --greedy --stats -p "..." --max-new-tokens 128` on
        `qwen2.5-0.5b-instruct-q4_k_m.gguf` and `-q4_0.gguf` under `--fp32`,
        `--int8`, `--int4`: decode tok/s, peak RSS (`/usr/bin/time -v`), and
        how many of the 128 ids equal the `--fp32` ids. Acceptance: the id
        test passes on all four files; the README gets the 3x2 table; the
        `--int4` run on the Q4_0 file reports every projection layer as
        loaded directly from the Q4_0 blocks. Record llama.cpp's tok/s on the
        same VM next to it. Depends on GA5-GA7.
  - [ ] GA9. `--gpu` with a `.gguf` (Colab, L4). `ChatTerminal
        qwen2.5-0.5b-instruct-q4_k_m.gguf --gpu --greedy --stats`, default
        `--int8` and `--int4`, against the same flags with `--cpu`.
        Acceptance: the first 32 generated ids are equal between `--gpu` and
        `--cpu` in each weight mode, and decode tok/s for the four runs is in
        the README table of GA8. No code change is expected; a difference is
        a defect to fix in this subtask. Depends on GA8.

- [ ] GGUF Feature B — more `general.architecture` values in the GGUF builder
      (plan written 2026-11-30). `BuildFromGGUFEx` (neuralpretrained.pas:
      25639) raises for everything except "llama", "qwen2", "gemma2". Rule
      for this list: an architecture gets a subtask when
      `ReadLlamaConfigFromJSONFile` (20171) and the Llama builder already
      build it from safetensors, so the work is a metadata-to-`TLlamaConfig`
      mapping and a tensor rename inside `CreateLlamaGGUFReader` (GA1).
      Feature B therefore starts after GA1 and uses the opt-in test of GA5;
      it does not need GA6-GA9. Every subtask has the same three parts.
      (1) Pico: extend `tools/make_pico_gguf_fixture.py` to convert the
      existing `tests/fixtures/tiny_<family>.safetensors` into
      `tiny_<family>_f32.gguf` with llama.cpp's tensor names and metadata
      keys; new test `TestBuildFromGGUF<Family>LogitParity`: logits within
      1e-4 of the safetensors build of the same fixture. (2) The mapping.
      Take the family flags from the `ReadLlamaConfigFromJSONFile` branch of
      that family; where the same flag block is needed twice, move it into a
      routine both call instead of copying it. (3) Colab, CPU High-RAM
      (procedure in Feature A): `pip install gguf` and `gguf-dump` on the
      real file first, to confirm key and tensor names before coding against
      them; then `TestGGUFRealCheckpointAgainstSafeTensors` (a)-(c) on the
      named file, which is the number that ends the subtask. Add the
      architecture to the error text at 25640 and to the README list.
      `SaveLlamaToGGUFEx` is not extended here. Whether llama.cpp permutes
      q/k rows for an architecture follows from GA5: its converter permutes
      for "llama" only, as far as this plan could establish.
  - [ ] GB1. "qwen3". Flags: `QKNorm`, `QKVBias` false, `HeadDim` from
        `qwen3.attention.key_length` (Qwen3-0.6B: 128 with hidden 1024).
        Renames: `blk.N.attn_q_norm.weight` / `attn_k_norm.weight` ->
        `self_attn.q_norm.weight` / `k_norm.weight` (read at 24978-25002).
        Fixture `tiny_qwen3`. Real file: unsloth/Qwen3-0.6B-GGUF
        `Qwen3-0.6B-Q4_K_M.gguf` and the F16 file vs unsloth/Qwen3-0.6B.
        Chat format detection is already `cfQwen` / `cfChatML`. Depends on
        GA1, GA5.
  - [ ] GB2. "gemma" (Gemma 1). The "gemma2" branch without `SandwichNorm`,
        `AltSlidingWindow`, the query scalar and the soft-caps: `GegluFFN`,
        `RMSNormAddOne`, `EmbedScale = sqrt(hidden)`. Fixture `tiny_gemma`.
        Real file: a `gemma-1.1-2b-it` Q4_K_M from an ungated mirror (e.g.
        bartowski or lmstudio-community; confirm the repo exists) vs the
        matching ungated safetensors mirror. Depends on GA1, GA5.
  - [ ] GB3. "gemma3" (text weights; HF model_type `gemma3_text`). The
        "gemma2" flags with the soft-caps off, plus `QKNorm` (same renames as
        GB1), `SlidingWindowPattern` from `gemma3.attention.
        sliding_window_pattern` (default 6), `RopeLocalTheta` from
        `gemma3.rope.freq_base_swa` (default 10000), `RopeTheta` default 1e6.
        Set `Config.ModelType := 'gemma3_text'` so
        `PretrainedModelTypeUsesLlamaBuilderDirectly` accepts it. Fixture
        `tiny_gemma3`. Real file: unsloth/gemma-3-1b-it-GGUF
        `gemma-3-1b-it-Q4_K_M.gguf` vs unsloth/gemma-3-1b-it. The 4B and
        larger files keep the vision tower in a separate mmproj file, which
        this subtask ignores. Depends on GB1.
  - [ ] GB4. "phi3". Flags: `FusedQKVGateUp`, `PartialRotaryFactor` from
        `phi3.rope.dimension_count / head_dim`, `SlidingWindow` from
        `phi3.attention.sliding_window`, `rms_norm_eps` default 1e-5.
        Renames: `blk.N.attn_qkv.weight` -> `self_attn.qkv_proj.weight`
        (24880) and `blk.N.ffn_up.weight` -> `mlp.gate_up_proj.weight`
        (25332; llama.cpp stores the fused gate|up under `ffn_up` and writes
        no `ffn_gate`). A file with `phi3.rope.scaling.attn_factor` or
        `rope_factors_long` tensors (the 128k checkpoints) follows whatever
        `ReadLlamaConfigFromJSONFile` does for "longrope" today. Fixture
        `tiny_phi3`. Real file: microsoft/Phi-3-mini-4k-instruct-gguf
        `Phi-3-mini-4k-instruct-q4.gguf` (2.2 GB) vs microsoft/Phi-3-mini-4k-
        instruct. Depends on GA1, GA5.
  - [ ] GB5. "olmo2". Flags: `PostNormReordered`, `QKNormFullWidth`.
        Renames: `blk.N.post_attention_norm.weight` ->
        `post_attention_layernorm.weight`, `blk.N.post_ffw_norm.weight` ->
        `post_feedforward_layernorm.weight`, q/k norms as GB1; no
        `attn_norm` / `ffn_norm`. Fixture `tiny_olmo2`. Real file: a Q4_K_M
        of allenai/OLMo-2-0425-1B from an ungated GGUF repo (confirm its
        name) vs allenai/OLMo-2-0425-1B. Depends on GB1.
  - [ ] GB6. "granite" (dense). The "llama" mapping plus four scalars:
        `granite.attention.scale` -> `AttentionMultiplier`,
        `granite.embedding_scale` -> `EmbeddingMultiplier`,
        `granite.residual_scale` -> `ResidualMultiplier`,
        `granite.logit_scale` -> `LogitsScaling`. Fixture `tiny_granite`.
        Real file: ibm-granite/granite-3.3-2b-instruct-GGUF Q4_K_M vs
        ibm-granite/granite-3.3-2b-instruct. Depends on GA1, GA5.
  - [ ] GB7. Chat formats for the new architectures (Colab, CPU High-RAM).
        `TestGGUFChatAgainstLlamaCpp` (GA8) on the real files of GB1, GB3,
        GB4: same prompt ids, same first 16 greedy ids. Fixes land in
        `DetectChatFormat` or the renderer of that format in neuralchat.pas.
        Depends on GA8, GB1, GB3, GB4.
  - Out of scope here, with the reason:
    - Qwen2 sliding-window attention: `ReadLlamaConfigFromJSONFile` rejects
      `use_sliding_window` for safetensors too, so no builder exists.
    - MoE files ("llama" with `blk.N.ffn_gate_inp` / `ffn_*_exps` slabs for
      Mixtral, "qwen3moe", "granitemoe", "olmoe"): the builders exist, but
      llama.cpp stacks the experts into 3-D slabs under other names and the
      smallest real Mixtral file is about 26 GB. Open one subtask per
      architecture after GB1-GB6, starting with the smallest real file.
    - "qwen35" / "qwen35moe" (the Qwen3.5/3.6 hybrid, HF `qwen3_5`):
      llama.cpp lists both names; this plan did not establish its tensor
      names for the gated-DeltaNet layers. Open question: run `gguf-dump` on
      one real file in the GB1 Colab session and record the names here.
      Image input for these checkpoints is planned from the safetensors
      directory only (entry "Image input for ChatTerminal / ChatServer",
      VI1-VI14); llama.cpp keeps the tower in a separate mmproj file.
    - "starcoder2", "gpt2", "phi2", "falcon", "mamba", "rwkv6",
      "deepseek2", "command-r", "t5", "bert": their safetensors builders
      take a file name and build outside the Llama builder
      (`BuildStarCoder2FromSafeTensorsWithConfig` 29637 etc.), so each first
      needs a builder that accepts an open reader. Not planned. For
      "deepseek2" the safetensors side is the entry "DeepSeek-V3-family
      import" (DV1-DV8) below; it adds no GGUF path.
    - "bitnet": the real files use ggml dtype I2_S, which `TNNetGGUFReader`
      does not decode (see the BitNet entry below).
    - "glm4", "minicpm", "smollm3", "gemma3n", "lfm2": not examined.

- [ ] Image input for ChatTerminal / ChatServer on the multimodal Qwen3.5 /
      Qwen3.6 / Qwen3.8 checkpoints (`Qwen3_5ForConditionalGeneration`,
      model_type `qwen3_5`; plan rewritten 2026-11-30, it replaces the five
      unnumbered pieces this entry held). Terms used here: "checkpoint" is the
      model directory on disk and "cache checkpoint" is a
      `TNNetDecoderStateCheckpoint` of `TChatEngine`; "text net" is the loaded
      language `TNNet`; "tower" is a `TQwen3VLVisionTower`; a "row" is one
      position of the prompt sequence, either a token id or one merged image
      embedding (an "image row"); "rope position" is the value an M-RoPE
      layer rotates a row by. Reference: transformers 5.17
      `models/qwen3_5/modeling_qwen3_5.py`, `models/qwen3_vl/
      processing_qwen3_vl.py`, `models/qwen2_vl/image_processing_pil_qwen2_vl.py`
      (installed in the `~/x` venv; line numbers below are of that copy).
      State of the code, read on branch a20:
      - Tower. `TQwen3VLVisionTower` (neuralpretrained.pas:9291, body 115639)
        holds FP32 weights in a one-merge-group net and builds a grid-sized
        net per image size (`PrepareNet` 115736). `Qwen3_5VisionModel`
        (modeling_qwen3_5.py:1124) is the same graph without DeepStack
        mergers, and `LoadQwen3VLVisionTowerWeights` (115558) already counts
        tensors for an empty DeepStack list. Two things stop it loading a
        qwen3_5 checkpoint: `ReadQwen3VLConfigFromJSONFile` (108555) raises
        unless model_type is `qwen3_vl`, and `ReadQwen3VLVisionConfig`
        (108502) fills `DeepStackIndexes` with (8, 16, 24) when the key is
        absent, which is the qwen3_5 case. The tower runs on the CPU only:
        `TQwenImage21Pipeline` (117868-117891) never arms it in an OpenCL
        context, so no OpenCL path for the tower exists to reuse.
      - Preprocessing. `Qwen3VLSmartResize` (115123), `Qwen3VLPreprocessImage`
        (115180) and `ReadQwen3VLImageProcessorConfig` (115044) implement
        `Qwen2VLImageProcessorPil`, except that `Qwen3VLPreprocessImage`
        raises when the image is not already at the resized size.
        `ResizeImagePIL` (neuralimageresize.pas:25, `irfBicubic`,
        `RoundToBytes`) is PIL's 8-bit bicubic resize, the processor's
        `resample`. Image rows of an H x W image: `Qwen3VLSmartResize(H, W,
        PatchSize * MergeSize, MinPixels, MaxPixels)` gives H' x W', the
        patch grid is (H' / PatchSize) x (W' / PatchSize), and
        `Qwen3VLImageSlotCount` (108697) returns grid area / MergeSize^2 (with
        the config defaults 16 and 2: H' * W' / 1024 rows).
      - Image decoding. `LoadImageFromFileIntoVolume` (neuraldatasets.pas:2974)
        decodes BMP, PCX, JPEG, PNG, GIF, PNM, PSD, TGA and TIFF through
        FPImage, from a file name only. No routine decodes from a stream, and
        there is no WebP reader.
      - Text net. `BuildLlamaFromTensorReaderWithConfig` skips `model.visual.*`
        and `mtp.*` in its unexpected-tensor check (25387-25393; line 22500 is
        the LoRA merge reader refusing an adapter that targets them). The
        qwen3_5 branch of `ReadLlamaConfigFromJSONFile` (20569-20630) reads
        neither `mrope_section` nor `mrope_interleaved` and leaves
        `MRoPEEnabled` false. If a caller set `MRoPEEnabled` today, the raise
        "M-RoPE has no partial rotary" (`CreateRoPELayerForConfig`, 20153)
        would not fire: `LlamaAttnHoistPlan` (23953) sends M-RoPE with
        partial rotary to the per-head split/concat path (24465-24610), which
        builds a depth-64 M-RoPE layer per head and gives up
        `TNNetFusedSDPA`. `TNNetMRotaryEmbedding` (neuralnetwork.pas:9681)
        takes no `pRotaryTileDims`, raises when no positions are set
        (58816), and its OpenCL forward writes a host-built angle table on
        every position change (58636).
      - Rope positions (`get_rope_index`, modeling_qwen3_5.py:1378). Text
        rows advance one position each, equal on the three axes. An image
        whose merged grid is h x w and whose first row falls at position p
        gives its row (r, c) the triple (p, p + r, p + c); the row after the
        image is at p + max(h, w). `BuildQwen2VLMRoPEPositionIds`
        (neuralpretrained.pas:108368, the N-image overload) computes exactly
        this. A text row after the images therefore sits at its row index
        plus the sum of (max(h, w) - h * w) over the images before it; HF
        keeps that sum as `rope_deltas` for the decode steps (1544).
        `TNNetStreamingDecoder.StepForward` (neuraldecode.pas:6329) writes
        its `AbsPos` argument to the position layers only (the KV cache
        length is separate), so a caller may pass a rope position there.
      - Splice. `LlavaAssembleEmbeddings` (107384) copies rows out of the
        FP32 embedding table for one whole sequence and one image, and its
        callers then run `Layers[i].Compute` in a loop; it does not fit a
        streamed window. The code to reuse is the Qwen3-VL one:
        `Qwen3VLExpandImagePads` (108707) and the sequence inside
        `Qwen3VLEncodeHiddenStatesWithImages` (108883-108895): `Compute` to
        layer 1, overwrite the image rows of the embedding output,
        `MarkOutputWrittenOnRAM`, `ComputeFromFilledInput(2, ...)`.
      - `TChatEngine` (neuralchatengine.pas:316) identifies a prompt by its
        integer ids everywhere: `CachedTokens`, `CommonPrefixLen`,
        `TokenPrefixHash` (1250), `TTokenPrefixGuard`, the cache checkpoints
        (`CheckpointInfo`) and the conversation slots (`TCacheResumePoint`).
        `FeedPrefillLadder` (2029) writes ids into the window volumes and
        passes the row index as `AbsPos`; the decode loop does the same
        (3544-3546). `ChatReply` (2790) and `RenderMessagePrefix` (2857) both
        encode through `EncodeChat`. qwen3_5 is a hybrid (recurrent
        gated-DeltaNet layers), so it resumes from cache checkpoints and
        slots, not from an arbitrary prefix, and re-feeds image rows often.
      - Chat template (tests/fixtures/qwen3_5_chat_template.jinja:8-18, same
        in the qwen3_8 file): an image content part renders as
        `<|vision_start|><|image_pad|><|vision_end|>` with no separator
        before the next part; `Qwen3VLProcessor.replace_image_token` then
        repeats `<|image_pad|>` once per image row. `RenderChatMLCore`
        (neuralchat.pas:761) takes `TChatMessage.Content` as one string.
      - ChatServer. `ContentNodeToText` (ChatServer.lpr:196) rejects every
        part that is not `text`, and `--selftest` asserts it (1746-1752). The
        program links `fphttpserver` only; `neuralhfhub.pas:116` shows
        `fphttpclient` + `opensslsockets` already work in this repository.
      Design decisions the subtasks share:
      - An image row enters the engine's id arrays as a negative row key
        derived from a hash of the image, so `CachedTokens`, the prefix hash,
        the guard, the cache checkpoints and the slots keep working on
        integers without change, and two different images never compare
        equal.
      - The text net of a vision-enabled engine is built with
        `TNNetInterleavedMRotaryEmbedding` layers in place of
        `TNNetRotaryEmbedding`. With no 3-D positions set, the M-RoPE layer
        rotates by row index + `PositionOffset`, which is the parent's
        result bit for bit, so text windows keep using `StepForward`.
      - `TChatEngine` creates the tower on the first image, not in
        `LoadModel`.
      - Until VI12, `--gpu` leaves vision off (plain RoPE build, a notice,
        images refused), so the CPU path is complete before any OpenCL work.
      Colab subtasks (VI10, VI11, VI13) follow the "Colab procedure"
      paragraph of GGUF Feature A above. What differs: the `hf:` items fetch
      the whole `Qwen/Qwen3.5-0.8B` repository into `/content/models/
      Qwen3.5-0.8B/`; the VM also needs `pip install -U transformers torch
      pillow` for the reference (transformers >= 5.17, the first with
      `qwen3_5`); test images are PNG files written by the reference script
      (FPImage's JPEG decoder is not bit-equal to libjpeg, and PNG is
      lossless). Subtasks run in this order; each ends with lazbuild -B and
      the default and -dAVX2 suites passing, plus the PoCL suite when the
      subtask touches OpenCL code.
  - [ ] VI1. qwen3_5 multimodal config and tower from a pico checkpoint.
        (a) `ReadQwen3VLVisionConfig` (108502) takes the family's default
        DeepStack list as a parameter, and `ReadQwen3VLConfigFromJSONFile`
        (108555) accepts `qwen3_5` and `qwen3_5_moe` beside `qwen3_vl`,
        passing an empty default for the two new types. (b) Move the
        `mrope_section` read of the qwen3_vl branch (20450-20496) into one
        routine and call it from the qwen3_5 branch (20569) too: sections
        from `rope_parameters.mrope_section` (transformers default
        [11, 11, 10]), `MRoPEInterleaved` from `mrope_interleaved`, and the
        check becomes 2 * section sum = rotary dims (`Trunc(HeadDim *
        PartialRotaryFactor)`), not head_dim. `MRoPEEnabled` stays false, so
        no existing build changes. (c) New `tools/qwen3_5_vl_tiny_fixture.py`
        (the pattern of `tools/qwen3_5_tiny_fixture.py` and
        `tools/make_pico_qwen3vl_image_text_fixture.py`; run under `ulimit -v
        2097152` in the `~/x` venv): a random
        `Qwen3_5ForConditionalGeneration` with a real tower (depth 2, hidden
        16, 2 heads, patch 16, merge 2, `out_hidden_size` = text hidden) and
        a text decoder whose rotary dims hold at least 4 pairs (e.g.
        head_dim 32, factor 0.25, `mrope_section` [2, 1, 1]); vocabulary =
        the 400 entries of `tiny_bpe_split_qwen35_tokenizer.json` plus
        `<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>`. It writes
        `tests/fixtures/tiny_qwen3_5_vl.safetensors`, `_config.json`,
        `_preprocessor_config.json`, `_tokenizer.json`, and
        `tiny_qwen3_5_vl_io.json` holding, in float64, for the cases "one
        image", "two images" and "text only": the expanded ids,
        `image_grid_thw`, the (3, L) positions, each image's
        `pooler_output`, the (L, vocab) logits, and 8 greedy ids from
        `generate`. Tests in TestNeuralPretrained.pas (next to
        `TestQwen3VLVisionConfig`, 1274): `TestQwen35VLConfig` (sections,
        `ImageTokenId`, `Vision` fields, `Length(DeepStackIndexes) = 0`; the
        `tiny_qwenimage21` config still yields its DeepStack list) and
        `TestQwen35VLVisionTowerParity` (`TQwen3VLVisionTower.
        CreateFromReader` on the pico, prefix `model.visual.`: `Merged`
        within 1e-4 of `pooler_output` for every fixture image). Depends on:
        nothing.
  - [ ] VI2. The image processor resizes. Add to neuralpretrained.pas
        `Qwen3VLResizeImageForProcessor(Image: TNNetVolume; const Processor:
        TQwen3VLImageProcessorConfig; Resized: TNNetVolume)`: a (W, H, 3)
        image in 0..255 to the `Qwen3VLSmartResize` size through
        `ResizeImagePIL(..., irfBicubic, {RoundToBytes=}true)`, a copy when
        the size already fits. `Qwen3VLPreprocessImage` keeps raising on a
        size mismatch (`TQwenImage21Pipeline` resizes on its own and relies
        on it); add `TQwen3VLVisionTower.EncodeResized(Image, Merged)` that
        calls the new routine and then `Encode`. Extend the VI1 tool with
        three images that need a resize (one below `min_pixels`, one above a
        `max_pixels` the fixture preprocessor config sets low, one whose
        sides are not multiples of 32) and their `Qwen2VLImageProcessorPil`
        `pixel_values` and `image_grid_thw`. Test
        `TestQwen3VLPreprocessResizeParity` (next to
        `TestQwen3VLVisionPreprocessParity`, 39634): grids equal and patch
        rows within 1e-5 of `pixel_values`. Depends on VI1.
  - [ ] VI3. `TNNetMRotaryEmbedding` takes partial rotary and runs without
        3-D positions. In neuralnetwork.pas: (a) `Create` (9716, body 58552)
        gains `pRotaryTileDims: integer = 0`, passed to the inherited
        constructor, which already zeroes the pass-through thetas
        (`BuildThetaCache`, 58300); it requires `pRotaryHeadDim > 0`, and the
        section-sum check (58566) compares against `pRotaryTileDims` when it
        is set. `BuildPairSections` (58741 and the interleaved override
        58756) sizes `FPairSection` to the tile's pair count and gives the
        pass-through pairs section 0; the `Compute` check at 58823 follows.
        The two layer factories (146684-146685, 147147-147148) pass
        `St[7]`. (b) New `ClearPositions()`; with no positions set,
        `Compute` (58853), `Backpropagate` (58906) and `ComputeOpenCL`
        (58683) use the row index on all three axes instead of raising. A
        non-empty position set of the wrong length still raises. Tests in
        tests/TestNeuralNumerical.pas next to `TestMRoPETiledMatchesPerHead`
        (2075): `TestMRoPEPartialRotaryMatchesPerHead` (one tiled layer with
        head dim 16, rotary dims 8, distinct T/H/W positions, equals bit for
        bit the per-head [M-RoPE over the 8-wide slice | pass-through]
        wiring, for the contiguous and the interleaved class, forward and
        backward) and `TestMRoPEWithoutPositionsEqualsRoPE` (same
        constructor arguments, no positions, `PositionOffset` 5: output
        bit-equal to `TNNetRotaryEmbedding`, full and partial rotary).
        Depends on: nothing.
  - [ ] VI4. The Llama builder builds qwen3_5 with M-RoPE on the fused path.
        `CreateRoPELayerForConfig` (20142): delete the raise at 20152-20153
        and pass `pRotaryTileDims` to both M-RoPE constructors.
        `LlamaAttnHoistPlan` (23942): `PerHeadOnly` no longer includes
        `Config.MRoPEEnabled and not FullRotary`. `BuildFromPretrained`
        (declaration 18505, body 118629) gains `pImageInput: boolean =
        false` with the meaning it has in
        `BuildQwen3VLTextEncoderFromSafeTensors` (108594-108601): in the
        Llama branch (118898) it sets `MRoPEEnabled` and raises when the
        config has no M-RoPE sections; every other branch raises when it is
        true; a borrowing build (`pWeightOwner`) must match its owner. Tests
        in TestNeuralPretrained.pas next to `TestQwen35LogitParity` (697):
        `TestQwen35TextOnlyMRoPEEqualsRoPE` (the `tiny_qwen3_5_vl` text
        case built with and without `pImageInput`: logits bit-equal, and
        both nets hold the same number of `TNNetFusedSDPA` layers) and
        `TestQwen35VLLogitParity` (a full-width `pImageInput` build, images
        through the VI1 tower, rows through
        `Qwen3VLEncodeHiddenStatesWithImages` with `DropCount` 0: positions
        equal to the fixture's and logits within 1e-4, cases "one image" and
        "two images"). That routine returns the last layer's rows, which are
        logits on a net built with its LM head; if its name then claims the
        wrong thing, rename it in this subtask. Depends on VI1, VI3.
  - [ ] VI5. Streamed windows that hold image rows. (a) neuralnetwork.pas:
        one `TNNet` routine for the sequence at 108883-108895 (embedding
        lookup to layer 1, replace the marked rows of its output from a
        (rows, 1, hidden) volume, continue from layer 2 to an end layer);
        `Qwen3VLEncodeHiddenStatesWithImages` calls it for its `Merged`
        rows. `LlavaRunLogits` and `Qwen2VLRunLogits` stay as they are (they
        inject a whole assembled sequence). (b) neuraldecode.pas:
        `TNNetStreamingDecoder` (1325) gains one step that takes the window
        ids, the per-row (T, H, W) rope positions, the replacement rows and
        which rows they replace, and a stop-at-hidden flag: it calls
        `SetPositions` with `PositionOffset` 0 on every collected rope that
        is a `TNNetMRotaryEmbedding`, raises if the net has any other
        position layer, runs the routine of (a), then `ClearPositions`, so
        the next `StepForward` is a text step again. Test
        `TestQwen35VLStreamedDecodeParity` (next to
        `TestQwen35StreamedDecodeParity`, 699), on the "two images" case:
        the prompt fed one row per step on a width-1 net, and again in
        windows of 4 on a width-4 borrowing twin (windows that start and end
        inside an image) with a snapshot handoff to the width-1 net; the
        LM-head input of every row within 1e-4 of the VI4 full forward; then
        8 greedy `StepForward` steps at rope position = row index + the
        position delta, ids equal to the fixture's `generate` ids. Depends
        on VI4.
  - [ ] VI6. `TChatEngine` takes images (CPU). neuralchatengine.pas and
        neuralchat.pas. (a) `TChatOptions` (175) gains `NoVision`
        (`--no-vision`, `ParseArgs` 845, `PrintChatOptionsHelp` 617).
        `LoadModel` (2099) sets a public `VisionEnabled` when the config
        read by `ReadQwen3VLConfigFromJSONFile` has a tower and an
        `image_token_id`, the model_type is `qwen3_5` or `qwen3_5_moe`,
        and none of `NoVision`, `Gpu`, `OmitLMHead`, raw mode holds; one
        notice states the outcome and the reason. The four
        `BuildFromPretrained` calls (2351, 2376, 2430, 2439) pass
        `pImageInput = VisionEnabled`. (b) neuralchat.pas: a constant for
        the placeholder `<|vision_start|><|image_pad|><|vision_end|>` and a
        predicate for the formats that render it (`cfQwen3_5`,
        `cfQwen3_8`); a front end puts the placeholder in
        `TChatMessage.Content` where the image belongs. (c) A `ChatReply`
        overload takes the images as (W, H, 3) volumes in 0..255, the k-th
        image for the k-th placeholder. One private routine, used by
        `ChatReply` (2790) and `RenderMessagePrefix` (2857) alike, encodes
        the messages, expands each `<|image_pad|>` with
        `Qwen3VLExpandImagePads` to the row count of its image, and
        replaces the image rows by row keys: negative integers from
        `SplitMix64` over a 64-bit hash of the image's pixels, size and
        processor pixel limits, a different key per row. A placeholder
        count that differs from the image count raises `ENeuralChatError`;
        a prompt with no images is encoded exactly as today. (d) The engine
        creates the tower on the first image (`CreateFromReader` on the
        checkpoint's weights file, `ReadQwen3VLImageProcessorConfig` on
        `preprocessor_config.json` or `processor_config.json` in the model
        directory), runs `EncodeResized` for an image whose rows the
        prefill has to feed, and calls `ReleaseNet` after the last image of
        the call. (e) `GenerateFromIds` (3044): `Chain.Reset` (3330)
        receives the prompt with the image rows removed (a negative id
        would index outside the penalty tables). `FeedPrefillLadder` (2029)
        and the decode step (3546) take the rope position of a row from
        `BuildQwen2VLMRoPEPositionIds` over the expanded ids: a window
        without image rows goes through `StepForwardToHidden` at the rope
        position of its first row, a window with image rows through the VI5
        step with `<|image_pad|>` as the id of those rows. A prompt without
        images runs the code path of today. Tests in TestNeuralPretrained.pas
        next to `TestQwen35ChatPrefillWindowParity` (746), on a model
        directory made from the `tiny_qwen3_5_vl` files:
        `TestQwen35VLChatReplyParity` (`--fp32 --greedy`, the "one image"
        and "two images" prompts given as ids and images: generated ids
        equal the fixture's; the same with `--prefill-window 4
        --prefill-tail-window 2`), `TestQwen35VLChatTextOnlyUnchanged` (a
        text prompt gives the same ids with and without `--no-vision`),
        `TestQwen35VLChatImageKeys` (the same text with a second image of
        the same size: `LastReusedTokens` does not pass the first image row
        and the ids equal a fresh engine's; a repetition penalty of 1.1
        raises nothing), and `TestQwen35VLChatRefusals` (`--no-vision`,
        `--gpu`, a count mismatch, a text-only fixture: each raises with
        its reason). Depends on VI2, VI5.
  - [ ] VI7. Image embeddings survive across calls, and every resume route
        is covered. The engine keeps the `Merged` volume of the last images
        by image hash (capacity 8 images; the oldest unused one is freed
        first), so a re-prefill of rows the cache checkpoint or slot route
        did not cover does not run the tower again; a public counter
        `VisionTowerEncodes` counts tower forwards. Tests:
        `TestQwen35VLChatEmbeddingReuse` (turn 2 of a conversation whose
        turn 1 held the image: ids equal a fresh engine's and
        `VisionTowerEncodes` stays 1, with and without `--no-cache-reuse`),
        `TestQwen35VLChatCheckpointResume` (`--cache-checkpoints 8`: an
        image in the first user message, three turns; the cache-checkpoint
        resume lands after the image rows and the ids equal a fresh
        engine's), `TestQwen35VLChatSlots` (`--kv-slots 2`, two
        conversations with different images of the same size, alternated
        twice: `LastResumeRoute = crrSlot` on the returns and ids equal
        fresh engines'). A defect any of these shows in the row-key or
        position code of VI6 is fixed here. Depends on VI6.
  - [ ] VI8. ChatTerminal attaches images. examples/ChatTerminal/
        ChatTerminal.lpr: `/image FILE` (`ParseReplCommand`, 169) loads the
        file with `LoadImageFromFileIntoVolume` (3 channels, alpha dropped
        as PIL `convert("RGB")` does) and queues it for the next user
        message, whose content then starts with one placeholder per queued
        image followed by the typed text; `--image FILE` (repeatable) does
        the same for `-p`. The REPL keeps each conversation image for the
        prompts of later turns and frees them on `/reset`. A load error, or
        `/image` on an engine with `VisionEnabled` false, prints the
        reason and queues nothing. `--image-max-pixels N` (a `TChatOptions`
        field) lowers the processor's `MaxPixels` so a large image costs
        fewer rows on the CPU; the value is part of the image hash. Update
        `PrintChatOptionsHelp`, examples/ChatTerminal/README.md (line 39
        calls the tower out of scope) and ChatTerminal.md. Tests:
        `ChatTerminal --selftest` gains the `/image` parse checks (next to
        the checks at 632-650); `TestChatVisionFlagParsing` in
        TestNeuralPretrained.pas (next to
        `TestQwen35ChatCheckpointFlagErrors`, 765: `--no-vision`,
        `--image-max-pixels` with a non-number and with a value below one
        merge group both fail with a message); `TestQwen35VLChatMaxPixels`
        (a lower limit gives fewer prompt rows, and the row count equals
        `Qwen3VLImageSlotCount` of the resized grid). Depends on VI6.
  - [ ] VI9. ChatServer accepts `image_url` parts. ChatServer.lpr:
        `ContentNodeToText` (196) becomes a routine that returns the text
        and the image sources of a content array (rename it to say so): an
        `image_url` part (`{"url": ...}` object or a bare string) appends
        the placeholder with no separator around it, as the template does,
        and records its URL; `text` parts keep today's newline join; other
        types stay rejected. A `data:image/...;base64,` URL is decoded with
        the FCL `base64` unit and a new
        `LoadImageFromStreamIntoVolume` in neuraldatasets.pas (beside 2974,
        reusing `LoadImageIntoVolume`). An `http://` or `https://` URL is
        fetched with `TFPHTTPClient` only when the new `--image-fetch` flag
        is given (off by default: the server would otherwise fetch any
        address a client names), with a 20 MB body limit and a 30 s
        timeout. `image_url.detail` is ignored. The handlers at 680 and 773
        answer 400 with the reason when the engine has `VisionEnabled`
        false, when decoding fails, or when a system message carries an
        image; `/v1/completions` and `/v1/systemone` take no images. Update
        the header comment, `PrintUsage` and ChatServer.md. Tests:
        `--selftest` replaces the rejection check at 1746-1752 with: a PNG
        data URL parses to one image and a content that starts with the
        placeholder; two images and a text part keep their order; a
        malformed base64 payload, an `http` URL without `--image-fetch` and
        an `input_audio` part are each rejected by name.
        `TestLoadImageFromStreamIntoVolume` in
        tests/TestNeuralImagePreprocess.pas (a PNG fixture read through a
        `TMemoryStream` equals `LoadImageFromFileIntoVolume`, value for
        value). Depends on VI6.
  - [ ] VI10. Real checkpoint against transformers (Colab, CPU High-RAM,
        `Qwen/Qwen3.5-0.8B`). New `tools/qwen3_5_vl_reference.py`: writes
        two PNG files (448x448 colour blocks; 1600x1200, above the default
        pixel limit, with drawn digits), loads the checkpoint in float32
        with `Qwen2VLImageProcessorPil`, and stores as JSON + `.npy`, per
        image and for one two-image prompt: `pixel_values`,
        `image_grid_thw`, `pooler_output`, the expanded prompt ids, the
        (3, L) positions, the logits of the last prompt row, and 32 greedy
        ids (`do_sample=False`, thinking off). New opt-in test
        `TestQwen35VLRealCheckpointAgainstTransformers`, skipped unless
        `NEURAL_QWEN35_VL_DIR` and `NEURAL_QWEN35_VL_REF` are set (the
        `NEURAL_KOKORO82M_DIR` pattern). Acceptance, per image: grid equal
        and patch rows within 1e-5; `Merged` against `pooler_output`: max
        |difference| below 1e-3 of the reference's max |value| and row
        cosine above 0.9999; `TChatEngine` `--fp32 --greedy --reasoning
        off`: prompt row count and row positions equal, last-row logits
        with the same argmax and max |difference| < 0.1, and the first 16
        generated ids equal. The run also records what this plan could not
        read locally and corrects VI1-VI9 code that assumed otherwise: the
        checkpoint's `vision_config` (depth, hidden, `out_hidden_size`),
        its `mrope_section`, which processor file it ships and that file's
        pixel limits and mean/std, and the ids of the three vision tokens.
        Depends on VI7.
  - [ ] VI11. Front ends on the real checkpoint, cost, and docs (Colab, CPU
        High-RAM, same VM class and checkpoint). Runs: `ChatTerminal DIR
        --image a.png -p "..." --greedy --stats` under `--fp32`, default
        `--int8` and `--int4`; ChatServer with one `curl` request carrying
        the PNG as a data URL, and one carrying an `https` URL of a public
        PNG with `--image-fetch`. Measurements for the README: tower load
        time, tower time per image at 448x448 and at the default pixel
        limit, prompt rows per image, peak RSS (`/usr/bin/time -v`) before
        and after the first image, how many of 32 ids under `--int8` and
        `--int4` equal the `--fp32` ids, and text-only prefill and decode
        tok/s of a 2000-token prompt with vision on against `--no-vision`.
        Acceptance: the ChatServer reply text for the data URL equals
        ChatTerminal's for the same image and prompt under `--greedy`; the
        fetched-URL request answers 200; text-only prefill and decode tok/s
        with vision on are within 3% of `--no-vision`. If the prefill is
        slower, this subtask gives `TNNetMRotaryEmbedding` a `ComputeRange`
        (its `ChunkEligible` returns false today, 58545, while the parent
        layer splits across threads) and measures again. Then the README
        table gains the image rows, and the Qwen3.5 row leaves "planned
        (coded)" for image input. Depends on VI8, VI9, VI10.
  - [ ] VI12. Images with `--gpu`: the text net on OpenCL, the tower on the
        CPU. `TNNetMRotaryEmbedding` with no positions set must cost what
        `TNNetRotaryEmbedding` costs in OpenCL: today `ComputeOpenCL`
        (58636) rebuilds and writes its angle table whenever
        `PositionOffset` changes, which is every decode step (the B1d3
        follow-up of the Qwen-Image entry describes the same write). Give
        the layer the parent's `cai_rope` route (`TNNetRoPECL`, theta
        table resident, offset as a kernel argument) for the no-positions
        case and keep the angle-table route for windows with 3-D positions;
        `OpenCLOutputBuffer` / `OpenCLOutputKernel` answer for whichever
        route ran last. Then `LoadModel` drops `Gpu` from the
        `VisionEnabled` conditions, and the VI5 step reads the embedding
        output back with `ForceOutputOnRAM` before it replaces rows. Tests
        (PoCL): `TestQwen35VLChatOpenCLParity` (the VI6 reply test under
        `--gpu`: ids equal the CPU ids, with and without `--prefill-window
        4`), `TestMRoPEWithoutPositionsOpenCLEqualsRoPE` (output within
        1e-6 of `TNNetRotaryEmbedding` on OpenCL, and the layer's OpenCL
        write count over 8 width-1 steps equals the parent's). Depends on
        VI7.
  - [ ] VI13. `--gpu` on the real checkpoint (Colab, L4, `Qwen/Qwen3.5-
        0.8B`). `ChatTerminal DIR --gpu --greedy --stats`, default `--int8`
        and `--int4`, with `--image a.png` and text-only. Acceptance: with
        the image, the first 32 generated ids under `--gpu` equal those
        under `--cpu` in each weight mode; text-only decode tok/s with
        vision on is within 3% of `--gpu --no-vision`. The README gains the
        L4 numbers (tower time on the CPU of that VM, prefill tok/s over
        the image rows, decode tok/s). Depends on VI11, VI12.
  - [ ] VI14. The tower on OpenCL. `TQwen3VLVisionTower` gets the arming
        the Qwen-Image nets use (`CreateOpenCLContextNet` 108917,
        `ArmWeightOwnerInOpenCLContext` 108929, then
        `EnableOpenCLInContextOf` on each grid-sized net in `PrepareNet`),
        sharing the engine's context under `--gpu`. Its layers are
        `TNNetPointwiseConvLinear`, `TNNetFusedSDPA`,
        `TNNetAxialRotaryEmbedding`, LayerNorm and GELU; a layer class with
        no OpenCL forward stays on the host and is listed in the report.
        Test (PoCL) `TestQwen35VLVisionTowerOpenCLParity`: `Merged` within
        1e-4 of the CPU tower on the VI1 images. Then on Colab L4, same
        checkpoint: tower time per image at the default pixel limit, CPU
        against OpenCL, and device memory held by the tower. Acceptance:
        the OpenCL tower is faster than the CPU tower of the same VM and
        the 16 greedy ids of VI10 are unchanged; otherwise the engine keeps
        the CPU tower and the README says why. Depends on VI13.
  - Other chat checkpoints, with the reason for each:
    - `qwen3_5_moe` (Qwen3.6-35B-A3B): comes with VI1-VI9. It shares the
      tower class (`Qwen3_5MoeVisionModel` is the same module text), the
      M-RoPE code and the template. No VI subtask runs a real MoE
      checkpoint: the smallest one needs an A100 High-RAM VM. Open one
      Colab subtask after VI13 if the owner wants that row tested.
    - Qwen3.8-27B (`qwen3_5`, format `cfQwen3_8`): same code; VI10-VI13
      measure the 0.8B checkpoint only.
    - `qwen3_vl` (Qwen3-VL chat checkpoints): `BuildFromPretrained` loads
      their text decoder, but images also need the DeepStack rows added
      after the first decoder blocks (`pDeepStackInputs`, 24727), per
      streamed window. Not in this plan; VI5's step is where it would go.
    - `qwen2_vl` / `qwen2_5_vl`, LLaVA, PaliGemma, Gemma-3 multimodal,
      Llama-4: `TChatEngine` does not load these model types
      (`BuildFromPretrained` dispatch, 118765-118908). Out of scope. The
      Qwen2-VL tower still lacks window attention (see the Qwen2-VL
      follow-ups entry).
  - Out of scope here, with the reason:
    - Video parts (`<|video_pad|>`, timestamps, two-frame patches):
      `Qwen3VLCheckTokenIds` (108609) refuses video ids and no frame
      decoder exists.
    - `.gguf` checkpoints: llama.cpp keeps the tower in a separate mmproj
      file (GGUF Feature B lists "qwen35" as not examined).
    - EXIF orientation: transformers' `load_image` applies
      `exif_transpose`; FPImage's JPEG reader ignores EXIF, so a rotated
      phone photo is encoded unrotated. WebP: no FPImage reader.
    - `add_vision_id` ("Picture N: " labels): the template leaves it off by
      default and no front end sets it.
    - An int8 tower: VI11 measures the FP32 tower's RSS first.
  - Open questions (VI10 answers the first three on the VM):
    - The real `Qwen/Qwen3.5-0.8B` `vision_config`, `mrope_section` and
      processor file were not read on this box (no download, no cached
      copy). The plan assumes the transformers defaults: tower depth 27,
      hidden 1152, about 410 M parameters (1.6 GB FP32), `mrope_section`
      [11, 11, 10], `max_pixels` 1003520 (980 image rows at the limit).
    - Whether the repository ships `preprocessor_config.json` or only
      `processor_config.json`; `ReadQwen3VLImageProcessorConfig` reads
      both shapes.
    - Whether FP32 greedy ids stay equal to transformers' for 16 tokens on
      both images; a near-tie in the logits would need the comparison to
      stop at the first position whose top-2 margin is below 0.1.
    - Whether the engine should also free the tower's FP32 weights after
      an idle period; nothing in this plan frees them once loaded.

- [ ] SDXL text-to-image in `TStableDiffusionPipeline` (diffusers
      `StableDiffusionXLPipeline`; plan written 2026-11-30, it replaces
      the three-line item this entry held). Terms used here: a "slot"
      is one tokenizer plus its text encoder: slot 0 is `tokenizer/` +
      `text_encoder/` (`CLIPTextModel`, CLIP ViT-L), slot 1 is
      `tokenizer_2/` + `text_encoder_2/` (`CLIPTextModelWithProjection`,
      OpenCLIP bigG); "hidden state k" is HF `hidden_states[k]` of a
      text encoder with N blocks (0 = the embedding output, N = the
      output of the last block, before `final_layer_norm`); "prompt
      embeds" is the (tokens, 1, width) volume the UNet cross-attends
      to; the "pooled vector" is diffusers `text_embeds`; "time ids"
      is the 6-vector (original height, original width, crop top, crop
      left, target height, target width); "added conditioning" is the
      pooled vector plus the time ids; an "SDXL folder" is a diffusers
      directory whose `model_index.json` names
      `StableDiffusionXLPipeline`; "pico folder" is
      `tests/fixtures/tiny_sdxl` (XL1). Reference: diffusers
      0.41.0.dev0 installed in the `~/x` venv, `pipelines/
      stable_diffusion_xl/pipeline_stable_diffusion_xl.py` and
      `schedulers/scheduling_euler_discrete.py` (the "ref" line
      numbers below are of that copy). Everything marked "recalled"
      was written from memory, with no download on the local box; XL10
      starts by checking those facts on the downloaded files.
      State of the code, read on branch a20 (neuralpretrained.pas
      unless another file is named):
      - Pipeline class. `IsStableDiffusionPipelineClass` (110054)
        lists the `model_index.json` classes the constructor accepts;
        no SDXL class is in it. `TStableDiffusionPipeline.Create`
        (110069) then reads `scheduler/`, `text_encoder/config.json`,
        `tokenizer/`, `unet/config.json`, `vae/config.json`, raises
        "SDXL is not supported yet" when the UNet config has
        `UseAddEmbedding` (110165), and raises unless the text hidden
        size equals `cross_attention_dim` (110181). The pipeline loads
        diffusers folders only; it has no single-file loader for SD
        1.5 either.
      - UNet. `ReadSDUNetConfigFromJSONText` reads
        `addition_embed_type` "text_time" (80593-80621) and computes
        `AdditionEmbedTextDim` as `projection_class_embeddings_
        input_dim` - 6 x `addition_time_embed_dim`, so it assumes six
        time ids. `BuildSDUNet` builds the add-embeds `TNNetInput`
        and the `add_embedding` MLP (81437-81452, weights at 81698);
        `SDUNetFillAddEmbeds` (81971) writes pooled vector |
        sinusoidal time ids into that input, which is input number
        `SDUNetSkipInputBase(Config) - 1`; `SDUNetDenoiseSDXL` (82958)
        is one forward with it. `TSDUNetConditioningInputs` (12546)
        has no field for that input, and `SDUNetDenoiseSDXL` has no
        caller outside `TestSDUNetSDXLParity`
        (TestNeuralPretrained.pas:47169). That test compares against
        a numpy oracle (tools/sd_unet_sdxl_tiny_fixture.py) on a
        two-block config without `use_linear_projection` and with
        one transformer layer per block. No test runs the SDXL
        combination (text_time + linear projection + a
        `transformer_layers_per_block` list + `DownBlock2D` first)
        and none compares the add-embeds path with diffusers.
      - Text encoder. `BuildClipTextTower` (67243) builds token and
        position embeddings, `Config.Text.NumLayers` blocks
        (`AddClipEncoderBlock`, 66700, each ending in a `TNNetSum`),
        `final_layer_norm`, and `text_projection` when
        `ProjectionTensorName` is given, applied to every token. It
        returns the net only: no caller can name the layer that
        holds a hidden state. `ReadClipConfigFromJSONFile` (67382)
        reads `model_type` "clip_text_model" with `projection_dim`
        and `hidden_act` "gelu"; `ClipTextEosPosition` (67518) gives
        the pooling position (the first highest id when
        `eos_token_id` is 2). `ClipExtractEmbedding` copies one token
        row and L2-normalizes it; SDXL needs the row without the
        normalization.
      - What SDXL takes from the text encoders (ref 398-420): from
        each slot hidden state N - 1 (`hidden_states[-2]`; with
        `clip_skip` c, hidden state N - 1 - c), without
        `final_layer_norm`, concatenated along the width (768 + 1280
        = 2048, recalled); and the pooled vector of slot 1, which is
        `text_projection(final_layer_norm(hidden state N))` at the
        EOS position, whatever `clip_skip` is. The pipeline's
        `ClipSkip` does something else: `AcquireTextEncoder` (110353)
        builds N - `ClipSkip` blocks and keeps `final_layer_norm`,
        which is the SD 1.x rule.
      - Tokenizers. `EnsureTokenizer` (110948), `PromptTextIds`
        (111399), `LayoutPromptChunks` (111468) and `EncodePromptList`
        (111566) use one `FTokenizer`, one `FPadToken` and one
        `FMaxTokenCount`. diffusers tokenizes the prompt once per
        slot with that slot's tokenizer (ref 380-391). Recalled: the
        two SDXL vocabularies are equal and `tokenizer_2` pads with
        "!" (id 0) where `tokenizer` pads with `<|endoftext|>`.
      - Negative prompt (ref 424-427). With no negative prompt and
        `force_zeros_for_empty_prompt` true in `model_index.json`,
        diffusers uses all-zero negative prompt embeds and an
        all-zero negative pooled vector; otherwise it encodes the
        negative prompt through both slots. `EnsureNegativePromptEmbeds`
        (111824) always encodes `FNegativePrompt`.
      - Denoise loop. Every UNet pass of every conditioner goes
        through `TStableDiffusionConditioner.PredictPass` (112605),
        which calls `TStableDiffusionPipeline.FillUNetInputs` (112459)
        with the pass's `TStableDiffusionPassInputs` before
        `PredictNoise`. That is the one place where the added
        conditioning has to be written, and `sdpiPrompt in Inputs`
        tells the prompt pass from the negative pass. One caller
        skips it: `NullTextInversion` calls `SDUNetDenoise` directly
        (111894).
      - VAE. `ParseVaeDecoderConfigObject` reads `scaling_factor`
        from `vae/config.json` (78031); `BuildVaeDecoder` divides by
        it (78390), `BuildVaeEncoder` multiplies by it (85141) and
        `EncodeVaeImage` uses `FVaeConfig.ScalingFactor` (110603). An
        SDXL folder's 0.13025 therefore needs no code. The reader
        ignores `latents_mean` / `latents_std` (ref 1276-1285;
        recalled: null in the SDXL VAE). The fp16 overflow of the
        SDXL VAE does not concern this library: `TNNet` computes in
        FP32 on the CPU and in OpenCL, and diffusers itself decodes
        that VAE in float32 (`force_upcast`, ref 1264).
      - Scheduler. Recalled: `scheduler/scheduler_config.json` is
        `EulerDiscreteScheduler`, scaled_linear betas 0.00085 to
        0.012, `timestep_spacing` "leading", `steps_offset` 1,
        epsilon prediction. `TNNetDiffusionScheduler.
        CreateFromDiffusersConfig` (neuraldiffusion.pas:1010-1021)
        reads the spacing and the offset, `DiffusersSchedulerSampler`
        (3597) maps the class to `smEuler`, `InitialNoiseScale`
        (2081) follows diffusers `init_noise_sigma` (ref
        scheduling_euler_discrete.py:288), and
        `TestStableDiffusionPipelineSamplers` (48504) has diffusers
        parity for Euler on a leading, offset-1 config. No scheduler
        work is planned.
      - Memory (parameter counts recalled; x 4 bytes for FP32): UNet
        2.57 B = 10.3 GB, slot 1 text encoder 695 M = 2.78 GB, slot 0
        123 M = 0.49 GB, VAE 84 M = 0.33 GB; 13.9 GB of weights. The
        pipeline builds each component when its stage starts and
        frees it when the stage ends unless `LoadComponents` keeps
        them, so the unkept peak is the UNet stage. Options that
        exist and apply: `UNetInt8` / `TextEncoderInt8`
        (`TNNet.QuantizeWeightsInt8` after an FP32 build, about 2.6
        GB of UNet codes), `VaeTileSize` (`TiledVaeDecode` /
        `TiledVaeEncode`), the weight owners of `LoadComponents`
        (a size change reads no file), and MultiDiffusion windows
        (`PanoramaWindowWidth`), which bound the UNet grid. The
        pipeline has no attention slicing. Activation sizes at
        1024x1024 that XL11 measures: one 128-channel VAE decoder
        output is 0.5 GB and the VAE mid-block attention over 128 x
        128 latent cells scores 16384 x 16384 pairs (1.07 GB); a
        UNet self-attention head at the 64 x 64 grid scores 4096 x
        4096 pairs (67 MB per head, 10 heads).
      - OpenCL. After `EnableOpenCL[Device]`, `PrepareComponent`
        (110246) calls `Net.EnableOpenCL` on each net the pipeline
        builds (text encoder, UNet, VAE decoder and encoder, FP32 or
        int8); the pipeline's own code writes the extra inputs into
        `TNNetInput.Output` on the host and reads results with
        `GetOutput` or after `ForceOutputOnRAM`. SDXL needs three
        things there: slot 1 through the same `PrepareComponent`,
        `ForceOutputOnRAM` on a hidden-state layer before the host
        reads it (as `EncodeVaeImage` does at 110640), and the
        add-embeds input written on the host as
        `SDUNetFillGuidanceScale` writes its input. The CPU path is
        complete in XL5 before any OpenCL test (XL6).
      - Example. examples/StableDiffusion/StableDiffusion.lpr parses
        its flags at 801-933, creates the pipeline at 1228 and
        generates at 1791-1843 (`Generate` for one image;
        `EncodePrompts` + `GenerateFromEmbeds` for `--repeat`,
        inversion, edits and IC-Light). README.md:542 says SDXL is
        not supported.
      Design decisions the subtasks share:
      - The pooled vector does not travel inside the prompt embeds
        volume. It is pipeline state next to the negative prompt
        embeds the pipeline already holds (`FNegativePromptEmbeds`):
        one pooled vector for the prompt, one for the negative
        prompt, and the time ids of each. `FillUNetInputs` writes
        them. Every routine that takes `PromptEmbeds` keeps its
        parameters, so the conditioners need no change.
      - Slot 0 on an SDXL folder builds N - 1 - `ClipSkip` blocks and
        the pipeline reads the input of `final_layer_norm`; slot 1
        always builds all N blocks plus `text_projection` and the
        pipeline reads hidden state N - 1 - `ClipSkip` and the
        projected row at `ClipTextEosPosition`.
      - One chunk of 77 tokens with no weights is the diffusers
        result. Long prompts and A1111 weights keep working the way
        they do for SD 1.x: each slot lays out and weights its own
        chunks (`ApplyPromptWeights` per slot, before the
        concatenation), and the pooled vector comes from the first
        chunk. Open question: the installed diffusers package has no
        SDXL long-prompt pipeline to compare with; "first chunk" is
        the A1111 rule as recalled.
      - An empty `NegativePrompt` with `ForceZerosForEmptyPrompt`
        gives zero negative embeds. diffusers tells "no negative
        prompt" from "" and encodes ""; this pipeline holds a string,
        so a caller who wants "" encoded sets
        `ForceZerosForEmptyPrompt := false`.
      Colab subtasks (XL10-XL13) follow the "Colab procedure"
      paragraph of the entry "GGUF Feature A", with these
      differences: the recipe has one `hf:` item per file of the
      SDXL folder, each with the `dest` of its own subfolder
      (`/content/models/sdxl-base/unet/`, ...), because two items
      with one file name in one `dest` are an error; `pip:` adds
      `diffusers`, `transformers`, `safetensors`, `torch`; the
      program to build is `examples/StableDiffusion/
      StableDiffusion.lpi`; the first command on a new VM is
      `schu-colab run NAME -- sh -c "free -g; nproc; df -h /content"`
      (recalled: CPU High-RAM has about 51 GB of RAM). Local
      subtasks (XL1-XL9) run under the 3 GB cap and each ends with
      lazbuild -B and the default and -dAVX2 suites passing; XL5 and
      XL6 also run the PoCL suite. Subtasks run in this order.
  - [ ] XL1. Pico folder, diffusers oracle, and the UNet against
        diffusers. New `tools/make_pico_sdxl_pipeline_fixture.py`,
        importing `train_clip_bpe`, `write_tokenizer`, `perturb`,
        `chw` and `rounded` from make_pico_sd_pipeline_fixture.py
        the way make_pico_sd2_pipeline_fixture.py does. It saves a
        real `StableDiffusionXLPipeline` of random-weight components
        to `tests/fixtures/tiny_sdxl/` (target size below 1 MB, as
        `tiny_sd15`): `text_encoder` = `CLIPTextModel`, 3 blocks,
        hidden 16, quick_gelu; `text_encoder_2` =
        `CLIPTextModelWithProjection`, 3 blocks, hidden 24, gelu,
        `projection_dim` 20 (different from its hidden size on
        purpose); `tokenizer_2` with pad token "!"; UNet with
        `down_block_types` (`DownBlock2D`, `CrossAttnDownBlock2D`),
        `use_linear_projection`, `transformer_layers_per_block`
        [1, 2], `attention_head_dim` [2, 4], `cross_attention_dim`
        40, `addition_embed_type` "text_time",
        `addition_time_embed_dim` 8, `projection_class_embeddings_
        input_dim` 68; VAE of two blocks with `scaling_factor`
        0.13025; `EulerDiscreteScheduler` with the recalled SDXL
        values; `force_zeros_for_empty_prompt` true. It writes
        `tests/fixtures/tiny_sdxl_pipeline_io.json` from a float64
        run: per slot the padded `input_ids` of three prompts (one
        holding "!"), hidden state N - 1, hidden state N - 2 and,
        for slot 1, `text_embeds`; `prompt_embeds`,
        `pooled_prompt_embeds`, the encoded "" pair; `unet_check`
        (sample, timestep, encoder_hidden_states, text_embeds,
        time_ids, output of one `unet(...)` call); the unit-noise
        `latents`, `timesteps`, `noise_pred_0`, `latents_after` each
        step (divided by sqrt(sigma_next^2 + 1), the convention of
        `tiny_sd15_samplers_io.json`) and `image`, at guidance 5.0
        with the zero negative; the same run with `negative_prompt`
        "blurry"; one run with `original_size` (24, 40),
        `crops_coords_top_left` (2, 4), `target_size` (16, 16) and
        `negative_original_size` (8, 8) + `negative_target_size`
        (16, 16); one with `clip_skip` 1; and one at 32x16. Test in
        TestNeuralPretrained.pas: `TestSDUNetSDXLDiffusersParity`
        builds `tiny_sdxl/unet` with `BuildSDUNetFromSafeTensors`
        and asserts `SDUNetDenoiseSDXL` on `unet_check` is within
        1e-4 of the diffusers output. A failure here is a defect of
        `BuildSDUNet` on the SDXL combination and is fixed in this
        subtask. Depends on: nothing.
  - [ ] XL2. `BuildClipTextTower` reports its hidden-state layers.
        Add an overload with `out HiddenStateLayers:
        TNNetLayerRefArr` (index k = the layer whose output is
        hidden state k: the position-embedding layer, then
        `NN.GetLastLayer()` after each `AddClipEncoderBlock`, 67288);
        the existing signature calls it and drops the array. Add
        `ClipCopyTokenRow(NetOutput: TNNetVolume; TokenPos: integer;
        Row: TNNetVolume)` (the copy inside `ClipExtractEmbedding`,
        which then calls it and normalizes; `EncodePooledPhrases`
        111756 calls it instead of its own `Move`). Test
        `TestClipTextTowerHiddenStates` on `tiny_sdxl/text_encoder_2`
        and `tiny_sdxl/text_encoder` with the io file's `input_ids`:
        `Length(HiddenStateLayers)` = N + 1; hidden states N - 1 and
        N - 2 within 1e-4 of the oracle for both slots; for slot 1
        the row of the projected output at `ClipTextEosPosition`
        within 1e-4 of `text_embeds`. `TestClipParity` and
        `TestStableDiffusionGLIGENPositionNetParity` unchanged.
        Depends on XL1.
  - [ ] XL3. Text encoder slots in `TStableDiffusionPipeline`, no
        change of behaviour. Introduce `TSDTextEncoderSlot` (record:
        tokenizer folder name, text encoder folder name, `Config:
        TClipConfig`, `PadToken`, `Tokenizer`, the kept `Net`, its
        `NetSeqLen` and `NetClipSkip`) and `FTextEncoderSlots:
        array[0..1]` with `FTextEncoderCount` = 1. Move into slot 0
        the fields `FTextConfig`, `FPadToken`, `FTokenizer`,
        `FTextEncoder`, `FTextEncoderSeqLen`, `FTextEncoderClipSkip`
        (13023-13061). The constructor's text block (110127-110154)
        becomes one routine that fills a slot. `EnsureTokenizer`,
        `AcquireTextEncoder`, `EncodeTokenIdLists`, `PromptTextIds`,
        `LayoutPromptChunks` and `TokenizePrompt` take a `SlotPos`
        (the public `TokenizePrompt` defaults it to 0);
        `SetTextEncoderInt8`, `FreeKeptComponents`, `LoadComponents`
        and `LoRAsChanged` loop over the slots. Textual inversion
        (`FInversionTokens`, `RegisterInversionTokens`) stays on
        slot 0. `FMaxTokenCount` stays one field. Properties
        `TextConfig` (slot 0) kept; new `TextEncoderCount`. Tests:
        no new one; `TestStableDiffusionPipelineTokens`,
        `...FastTokenizer`, `...Embeds`, `...Parity`,
        `...KeepLoaded`, `...Int8`, `TestStableDiffusion2Tokens`,
        `TestStableDiffusionTextualInversionEmbeds`,
        `TestStableDiffusionLongPromptEmbeds`,
        `TestStableDiffusionClipSkipParity` and
        `TestStableDiffusionGLIGENPipelineParity` pass with their
        assertions untouched. Depends on: nothing (XL2 first keeps
        the order simple).
  - [ ] XL4. The pipeline opens an SDXL folder and encodes prompts.
        `IsStableDiffusionPipelineClass` accepts
        `StableDiffusionXLPipeline`. For a UNet config with
        `UseAddEmbedding` the constructor fills slot 1 from
        `tokenizer_2/` and `text_encoder_2/`, sets
        `FTextEncoderCount` 2, and raises unless: both slots have
        the same `model_max_length`; slot 0 hidden + slot 1 hidden =
        `CrossAttentionDim` (replacing the check at 110181 for this
        case); slot 1 `ProjectionDim` = `AdditionEmbedTextDim`;
        `text_encoder` is not null in `model_index.json` (the
        refiner layout); `vae/config.json` has null `latents_mean`.
        It reads `force_zeros_for_empty_prompt` (default true) into
        the new property `ForceZerosForEmptyPrompt` and sets
        `GuidanceScale` 5.0 (ref 835). The "SDXL is not supported
        yet" raise moves from the constructor to `RunSteps`, where
        XL5 removes it. `AcquireTextEncoder` on an SDXL folder
        builds per the design decision above, through the XL2
        overload, and keeps the hidden-state layer and the
        projection layer in the slot. `EncodeTokenIdLists` returns
        the hidden state (after `ForceOutputOnRAM`) and, when asked,
        the pooled row (`ClipTextEosPosition` with the slot's
        `EosTokenId`, `ClipCopyTokenRow`). `EncodePromptList` gets
        `const PooledEmbeds: array of TNNetVolume` (empty: none
        wanted): it runs `PromptTextIds` / `LayoutPromptChunks` per
        slot, raises when the slots disagree on a prompt's chunk
        count, weights each slot's rows, and concatenates the two
        slots' rows along the depth, slot 0 first. New public
        overloads `EncodePrompt(Prompt, PromptEmbeds,
        PooledEmbeds)` and `EncodePrompts(Prompts, Embeds,
        PooledEmbeds)`. `SetClipSkip` (111673) bounds the value by
        the smaller slot. `LoadTextualInversion` raises on an SDXL
        folder (two embedding tables; see the follow-ups). Tests
        (helper `CreateSDPipeline('tiny_sdxl')`):
        `TestStableDiffusionXLConfig` (two slots, `DefaultImageSize`
        16, `GuidanceScale` 5.0, `Sampler` = `smEuler`,
        `ForceZerosForEmptyPrompt`, a copy of the folder with
        `text_encoder` null raises); `TestStableDiffusionXLTokens`
        (`TokenizePrompt` of both slots equals the oracle ids, pads
        included); `TestStableDiffusionXLEmbeds` (prompt embeds and
        pooled vector of the prompt and of "" within 1e-4);
        `TestStableDiffusionXLClipSkipParity` (the `clip_skip` 1
        case, prompt embeds within 1e-4 and the pooled vector equal
        to the `clip_skip` 0 one). Depends on XL1-XL3.
  - [ ] XL5. Added conditioning in the denoise loop; `Generate` on an
        SDXL folder. `TSDUNetConditioningInputs` gets `AddEmbeds:
        TNNetLayer`, set by `SDUNetConditioningInputs` (82073) to
        input `SDUNetSkipInputBase(Config) - 1` when
        `UseAddEmbedding`. `SDUNetFillAddEmbeds` gets an overload
        that takes that layer instead of the net; the existing one
        calls it. New pipeline state: `FPooledPromptEmbeds`,
        `FNegativePooledEmbeds`, and a record `TSDXLSizeConditioning`
        (original width and height, crop left and top, target width
        and height; 0 = the image size) as properties
        `SizeConditioning` and `NegativeSizeConditioning` (unset:
        equal to `SizeConditioning`, ref 1140-1148). New
        `SetPooledPromptEmbeds(Pooled)`; `SetNegativePromptEmbeds`
        gets `Pooled: TNNetVolume = nil`. `FillUNetInputs` (112459)
        calls the overload with the prompt's pooled vector and time
        ids when `sdpiPrompt in Inputs`, else the negative ones;
        `RunSteps` computes both time-id vectors from `Width`,
        `Height` once and raises when the UNet has `UseAddEmbedding`
        and no pooled vector was set. `EnsureNegativePromptEmbeds`
        (111824): empty `NegativePrompt` with
        `ForceZerosForEmptyPrompt` gives zero embeds of the
        prompt's size and a zero pooled vector, otherwise it encodes
        with `PooledEmbeds`. `Generate` (112543) encodes with the
        pooled overload and sets the state. On an SDXL folder
        `NullTextInversion` and `DenoiseEdit` raise (the first
        bypasses `FillUNetInputs`, the second needs a second pooled
        vector), and `ReadControlNetConfigFromJSONFile` (83623)
        raises for a ControlNet config with `addition_embed_type`
        (`BuildControlNet` builds no `add_embedding`).
        `SDUNetDenoiseSDXL` stays for the two builder tests. Tests:
        `TestSDUNetConditioningInputsLayout` (49611) extended with an
        add-embeds UNet;
        `TestStableDiffusionXLGuidedNoise` (`noise_pred_0` within
        1e-4); `TestStableDiffusionXLParity` through
        `CheckSDPipelineParity` (48451), which sets the pooled
        vector when `UNetConfig.UseAddEmbedding`: latents after each
        step and the image within 1e-4 for the zero-negative run,
        the "blurry" run and the 32x16 run;
        `TestStableDiffusionXLSizeConditioning` (the non-default
        size run within 1e-4); `TestStableDiffusionXLRefusals`
        (the four raises above and `GenerateFromEmbeds` with no
        pooled vector). Depends on XL4.
  - [ ] XL6. Kept components, int8 and OpenCL on the pico folder. No
        new routine is expected; a failing assertion is a defect to
        fix here. `TestStableDiffusionXLKeepLoaded`: after
        `LoadComponents(16, 16)` `WeightFileLoadCount` is 4 (two
        text encoders, UNet, VAE), two `Generate` calls equal the
        unkept image bit for bit and read no file, and a change to
        32x16 reads no file (the `CheckSD15KeptSizeChange` 52372
        assertions on the pico folder). `TestStableDiffusionXLInt8`
        (the `TestStableDiffusionPipelineInt8` 52607 sequence: both
        slots and the UNet rebuilt once, image max |diff| to FP32
        above 0 and below 0.05). `TestStableDiffusionXLOpenCL`
        (-dOpenCL, PoCL): prompt embeds, pooled vector and image of
        `Generate` against the CPU run, with the tolerance
        `TestStableDiffusionPipelineFreeUOpenCL` (48901) uses, FP32
        and int8, kept and unkept. Depends on XL5.
  - [ ] XL7. img2img on an SDXL folder. `TStableDiffusionImg2Img`
        runs unchanged: `EncodeVaeImage` scales by the config's
        0.13025 and `RunSteps` truncates the Euler schedule
        (`BuildImg2ImgSchedule`). The tool of XL1 gets
        `--img2img-only`: `StableDiffusionXLImg2ImgPipeline` on the
        pico folder (`requires_aesthetics_score` false, so its time
        ids are the six of text-to-image, ref
        pipeline_stable_diffusion_xl_img2img.py:845-861), strength
        0.6, with the VAE sample noise and the initial noise
        injected the way `tiny_sd15_img2img_io.json` is produced;
        output `tests/fixtures/tiny_sdxl_img2img_io.json`. Test
        `TestStableDiffusionXLImg2ImgParity`: latents after each
        step and the image within 1e-4. Depends on XL5.
  - [ ] XL8. LoRA files on an SDXL folder. `AcquireTextEncoder`
        passes `SDTextEncoderLoRAStripPrefixes` (18687:
        `text_encoder.`, `lora_te_`, `lora_te1_`) for every slot;
        slot 1 needs `text_encoder_2.` and `lora_te2_`. Put the
        prefix list in `TSDTextEncoderSlot`. The UNet side
        (`SDUNetLoRAStripPrefixes`, skip prefixes `text_encoder`,
        `lora_te`) already skips both slots' keys. The tool of XL1
        gets `--lora-only`, following the `tiny_sd15_lora` section
        of make_pico_sd_conditioning_fixtures.py (peft 0.21.1 is in
        the venv): `tests/fixtures/tiny_sdxl_lora/peft.safetensors`
        from `StableDiffusionXLPipeline.save_lora_weights` with UNet
        and both text encoder layers, `kohya.safetensors` with
        `lora_unet_` / `lora_te1_` / `lora_te2_` keys in diffusers
        module names, and `tiny_sdxl_lora_io.json` from
        `load_lora_weights` + `fuse_lora`. Test
        `TestStableDiffusionXLLoRAParity`: prompt embeds, pooled
        vector and image within 1e-4 for both files, and a count
        assertion that no LoRA key of either file was left
        unmerged. Depends on XL5.
  - [ ] XL9. examples/StableDiffusion drives an SDXL folder. New
        flags `--original-size WxH`, `--target-size WxH`, `--crop
        TOP,LEFT`, the three with a `--negative-` prefix, and
        `--encode-empty-negative` (`ForceZerosForEmptyPrompt :=
        false`); each raises on a folder with one slot. The
        `--guidance` default comes from the pipeline (5.0 on SDXL).
        Every `EncodePrompts` + `GenerateFromEmbeds` path of
        1791-1843 that stays legal on SDXL (`--repeat`,
        `--invert-image` without `--null-text`) uses the pooled
        overload and `SetPooledPromptEmbeds`. `--freeu sdxl` preset
        (0.6, 0.4, 1.1, 1.2; this closes the FreeU `sdxl` item
        below). The start-up lines print both text encoders.
        README.md: a "## SDXL" section (what the pipeline reads
        from the folder, the size-conditioning flags, the zero
        negative, what is refused), the Checkpoints row (542) and
        the Limits list. Acceptance, each under `ulimit -v 3145728`:
        `StableDiffusion --model tests/fixtures/tiny_sdxl --steps 2`
        writes a PNG and exits 0; the same with `--repeat 2
        --stats`, with `--negative blurry`, with `--init-image`,
        with `--original-size 32x32 --crop 2,4`, and with
        `--int8`; `--embedding`, `--edit-prompt`, `--null-text` and
        `--controlnet` each exit non-zero with the pipeline's
        message; the three test suites pass. Depends on XL5-XL8.
  - [ ] XL10. Real checkpoint against diffusers (Colab, CPU
        High-RAM). Checkpoint (repository and file names recalled):
        `stabilityai/stable-diffusion-xl-base-1.0`, the F32 files
        `unet/diffusion_pytorch_model.safetensors` (10.3 GB),
        `text_encoder/model.safetensors`,
        `text_encoder_2/model.safetensors`,
        `vae/diffusion_pytorch_model.safetensors`, the six config
        files and the two tokenizer folders; not the `fp16` variant
        files and not `sd_xl_base_1.0.safetensors`. First, on the
        downloaded files, check every recalled fact of this entry
        and correct the entry where it is wrong: file names and
        sizes; `text_encoder_2/config.json` (`eos_token_id`,
        `hidden_act`, `projection_dim`, 32 blocks); the pad tokens
        and whether the tokenizer folders hold a `tokenizer.json`;
        the scheduler config; `vae/config.json` (`scaling_factor`
        0.13025, `latents_mean`); `force_zeros_for_empty_prompt`;
        the UNet config keys `ReadSDUNetConfigFromJSONText` raises
        on. New `tools/sdxl_diffusers_reference.py --model DIR
        --out DIR --prompt P [--negative N] --width W --height H
        --steps S --guidance G --seed K`: `StableDiffusionXLPipeline.
        from_pretrained(DIR, torch_dtype=torch.float32,
        add_watermarker=False)` on the CPU; writes `reference.json`
        (the arguments, the scheduler class and config) and `.npy`
        files: both slots' ids, prompt embeds, pooled vector, the
        negative pair, the unit-noise latents, the guided noise
        prediction of step 0, the latents after each step in the
        scale of XL1, the image. New opt-in test
        `TestStableDiffusionXLRealCheckpointAgainstDiffusers`,
        skipped unless `NEURAL_SDXL_DIR` and
        `NEURAL_SDXL_REFERENCE_DIR` are set (the
        `NEURAL_KOKORO82M_DIR` pattern, TestNeuralPretrained.pas:
        26464; `LoadVolumeFromNpy`, neuralnumpy.pas:76;
        `ComputePSNR`, neuralimagemetrics.pas:189). It reads
        `reference.json` and asserts: (a) both slots' ids equal;
        (b) prompt embeds and pooled vector: max |diff| below 1e-3 x
        max |reference|; (c) the guided noise prediction of step 0
        from the reference latents: max |diff| below 2e-3 x max
        |reference|; (d) the image after all steps from the
        reference latents: PSNR above 35 dB. Reference run: "a
        photo of an astronaut riding a horse on mars", no negative
        prompt, 1024x1024, 10 steps, guidance 5.0. If one Pascal
        UNet pass at 1024x1024 takes more than 15 minutes, (d) runs
        at 512x512 and the report says so. The subtask ends when
        (a)-(d) pass in FP32; report seconds per UNet pass, peak
        RSS (`/usr/bin/time -v`) and the cost. Depends on XL9.
  - [ ] XL11. Memory and time at 1024x1024 (Colab, CPU High-RAM, the
        VM of XL10). `/usr/bin/time -v StableDiffusion --model
        /content/models/sdxl-base --size 1024 --steps 4 --stats`
        for three rows: FP32; `--int8`; `--int8 --vae-tile 512`.
        Per row: peak RSS, seconds per UNet pass, seconds of the
        VAE decode, and which stage held the peak (`VmHWM` of
        `/proc/PID/status` read at each `--stats` stage line; add
        that read to the example's phase reporter if it is not
        there). Then 20 steps FP32 and `--int8` from one seed: PSNR
        of the int8 image against the FP32 image. Acceptance: the
        `--int8` peak is at least 5 GB below the FP32 peak (a
        smaller gap means `QuantizeWeightsInt8` or the pipeline
        keeps FP32 UNet weights alive; find and fix it here); the
        `--vae-tile 512` peak is not above the `--int8` peak; the
        table and the PSNR are in README.md "## SDXL". If the third
        row's peak is above 16 GB, name the stage and the layers
        that hold it and add a follow-up item here (attention
        slicing in `TNNetScaledDotProductAttention`, or freeing
        layer outputs during the UNet forward); do not build it in
        this subtask. Depends on XL10.
  - [ ] XL12. `--gpu` on a real checkpoint (Colab, L4). No SD UNet or
        VAE of real size has run under OpenCL yet (pico tests on
        PoCL only), so defects found here may not be SDXL-specific;
        fix them here. First `nvidia-smi` for the device memory
        (recalled: about 22.5 GB; the FP32 UNet weights are 10.3
        GB). Runs at 1024x1024, 10 steps, the prompt and seed of
        XL10, each with and without `--gpu` (the example has no
        `--cpu` flag): FP32, then `--int8`. Acceptance: PSNR of the
        `--gpu` image against the image of the same run without
        `--gpu` above 35 dB in FP32 and in int8; seconds per
        UNet pass and peak device memory (`nvidia-smi
        --query-gpu=memory.used` polled once a second) for both
        `--gpu` rows in the README table of XL11. A `--gpu` FP32
        run that exceeds device memory is reported as that result
        and the int8 row decides the subtask. Depends on XL11.
  - [ ] XL13. SDXL-Turbo (Colab, CPU High-RAM). Recalled:
        `stabilityai/sdxl-turbo` is an SDXL folder with the base
        architecture, `EulerAncestralDiscreteScheduler` with
        `timestep_spacing` "trailing", meant for 1 to 4 steps at
        512x512 with guidance 0.0; check that the repository is
        ungated and has F32 files before anything else, and stop
        with that finding if not. No code change is expected:
        `DiffusersSchedulerSampler` maps the class to
        `smEulerAncestral`, `InitialNoiseScale` covers trailing
        spacing, and guidance 0 runs no negative pass. The tool of
        XL10 gets `--step-noise`, which records the noise each
        Euler a step draws (patch `randn_tensor` as
        make_pico_sd_pipeline_fixture.py does for its Euler a
        case); the opt-in test replays it through
        `OnAncestralNoise`. Acceptance with the test of XL10 on two
        reference folders: 1 step, guidance 0, 512x512: (a)-(c) and
        image PSNR above 35 dB; 4 steps with replayed noise: PSNR
        above 30 dB. README.md gets the row. Depends on XL10.
  - What the other pipeline features do on an SDXL folder after
    XL5 (none has a subtask; each is one open item):
    - Same code path as SD 1.x, not tested on SDXL: the other
      samplers (DDIM, PNDM, Euler a, DPM++ 2M, Karras sigmas, LCM
      with an LCM-LoRA), PAG, SAG, DeepCache, FreeU, MultiDiffusion
      windows, tiled VAE encode, DDIM inversion (`InvertLatents`),
      `TStableDiffusionDifferentialImg2Img`, and the 4-channel
      blend of `TStableDiffusionInpainter` (diffusers
      `StableDiffusionXLInpaintPipeline` is the reference for a
      pico parity test). A 9-channel SDXL inpainting UNet goes
      through `AcceptsUNetInChannels` as on SD 1.x; untested.
    - Few-step UNets shipped as a file to put in `unet/`
      (SDXL-Lightning, recalled: `ByteDance/SDXL-Lightning`, Euler
      with trailing spacing) or as a LoRA: no code is expected
      after XL8 and XL13; not measured.
    - Refused on SDXL, with what each needs: textual inversion
      (recalled: SDXL embedding files hold one table per slot,
      `clip_l` and `clip_g`; `FInversionVectors` is per pipeline);
      Prompt-to-Prompt (a pooled vector for the edit prompt);
      null-text inversion (`NullTextInversion` must fill the
      add-embeds input); ControlNet (`BuildControlNet` must build
      `add_embedding` and the conditioner must pass the added
      conditioning); T2I-Adapter XL, IP-Adapter SDXL and
      `StableDiffusionXLInstructPix2PixPipeline` (not examined).
    - kohya SDXL LoRA files that name UNet modules by the original
      block names (`lora_unet_input_blocks_...`, recalled):
      diffusers maps them in `loaders/lora_conversion_utils.py`
      (in the venv); port that mapping and run one real community
      file on Colab.
  - Out of scope, with the reason:
    - The SDXL refiner (`StableDiffusionXLImg2ImgPipeline` with
      `requires_aesthetics_score`): its UNet takes five time ids
      (original size, crop, aesthetic score), which
      `ReadSDUNetConfigFromJSONText` and `SDUNetFillAddEmbeds`
      cannot express (both fix six); it has slot 1 only; and base
      plus refiner needs `denoising_end` / `denoising_start`. XL4
      makes the constructor refuse that folder.
    - Single-file `.safetensors` checkpoints
      (`sd_xl_base_1.0.safetensors`, Civitai files): the pipeline
      reads a diffusers folder for SD 1.5 too; a single-file reader
      is a separate entry covering SD 1.5 and SDXL together.
    - `*.fp16.safetensors` variant files: see the F16 item below;
      XL10 uses the F32 files.
    - Attention slicing: the pipeline has none for SD 1.5; XL11
      decides whether SDXL needs it.

- [ ] bitsandbytes 4-bit checkpoints as `save_pretrained` writes them (NF4
      and FP4, with and without double quantization) load through
      `BuildFromPretrained`, ChatTerminal and ChatServer (plan written
      2026-11-30; replaces the old "NF4 double-quantized absmax" item). In
      this entry "bnb 4-bit file" means a safetensors file that a
      bitsandbytes 4-bit `save_pretrained` wrote, "quantized linear" means
      one `nn.Linear` weight that bitsandbytes stored as 4-bit codes,
      "sibling tensors" means the extra tensors bitsandbytes stores next to
      it, and "decode" means turning the 4-bit codes into FP32 values.
      State of the code, read on branch a20:
      - `DequantizeNF4` (neuralnf4.pas:101) decodes a whole tensor from packed
        codes and an FP32 absmax array with the built-in NF4 codebook
        `cNF4Code`. It has no FP4 codebook and no way to start at an element
        other than 0.
      - `IsNF4QuantizedTensor` (neuralpretrained.pas:21284) and
        `LoadNF4QuantizedTensorFlat` (21308) are called from two places only:
        `LoadLlamaLinearWeights` (21647, 21704, 21718, 21830, 21845) and
        `StageTensorSlabFlat` (21522). So the builders that load every linear
        through `LoadLlamaLinearWeights` accept the form the fixture
        `pico_nf4_linear.safetensors` has (U8 `weight` + F32 `weight.absmax`,
        nothing else); every other importer raises 'unsupported dtype "U8"'
        from `TNNetSafeTensorsReader.LoadTensorFlat` (neuralsafetensors.pas:
        1195) or fails its `[out, in]` shape check. The route is in the
        Llama linear loader, not in the tensor reader.
      - `LoadNF4QuantizedTensorFlat` raises (21318-21328) when
        `.nested_absmax`, `.nested_quant_map`, `.quant_state.bitsandbytes__nf4`
        or `.quant_state.bitsandbytes__fp4` exists, or `.absmax` is not F32.
        It takes the block size as the constant 64 and never reads
        `.quant_map`.
      - A quantized linear answers `CanStreamTensorRows` false, so
        `LoadLlamaLinearWeights` switches off the direct int8 route (21704)
        and the row-stream route (21830), decodes the whole `[SrcRows,
        InDim]` tensor to FP32 per call, and takes the FP32 route
        (`EnsureWritableImportWeights`, 21730).
      - `TNNetLoRAMergeReader.ReadAdapterModules` (22508-22514) refuses a
        base tensor whose dtype is not F32/F16/BF16, so a LoRA adapter over
        a bnb 4-bit file raises.
      - Nothing reads `quantization_config` from `config.json`, and nothing
        handles the bitsandbytes 8-bit form (`grep` for `SCB`, `load_in_8bit`
        in `neural/` finds nothing): an 8-bit file raises 'unsupported dtype
        "I8"'.
      - Tensors bitsandbytes leaves unquantized (embeddings, LM head, norms,
        biases) need no code: `ReadElementsInto` (neuralsafetensors.pas:1155)
        decodes F32, F16 and BF16 per tensor, so mixed dtypes in one file
        already load.
      What a bnb 4-bit file holds. Read in the local transformers 5.17.0
      source (`quantizers/quantizer_bnb_4bit.py`, `get_weight_conversions`):
      the loader collects seven keys per quantized linear: `weight`,
      `weight.absmax`, `weight.quant_map`, `weight.nested_absmax`,
      `weight.nested_quant_map`, `weight.quant_state.bitsandbytes__nf4`,
      `weight.quant_state.bitsandbytes__fp4`. bitsandbytes itself is not
      installed in `~/x`, so everything in the next list is RECALLED from
      `bitsandbytes/functional.py` (`QuantState.as_dict`, `quantize_4bit`,
      `dequantize_4bit`) and BN1 checks each line against the real library
      before any Pascal changes:
      - `weight`: U8, shape `[ceil(n/2), 1]`, two codes per byte, high
        nibble = even element, over the matrix flattened row-major.
      - `weight.quant_map`: F32 `[16]`, the codebook (NF4 or FP4 values).
      - `weight.quant_state.bitsandbytes__<type>`: U8 `[len]`, the UTF-8
        bytes of a JSON object with `quant_type`, `blocksize` (64), `dtype`
        (dtype of the original weight, e.g. "float16"), `shape` (`[out,
        in]`), and for double quantization `nested_blocksize` (256),
        `nested_dtype`, `nested_offset`. bitsandbytes writes it for EVERY
        quantized linear, single or double.
      - Single quantization: `weight.absmax` is F32 `[ceil(n/64)]`. Decode:
        `quant_map[code] * absmax[element div 64]`.
      - Double quantization (`bnb_4bit_use_double_quant`): `weight.absmax` is
        U8 `[ceil(n/64)]`, `weight.nested_absmax` F32 `[ceil(blocks/256)]`,
        `weight.nested_quant_map` F32 `[256]`. Decode of block b:
        `absmax[b] = nested_quant_map[code_b] * nested_absmax[b div 256] +
        nested_offset`.
      - Open question for BN1: whether `weight.quant_map` of an FP4 file
        holds the values the bitsandbytes FP4 kernel multiplies by, in the
        kernel's code order. If not, the FP4 codebook is a constant taken
        from the kernel instead of from the file.
      Consequence, if the recalled list holds: the present guard refuses
      every real bnb 4-bit file, not only the double-quantized ones, because
      `quant_state.bitsandbytes__nf4` is always there. The form the fixture
      `pico_nf4_linear.safetensors` has is a form bitsandbytes never writes.
      Design decisions for the subtasks:
      - The decode moves into a tensor reader, `TNNetBnb4bitReader`, built
        the way `TNNetGGUFReader` (neuralgguf.pas:168) serves its quantized
        dtypes: logical `[out, in]` shape, FP32 from `LoadTensorFlat`, FP32
        row ranges from `LoadTensorRowsFlat`. `CreatePretrainedTensorReader`
        (19064, 170 call sites) returns it, so every builder that opens its
        checkpoint there accepts a bnb 4-bit file without a change, the
        direct int8 and int4 row routes work, and the Llama loader keeps no
        NF4 branch. The three places that call
        `TNNetSafeTensorsReader.Create` directly (neuralpretrained.pas:79790,
        79931, 115848) and `.bin` files (`TNNetTorchBinReader`) stay as they
        are.
      - Int4 weights: `TNNetVolumeQuant4` (neuralvolume.pas:1117) is the
        Q4_0 layout: codes `(q - 8) * scale`, 16 evenly spaced levels, one
        scale per block of 32 inside a row. NF4 and FP4 have 16 unevenly
        spaced levels and one absmax per block of 64 over the flattened
        matrix, so no scale makes a Q4_0 block equal to an NF4 block and the
        copy that `NeuralImportInt4FromQ4_0` does for GGUF Q4_0 is not
        possible. Under `--int4` the route is: the reader decodes rows to
        FP32, `NeuralImportInt4FromRows` quantizes each row to Q4_0. The
        weights are quantized twice; BN6 measures the cost. With row
        streaming the FP32 held during load is one chunk of about 4 MB of
        rows (`ChunkRows`, 21748), not the tensor. Keeping the NF4 codes in
        the loaded `TNNet` would need a new weight row format with its own
        kernels; this entry does not plan it.
      - `quantization_config` in `config.json`: the reader does not read it.
        `quant_state` states type, block size, shape and nesting per tensor;
        `bnb_4bit_compute_dtype` only sets the dtype bitsandbytes computes
        in. The reference tool of BN6 reads it to configure transformers.
      - bitsandbytes 8-bit files (`load_in_8bit`; keys `weight` I8, `SCB`,
        `weight_format`, read in `quantizer_bnb_8bit.py:173`): decoding is
        not in this entry. BN4 makes the reader factory raise an error that
        names the format. For a later entry: transformers decodes it as
        `weight * SCB[row] / 127` (`integrations/bitsandbytes.py`,
        `dequantize_bnb_weight`).
      Colab: the "Colab procedure" paragraph of "GGUF Feature A" applies
      to BN1 and BN6 with these differences: machine `schu-colab new NAME
      --gpu T4` (bitsandbytes needs CUDA on the versions where its CPU 4-bit
      kernels are missing; T4 is the cheapest CUDA machine); the recipe adds
      `pip: [bitsandbytes, accelerate, peft]`. Repository names below are
      RECALLED: `unsloth/SmolLM2-135M-Instruct-bnb-4bit`,
      `unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit`,
      `unsloth/gemma-2-2b-it-bnb-4bit`; BN1 checks that each exists and is
      ungated, and replaces a missing one with another `*-bnb-4bit`
      repository of the same base model. Subtasks run in this order; each
      local one ends with lazbuild -B and the default and -dAVX2 suites
      passing under the 3 GB cap.
  - [ ] BN1. The format, settled with real bitsandbytes, and pico fixtures
        from it (Colab, T4). New `tools/make_pico_bnb_fixture.py` (replaces
        `tools/make_pico_nf4_fixture.py`'s safetensors output; the
        `pico_nf4.json` part stays). It builds one random `LlamaForCausalLM`
        (hidden 64, intermediate 272, 1 layer, 4 heads, 2 KV heads, vocab
        64, 32 positions; `gate_proj` then has 272 absmax blocks, which is
        two nested blocks), and writes under `tests/fixtures/pico_bnb/`
        five folders through `BitsAndBytesConfig` + `save_pretrained`:
        `nf4`, `nf4_dq`, `fp4`, `fp4_dq` quantized from the float32 net and
        `nf4_dq_f16` quantized from the float16 net. Per folder:
        `model.safetensors`, `config.json`, `dequant.safetensors` (F32, same
        names, `bnb.functional.dequantize_4bit` of every quantized linear),
        `logits.json` (transformers logits for three fixed id sequences,
        `bnb_4bit_compute_dtype` float32), `listing.json` (name, dtype,
        shape of every tensor and the decoded `quant_state` text). It also
        writes `pico_bnb/int8_keys.safetensors` (three tensors
        `model.layers.0.self_attn.q_proj.weight` I8, `.SCB`,
        `.weight_format`, made with numpy). The tool carries its own numpy
        decode following the recalled list above and prints, per folder, max
        |numpy decode - `dequant.safetensors`|. Also on the VM: download the
        three recalled repositories and print the listing of one quantized
        linear of each. Acceptance: the numpy decode is within 1e-6 of
        bitsandbytes in the four float32 folders, and the measured max
        relative difference of `nf4_dq_f16` is written into this entry
        (bitsandbytes decodes into the `dtype` of `quant_state`, so that
        reference is FP16); every recalled line above and the FP4 open
        question is marked confirmed or corrected in this entry; the
        committed files total under 1 MB; the three repository names are
        confirmed or replaced here. If a line was wrong, correct BN2-BN6 in
        this entry before closing BN1. Depends on: nothing.
  - [ ] BN2. Decode of an element range with a given codebook, and the
        absmax of double quantization. In neuralnf4.pas add
        `DequantizeBnb4bit(Codes: PByte; Codebook, Absmax: PSingle;
        FirstElement, NumElements: Int64; Dest: PSingle; BlockSize: Int64)`:
        `Codes` and `Absmax` point at the byte and the block scale that hold
        element `FirstElement`. It is the loop of `DequantizeNF4` (101-153)
        with the codebook as a parameter and a start inside a block and
        inside a byte; that loop already handles a block that starts on a
        low nibble. `DequantizeNF4` becomes a call to it with `cNF4Code` and
        `FirstElement` 0, so the three `TestNF4Dequant*` tests stay
        unchanged. Add `DecodeBnbNestedAbsmax(AbsmaxCodes: PByte;
        NestedQuantMap, NestedAbsmax: PSingle; FirstBlock, NumBlocks,
        NestedBlockSize: Int64; NestedOffset: single; Dest: PSingle)` with
        the formula BN1 confirmed. Correct the unit header (19-25), which
        says double quantization is unsupported. Tests in
        TestNeuralPretrained.pas: `TestBnb4bitDequantElementRange` (n = 200,
        block sizes 64 and 7: every `(FirstElement, NumElements)` range is
        bit-equal to the same span of the whole decode) and
        `TestBnbNestedAbsmaxAgainstBitsandbytes` (for `gate_proj` of
        `pico_bnb/nf4_dq`: `DecodeBnbNestedAbsmax` then `DequantizeBnb4bit`
        on the raw tensors gives `dequant.safetensors` within 1e-6).
        Depends on BN1.
  - [ ] BN3. `TNNetBnb4bitReader = class(TNNetSafeTensorsReader)` in
        neuralnf4.pas (the unit gains `neuralsafetensors`, `neuralvolume`,
        `fpjson`; `TNNetGGUFReader` is the model for a format unit that owns
        its reader). `Create(pFileName)` calls the inherited constructor,
        so single files and `model.safetensors.index.json` shards both
        open, then for every tensor named `X.quant_state.bitsandbytes__nf4`
        or `__fp4`: parses the JSON; checks `X` is U8 with `ceil(n/2)` bytes
        and that the sibling tensors the JSON implies exist with the
        expected dtype and element count (a missing one, or a `weight`
        stored in another `bnb_4bit_quant_storage` dtype, raises
        `ENF4Error` naming the tensor); keeps per quantized linear the
        codebook, the block size, and for double quantization
        `nested_quant_map`, `nested_absmax` and the offset; sets the
        `FTensors` entry of `X` to the logical shape and to dtype 'NF4' or
        'FP4'; removes the sibling tensors from the name table (the
        compaction `RemoveTensorsWithPrefix`, neuralsafetensors.pas:965,
        does for a prefix). It does not hold a whole absmax array per
        tensor: a 7B checkpoint has about 1e8 blocks. Overrides:
        `CanStreamTensorRows` (true for a quantized linear, inherited
        otherwise), `LoadTensorRowsFlat` (reads the code bytes and the
        absmax span of the requested elements through a staging buffer of
        `NeuralLoaderStageBytes`, then BN2's two routines), `LoadTensorFlat`
        (the same over all rows). Public `QuantizedTensorCount`,
        `QuantType(const pName)`, `IsDoubleQuantized(const pName)`. Tests:
        `TestBnb4bitReaderAgainstBitsandbytes` (five folders: every tensor
        of `dequant.safetensors` equals `LoadTensorFlat` within 1e-6, for
        `nf4_dq_f16` within the relative number BN1 recorded; `DimSize`
        gives `[out, in]`; `HasTensor` is false for each sibling tensor; an
        F16 embedding of `nf4_dq_f16` loads through the inherited path) and
        `TestBnb4bitReaderRowRanges` (rows 0..0, a middle range with an odd
        first row, and the last row of `gate_proj` are bit-equal to the same
        rows of `LoadTensorFlat`). Depends on BN2.
  - [ ] BN4. `CreatePretrainedTensorReader` returns the reader, and the old
        route goes. In neuralpretrained.pas:19064, after the safetensors
        reader opens: if any tensor name ends in
        `.quant_state.bitsandbytes__nf4` / `__fp4`, free it and return
        `TNNetBnb4bitReader.Create(FileName)`; if any name ends in `.SCB`
        beside an I8 `weight`, raise `EPretrainedImportError` saying the
        file is a bitsandbytes 8-bit (LLM.int8) checkpoint and that the
        4-bit form or the original loads. Add the unit variable
        `NeuralPretrainedBnb4bitTensorCount` beside
        `NeuralImportInt4LayerCount` (19005, same zero-before, read-after
        use); the factory adds `QuantizedTensorCount` to it. Delete
        `IsNF4QuantizedTensor`, `LoadNF4QuantizedTensorFlat` (declarations
        566-571, bodies 21278-21355) and their five uses in
        `LoadLlamaLinearWeights`; `StageTensorSlabFlat` (21522) keeps only
        `Reader.LoadTensorFlat`; correct the comments that list packed NF4
        among the readers with no row view (21574, 21826, 24916, 76405).
        Delete `TestNF4ImporterLinearParity`,
        `TestNF4ImporterRejectsDoubleQuant` and the fixtures
        `pico_nf4_linear.*`, `pico_nf4_doublequant.safetensors`. In
        `TChatEngine.LoadModel` (neuralchatengine.pas:2341-2354) zero the
        counter before the build and, when it is above 0, print one
        `Notice` after it: the count, and that under `--int8` / `--int4`
        the rows are quantized a second time. Tests:
        `TestBuildFromPretrainedBnb4bitLogitParity` (`BuildFromPretrained`
        on each of the five folders, FP32: logits within 1e-4 of
        `logits.json`, and for `nf4_dq_f16` equal argmax with max |logit
        difference| < 0.05; the counter reads 7; with `pQuantizeInt8` the
        argmax equals the FP32 argmax at every position and no projection
        layer holds FP32 weights; with `NeuralImportInt4FromRows` set,
        `NeuralImportInt4FromRowsLayerCount` is above 0 and
        `NeuralImportInt4LayerCount` stays 0) and
        `TestBnb8bitCheckpointRaises`
        (`int8_keys.safetensors`). Depends on BN3.
  - [ ] BN5. A LoRA adapter over a bnb 4-bit file (the usual pairing: QLoRA
        adapters name a `*-bnb-4bit` repository as their base).
        `TNNetLoRAMergeReader.ReadAdapterModules` (22508-22514) tests the
        base dtype against F32/F16/BF16; replace that test with
        `FBase.CanStreamTensorRows(BaseName)`, which is the same condition
        for `TNNetSafeTensorsReader` (neuralsafetensors.pas:1228) and is
        also true for a quantized linear of `TNNetBnb4bitReader`. Check
        first that `TNNetGGUFReader` bases still behave as
        `TestLoRAMergeRejectsUnsupportedAdapters` expects, and keep the
        refusal for them if that test needs it. Test
        `TestLoRAMergeOverBnb4bitBase`: the test writes a rank-2 adapter for
        `q_proj` and `v_proj` of `pico_bnb/nf4_dq` with
        `TNNetSafeTensorsWriter` plus an `adapter_config.json`; the merged
        `LoadTensorFlat` and a middle `LoadTensorRowsFlat` range equal the
        reader's rows plus `(alpha / r) * B @ A` computed in the test,
        within 1e-6; `BuildFromPretrained(..., pLoRAAdapterDir)` builds and
        its logits differ from the adapter-free build. Depends on BN4.
  - [ ] BN6. Real bnb 4-bit files against bitsandbytes and transformers
        (Colab, T4). New `tools/bnb_reference.py`, run on the VM per
        repository: loads it with transformers + bitsandbytes on CUDA with
        the file's `quantization_config` but `bnb_4bit_compute_dtype`
        float32; saves `dequantize_4bit` of the seven quantized linears of
        the first and the last block as F32 safetensors, with
        `quant_state.dtype` set to float32 first so that the reference is
        FP32 (RECALLED that `dequantize_4bit` picks its kernel from that
        field; if it does not, keep the file's dtype and use the relative
        number of BN1); saves logits for 64 fixed ids, the ids of one fixed
        two-message chat rendered with the repository's template, and 32
        greedy ids. New opt-in test
        `TestBnb4bitRealCheckpointAgainstBitsandbytes` (`NEURAL_BNB_DIR`,
        `NEURAL_BNB_REFERENCE`; the `NEURAL_KOKORO82M_DIR` pattern,
        TestNeuralPretrained.pas:26464). Acceptance on the three
        repositories BN1 confirmed: (a) every saved tensor equals
        `TNNetBnb4bitReader.LoadTensorFlat` within 1e-6; (b)
        `BuildFromPretrained` FP32 has the transformers argmax at all 64
        positions and max |logit difference| < 0.05; (c) `TChatEngine` with
        `--greedy --fp32` produces the same prompt ids and the same first
        16 generated ids. Then measure `ChatTerminal DIR --greedy --stats -p
        "..." --max-new-tokens 128` on the Qwen2.5-0.5B repository under
        `--fp32`, `--int8`, `--int4`, and under the same three flags on the
        original `Qwen/Qwen2.5-0.5B-Instruct`: load seconds, peak RSS
        (`/usr/bin/time -v`), decode tok/s, and how many of the 128 ids
        equal that directory's `--fp32` ids. The 2x3 table and the
        `Notice` text go into `examples/ChatTerminal/README.md`; start
        ChatServer once on the bnb directory and record that it answers one
        request. A failed (a)-(c) is a defect to fix in this subtask.
        `--gpu` is not measured: after the load the `TNNet` holds FP32,
        int8 or int4 rows like any other checkpoint. Depends on BN4.

- [ ] SentencePiece `precompiled_charsmap`: `TNeuralHFTokenizer` applies it
      from a `tokenizer.json` (`"Precompiled"` normalizer) and from a raw
      `.model` (`normalizer_spec`), and loads the normalizer / pre-tokenizer
      entries that real files put next to it (plan written 2026-11-30;
      replaces the old one-paragraph item). In this entry "charsmap" means
      the `precompiled_charsmap` byte string, "tokenizers procedure" means
      the way the `tokenizers` crate applies a charsmap, "SentencePiece
      procedure" means the way SentencePiece applies it; the two give
      different text and each file format needs its own. Line numbers are
      neural/neuralhftokenizer.pas unless a file is named.
      State of the code, read on branch a20:
      - `AddNormalizer` (1830-1890) accepts Sequence, Prepend, Replace,
        Lowercase, BertNormalizer, NFC/NFD/NFKC/NFKD and raises 'Unsupported
        normalizer type' for the rest (1889). It does not keep the order of
        a Sequence: it writes `FNormUnicodeForm`, `FNormPrepend`,
        `FNormReplaceFrom/To`, and `EncodeSegment` applies the Unicode form
        first for every path (4676-4685), then Prepend, then the Replace
        list, in the metaspace-family branch only (4850-4854).
      - Defect: a `Replace` whose pattern is `{"Regex": ...}` other than
        `\s+` falls into the literal branch (1853-1859), which reads
        `pattern.String` = '' and so replaces nothing, without an error.
        The unit has no regex engine (2050); it matches known patterns
        verbatim. `Lowercase` and `Replace(\s+)` raise unless the CLIP Split
        is present (2375).
      - `AddPreTokenizer` (1964-2138) has no `WhitespaceSplit` and no
        `Punctuation`: both raise 'Unsupported pre_tokenizer type' (2136).
      - `LoadSentencePieceModel` (2732) skips `normalizer_spec` (ModelProto
        field 3; comment 2728, 2861) and hard-wires prepend 'always' and
        space -> U+2581 (2992-3003). It never removes extra whitespace, so
        "a  b" gives a lone U+2581 piece where SentencePiece gives none. Its
        declaration comment (357-362) still says a BPE `.model` raises;
        the header (76-85) is right about BPE.
      - No grapheme segmentation exists in neural/. Unicode tables that
        exist: `cUnicodeLetterRanges/NumberRanges/MarkRanges`
        (neuralunicodeclasses.inc, Unicode 15.0, from
        tools/gen_unicode_class_tables.py), `CPInRanges` (1034),
        `IsWhitespaceCP` (1014, equal to Unicode White_Space),
        `NextCodePoint` (621), `HFWriteCodePointUTF8` (671),
        `UnicodeNormalize` (930).
      - `EncodeWithOffsets` (4999) aligns each token by matching its decoded
        bytes against the source text; a token whose text a normalizer
        changed keeps Start=0/Length=0. That already holds for NFKC and
        stays so for the charsmap; this entry adds no offset map.
      - No test of a SentencePiece-family importer loads a tokenizer; all
        feed ids from fixtures. Text reaches a charsmap tokenizer in three
        places today: examples/MusicGenText/MusicGenText.lpr:186 prefers
        `spiece.model` of `t5-base` and loads it at 346 (charsmap skipped,
        ids wrong on any text the charsmap changes or that has repeated
        spaces); examples/DebertaReranker/DebertaReranker.lpr:194 and
        examples/Rerank (bge-reranker, XLM-R vocabulary) load
        `tokenizer.json` and are expected to raise on it. Importers whose
        checkpoints ship a charsmap tokenizer and have no text path yet:
        `BuildT5FromSafeTensors` (also the text encoder for PixArt,
        CogVideoX, MusicGen, Parler, BLIP-2), `BuildXLMRobertaFromSafeTensors`,
        `BuildDebertaV2FromSafeTensors`, `BuildMBartFromSafeTensors`,
        `BuildPegasusFromSafeTensors`, `BuildM2M100FromSafeTensors` (NLLB),
        `BuildMarianFromSafeTensors`, `BuildSeamlessM4TFromSafeTensors`,
        `BuildSigLIPFromSafeTensors`, `BuildTrOCRFromSafeTensors`
        (trocr-small). ALBERT, XLNet, RemBERT, CamemBERT, BigBird have no
        importer.
      What the files hold, from ~/x (transformers 5.17.0
      `convert_slow_tokenizer.py` and `models/*/tokenization_*.py`):
      - Normalizer: T5, XLM-R, CamemBERT classes: `Precompiled` alone.
        NLLB, Pegasus classes: `Sequence[Precompiled, Replace(Regex " {2,}",
        " ")]`. `SpmConverter.normalizer` (774; used by mBART, mBART-50,
        SeamlessM4T, BigBird, XGLM, Reformer): `Sequence[Precompiled,
        Strip(left=false, right=true), Replace(Regex " {2,}", "▁")]`.
        `DebertaV2Converter` (931): `[Lowercase,] Strip, Precompiled,
        Replace(Regex " {2,}", " ")`. ALBERT, XLNet, RemBERT: `Replace`
        literals, `NFKD`, `StripAccents`, `Lowercase`, `Precompiled`,
        `Replace(Regex " {2,}", " ")`. Gemma and Llama converters emit no
        `Precompiled`. No converter emits `Nmt` or the `ByteLevel`
        normalizer. RECALLED, for PC6 to check: files published with
        transformers 4.x (t5-small, xlm-roberta-base) hold
        `Sequence[Precompiled, Replace(Regex " {2,}", " ")]`.
      - Pre-tokenizer: T5, XLM-R, ALBERT, XLNet, CamemBERT, mBART classes:
        `Sequence[WhitespaceSplit, Metaspace]`. NLLB, Pegasus, the generic
        converter: `Metaspace`. DeBERTa-v2: `Sequence[Metaspace]`, with
        `Punctuation` first only under `split_by_punct`.
      - `normalizer_spec` fields (read from `sentencepiece_model_pb2_new.py`):
        1 `name`, 2 `precompiled_charsmap`, 3 `add_dummy_prefix`, 4
        `remove_extra_whitespaces`, 5 `escape_whitespaces` (all three
        default true), 6 `normalization_rule_tsv`; `trainer_spec` 24
        `treat_whitespace_as_suffix`.
      Local oracles (no network needed): `tokenizers` 0.23.2 in ~/x has
      `normalizers.Precompiled` (compiled, no source). `sentencepiece` is
      NOT installed in ~/x, so tools/make_pico_spm_fixture.py cannot run
      there; `curated_tokenizers.SentencePieceProcessor` (in ~/x) is a
      compiled SentencePiece that encodes but cannot train. Its test file
      `~/x/lib/python3.12/site-packages/curated_tokenizers/tests/toy.model`
      (253,270 bytes, Unigram, 1000 pieces, all three flags true) carries a
      real `nmt_nfkc` charsmap of 237,539 bytes. No `tokenizer.json` or
      `.model` with a charsmap is in tests/fixtures or ~/.cache/huggingface.
      Charsmap layout and both procedures were RECALLED and then checked on
      2026-11-30 with a Python re-implementation against both oracles on
      that charsmap (20,000 random strings each, 0 differences). The
      planning agent ran that check once, with throwaway scripts that are
      not in the repository; the PC1 and PC2 tests are the proof that
      counts, and a difference there overrides this text:
      - Layout: uint32 LE `TrieBytes` (177,152 here); `TrieBytes div 4`
        uint32 LE units; the rest is NUL-terminated UTF-8 replacement
        strings. Unit `U`: has-leaf = bit 8; label = `U and $800000FF`;
        offset = `(U shr 10) shl ((U and $200) shr 6)`; value = `U and
        $7FFFFFFF`, a byte index into the replacement strings.
      - Prefix search over key bytes: `Pos := 0; Pos := Pos xor
        offset(Unit[0])`; per byte B (stop at a NUL): `Pos := Pos xor B`;
        stop if `label(Unit[Pos]) <> B`; `Pos := Pos xor offset(Unit[Pos])`;
        if that unit has a leaf, `value(Unit[Pos])` is the match for the
        prefix read so far.
      - SentencePiece procedure: at each position take the LONGEST matching
        prefix and emit its replacement; with no match copy one UTF-8
        character (an invalid byte becomes U+FFFD). Around it: with
        `remove_extra_whitespaces` skip leading replacements equal to ' ',
        drop a leading ' ' of a replacement that follows a space, strip
        trailing spaces; `add_dummy_prefix` puts one space first unless the
        text is empty; `escape_whitespaces` writes each ' ' as U+2581.
      - tokenizers procedure: split the text into extended grapheme
        clusters; for a cluster shorter than 6 bytes take the SHORTEST
        matching prefix and replace the WHOLE cluster with it (so 'a' +
        U+0303 + U+0301 loses the U+0301); otherwise, and when the cluster
        has no match, do the same per code point, copying a code point with
        no match. Because only clusters under 6 bytes differ from the
        per-code-point result, rules GB3, GB4, GB5, GB9, GB9a, GB9b with the
        classes CR, LF, Control, Extend, ZWJ, SpacingMark, Prepend are
        enough: a Python version with only these, classes taken from the
        `regex` module (Unicode 15.0), matched `tokenizers` on 60,000 random
        strings over U+0020..U+2FFFF. Hangul, regional-indicator and emoji
        rules are not needed.
      Not planned here, they keep raising with the type in the message:
      `Lowercase` and `StripAccents` outside the paths that have them
      (`LowercaseCP` covers Latin only; their users ALBERT, XLNet, RemBERT
      have no importer), `Nmt`, the `ByteLevel` normalizer, `Punctuation`,
      any `Replace` regex other than `\s+` and ` {2,}`.
      Ordering with "GGUF Feature A": GA3 and GA4 change `LoadFromGGUF`
      only; PC1-PC6 change `AddNormalizer`, `AddPreTokenizer`, the
      metaspace-family branch of `EncodeSegment` and
      `LoadSentencePieceModel`, so either group can go first. PC7 needs GA4.
      Subtasks run in this order; each local one ends with lazbuild -B and
      the default and -dAVX2 suites passing under the 3 GB cap.
  - [ ] PC1. Charsmap reader, SentencePiece procedure, and the fixtures.
        New `tools/make_precompiled_charsmap_fixture.py` (run with
        /home/bpsa/x/bin/python; imports `tokenizers`, `curated_tokenizers`,
        `transformers.utils.sentencepiece_model_pb2_new`). It copies
        toy.model to `tests/fixtures/toy_spm_nmt_nfkc.model`; builds with
        `tokenizers` a Unigram tokenizer from its pieces with normalizer
        `Sequence[Precompiled, Replace(Regex " {2,}", " ")]` and
        pre-tokenizer `Sequence[WhitespaceSplit, Metaspace]` and saves
        `toy_unigram_precompiled_tokenizer.json`; writes
        `precompiled_charsmap_cases.json` with, for a fixed text set, the
        `Precompiled.normalize_str` output, the joined `encode_as_pieces`
        output for the four flag settings {all true; no dummy prefix; no
        whitespace removal; no escape} (variants made in memory by editing
        `normalizer_spec` and `from_protobuf`), the `tokenizers` ids and the
        SentencePiece ids. Text set: full-width and half-width forms (with
        dakuten), ligatures, combining sequences including 'a' U+0303
        U+0301, Thai, Devanagari, CR LF, tab, U+0007, U+200B, U+00AD,
        U+FEFF, U+00A0, U+3000, CJK compatibility (U+337F, U+2460, U+3314),
        Hangul jamo, an emoji ZWJ sequence, leading / trailing / repeated
        spaces, an invalid UTF-8 byte (SentencePiece cases only), plus 300
        seeded random strings. Pascal: new class
        `TNeuralPrecompiledCharsMap` in neuralhftokenizer.pas (interface
        section): `LoadFromBytes`, `LoadFromBase64` (FPC `base64` unit),
        `FindPrefix(P: PAnsiChar; ByteCount: integer; Longest: boolean; out
        MatchedBytes: integer; out Replacement: string): boolean`, and
        `NormalizeSentencePiece(const Text: string; AddDummyPrefix,
        RemoveExtraWhitespaces, EscapeWhitespaces: boolean): string`, which
        also works with an empty charsmap. Reuse `NextCodePoint`. A unit
        index outside the array raises EHFTokenizerError. Test in
        tests/TestNeuralHFTokenizer.pas: `TestPrecompiledCharsMapSentencePiece`
        reads the base64 charsmap out of the tokenizer.json fixture and
        asserts `NormalizeSentencePiece` equals the pinned string for every
        text and all four flag settings. Committed files stay under 1 MB.
        Depends on: nothing.
  - [ ] PC2. tokenizers procedure. Extend tools/gen_unicode_class_tables.py
        to emit `cGraphemeExtendRanges`, `cGraphemeSpacingMarkRanges`,
        `cGraphemePrependRanges`, `cGraphemeControlRanges` into
        neuralunicodeclasses.inc from `regex` `\p{GCB=...}` (the existing
        three tables must come out unchanged). Add
        `TNeuralPrecompiledCharsMap.NormalizeGraphemes(const Text: string):
        string` with a nested cluster-end routine for the six rules above,
        using `CPInRanges` and `FindPrefix(Longest = false)`. Test
        `TestPrecompiledCharsMapGraphemes`: equal to the pinned
        `normalize_str` output on every text of the fixture. If a random
        text differs, the first suspect is a Unicode-version difference
        between `regex` and the crate; state it in this entry. Depends on
        PC1.
  - [ ] PC3. `AddNormalizer` keeps the order of a Sequence and accepts
        `Precompiled`, `Strip` and `Replace(Regex " {2,}")`. Replace
        `FNormPrepend` and `FNormReplaceFrom/To` (used only at 1402, 1441,
        1845-1858, 4850-4854) by one ordered list `FNormSteps` of
        `TNeuralHFNormStep` (kind: Unicode form, Prepend, literal Replace,
        space-run Replace, Strip left/right, Precompiled; text arguments),
        filled in file order, and one method `ApplyNormSteps(const Segment:
        string): string` that the metaspace-family branch calls in place of
        4850-4854. In that branch the Unicode form runs as a step, so the
        block at 4676-4685 skips it there; the other branches (WordPiece,
        CLIP, ByteLevel, Split) keep the block. `Strip` uses
        `IsWhitespaceCP`. The tokenizer owns one
        `TNeuralPrecompiledCharsMap` (freed in `ClearState` and the
        destructor). A `Replace` Regex that is neither `\s+` nor ` {2,}`
        raises EHFTokenizerError with the pattern (fixes the silent no-op).
        Tests: `TestNormalizerSequenceOrder` (inline JSON, as line 1151
        does: a toy Unigram vocabulary with `Sequence[Replace("``", "\""),
        NFKD]` against the reverse order on U+FF40 U+FF40, with expected
        ids worked out by hand in the test; `Strip` left/right; space-run
        Replace to " " and to "▁"); `TestUnsupportedReplaceRegexRaises`;
        every existing tokenizer test unchanged. The charsmap fixture still
        raises here, on `WhitespaceSplit`. Depends on PC2.
  - [ ] PC4. `WhitespaceSplit` pre-tokenizer. `AddPreTokenizer` accepts it
        only as `Sequence[WhitespaceSplit, Metaspace]` and sets
        `FWhitespaceSplitPreTok`; alone or in another Sequence it raises. In
        the metaspace-family branch, with the flag set, cut the normalized
        segment at runs of `IsWhitespaceCP` and give each word to the
        existing Metaspace code (prepend per `FMSPrependScheme`: 'always'
        on every word, 'first' on the first word of the first segment;
        `FMSSplit`); a segment of whitespace only emits nothing. Test
        `TestUnigramPrecompiledParityWithHF`: `LoadFromFile` of
        `toy_unigram_precompiled_tokenizer.json`, ids equal to the pinned
        `tokenizers` ids on every text; `EncodeWithOffsets` on the
        full-width text returns as many entries as `Encode` gives ids.
        Depends on PC3.
  - [ ] PC5. `LoadSentencePieceModel` reads `normalizer_spec`. Add
        `ParseNormalizerSpec` next to `ParseTrainerSpec` (fields 2-5; a
        non-empty charsmap goes to `LoadFromBytes`), read `trainer_spec`
        field 24 and raise when it is true. `EncodeSegment` calls
        `NormalizeSentencePiece` with the three flags for a `.model`
        tokenizer (new field `FSpmNormalize`) and then cuts at U+2581 with
        the existing `FMSSplit` code, without the space replacement and
        prepend of 2992-3003. First check in the code which piece types
        `LoadSentencePieceModel` turns into added tokens: `Encode` cuts
        those out before `EncodeSegment`, which stands in for
        SentencePiece's rule that a user-defined symbol is not normalized
        (RECALLED). Tests: `TestSentencePieceModelCharsMapParity`
        (`toy_spm_nmt_nfkc.model`, ids equal to the pinned SentencePiece
        ids on every text); the three existing `.model` tests unchanged.
        Correct the stale comments: 76-85, 357-362, 2728, 2861;
        neuralpretrained.pas 2378-2380, 3033-3036, 3137-3141, 7766-7767;
        the docstring of tools/make_pico_spm_fixture.py;
        examples/LlamaImport/README.md:39-40. Depends on PC1.
  - [ ] PC6. Real tokenizer files (Colab, CPU). The "Colab procedure"
        paragraph of "GGUF Feature A" applies with these differences: a
        plain `--gpu CPU` machine without `--high-mem`; the recipe adds
        `pip: [tokenizers, sentencepiece, transformers, protobuf]` and
        downloads tokenizer files only (`tokenizer.json`, `*.model`,
        `*.spm`, `tokenizer_config.json`); build tests/RunTests only.
        Repository names are RECALLED; replace a missing or gated one with
        another of the same family: google-t5/t5-small, google/flan-t5-small,
        google/mt5-small, FacebookAI/xlm-roberta-base,
        BAAI/bge-reranker-base, microsoft/deberta-v3-small,
        facebook/mbart-large-50, google/pegasus-xsum,
        facebook/nllb-200-distilled-600M, Helsinki-NLP/opus-mt-en-de,
        google/siglip-base-patch16-224, microsoft/trocr-small-printed. New
        `tools/tokenizer_parity_reference.py` writes per repository
        `reference_ids.json`: for each `tokenizer.json` the
        `Tokenizer.from_file(...).encode(text, add_special_tokens=False)`
        ids, for each `.model` / `.spm` the `SentencePieceProcessor.encode`
        ids, the `normalizer_spec` name and flags, and the normalizer and
        pre-tokenizer JSON without the charsmap; when a repository has no
        `tokenizer.json` it saves the one `AutoTokenizer` builds. Texts: the
        PC1 set plus 2,000 seeded random strings. New opt-in test
        `TestRealTokenizerAgainstReference`, skipped unless
        `NEURAL_TOKENIZER_PARITY_DIR` is set (the `NEURAL_KOKORO82M_DIR`
        pattern). Acceptance: ids equal on every text for every file of the
        twelve repositories. Fix what fails when the cause is in PC1-PC5
        code; when a file holds a type listed under "Not planned", write
        the type and the repository into this entry and leave that file
        out of the count. Also write into this entry: the normalizer /
        pre-tokenizer layout of each file (settles the RECALLED 4.x line)
        and the `normalizer_spec` name of each `.model`. Closes the
        tokenizer half of the "M2M100/NLLB translate demo" item and the
        "Tokenizer:" line under DocumentOCR when their files pass. Depends
        on PC4, PC5.
  - [ ] PC7. `LoadFromGGUF` "t5" path applies the charsmap. RECALLED keys,
        to check first against a real T5 `.gguf` or the llama.cpp
        converter source on the PC6 machine:
        `tokenizer.ggml.precompiled_charsmap` (uint8 array),
        `tokenizer.ggml.remove_extra_whitespaces`,
        `tokenizer.ggml.add_space_prefix`. The "t5" branch that GA4 creates
        loads them into the same fields PC5 sets; `SaveTokenizerToGGUF`
        writes them. Test `TestLoadFromGGUFT5CharsMapRoundTrip`:
        `toy_spm_nmt_nfkc.model` saved to GGUF and reloaded gives the PC1
        SentencePiece ids on every text. Depends on GA4, PC5.

- [ ] Reduced-precision activations, shared part: one chat-level accuracy
      and speed harness for the two entries below (plan written 2026-11-30).
      The two entries are separate features: `--experimental-fp16` changes
      OpenCL kernels only (`neural/neural.cl`, `neural/neuralopencl.pas`) and
      `--experimental-int8-input` changes CPU code only
      (`neural/neuralvolume.pas`, `neural/neuralnetwork.pas`). They share no
      kernel and no buffer. In one layer they exclude each other at run time:
      `TNNetConvolution.ShouldComputeInt8Int8CPU` (neuralnetwork.pas:123736)
      requires `not WillOpenCL()`. The only code they share is RP1.
      In the three entries "linear" means a `TNNetPointwiseConvLinear` layer
      (the class every `nn.Linear` of the Llama, GPT-2 and Mamba builders
      becomes, LM head included: neuralpretrained.pas:24748, 19408-19677,
      60010-60416), "bank" means `TNNetMoEExpertBankGateUp` or
      `TNNetMoEExpertBankDown` (the FFN of qwen3_moe and olmoe,
      neuralpretrained.pas:23158), "weight mode" means `--int8`, `--int4` or
      `--fp32`, and "B operand" means the activation matrix of a GEMM
      (`FNumBs` columns of `FSize` elements); the A operand is the weights.
  - [x] RP1. Chat-level agreement test and A/B speed tool. In
        tests/TestNeuralPretrained.pas add `RunChatLogitAgreement(const
        ModelDir: string; const RefFlags, CandFlags: array of string;
        PositionCount, TokenCount: integer; out MaxRelDrift: double; out
        ArgmaxAgree, FirstFreeRunDiff: integer)`. It loads one `TChatEngine`
        per flag set, one after the other (the `RunEngine` pattern of
        `TestLlamaChatInt4RowImport`, line 8750). Reference engine:
        `GenerateFromIds` with `--greedy --max-new-tokens TokenCount` gives the
        reference ids; then `PrefillDecisionPrefix(PromptIds)` once and
        `ScoreDecisionBranch` (neuralchatengine.pas:481-485) on the first k
        reference ids for `PositionCount` evenly spaced k give one logit row
        per position. Candidate engine: the same calls on the same ids
        (teacher forcing), and its own greedy reply. Results: `MaxRelDrift` =
        largest |logit difference| over all positions divided by the largest
        |reference logit| (the measure `AssertInt8DriftPair` uses, line 6403);
        `ArgmaxAgree` = positions where both argmax ids are equal;
        `FirstFreeRunDiff` = index of the first id where the two greedy
        replies differ (TokenCount when none). A non-finite candidate logit
        fails the test. Two tests use it: `TestChatLogitAgreementPico`
        (`MakeChatModelDir('tiny_llama')`, line 13431; `--fp32 --cpu` against
        itself gives drift 0 and full agreement; `--int8 --cpu` against
        `--fp32 --cpu` gives 0 < drift < 5e-2) and the opt-in
        `TestChatReducedPrecisionRealCheckpoint`, skipped unless
        `NEURAL_CHAT_CHECK_DIR` is set (the `NEURAL_KOKORO82M_DIR` pattern,
        line 26464); it reads `NEURAL_CHAT_CHECK_REF_FLAGS`,
        `NEURAL_CHAT_CHECK_FLAGS`, `NEURAL_CHAT_CHECK_MAX_DRIFT` and
        `NEURAL_CHAT_CHECK_MIN_AGREE`, runs 32 positions over 128 tokens,
        prints the three results and asserts the two limits. New
        `tools/chat_ab_speed.py`: runs a ChatTerminal binary `-p PROMPT
        --greedy --max-new-tokens 256 --stats` three times per flag set,
        reads the decode tok/s from the `--stats` lines on stderr, prints the
        median per flag set and the ratio. Its first real use is FH8 and IA4.
        Subtask QG1 of the entry "qwen3_5 checkpoints under `--int4 --gpu`"
        below adds environment variables per flag set and the prefill tok/s.
        Depends on: nothing.
        Done 2026-12-03: `RunChatLogitAgreement`, `TestChatLogitAgreementPico`,
        `TestChatReducedPrecisionRealCheckpoint` in
        tests/TestNeuralPretrained.pas; `tools/chat_ab_speed.py`. Differences
        from the plan: (1) the routine has two more parameters, `PromptText`
        (one user message, rendered with `EncodeChat` through the reference
        engine's tokenizer and chat format; the real-checkpoint test uses
        it) and `PromptIds` (used when `PromptText` is ''; the pico test).
        (2) Each engine runs `--max-new-tokens TokenCount + 1` and takes the
        reply ids from `CachedTokens`, because `GenerateFromIds` returns
        text and never feeds (never caches) its last id; no engine change.
        (3) The fixture call is `MakeChatModelDir('llama')` (the routine adds
        `tiny_`), and the pico test writes the EOS-free 11-id tokenizer
        (`WriteEndOfTurnTokenizer(.., '', 0)`): with the fixture tokenizer
        the greedy reply stopped after 2 ids. Pico: prompt 4 ids, 10 tokens,
        4 positions, `--ctx 16`. (4) The real test prepends `--ctx 512` to
        both flag sets; defaults: REF `--fp32 --cpu`, FLAGS `--int8 --cpu`,
        MAX_DRIFT 5e-2, MIN_AGREE 32; positions k = 1 + i*(N-1)/31 over the
        N <= 128 reference ids. Tests on Colab L4 (session qg-l4b; the
        suites run without the cgroup cap, see below): cpu 4099 tests,
        0 failures, 141 s; avx2 4099, 1 failure, 134 s; opencl 4099,
        6 failures, 167 s; the failures are the same 7 tests as on the
        unchanged tree (TestStreamingDecoderT5AndALiBiCacheModes on avx2;
        TestBicubicUpsampleBackwardOpenCLParity,
        FusedSDPANonCausalOpenCLParity, FusedSDPAFlashCausalOpenCLParity,
        TestActivationOpenCLExtremeInputs, TestTiledGemmInt8OpenCLParity,
        TestRoPEOpenCLExtremeInputs on the L4). Real checkpoint, 0.8B,
        RunTestsCL, 32 positions over 128 tokens: `--int4 --gpu` against
        itself MaxRelDrift 0, ArgmaxAgree 32/32, FirstFreeRunDiff 128/128
        (38 s); `--int4 --gpu` against `--fp32 --cpu` MaxRelDrift 0.269,
        ArgmaxAgree 25/32, FirstFreeRunDiff 13/128 (139 s).
        `chat_ab_speed.py` on the 0.8B, default prompt, 256 tokens, 3 runs:
        `--int4 --gpu` 188.9/186.3/187.2, median 187.2 tok/s decode;
        `--int8 --gpu` median 161.5 tok/s (0.863 x).

- [ ] `--experimental-fp16` finished: half-precision activations in every
      GEMM a chat decode step runs on OpenCL (plan written 2026-11-30;
      replaces the old "FP16 (half-precision) OpenCL compute path" item). In
      this entry "half B" means a B operand stored as OpenCL `half` (2 bytes
      per element) and "half path" means a kernel that reads a half B.
      Corrections to the old item and to the survey that preceded this plan:
      - The old item said the FP32 kernels "still read FP32 weights". The
        open work is the B operand, not the weights.
      - `simpleGEMMT` (neural.cl:2264), `myGEMM5` (2367), `myGEMM6` (2435),
        `cai_dot_product2` and `cai_dot_product_simple` are in the program
        text, but no Pascal unit, example or test binds them (`grep` over
        `*.pas`, `*.lpr`, `*.inc` finds no use). They are not on any path
        and this entry does not touch them.
      - The half path needs no `cl_khr_fp16`. Every kernel reads `half`
        through `vload_half` / `vloada_half4` and writes it through
        `vstore_half`; these are core OpenCL and return or take `float`. No
        Pascal code queries the extension. A half-arithmetic variant is not
        planned.
      State of the code, read on branch a20.
      Where the flag is read: `ParseArgs` sets `Opt.ExperimentalFP16`
      (neuralchatengine.pas:987). `TChatEngine.LoadModel` clears it without
      `--gpu` (2274) and for every weight mode other than `--int8` (2279),
      prints the notice (2488) and assigns `TNNet.OpenCLFP16` on `NN`,
      `WindowNN` and `TailNN` before each `EnableOpenCL` (2497, 2502, 2513).
      `TNNet.FOpenCLFP16` (neuralnetwork.pas:21531) has two readers:
      `TNNetConvolutionBase.ShouldOpenCLFP16` (93360: `FQuantInt8 and
      FNN.FOpenCLFP16`) and `TNNet.PrepareForwardPass` (151562, the pass id of
      the shared half copy). examples/GemmBench has its own switch (`--b
      fp16`). No other program reads it.
      How a layer selects the kernel: `TNNetLayerConcatedWeights.EnableOpenCL`
      (93494) asks `ShouldOpenCLFP16`, fetches `cai_dot_product_int8_h` from
      the net's kernel list (`TNNet.GetKernel`, 150930) and sets
      `FFP16Active` only when that kernel exists. `PrepareInt8DotCL` (93589)
      passes `FFP16Active` to `TDotProductSharedKernel.PrepareForComputeInt8`
      (neuralopencl.pas:1519), which sets `FFP16Activations` (1542) and
      creates `FInputBufferBsFP16` (1560). From then on
      `TiledCodesKernelName` (2222), `PrepareSplitK` (2851) and the
      single-pass clone (3260) pick the `_h` entry point, and
      `TNNetConvolutionBase.EnableOpenCL` picks `cai_im2col_h` (93405).
      `TEasyOpenCL` compiles one program from neural.cl; a kernel the OpenCL
      device rejects comes back unassigned and the layer keeps the FP32 B
      operand.
      Where FP32 becomes half: only in OpenCL memory. The host has no half
      type (`csHalfSize`, neuralopencl.pas:66) and uploads FP32.
      `cai_f32_to_half` (neural.cl:4081) casts a bound source or an uploaded
      B operand (`PrepareInt8BOperand`, neuralopencl.pas:2910);
      `cai_im2col_h` (4050) writes half while it gathers. Buffers that hold
      half: `FInputBufferBsFP16` of each `TDotProductSharedKernel`;
      `FPartialBuffer` of the untiled split-K when `FFP16Activations` is set
      (2861); `TNNetLayer.FOpenCLHalfCopy` (neuralnetwork.pas:153895), which
      is a reference to the `FInputBufferBsFP16` of the first consumer of a
      source in the forward pass (commit 7b9b7a3e).
      What stays FP32, and why that matters: every kernel accumulates in
      `float`; the result buffer, the row scales, the bias, the output of
      every layer (so the residual stream that `TNNetSum` carries) and the
      FP32 KV cache stay FP32 (`--kv-int8`, the default with int8 weights,
      stores int8 codes with one scale per row). A half B is a copy made per
      GEMM from FP32 data. So the rounding of half (about 5e-4 relative per
      element, neural.cl:391) enters once per GEMM input and is not stored
      back; the residual stream is never limited to the half range of 65504.
      Prefill and decode take different kernels. A decode step has `FNumBs =
      1`: `ComputeResidentCodes` (neuralopencl.pas:3127) runs the untiled
      split-K pair `cai_dot_product_int8_splitk_h` +
      `cai_dot_product_int8_splitk_reduce_h` when `FNumAs` is below the
      thread target (`Int8SplitCount`, 2799) and the single pass
      `cai_dot_product_int8_h` otherwise (the LM head). A prefill window of
      16 or more columns runs `cai_dot_product_int8_tiled_h`, its `_block`
      grid or `cai_dot_product_int8_tiled_h_splitk`.
      Suspected defect, not verified by a run (FH2 settles it):
      `cai_dot_product_int8_splitk_h` (neural.cl:580) stores each raw slab
      sum as half. A slab of L codes sums to at most L * 127 * max|b|; with
      the smallest slab (`csInt8SplitKMinSlab` = 128) that passes 65504 at
      |b| = 4.1 when all terms have one sign, and at an RMS of about 45 for
      random signs. `vstore_half` then writes infinity and the output row is
      not finite. The kernel comment (neural.cl:761) names the ceiling; no
      test feeds a large B. The tiled twin keeps FP32 partials (1356).
      Map of the GEMMs a chat decode step can run on OpenCL:

      | Layer / kernel | Half path | Where |
      | --- | --- | --- |
      | linear, int8 weights: `cai_dot_product_int8_h`, `_splitk_h` + `_splitk_reduce_h`, `_tiled_h`, `_tiled_h_splitk`, `_tiled_h_block` | yes | neural.cl:393, 580, 764, 1335, 1358, 2082 |
      | spatial convolution, int8 weights: `cai_im2col_h` + the kernels above | yes (not on the chat path) | neural.cl:4050 |
      | linear, int4 weights: `cai_dot_product_int4_splitk`, `_int4_tiled`, `_int4_tiled_splitk`, `_int4_tiled_block` | no; `PrepareForComputeInt4` sets `FFP16Activations := false` | neuralopencl.pas:1617; neural.cl:654, 1740, 1764, 2105 |
      | linear, FP32 weights: `cai_dot_product`, `cai_dot_product_tiled` | no | neuralopencl.pas:1399; neural.cl:140, 1105 |
      | bank, int8 or FP32 weights: `cai_moe_expert_gateup[_int8]`, `cai_moe_expert_down[_int8]` | no | neuralnetwork.pas:46974; neural.cl:7495, 7554, 7379, 7431 |
      | `TNNetFullConnect`, int8 weights | no (`ShouldOpenCLFP16` is false, 93467); no chat builder creates one | neuralnetwork.pas:126551 |
      | attention: `cai_sdpa_decode_split[_int8]` | not applicable: it reads the KV cache, not weights | neural.cl:6133, 7181 |
      | `TNNetEmbedding` gather | not applicable: no B operand | neural.cl:3891 |

      Ranking of the three missing consumers by decode time. No per-layer
      decode timing is recorded in `docs/` or in this file, so the ranking is
      by multiply-accumulate count from the layer shapes and is unverified:
      (1) int4 linears: all linears of every block, and `--int4 --gpu` is the
      mode the tested Open-Jev-2B row uses; an int4 code is half a byte, so
      the 4-byte B element is the larger part of the bytes one
      multiply-accumulate reads. (2) banks: in a qwen3_moe or olmoe block the
      banks do more multiply-accumulates than the four attention linears
      (which already have the half path); the bank kernels are one scalar
      loop per work-item and their throughput is itself unmeasured (item
      "Follow-ups of the `TNNetTopKGate`" below). (3) FP32 linears: all
      linears, but `--fp32` is not the default and the 4-byte weight halves
      the share of B.
      Recorded measurement: the owner measured +10.2% decode speed on a 27B
      checkpoint with int8 weights. Nothing else is measured.
      CPU: fp16 has no CPU meaning in this library and this entry gives it
      none. `LoadModel` reports the flag as ignored without `--gpu`.
      PoCL: the half path runs on the PoCL device of the local box
      (`TestInt8ConvFP16OpenCLParity`, `TestTiledGemmInt8OpenCLParity`,
      `TestFP16HalfSourceCopyShared` in tests/TestNeuralNumerical.pas), run
      with `tests/run_suite_capped.sh opencl`. PoCL proves parity; it gives
      no speed number.
      "Finished" means: with `--gpu --experimental-fp16`, every linear and
      every bank of a chat decode step reads a half B in all three weight
      modes; the accuracy criterion below holds; the help text, the notice
      and the README row no longer say "under construction".
      Accuracy criterion (FH8): `TestChatReducedPrecisionRealCheckpoint` on
      `Qwen/Qwen2.5-0.5B-Instruct`, candidate = reference flags plus
      `--experimental-fp16`, per weight mode: argmax equal at 31 or more of
      32 positions, `MaxRelDrift` <= 1e-2, no non-finite logit. The 1e-2
      limit was fixed on 2026-11-30, by delegation from the owner (the layer tests accept 1e-2
      absolute); FH8 reports the measured value against it.
      Speed criterion (FH8): decode tok/s with the flag >= 1.05 x the same
      run without it (`tools/chat_ab_speed.py`), per weight mode.
      Decision rule, decided 2026-11-30 by delegation from the owner (the 1.05 x is
      fixed, above the 1.03 x keep rule of the qwen3_5 entry because this
      flag also costs accuracy): the flag stays, and
      keeps "experimental" in its name. A weight mode that passes both
      criteria loses "under construction". For a weight mode below 1.05 x,
      FH8 reports the number and FH9 removes that mode's half kernels and
      keeps the "ignored" notice for it.
      Colab: the "Colab procedure" paragraph of "GGUF Feature A" applies to
      FH8 with these differences: machine `schu-colab new NAME --gpu L4`;
      the recipe fetches safetensors model folders, not `.gguf` files; the
      build is `lazbuild -B examples/ChatTerminal/ChatTerminal.lpi` and
      `examples/GemmBench`. Whether the NVIDIA OpenCL driver of a Colab GPU
      builds every `_h` kernel is not recorded in this repository; FH8
      checks it first. Local subtasks run in this order; each ends with
      lazbuild -B, the default and -dAVX2 suites and the PoCL suite passing.
      Subtasks QG7, QG8, QG9 and QG13 of the entry "qwen3_5 checkpoints
      under `--int4 --gpu`" below edit the int4 kernels FH3 and FH4 edit;
      that entry states the order.
  - [ ] FH1. `LoadModel` reports how many layers took the half path, and a
        chat-level PoCL test covers it. Add `TNNet.CountOpenCLFP16Layers():
        integer` (layers whose `FP16Active` is true, neuralnetwork.pas:1463)
        beside `TNNet.EnableInt8Input` (152117), and print the count in the
        notice at neuralchatengine.pas:2488 after `EnableOpenCL`, the way the
        int8-input notice prints its count (2527). New test
        `TestLlamaChatFP16OpenCLParity` in TestNeuralPretrained.pas, built
        like `TestQwen35ChatPrefillWindowInt8WeightsOpenCLParity` (16429):
        `tiny_llama` chat directory, `--gpu --int8 --experimental-fp16`
        against `--gpu --int8` through `RunChatLogitAgreement`, once with
        width-1 decode and once with `--prefill-window 4`. It asserts: the
        count equals the number of linears that have an OpenCL kernel, on
        `NN` and on the window twin; full argmax agreement; `MaxRelDrift` <
        1e-2; and with `--int4` or `--fp32` the count is 0 and the "ignored"
        notice appears (FH5 and FH6 change those two asserts). Depends on
        RP1.
  - [ ] FH2. Range of the untiled split-K partials. First step: new test
        `TestInt8SplitKFP16PartialRange` in TestNeuralNumerical.pas, the
        'splitk 3x3 d64' case of `TestInt8ConvFP16OpenCLParity` (82329) with
        every weight positive and every input element 40; it asserts a
        finite output within 1e-2 relative of the CPU output. If it passes
        unchanged, the analysis above is wrong: keep the test, correct this
        entry, stop. If it fails: `cai_dot_product_int8_splitk_h`
        (neural.cl:580) writes `float` partials, `PrepareSplitK`
        (neuralopencl.pas:2851-2861) sizes `FPartialBuffer` in FP32 for both
        modes and binds the FP32 `cai_dot_product_int8_splitk_reduce`;
        remove `cai_dot_product_int8_splitk_reduce_h` (764) and
        `FSplitKReduceFP16Kernel`. This is what the tiled twin
        `cai_dot_product_int8_tiled_h_splitk` already does. Cost by
        arithmetic, unmeasured: the partials are `Splits * FNumAs` elements
        against `FNumAs * FSize` weight bytes, under 1% of the bytes at 8
        splits and `FSize` 5120; FH8 measures the decode speed after this
        change. Existing `TestInt8ConvFP16OpenCLParity` and
        `TestInt8SplitKOpenCLParity` stay green. Depends on: nothing.
  - [ ] FH3. Preparation with no change of behaviour: the B-operand code
        stops being int8-only. In neuralopencl.pas rename
        `PrepareInt8BOperand` (2910) to `PrepareBOperand` (FH4 and FH6 call
        it for int4 and FP32 weights); move the lines that resolve
        `FFP16Activations` and create `FInputBufferBsFP16`, repeated in
        `PrepareForComputeInt8` (1540-1561) and
        `PrepareForComputeBorrowingCodes` (1678-1689), into one routine
        `PrepareFP16BOperandBuffer(pFP16: boolean)`; move the launch of
        `cai_f32_to_half` (`CastBOperandToFP16`, 2885-2907) into a routine a
        caller outside `TDotProductSharedKernel` can use with its own
        destination buffer (FH7 needs it). In neural.cl give
        `cai_codes_int4_body` (1660), `cai_codes_int4_launch` (1715) and the
        FP32 tiled body behind `cai_dot_product_tiled` (1105) the `Bh`,
        `BIsHalf` parameters that `cai_codes_int8_body` has; they pass them
        to `cai_tiled_stage_b` (851), which already accepts them; every
        existing entry point passes `0, 0`. Proof: the existing
        `TestInt4OpenCLParity`, `TestTiledGemmInt4OpenCLParity`,
        `TestTiledGemmFP32OpenCLParity`, `TestTiledGemmInt8OpenCLParity`,
        `TestInt8ConvFP16OpenCLParity` and `TestFP16HalfSourceCopyShared`
        pass unchanged on PoCL. Depends on FH2.
  - [ ] FH4. Half path for int4 weights in `TDotProductSharedKernel`. New
        entry points in neural.cl: `cai_dot_product_int4_splitk_h` (the
        decode kernel; twin of 654 that reads B through `vload_half`, FP32
        partials, the shared FP32 reduce), `cai_dot_product_int4_tiled_h`,
        `cai_dot_product_int4_tiled_h_splitk` and
        `cai_dot_product_int4_tiled_h_block` (wrappers over the bodies of
        FH3 and over `cai_block_launch`, which already takes `AIsInt4` and
        `BIsHalf`, 2042). neuralopencl.pas: `PrepareForComputeInt4` (1588)
        takes `pFP16` and calls `PrepareFP16BOperandBuffer`;
        `TiledCodesKernelName` (2222) and `PrepareSplitK` (2843) pick the
        int4 `_h` names; `ComputeInt4` (3084) takes `pExternalVBsIsHalf`.
        neuralnetwork.pas: `ShouldOpenCLFP16` (93360) accepts `FQuantInt4`;
        `PrepareInt4DotCL` (93612) passes `FFP16Active`;
        `ComputeOpenCLQuantized` (123680) gives the int4 branch the shared
        half copy the int8 branch has. A device that rejects an int4 `_h`
        kernel keeps the FP32 B operand, as for int8. Tests in
        TestNeuralNumerical.pas: `TestInt4FP16OpenCLParity` (the shapes of
        `TestInt4OpenCLParity`, 82556: `FP16Active` true, max |difference|
        to the CPU int4 forward < 1e-2) and
        `TestTiledGemmInt4FP16OpenCLParity` (the shapes of
        `TestTiledGemmInt4OpenCLParity`, 82939, large grid, block grid and
        split-K). Depends on FH3.
  - [ ] FH5. `--int4 --gpu --experimental-fp16` in the chat engine and in
        GemmBench. neuralchatengine.pas:2279 clears the flag only for
        `--fp32`; help text (667-670), the field comment (264-269), the
        notice and the README row (examples/ChatTerminal/README.md:174)
        say int8 and int4. examples/GemmBench/GemmBench.lpr: `--b fp16`
        runs the int4 rows (remove the two "int4 has no FP16-B kernel"
        messages, 609-612). Test: `TestLlamaChatFP16OpenCLParity` gains the
        `--int4` case (count > 0, full argmax agreement, `MaxRelDrift` <
        1e-2 against `--int4 --gpu`); `TestLlamaBorrowedTwinInt4OpenCLParity`
        (16814) repeated with `OpenCLFP16` proves the borrowing twin.
        Depends on FH4, FH1.
  - [ ] FH6. Half path for FP32-weight linears. New entry points
        `cai_dot_product_h` (twin of neural.cl:140 that reads B through
        `vload_half`) and `cai_dot_product_tiled_h` (wrapper over the body
        of FH3). `TDotProductSharedKernel.PrepareForCompute` (1272, 1279)
        takes `pFP16`; `Compute` (1399) gets its B operand from
        `PrepareBOperand` and picks the `_h` name for `FMainKernel` and
        `FTiledKernel`. `ShouldOpenCLFP16` (93360) also accepts a layer with
        FP32 weights when `FPointwise` and `not FIsTrainable`: the OpenCL
        backward reads the FP32 host input, and a spatial FP32 convolution
        takes the implicit GEMM, which has no B buffer. `FFP16Active` is
        resolved against the kernel the layer's weight mode launches.
        `LoadModel` stops clearing the flag for `--fp32`; texts as in FH5.
        Tests: `TestPointwiseFP32FP16OpenCLParity` in
        TestNeuralNumerical.pas (untiled and tiled shapes of
        `TestTiledGemmFP32OpenCLParity`, 83355; max |difference| to the CPU
        < 1e-2 and `FP16Active` true; a trainable layer and a 3x3 layer keep
        `FP16Active` false); the `--fp32` case of
        `TestLlamaChatFP16OpenCLParity`. Depends on FH3, FH1.
  - [ ] FH7. Half path for the banks. `TNNetMoEExpertBankCL`
        (neuralnetwork.pas:6998) is not a `TDotProductSharedKernel`, so it
        gets its own `_h` twins: `cai_moe_expert_gateup_h`,
        `cai_moe_expert_gateup_int8_h`, `cai_moe_expert_down_h`,
        `cai_moe_expert_down_int8_h` (the loops of neural.cl:7495, 7554,
        7379, 7431 with `vload_half` on the source). The gate|up bank reads
        the block's normed source, which the router linear also reads: it
        binds `FSourceLayer.OpenCLHalfOutputCopy` (153895) when a consumer
        published one in this pass, else it casts with the routine FH3
        exposed and publishes. The down bank casts the gate|up output (one
        consumer, so no sharing). `TNNetMoEExpertBankBase` overrides
        `ShouldOpenCLFP16` and picks the entry point in
        `TNNetMoEExpertBankCL.Create` (121596, 121645) the way it picks the
        int8 one. First step: read `TNNetMoEExpertBankBase.EnableOpenCL`
        (121636) and `TNNetMoEExpertBankCL.Compute` (46974) and confirm that
        a bank can reach the net's `cai_f32_to_half` kernel without a
        `TDotProductSharedKernel`; this plan did not verify it. Tests:
        `TestMoEExpertBankFP16OpenCLParity` in tests/TestNeuralLayersExtra.pas
        beside `TestMoEExpertBankInt8Parity` (203): int8 and FP32 banks,
        decode and 4 tokens, max |difference| to the CPU < 1e-2, cast count
        through `OpenCLCastFP16LaunchCount`; `TestQwen3MoeLogitParity`
        fixture (`tiny_qwen3_moe`) run with `OpenCLFP16`: logits within
        1e-2 relative of the OpenCL run without it. Depends on FH3, FH1.
  - [ ] FH8. Real checkpoints on a GPU (Colab, L4). First step: load
        `Qwen/Qwen2.5-0.5B-Instruct` with `--gpu --experimental-fp16` and
        read the FH1 count for each weight mode; a count of 0 means the
        NVIDIA driver rejected an `_h` kernel: record the build log and
        stop. Then, per weight mode (`--int8`, `--int4`, `--fp32`):
        accuracy with `TestChatReducedPrecisionRealCheckpoint` on
        `Qwen/Qwen2.5-0.5B-Instruct` (criterion above); speed with
        `tools/chat_ab_speed.py` on `Qwen/Qwen2.5-7B-Instruct` for `--int8`
        and `--int4` and on `Qwen/Qwen2.5-3B-Instruct` for `--fp32`
        (12 GB of FP32 weights; that it fits the 24 GB of the L4 beside the
        KV cache is unverified); the banks on
        `allenai/OLMoE-1B-7B-0125-Instruct` with `--int8`. Also one
        `--prefill-window 64` prompt of 2000 tokens per weight mode
        (prefill tok/s from `--stats`), and `examples/GemmBench --b both`
        for the kernel-level table. This subtask also closes the item "GPU-
        box check of `TNNet.ShareOpenCLHalfSourceCopies`" below: the
        `--int8` run repeated on a build of the parent of 7b9b7a3e. Record
        in this entry and in examples/ChatTerminal/README.md: tok/s with
        and without the flag, the ratio, `MaxRelDrift`, argmax agreement,
        `schu-colab cost`. Ends when every weight mode has both numbers and
        a pass or fail against the two criteria. The owner's 27B number
        needs more than the 24 GB of an L4 for the int8 codes; repeating it
        on `--gpu A100` is not part of FH8 (decided 2026-11-30). Depends on FH1,
        FH2, FH5, FH6, FH7.
  - [ ] FH9. Texts follow the measurements. For each weight mode that
        passed FH8, remove "under construction" from the help text
        (neuralchatengine.pas:667), the startup notice (2488), the field
        comment (264) and the README row; state the measured ratio and
        drift there. For each weight mode that failed the speed criterion,
        apply the decision rule above; it is already decided. Test:
        `TestLlamaChatFP16OpenCLParity` asserts the new notice text;
        ChatTerminal `--selftest` passes. Depends on FH8.

- [ ] `--experimental-int8-input` finished: int8 activations into the
      int8 and int4 weight kernels on the CPU (plan written 2026-11-30). In
      this entry "int8 input copy" means `FInputCopyInt8` of a layer, "row"
      means one (x, y) position of a volume (one token in a chat net), and
      "int8-input path" means a forward that multiplies weight codes by the
      codes of the int8 input copy.
      Survey findings that the code contradicts:
      - "Only `TNNetConvolution` reads the copy, so the flag changes nothing
        on chat checkpoints" (help text, neuralchatengine.pas:671; README
        row, examples/ChatTerminal/README.md:175; field comment, 270;
        notice, 2527; commit aeedf515). A linear IS a `TNNetConvolution`
        descendant, so every linear of a chat net takes the int8-input path
        under `--cpu --int8 --experimental-int8-input`. Commit 371ac134
        records it: "on Qwen3.5-4B (--cpu --low-memory) that was 169
        TNNetPointwiseConvLinear layers". Not confirmed by a run in this
        plan; IA1 pins it with a test.
      - `--int4 --cpu` always runs the int8-input path, with or without
        the flag: the int4 conversion enables the copy (92770; a link to
        an int4 owner does too, 93162) and
        `RaiseWhenInt4WithoutInt8Input` (123805) refuses an int4 layer
        without it. So the accuracy cost of int8 activations is already
        part of `--int4` on the CPU.
      - There is no AVX-512 VNNI kernel. `grep -i 'vpdpbusd\|vnni'` over
        `neural/*.pas` finds nothing.
      State of the code, read on branch a20.
      Where the flag is read: `ParseArgs` (neuralchatengine.pas:988);
      `LoadModel` clears it for `--fp32` (2286) and, after the weights are
      quantized and after `EnableOpenCL`, calls `TNNet.EnableInt8Input` on
      `NN`, `WindowNN` and `TailNN` (2525-2533). examples/QwenImage has its
      own `--int8-input` (`TQwenImage21Pipeline.Int8Input`,
      neuralpretrained.pas:116238, 116333).
      Who owns the copy: each `TNNetLayerConcatedWeights` owns its
      `FInputCopyInt8: TNNetVolumeQuant8` (neuralnetwork.pas:1285).
      `EnableInt8Input` (92927) allocates it once, sized as the previous
      layer's output (a convolution adds its padding, 126186). A pointwise
      convolution uses the same object as its int8 column matrix
      `FInputPreparedInt8` (123900); a spatial convolution owns a second
      one and fills it with `PrepareInputForConvolutionInt8` (123987).
      `DisableInt8Input`, `DequantizeWeightsInt8` (92648) and a link from an
      int4 layer to an int8 owner (93135) free it.
      When it is refreshed: on every forward.
      `TNNetConvolution.PrepareQuantInt8Input` (123775) calls
      `QuantizeInputInt8`; `Compute` reaches it through
      `ComputeQuantInt8InputCPU` (124756) and the chunk scheduler through
      `PrepareChunkedForward` (124727), once, before any chunk runs.
      How it is quantized: `QuantizeInputInt8` (92938) takes ONE maximum
      over the whole input volume (`TNNetVolume.MaxAbsFinite`, all rows,
      all channels), scale = max / 127, symmetric, round to nearest, codes
      in [-127, 127], NaN -> 0, +/-Inf -> +/-127
      (`TNNetVolume.QuantizeInt8`, neuralvolume.pas:15709). The scale lives
      in `FInputScaleInt8` and is copied into every element of
      `FInputCopyInt8.ScaleData`, which has one slot per row
      (neuralvolume.pas:21656). The kernels do not read that plane: they
      take the scale as the `BScale` parameter.
      What the code does about range: nothing more than the maximum. No
      clipping, no percentile, no scale per row, no scale per channel.
      For a transformer that has two costs a convolution does not have.
      (a) Across tokens: in a prefill window of N tokens one large token
      sets the scale of all N, so the codes of a token depend on which
      other tokens share its window, and a width-N forward differs from N
      width-1 forwards. (b) Inside a token: the inputs of q/k/v and
      gate/up are RMSNorm outputs, but the input of `o_proj` (attention
      output) and of `down_proj` (the SwiGLU product) are not normalized,
      and a channel 127 times larger than the others leaves the others at
      code 0. Neither cost is measured on a chat checkpoint. Recorded
      numbers: Qwen-Image transformer velocity drift 0.19% int8 weights,
      0.45% with the int8-input path, 3.1% int4
      (`TestQwenImage21TransformerQuantizedDrift`,
      TestNeuralPretrained.pas:34152).
      Kernels on `TNNetVolume`: `DotProductInt8Int8`
      (neuralvolume.pas:15556; AVX2 `AVXDotProductInt8Int8`, 2547,
      `vpmaddubsw` + `vpmaddwd`, 32 codes per iteration, exact int32;
      plain-Pascal fallback in the same method) and `DotProductInt4Int8`
      (15577; AVX2 `AVXDotProductInt4Int8`, 2611; fallback in the same
      method; reads the two int4 input planes that
      `TNNetVolumeQuant8.ComputeInt4InputPlanes` builds, 21703). The tile
      loops are `DotProductsTiledInt8Int8` (16005) and
      `DotProductsTiledInt4Int8` (16072), plain Pascal around those two
      kernels. The int8 x FP32 kernel the path replaces is
      `DotProductInt8` (15535; AVX2 2439). No subtask below needs a new
      inner kernel; a subtask that adds one must add the AVX path and the
      plain-Pascal fallback (OPTIMIZATION-GUIDE "Authoring a new
      TNNetVolume method").
      Map of the CPU forwards over int8 or int4 weights:

      | Layer | int8-input path | Where |
      | --- | --- | --- |
      | `TNNetConvolution` and descendants, int8 weights (every linear) | yes: `DotProductsTiledInt8Int8`, serial and chunked | neuralnetwork.pas:123763, 123281, 123363, 124756 |
      | the same, int4 weights | yes, and it is the only int4 forward: `DotProductsTiledInt4Int8` | neuralnetwork.pas:123767 |
      | bank (`ComputeExpertsQuantizedInt8`, `ComputeMixtureQuantizedInt8`) | no: `DotProductInt8`, FP32 source; `EnableInt8Input` allocates a copy nothing reads | neuralnetwork.pas:122014, 122353 |
      | `TNNetFullConnect` family (`ComputeQuantizedInt8Range`) | no; copy allocated and unread; no chat builder creates one | neuralnetwork.pas:126517 |
      | `TNNetGroupedConvolutionLinear`, `TNNetDepthwiseConv` | no; copy allocated and unread; not on the chat path | neuralnetwork.pas:64765, 70596 |
      | `TNNetEmbedding` | not applicable: a gather | neuralnetwork.pas:127597 |
      | any layer that runs on OpenCL | no: `ShouldComputeInt8Int8CPU` requires `not WillOpenCL()`; the copy is allocated and unread | neuralnetwork.pas:123741 |

      Ranking of the missing consumers for a chat decode step: the banks
      are the only one on the path of a tested checkpoint
      (`Qwen/Qwen3-30B-A3B-Thinking-2507`, `allenai/OLMoE-1B-7B-0125-
      Instruct`), and there they are the FFN of every block, more
      multiply-accumulates than the attention linears (from the layer
      shapes; unverified, no timing recorded). `TNNetFullConnect`, grouped
      and depthwise convolutions are on no chat path and get no subtask.
      Recorded speed numbers: one linear 4096 -> 4096 on the 1-core local
      VM, 64 / 256 tokens: int8 x FP32 43 / 263 ms, int8-input path 21 /
      163 ms, int4 22 / 94 ms (item B0 of the Qwen-Image entry); a
      16-linear 2048-wide stack 27.85 -> 14.45 ms per forward (commit
      371ac134). No decode tok/s with the flag is recorded.
      OpenCL consumer: not in scope. The OpenCL code kernels read an FP32
      or a half B operand; under `--gpu` the reduced-precision choice is
      `--experimental-fp16`. The CPU path stands alone.
      "Finished" means: the help text, the notice and the README state
      what the code does; every linear and every bank of a chat decode step
      takes the int8-input path under `--cpu`; a token's codes do not
      depend on the other tokens of its window; the two criteria below are
      measured on a real checkpoint; the "under construction" label is
      gone or the flag is.
      Accuracy criterion (IA4): `TestChatReducedPrecisionRealCheckpoint` on
      `Qwen/Qwen2.5-0.5B-Instruct`, reference `--cpu --int8`, candidate
      `--cpu --int8 --experimental-int8-input`: argmax equal at 30 or more
      of 32 positions and `MaxRelDrift` <= 5e-2 (the limit every
      `AssertInt8DriftPair` call uses for int8 weights). Both numbers are
      also reported against `--cpu --fp32`, and for `--cpu --int4`.
      Speed criterion (IA4): decode tok/s on `Qwen/Qwen2.5-1.5B-Instruct`,
      `--cpu --int8` with the flag >= 1.3 x without it
      (`tools/chat_ab_speed.py`). Fixed at 1.3 x and 5e-2 on 2026-11-30,
      by delegation from the owner: the flag costs more accuracy than fp16 does, so it must
      return more speed to stay.
      Decision rule, decided 2026-11-30 by delegation from the owner: if either
      criterion fails, IA4 reports the numbers and IA5 removes
      `--experimental-int8-input` from the chat engine (option, help,
      notice, README row). `TNNet.EnableInt8Input` and the int8-input path
      stay in both cases: `--int4` on the CPU and QwenImage `--int8-input`
      need them. If both pass, the flag stays, keeps "experimental" in its
      name and loses "under construction".
      Not planned, with the reason: one shared int8 copy per source (the
      q, k and v linears each quantize the same input; that is `FSize`
      elements of work per layer against `FNumAs * FSize` for the GEMM); a
      VNNI kernel (open question below); clipping the range (IA4 measures
      first).
      Decided 2026-11-30: no `vpdpbusd` (AVX-512 VNNI / AVX-VNNI) twin of
      `AVXDotProductInt8Int8` is planned. It would be a third kernel path
      to keep beside AVX2 and the plain-Pascal fallback, and neither the
      FPC assembler's support for the instruction nor its presence on the
      local or the Colab CPU is verified. Reopen it only if IA4 shows the
      integer dot product at half or more of the decode step on a CPU
      that has the instruction.
      Open question: Item "B0 step
      2" of the Qwen-Image entry (awaiting approval) wraps the same tile
      loops IA2 changes; whichever is done second rebases on the first.
      Colab: the "Colab procedure" paragraph of "GGUF Feature A" applies to
      IA4 with these differences: machine `schu-colab new NAME --gpu CPU
      --high-mem`; the recipe fetches safetensors model folders; the first
      command records `lscpu` (core count and AVX2), because the speed
      numbers mean nothing without it. Local subtasks run in this order;
      each ends with lazbuild -B and the default and -dAVX2 suites passing
      under the 3 GB cap.
  - [ ] IA1. The texts say what the code does, and only a layer with an
        int8-input path gets a copy. Add `function SupportsInt8Input():
        boolean; virtual` to `TNNetLayerConcatedWeights` beside
        `SupportsInt4Weights` (neuralnetwork.pas:1356): false there, true
        on `TNNetConvolution` (beside 123731). `TNNet.EnableInt8Input`
        (152117) calls the layer only when it answers true, so the count
        it returns is the number of layers that can run the path. The
        layer-level `EnableInt8Input` is unchanged (int4 conversion and
        tests call it directly). Move `ShouldComputeQuantInt8InputCPU`
        (17976) to the public section; it changes no state. Rewrite the
        help text (neuralchatengine.pas:671-675), the field comment
        (270-274), the notice (2527-2531) and the README row: every linear
        runs int8 x int8 under `--cpu`; banks run int8 x FP32 (until IA3);
        a layer that runs on OpenCL ignores the flag, and `LoadModel` says
        so when `Opt.Gpu` is set; `--int4` on the CPU runs the int8-input
        path without the flag. Keep "under construction" until IA5. Tests:
        `TestNetEnableInt8InputCountsQuantizedLayers`
        (TestNeuralLayers.pas:6064) expects 1 and a nil copy on the
        `TNNetFullConnectLinear`; new `TestLlamaChatInt8InputTakesInt8Path`
        in TestNeuralPretrained.pas: `tiny_llama` chat directory, `--cpu
        --int8 --experimental-int8-input`; after one turn every linear of
        `NN` answers `ShouldComputeQuantInt8InputCPU` true, the notice
        count equals the number of linears, and `RunChatLogitAgreement`
        against `--cpu --int8` gives 0 < `MaxRelDrift` < 5e-2. Depends on
        RP1.
  - [ ] IA2. One scale per row for pointwise layers.
        `DotProductsTiledInt8Int8` (neuralvolume.pas:16005) and
        `DotProductsTiledInt4Int8` (16072) read the scale of B column
        `CntB` from `VBs.ScalePtr` instead of the `BScale` parameter, and
        the parameter goes (callers: neuralnetwork.pas:123767-123771 and
        the tests). Both layers already fill that plane on every forward
        (92974, 123987), so a spatial convolution keeps one scale for the
        whole input with no other change: its column matrix copies codes of
        several pixels into one row, so those codes must share a scale.
        Add `function Int8InputScalePerRow(): boolean; virtual` to
        `TNNetLayerConcatedWeights` (false; `TNNetConvolutionBase` answers
        `FPointwise`). When true, `QuantizeInputInt8` (92938) quantizes
        each row of `Int8InputSource` with `QuantizeInt8RowTolerant`
        (92557, the routine the weight rows use: row maximum, codes, zero-
        row convention) and stores that row's scale in `ScaleData`;
        `FInputScaleInt8` then holds the largest row scale. No allocation
        (rule #17): the loop writes into the existing copy. The inner
        kernels do not change, so no AVX work. Effect: a token's codes
        depend on that token only, so a prefill window and width-1 decode
        produce the same codes. Tests: `TestConvolutionInt8InputPerRowScale`
        in TestNeuralLayers.pas (pointwise, 4 rows, row 0 multiplied by
        1000: rows 1..3 of the output are bit-equal to a 1-row net with
        linked weights fed that row alone; a 3x3 layer keeps one scale);
        the same for int4 weights; `TestLlamaChatInt8InputPrefillWindowParity`
        in TestNeuralPretrained.pas (`--cpu --int8 --experimental-int8-input`
        and `--cpu --int4`, each with and without `--prefill-window 4`: the
        greedy reply ids are equal, compared as `TChatTurnRecord`, line
        30); `TestQwenImage21TransformerQuantizedDrift` still passes, and
        its comment records the new int8-input and int4 drift. Depends on
        IA1.
  - [ ] IA3. The banks take the int8-input path. `SupportsInt8Input` and
        `Int8InputScalePerRow` answer true on `TNNetMoEExpertBankBase`
        (17367). `PrepareForward` of each bank (called by `Compute` and by
        `PrepareChunkedForward`, 121917-121935, before any chunk) calls
        `QuantizeInputInt8` when the copy exists. In
        `TNNetMoEExpertBankGateUp.ComputeExpertsQuantizedInt8` (122014) and
        `TNNetMoEExpertBankDown.ComputeMixtureQuantizedInt8` (122353) the
        dot becomes `TNNetVolume.DotProductInt8Int8` over the row of
        `FInputCopyInt8` times `ScalePtr[row] * (the row's input scale)`
        when the copy exists, else today's `DotProductInt8`; hoist the
        test out of the row loops (rule #20). First step: confirm that
        `Int8InputSource` (92920, `FPrevLayer.Output`) is `FSourceLayer`'s
        output for the gate|up bank (`inherited SetPrevLayer(FSourceLayer)`,
        121748) and the gate|up output for the down bank; override it if
        not. Int4 banks are not planned (`SupportsInt4Weights` stays
        false), so under `--int4` a bank keeps int8 weights. Tests in
        tests/TestNeuralLayersExtra.pas beside `TestMoEExpertBankInt8Parity`
        (203): `TestMoEExpertBankInt8InputParity` (output within the
        half-step input bound of the int8 x FP32 output, the bound
        `AssertInt8Int8ConvMatches` computes, TestNeuralLayers.pas:5059;
        dense and top-k routing, `FScaleInputByGate` on and off) and
        `TestMoEExpertBankInt8InputChunkedParity` (chunked equals serial
        bit for bit, decode and 4 tokens); in TestNeuralPretrained.pas the
        `tiny_qwen3_moe` and `tiny_olmoe` nets with `EnableInt8Input`
        against the same int8 net without it: relative logit drift < 5e-2
        and a count equal to linears + banks. Depends on IA2.
  - [ ] IA4. Real checkpoints on a CPU (Colab, CPU High-RAM). Run the
        accuracy criterion on `Qwen/Qwen2.5-0.5B-Instruct` and the speed
        criterion on `Qwen/Qwen2.5-1.5B-Instruct` as stated above; repeat
        the accuracy run on `allenai/OLMoE-1B-7B-0125-Instruct` (banks) if
        it fits the machine's RAM in int8 (about 7 GB of codes; unverified).
        `TestChatReducedPrecisionRealCheckpoint` also prints, per linear
        role (q/k/v, o, gate/up, down, LM head; by position in the block),
        the largest max|x| / RMS(x) over the rows of `Int8InputSource`
        seen in the run, computed in the test from the public volumes, so
        a failed accuracy criterion names the layers that lose range. Also
        measured: prefill tok/s with `--prefill-window 16`, and `--serial`
        against the default scheduler. Record in this entry and in
        examples/ChatTerminal/README.md: `lscpu` line, tok/s with and
        without the flag, the ratio, `MaxRelDrift` and argmax agreement
        against `--int8` and against `--fp32`, the per-role range table,
        `schu-colab cost`. Ends when both criteria have a number and a pass
        or fail. Depends on IA2 (IA3 for the OLMoE run).
  - [ ] IA5. Texts follow the measurements. Both criteria passed: remove
        "under construction" from the help text, the notice, the field
        comment and the README row, and state the measured ratio and
        drift. One failed: apply the decision rule above (already
        decided); `ParseArgs` then rejects the removed flag with its
        ordinary unknown-option error, and
        `TestLlamaChatInt8InputTakesInt8Path` moves to
        `TNNet.EnableInt8Input` called directly. Test: ChatTerminal
        `--selftest` passes and the notice assert of IA1 matches the new
        text. Depends on IA4.

- [ ] WhisperTranscribe cached decode — examples/WhisperTranscribe decodes
      through `DecodeSeq2SeqForcedPrefixCached` (plan written 2026-11-30;
      replaces the old item "Refactor examples/WhisperTranscribe to USE the
      landed cached forced-prefix seq2seq decode helper"). In this entry
      "full-width decoder" is a Whisper decoder net built with DecSeqLen > 1,
      "width-1 decoder" is one built with DecSeqLen = 1, "forced prefix" is
      the token list the example calls `Prologue`, "chunk" is one 30-second
      window, "encoder-states input" is the decoder's second `TNNetInput`,
      and "K/V branch" is the set of decoder layers whose only source is the
      encoder-states input (per block: the cross-attention `KProj`, `VProj`,
      their `TNNetSplitChannels` and the `TNNetDeepConcat` `KVPack`,
      neuralpretrained.pas:45917-45934).
      State of the code, read on branch a20:
      - The example (examples/WhisperTranscribe/WhisperTranscribe.lpr, 289
        lines) does much less than the old item assumed. It builds the forced
        prefix `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>`
        (155-161), builds a full-width decoder of DecSeqLen = prefix +
        MaxNewTokens = 36 by default (166-173), runs the encoder once (189),
        and runs `Dec.Compute(DecToks)` plus an inline argmax per token
        (216-239). With `--word-timestamps` it runs one more full-width
        forward (266) and calls `WhisperWordTimestamps` (272). It has no
        language detection, no `suppress_tokens` / `begin_suppress_tokens`,
        no timestamp tokens, no temperature fallback, no compression-ratio or
        no-speech check, no beam search, no chunking (audio past 30 s is cut)
        and no conditioning on previous text. Of these, this entry adds only
        the two suppression lists (WT5), because `transformers` applies them
        in every greedy `generate` (`generation_whisper.py:1790-1808`) and
        the token ids cannot equal the reference without them.
      - `DecodeSeq2SeqForcedPrefixCached(DecoderNet, EncoderStates,
        ForcedPrefix, EOSTokenId, MaxNewTokens)` (neuraldecode.pas:2325,
        body 9983): copies `EncoderStates` into the encoder-states input,
        raises unless the token input has width 1, creates a
        `TNNetStreamingDecoder` (1325) with cache length prefix +
        MaxNewTokens, feeds the forced prefix one token per `StepForward`,
        then takes the argmax of each step. It has no per-step parameter of
        any kind. Callers: `DecodeTrOCRGreedy` (neuralpretrained.pas:68984)
        and the three `TestForcedPrefixCached*` tests
        (TestNeuralDecode.pas:9588-9720). `DecodeMoonshineGreedyCached`
        (neuraldecode.pas:9911; caller examples/MoonshineTranscribe) is a
        near copy with a one-token prefix.
      - The same loop exists a third time, with the hooks this task needs:
        `GenerateTokensStreamedWithProcessors` (neuraldecode.pas:2105, body
        6802) prefills a prompt into a session, then per step calls
        `Processors.ProcessRow`, the sampler or the argmax, and
        `Processors.Commit`, and stops on `EOSTokens`. It expects a
        probability row (the causal nets end in a SoftMax); a seq2seq decoder
        ends in logits. `TNNetSequenceBiasProcessor.AddBadWord`
        (neuraldecode.pas:1055, 1083) already bans a token always (one-token
        entry) or only after a given token (two-token entry).
      - The Whisper builder cannot build a width-1 decoder that streams.
        `BuildWhisperFromSafeTensorsWithConfig` (neuralpretrained.pas:46137)
        creates `TNNetLearnedPositionalEmbedding.Create(DecSeqLen)` (46259)
        and loads `DecSeqLen` rows (46314), so a width-1 decoder holds
        position row 0 only and `StepForward` at position p > 0 reads past
        the table (the range check is `{$IFDEF Debug}` only,
        neuralnetwork.pas:127817). The TrOCR builder already does it right:
        it creates the table with `Config.MaxPositions` rows (68817-68819).
        The builder has no `pWeightOwner` and no `pQuantizeInt8` parameter;
        this entry needs neither (after WT4 the example holds one decoder).
      - Each cached step recomputes the K/V branch. `StepForward`
        (neuraldecode.pas:6329) calls `TNNet.Compute` from layer 0, and
        `ComputeSerial` (neuralnetwork.pas:149130) runs every layer that is
        not `ForwardSkipped`. The K/V branch is two `[1500, d_model]` x
        `[d_model, d_model]` products per block and does not depend on the
        token. Arithmetic for whisper-tiny (d_model 384, 4 blocks, 6 heads,
        vocabulary 51865; multiply-adds, UNVERIFIED by any run): K/V branch
        1.77e9 per forward; everything else 3.3e7 per token position (2.0e7
        of it the LM head). The present loop at DecSeqLen 36 therefore costs
        about 2.95e9 per token, a cached step with the K/V branch recomputed
        1.80e9 (1.6 times less), a cached step without it 3.3e7 (about 90
        times less). The cached routine alone is not the fix; WT2 is. The
        same waste is in the Moonshine and TrOCR cached decodes today.
      - The encoder runs once per chunk (189), not per token.
      - Word timestamps. `WhisperCollectCrossAttention` (46536) reads
        `TNNetCrossAttention.AttentionWeights` of the alignment heads after a
        full-width forward, sums the heads, filters and renormalizes each
        row; `WhisperWordTimestamps` (46727) runs `WhisperDTW` on the rows
        from `TextStart` on. Row i is the attention when token i is the
        decoder input. A width-1 step computes exactly that row for the
        token it feeds, and `TNNetCrossAttention` already offers
        `OnAttentionProbabilities` (neuralnetwork.pas:5851; called at 42340,
        after which `AttentionValueSum` redoes the value sum with the same
        `MulAdd` sequence). So collecting the rows during the cached steps
        costs one row copy per alignment head per token and needs no
        full-width decoder; a full-width pass at the end would need a second
        decoder net with its own K/V branch at 1500 frames. WT4 plans the
        row collection. `transformers` does the same
        (`_extract_token_timestamps`, `generation_whisper.py:241-334`: rows
        of the generation steps, prefix rows dropped). One row is missing
        when the decode stops on MaxNewTokens: the last token was never
        fed; WT4 feeds it.
      - Memory. The decoder is not where the memory goes: its width is 36,
        not 448. Arithmetic for whisper-tiny, FP32, UNVERIFIED: weights 151
        MB plus an 80 MB copy of the embedding in the LM head (46301-46306);
        encoder layer outputs 49 x d_model floats per frame per block = 113
        MB x 4 blocks = 452 MB; encoder self-attention maps
        (`TNNetScaledDotProductAttention.FAttn`, 1500 x 1500 floats = 9 MB
        per head, neuralnetwork.pas:37819) x 24 heads = 216 MB; decoder
        about 80 MB, 55 MB of it the K/V branch. That sums to about 1.0 GB;
        the README states 2.5 GB resident and `ulimit -v 4000000`, so about
        1.5 GB is not explained by reading the code, and WT7 measures it.
        The cached decode removes almost none of this. What removes the
        452 MB is `TNNet.ShareHostOutputsByLiveness` (neuralnetwork.pas:
        23652), which other inference builders set (neuralpretrained.pas:
        98434) and the Whisper builder does not; of the classes in a Whisper
        stack only `TNNetConvolution` descendants, `TNNetTokenLayerNorm`,
        `TNNetSum`, `TNNetDeepConcat` and `TNNetSplitChannels` answer
        `CanShareHostOutput` true today, which covers 28 of the 49 x d_model
        floats (WT6 adds the rest). Expected after WT6, same arithmetic,
        UNVERIFIED (parameter counts RECALLED: tiny 39 M, base 74 M, small
        244 M, medium 769 M, large-v3 1550 M): tiny about 0.6 GB and base
        about 1.0 GB, both under the 3 GB cap; small about 2.6 GB (0.97 GB
        weights, 1.3 GB `FAttn` of 144 heads), so the cap decides on the
        allocator's overhead; medium (3.1 GB of FP32 weights) and large-v3
        (6.2 GB) do not fit in FP32.
      - Int8 and OpenCL do not apply to this example today: the builder
        takes no `pQuantizeInt8`, the example never calls `EnableOpenCL`,
        and `TNNetCrossAttention.Compute` offloads only at a query length of
        32 or more (42262), so a width-1 step stays on the CPU.
      - Tests today (TestNeuralPretrained.pas): `TestWhisperParity` (23796:
        encoder states and full-width logits against the float64
        transformers oracle of `tools/whisper_tiny_fixture.py`, fixture
        `tests/fixtures/tiny_whisper.*`: 2+2 layers, d_model 12, vocabulary
        31, 13 encoder frames, 12 target positions),
        `TestWhisperWordTimestamps` (23937: score matrix and DTW path
        against the same tool), `TestWhisperLogMelFrontend` (1868). No test
        decodes a token with a Whisper net.
      Other decode loops. With no new code beyond WT1 and WT2:
      examples/MoonshineTranscribe (`DecodeMoonshineGreedyCached`) and
      examples/OCRTranscribe / DocumentOCR (`DecodeTrOCRGreedy` at width 1)
      take the WT2 saving through the shared routine. Out of scope here:
      examples/Wav2Vec2Transcribe (CTC, no decoder loop); `TMusicGenModel`
      and `TParlerTTSModel` (neuralpretrained.pas:41578, 42344), which arm
      the caches with an inline scan instead of `TNNetStreamingDecoder` and
      also recompute their K/V branch per step; the full-width loops over
      token-id encoders (`DecodeSeq2SeqSampled`, `DecodeSeq2SeqBeamSearchAll`,
      `DecodeBlipCaptionGreedy`, the full-width half of `DecodeTrOCRGreedy`).
      Not planned in this entry, each a later entry of its own: language
      detection, timestamp tokens, temperature fallback, beam search
      (`DecodeBeamSearchCached` takes a session, neuraldecode.pas:1622),
      conditioning on previous text; chunking is item (b) of "Whisper
      word-timestamp follow-ups"; int8 Whisper weights; OpenCL; freeing the
      encoder `FAttn` maps (`EnableTiledForward`, neuralnetwork.pas:5130,
      does not build them but is equal only to 1e-5 and does not free
      them); the encoder's seconds per chunk, which become most of the run
      time after WT2.
      Colab: the "Colab procedure" paragraph of "GGUF Feature A" applies to
      WT7 with the differences WT7 states. WT1-WT6 are local, run in this
      order, and each ends with lazbuild -B and the default and -dAVX2
      suites passing under the 3 GB cap.
  - [ ] WT1. One streamed forced-prefix loop, with logits processors. In
        neuraldecode.pas, `GenerateTokensStreamedWithProcessors` (6802)
        gains a last parameter `RowHoldsLogits: boolean = false`; when it is
        true and `Processors` or `Sampler` is assigned, the routine turns
        the row into probabilities (`TNNetVolume.SoftMax`) before
        `ProcessRow`; with neither assigned it takes the argmax of the
        logits as now. `DecodeSeq2SeqForcedPrefixCached` (9983) gains a last
        parameter `Processors: TNNetLogitsProcessor = nil` and keeps only
        its checks, the copy into the encoder-states input and the session;
        the prefill and the token loop (10036-10061) become one call of
        `GenerateTokensStreamedWithProcessors` with `EOSTokens =
        [EOSTokenId]`. `DecodeMoonshineGreedyCached` (9911) keeps its
        encoder run and its size check and calls
        `DecodeSeq2SeqForcedPrefixCached` with `[StartTokenId]`, as
        `DecodeTrOCRGreedy` does. Known limit to state in the declaration
        comment: after the SoftMax, a token more than about 87 below the top
        logit has probability 0, so a ban of every token above it leaves no
        choice (the processors then leave the row as it was). Tests:
        `TestForcedPrefixCachedMatchesFullReDecode`,
        `TestForcedPrefixSteersGreedyContinuation`,
        `TestForcedPrefixCachedRejectsInvalidArguments`,
        `TestMoonshineKVCacheDecodeParity` and
        `TestTrOCRCachedDecodeAndRegion` pass unchanged; new
        `TestForcedPrefixCachedAppliesProcessors` in TestNeuralDecode.pas:
        with a `TNNetSequenceBiasProcessor` that bans the first token of the
        plain run, the cached ids equal those of
        `ForcedPrefixFullReDecode` (9542) extended with a banned-id list
        that it sets to -1e30 in the logits row, and the first id differs
        from the plain run. Depends on: nothing.
  - [ ] WT2. The session computes the K/V branch once per chunk. Add to
        `TNNet` a function that returns the layers all of whose sources
        (`AppendInputLayers`, neuralnetwork.pas:1128) lead back to one given
        layer and to no other `TNNetInput` (name it after what it returns,
        e.g. `LayersFedOnlyBy(Source: TNNetLayer): TNNetLayerRefArr`). Add
        to `TNNetStreamingDecoder` (neuraldecode.pas:1325)
        `HoldLayersFedOnlyBy(Source: TNNetLayer): integer`: the next
        `StepForward` computes those layers, every later one skips them
        (`TNNetLayer.ForwardSkipped`, neuralnetwork.pas:1209) and their
        consumers read the outputs of that first step; a second call starts
        over (new encoder states); `Destroy` clears the flags.
        `DecodeSeq2SeqForcedPrefixCached` calls it with
        `Seq2SeqEncoderStatesInput(DecoderNet)` after the copy. Three things
        the code needs: (1) the held layers that a not-held layer reads
        (`KVPack`) get `OutputPinned := true` (1206) while held, or a
        liveness plan gives their storage to a later layer; (2) the comment
        of `ForwardSkipped` says nothing may read a skipped output, and a
        `TNNetSum` counts a skipped source as zero (94041), so the routine
        refuses a held layer that feeds a `TNNetSum` and the comment is
        corrected; (3) a net with OpenCL enabled holds nothing (the function
        returns 0) — the CPU path stands alone and an OpenCL form is a later
        entry. Tests in TestNeuralDecode.pas on `BuildCrossAttnSeq2SeqPair`
        (9500): the three `TestForcedPrefixCached*` tests pass unchanged;
        new `TestStreamingDecoderHoldsEncoderFedLayers`: (a) the count
        returned is the K/V branch of the pair's one decoder block; (b)
        after the encoder-states input is overwritten with other values and
        no new hold, the next step's logits are bit-equal to a session that
        kept the old values (the branch was skipped); (c) after a new hold
        they are bit-equal to a fresh session on the new values; (d) with
        `ShareHostOutputsByLiveness := true` on the width-1 decoder the ids
        still equal `ForcedPrefixFullReDecode`. Depends on WT1.
  - [ ] WT3. A width-1 Whisper decoder that streams, and
        `DecodeWhisperGreedy`. In `BuildWhisperFromSafeTensorsWithConfig`
        create the decoder position table with `Config.MaxTargetPositions`
        rows (46259) and load the whole tensor (46314), as the TrOCR builder
        does (68817); full-width nets read the same first rows as before.
        Add next to `DecodeTrOCRGreedy` (68964), which is the model,
        `DecodeWhisperGreedy(EncoderNet, DecoderNet: TNNet; Mel:
        TNNetVolume; const Config: TWhisperConfig; const ForcedPrefix: array
        of integer; MaxNewTokens: integer; Processors: TNNetLogitsProcessor
        = nil): TNeuralIntegerArray`: it runs the encoder on `Mel` and calls
        `DecodeSeq2SeqForcedPrefixCached` with `Config.EosTokenId` and
        `Min(MaxNewTokens, Config.MaxTargetPositions - Length(ForcedPrefix))`.
        It has no full-width branch. Correct the declaration comment at
        3892-3905 ("Run the pair with RunT5"). Tests in
        TestNeuralPretrained.pas: `TestWhisperParity` and
        `TestWhisperWordTimestamps` pass unchanged; new
        `TestWhisperCachedDecodeMatchesFullWidth`: for both `mel_inputs` of
        `tiny_whisper_logits.json` and the forced prefix [2, 5, 7, 9],
        `DecodeWhisperGreedy` on a width-1 decoder built with `pTrainable =
        false` returns the ids of a full-width loop written in the test
        (DecSeqLen 12, argmax of row CurLen - 1, the loop
        `TestMoonshineKVCacheDecodeParity` has from 25203 on), at least two
        ids long; and the width-1 decoder's
        `TNNetLearnedPositionalEmbedding.MaxPosition` is 12. Depends on WT2.
  - [ ] WT4. Word timestamps from the rows of the cached steps. In
        neuralpretrained.pas split `WhisperCollectCrossAttention` (46536)
        into the leaf enumeration (46549-46566), the head sum, and a routine
        that averages, median-filters and renormalizes a summed matrix
        (46611-46643); split `WhisperWordTimestamps` (46727) into the
        collection and a routine that takes the normalized matrix (46779 to
        the end). Both keep their present signatures and results. Add
        `TWhisperCrossAttentionCollector`: `Create(DecoderNet, Config,
        AlignmentHeads, MaxTokens)` sets `OnAttentionProbabilities` of the
        alignment-head leaves to its own method, which adds each row it is
        given to the row of the token being fed (row index = calls so far
        div number of alignment heads); `Destroy` clears the events; a
        function returns the summed matrix for the first N tokens.
        `DecodeSeq2SeqForcedPrefixCached` gains `FeedLastToken: boolean =
        false`: when the decode stops without EOS, it feeds the last
        returned token through `StepForwardToHidden` (neuraldecode.pas:6335)
        so every returned token has been a decoder input.
        `DecodeWhisperGreedy` gains `Collector:
        TWhisperCrossAttentionCollector = nil` and passes `FeedLastToken`
        when it is assigned. Test, new
        `TestWhisperWordTimestampsFromCachedDecode` in
        TestNeuralPretrained.pas, on the WT3 setup with the alignment heads
        of `tiny_whisper_alignment.json`, once ending on EOS or on the
        position limit and once on MaxNewTokens = 3: (a) the ids with a
        collector equal the ids without; (b) the collector's normalized
        matrix equals `WhisperCollectCrossAttention` on a full-width decoder
        that ran prefix + ids, max difference 1e-6 (the heads are summed in
        another order; expected about 1e-7); (c) the word list from the
        collector equals the list of `WhisperWordTimestamps` on that
        full-width decoder: same words, start and end within 0.02 s (one
        encoder frame; expected equal). Depends on WT3.
  - [ ] WT5. `generation_config.json`: the two suppression lists and the
        alignment heads. First step, before any Pascal: read
        `generation_whisper.py` (1783-1808, 1155-1163) and
        `generation/logits_process.py` in `~/x` for the exact rule of
        `SuppressTokensLogitsProcessor` and
        `SuppressTokensAtBeginLogitsProcessor` (RECALLED: the first sets the
        listed logits to -inf at every step, the second only at the step
        whose input length is `begin_index` = the forced prefix length), and
        try `WhisperForConditionalGeneration.generate` on the pico model of
        `tools/whisper_tiny_fixture.py`; whether `generate` accepts a
        31-token vocabulary without language and task tables is UNVERIFIED,
        and if it does not, the tool runs its own greedy loop over the model
        logits with those two transformers classes. Extend the tool to
        write `tests/fixtures/tiny_whisper_generation_config.json`
        (`suppress_tokens`, `begin_suppress_tokens`, `alignment_heads`) and
        `tiny_whisper_generate.json` (float64 greedy ids for the WT3 prefix,
        with and without the lists; the tool asserts a top-2 logit margin
        above 1e-3 at every step and that the lists change the ids). Add to
        neuralpretrained.pas `TWhisperGenerationConfig` (`SuppressTokens`,
        `BeginSuppressTokens`, `AlignmentHeads: TWhisperAlignmentHeads`,
        `Found`), `ReadWhisperGenerationConfigFromJSONFile` (a missing file
        or key gives empty lists), and
        `CreateWhisperSuppressProcessor(const GenerationConfig; const
        ForcedPrefix: array of integer): TNNetSequenceBiasProcessor`: one
        `AddBadWord([id])` per suppressed id and one
        `AddBadWord([last forced token, id])` per begin-suppressed id. It
        raises when the last forced token is not itself in `SuppressTokens`,
        because the two-token rule would then also act later in the text
        (RECALLED: `<|notimestamps|>` is in the list of the openai
        checkpoints; WT7 confirms). Tests, new in TestNeuralPretrained.pas:
        `TestWhisperGenerationConfigFromJSONFile` (the three lists of the
        fixture; a missing file gives `Found = false`) and
        `TestWhisperSuppressTokensMatchTransformers` (`DecodeWhisperGreedy`
        with the processor returns the `tiny_whisper_generate.json` ids
        with the lists, and without the processor the ids without). This
        closes item (c rest) of "Whisper word-timestamp follow-ups". Depends
        on WT3.
  - [ ] WT6. Inference memory of the two Whisper nets. First step: for each
        class of a Whisper stack that answers `CanShareHostOutput` false
        (`TNNetMulByConstant`, `TNNetErf`, `TNNetAddConstant`, `TNNetReGLU`,
        `TNNetScaledDotProductAttention`, `TNNetCrossAttention`,
        `TNNetLearnedPositionalEmbedding`, `TNNetEmbedding`, `TNNetPadXY`)
        read `Compute` and every path it can take (KV cache, OpenCL) and add
        the override `Result := not FIsTrainable`, as `TNNetSwish` has it
        (neuralnetwork.pas:28634), only where every forward writes the whole
        `FOutput` without reading what it held (the rule at 868-870); leave a
        class out and say why when one path does not. Then
        `BuildWhisperFromSafeTensorsWithConfig` sets
        `ShareHostOutputsByLiveness := true` on both nets when `pTrainable`
        is false (the line at neuralpretrained.pas:98434 is the model). Tests:
        the WT3, WT4 and WT5 tests pass unchanged (their width-1 decoder is
        built with `pTrainable = false`, so they now run on shared outputs,
        with a collector attached and a held K/V branch); new
        `TestWhisperInferenceBuildSharesHostOutputs` in
        TestNeuralPretrained.pas: encoder states and full-width logits of a
        `pTrainable = false` build are bit-equal to the same build with
        sharing switched off afterwards, `HostSharedOutputLayerCount` is
        above 0 on both nets, and `NonWeightBytes` of the encoder is under
        half of its value with sharing off. One test per class that gained
        the override goes in TestNeuralLayers.pas next to the existing
        sharing tests if that unit has them for `TNNetSwish`; otherwise the
        Whisper test is the proof. Depends on WT4 (WT5 may come before or
        after).
  - [ ] WT7. The example on the cached path, and the measurement (Colab,
        CPU). Before editing, record `git rev-parse HEAD` of the commit
        before WT1 in this entry and export that tree's `examples/
        WhisperTranscribe` and `neural` with `git archive` to a scratch
        directory: it is the baseline program. Then rewrite
        WhisperTranscribe.lpr 166-280: one width-1 decoder
        (`BuildWhisperFromSafeTensorsWithConfig(..., {DecSeqLen=}1,
        {pTrainable=}false)`); `ReadWhisperGenerationConfigFromJSONFile`;
        `CreateWhisperSuppressProcessor` unless `--no-suppress`;
        `DecodeWhisperGreedy`; with `--word-timestamps` a
        `TWhisperCrossAttentionCollector` (heads from the generation config,
        else `WhisperDefaultAlignmentHeads`) and the WT4 routines. The
        inline loop, the padding of `DecToks` and the second full-width
        forward go. MaxNewTokens defaults to `MaxTargetPositions` minus the
        forced prefix length (it no longer sizes a net). The example prints
        the ids on one `Tokens:` line as now, seconds for build, log-mel,
        encoder and decode, and `CountWeights`, `NonWeightBytes` and
        `HostSharedOutputBytes` of each net. Update README.md (usage,
        resources paragraph, the "no KV cache" sentence) and the header
        comment. New `tools/whisper_reference.py`: transformers float32 on
        the CPU, `WhisperFeatureExtractor` + `generate(language="en",
        task="transcribe", return_timestamps=False, num_beams=1,
        do_sample=False, max_new_tokens=N)`, prints the ids and the top-2
        logit margin of every step; `--no-suppress` passes empty
        `suppress_tokens` and `begin_suppress_tokens` (first check in
        `generation_whisper.py:1790-1808` that an empty list switches the
        rule off; UNVERIFIED). Colab differences from the "Colab procedure":
        machine `schu-colab new NAME --gpu CPU --high-mem`; first command
        `lscpu; free -g`; recipe `apt: [ffmpeg]`, `pip: [transformers,
        torch, safetensors]`, `hf:` items for `model.safetensors`,
        `config.json`, `tokenizer.json`, `generation_config.json` of
        `openai/whisper-tiny`, `openai/whisper-base` and
        `openai/whisper-small`, each repository with its own `dest`
        (repository and file names RECALLED; if `model.safetensors` is
        missing take `pytorch_model.bin`, which the example also reads), and
        a `url:` item for `jfk.wav` of whisper.cpp (RECALLED:
        `https://github.com/ggerganov/whisper.cpp/raw/master/samples/jfk.wav`,
        11 s, 16 kHz mono 16-bit; the README quotes its transcript); a
        `run:` line makes `jfk30.wav` (`ffmpeg -stream_loop 2 -i jfk.wav -t
        30 -ar 16000 -ac 1 jfk30.wav`); push the baseline directory too and
        build both `WhisperTranscribe.lpi`. Runs, each under `/usr/bin/time
        -v` and once more under `ulimit -v 3145728`: the baseline program on
        tiny with `jfk.wav` and `jfk30.wav` (MaxNewTokens 100, with and
        without `--word-timestamps`) and on base with `jfk.wav`; the new
        program on tiny, base and small with both files, with and without
        `--no-suppress`, and with `--word-timestamps`;
        `tools/whisper_reference.py` for the same checkpoints and files in
        both modes. Acceptance: (1) on tiny, both files, and base,
        `jfk.wav`: new ids with `--no-suppress` = baseline ids = reference
        ids with `--no-suppress`; (2) on tiny, base and small, both files:
        new ids = reference ids; a difference at a step where the reference
        margin is under 1e-3 is recorded with the margin and does not fail
        the subtask, any other difference does; (3) word start and end times
        of the new program within 0.02 s of the baseline on tiny, both
        files; (4) decode seconds on tiny `jfk30.wav`: new at most one tenth
        of baseline (the arithmetic above expects about one ninetieth); (5)
        the new program completes under `ulimit -v 3145728` on tiny and
        base. Write into this entry: seconds per 30-second chunk (log-mel +
        encoder + decode) and peak resident memory, baseline and new, per
        checkpoint; whether small completes under the cap; the printed byte
        counts against the memory arithmetic above, naming the largest term
        the arithmetic missed; whether `<|notimestamps|>` is in
        `suppress_tokens`; `schu-colab cost NAME`. Fix what fails when the
        cause is in WT1-WT6. Depends on WT5 and WT6.

- [ ] DeepSeek-V3-family import (model_type "deepseek_v3") on top of the
      DeepSeek-V2 importer (plan written 2026-11-30). In this entry
      "checkpoint" means the files on disk, "net" the loaded `TNNet`,
      "routing gate" a layer of the `TNNetTopKGate` family, "DeepSeek
      builder" `BuildDeepSeekV2FromSafeTensorsWithConfig`
      (neuralpretrained.pas:66096). "Reference" is the installed
      transformers 5.17.0 source, cited as `v3:N` =
      ~/x/lib/python3.12/site-packages/transformers/models/deepseek_v3/
      modeling_deepseek_v3.py line N, `v3cfg:N` = configuration_deepseek_v3.py
      in the same folder, `v2:N` / `v2cfg:N` = the two files of
      models/deepseek_v2/. RECALLED marks a fact written from memory and
      not read in any file.
      State of the code, read on branch a20:
      - `ReadDeepSeekV2ConfigFromJSONFile` (65899) raises for a model_type
        other than "deepseek_v2" (65947), a non-null `q_lora_rank` (65997),
        `topk_method` other than "greedy" (66013), `scoring_func` other
        than "softmax" (66018), `moe_layer_freq` other than 1,
        `attention_bias`, `mlp_bias`, `v_head_dim <> qk_nope_head_dim`.
        `BuildFromPretrained` has the one branch 'deepseek_v2' (119016).
      - The DeepSeek builder wires MLA as one `TNNetSplitChannels` /
        `TNNetRotaryEmbedding` / `TNNetScaledDotProductAttention` group per
        head (66277-66307). It builds every routed expert as its own layer
        chain and multiplies each chain by its routing weight (66349-66366):
        every token pays for all `n_routed_experts` experts. It does not
        use `TNNetMoEExpertBankGateUp` / `TNNetMoEExpertBankDown`
        (neuralnetwork.pas:17448, 17548), which the Llama builder uses
        (`BuildMixtralMoEBranch`, neuralpretrained.pas:23107). So the
        reduced-precision subtasks FH7 and IA3 (they change the banks) do
        not reach a DeepSeek net today.
      - It has no `pWeightOwner`, `pLoRAAdapterDir`, `pOmitLMHead`;
        `BuildFromPretrained` raises for `pWeightOwner` on a model_type
        outside `PretrainedModelTypeCanBuildWeightTwin` and for the other two
        outside `PretrainedModelTypeUsesLlamaBuilderDirectly` (118746-118762).
      - Tests: `TestDeepSeekV2LogitParity` (TestNeuralPretrained.pas:18761),
        `TestDeepSeekV2YarnMScaleLogitParity` (18923),
        `TestInt8QuantizedDeepSeekV2LogitDrift` (6802, relative drift <
        5e-2). Fixtures `tests/fixtures/tiny_deepseek_v2*.{safetensors,
        _config.json,_logits.json}` come from
        `tools/deepseek_v2_tiny_fixture.py` and
        `tools/deepseek_v2_yarn_tiny_fixture.py`: a random pico
        `DeepseekV2ForCausalLM` run in float64, weights saved under the hub
        tensor names (per-expert `mlp.experts.N.*`), logits compared at <
        1e-4 by `AssertLogitParityWithFixture` (498). No test or document
        records a run on the real DeepSeek-V2-Lite checkpoint: the importer
        is proven on pico fixtures only.
      - Routing gates. `TNNetTopKGate` (neuralnetwork.pas:17229): top-k per
        cell through `NeuralMarkTopK` (26509), survivors renormalized, or
        kept raw when `FStruct[1] = 1`. `TNNetBiasBalancedTopKGate` (17328):
        selects by score + bias (bias in neuron 0, 121409-121417), combines
        with the unbiased scores, always renormalized (121474). Both train:
        `TNNetTopKGate.Backpropagate` (121137) finds the survivors as the
        non-zero outputs, so it needs no change for any selection rule.
        The scoring function is not part of these layers: the builder puts
        `TNNetPointwiseSoftMax` or `TNNetSigmoid` before them. The Nemotron-H
        importer already builds sigmoid -> `TNNetBiasBalancedTopKGate` and
        loads `gate.e_score_correction_bias` into neuron 0 (63111-63124,
        63242-63272). No layer selects by groups.
      - `TNNetStreamingDecoder.Create` (neuraldecode.pas:6206) collects
        every `TNNetScaledDotProductAttention` and `TNNetRotaryEmbedding`
        of a net, whatever builder made it, so the per-head MLA wiring
        decodes with a KV cache. Each head caches its expanded K and V
        (2 x (qk_nope_head_dim + qk_rope_head_dim) values per head, token
        and layer), not the MLA latent.
      - `TChatEngine.LoadModel` passes any model_type to
        `BuildFromPretrained` (neuralchatengine.pas:2351). It requires
        `tokenizer.json` (2123-2129). With `--prefill-window` and a
        model_type outside `PretrainedModelTypeCanBuildWeightTwin` it builds
        the whole net a second time (2364-2380). `cfDeepSeek` exists
        (neuralchat.pas:138); a template that no fixed format matches goes
        to the mini-Jinja interpreter (neuralchat.pas:2312).
      Suspected defects found while reading (both unconfirmed, nothing was
      run):
      - DV1: the reference multiplies the attention score scale by
        `yarn_get_mscale(factor, mscale_all_dim)^2` (`yarn_apply_mscale`,
        v2:289-296 used at v2:355; v3:279-286 used at v3:417). The DeepSeek
        builder creates the attention with the plain 1/sqrt(dn+dr) (66300)
        and nothing else applies that factor. The committed YaRN fixture
        dates from 2026-06-13; the installed transformers from 2026-09-23.
        For DeepSeek-V2-Lite (RECALLED: factor 40, mscale_all_dim 0.707)
        the factor is 1.59.
      - DV2: `TNNet.CreateLayer` rebuilds the routing gate with
        `TNNetTopKGate.Create(St[0])` (neuralnetwork.pas:146792, 147257)
        and does not pass `St[1]`, so a net saved with `norm_topk_prob =
        false` (every DeepSeek-V2 net) reloads with renormalizing routing
        gates. `TestTopKGateLoadFromString` (TestNeuralNumerical.pas:102823)
        covers the default only.
      What a "deepseek_v3" checkpoint needs beyond what the DeepSeek
      builder builds:
      - Config keys. V2-Lite values are RECALLED; V3 values are the
        defaults of `DeepseekV3Config` (v3cfg:83-117); Moonlight values are
        RECALLED and DV8 reads them first.
        | key | V2-Lite | deepseek_v3 default | Moonlight-16B-A3B |
        | --- | --- | --- | --- |
        | `q_lora_rank` | null | 1536 | 1536 |
        | `scoring_func` (hub key) | "softmax" | no such key; always sigmoid (v3:147) | "sigmoid" |
        | `topk_method` (hub key) | "greedy" | no such key; always group-limited (v3:149-163) | "noaux_tc" |
        | `n_group` / `topk_group` | 1 / 1 | 8 / 4 | 1 / 1 |
        | `norm_topk_prob` | false | true | true |
        | `routed_scaling_factor` | 1.0 | 2.5 | 2.446 |
        | `first_k_dense_replace` | 1 | 3 | 1 |
        | `n_shared_experts` | 2 | 1 | 2 |
        | `n_routed_experts` / `num_experts_per_tok` | 64 / 6 | 256 / 8 | 64 / 6 |
        | `rope_interleave` | absent | true | absent |
        | `num_nextn_predict_layers` | absent | 1 | absent |
        | `rope_scaling` | yarn, factor 40 | none in the class; DeepSeek-V3 hub file RECALLED yarn, factor 40, mscale 1.0 | not recalled |
        The reference has no `moe_layer_freq`: a layer is MoE when its index
        is >= `first_k_dense_replace` (v3:504), which is what the DeepSeek
        builder does (66229).
      - Tensor names. Same as V2 (`model.layers.N.mlp.gate.weight`,
        `mlp.experts.E.{gate_proj,up_proj,down_proj}.weight`,
        `mlp.shared_experts.*`, `self_attn.kv_a_proj_with_mqa.weight`,
        `kv_a_layernorm.weight`, `kv_b_proj.weight`, `o_proj.weight`) plus
        `mlp.gate.e_score_correction_bias` [n_routed_experts] (a buffer,
        v3:142) and, in place of `self_attn.q_proj.weight`,
        `self_attn.q_a_proj.weight` [q_lora_rank, hidden],
        `self_attn.q_a_layernorm.weight` [q_lora_rank],
        `self_attn.q_b_proj.weight` [heads x (dn + dr), q_lora_rank]
        (v3:382-397). The reference class itself stores the experts stacked
        (`mlp.experts.gate_up_proj`, v3:181); the per-expert hub names are
        the source side of the "qwen2_moe" conversion
        (transformers/conversion_mapping.py:49, 1036-1044).
      - Forward. Router: `scores = sigmoid(logits)` (v3:147); selection on
        `scores + e_score_correction_bias` (v3:148); group score = sum of
        the 2 largest biased scores of the group (v3:149-153); keep
        `topk_group` groups (v3:154); top-k among the experts of the kept
        groups (v3:162-163); weights = unbiased `scores` of the selected
        experts (v3:164), divided by their sum + 1e-20 when `norm_topk_prob`
        (v3:165-167), times `routed_scaling_factor` (v3:168). The shared
        expert is one SwiGLU MLP of width `moe_intermediate_size x
        n_shared_experts`, added without a weight (v3:222-232). Query:
        `q_b_proj(q_a_layernorm(q_a_proj(x)))` (v3:452), the norm with the
        class default eps 1e-6 (v3:38, 392), like `kv_a_layernorm` (v3:404).
        Rotary: with `rope_interleave` the stored rows are consecutive pairs
        (v3:353-357), the layout the DeepSeek builder already loads without
        a permutation; the output order differs from V2's but is the same
        for q and k, so the scores are equal.
      - The V2 reference selects by groups too, with other rules
        (`topk_method = "group_limited_greedy"`, v2:104-113): softmax
        scores, group score = the largest score of the group, no bias,
        weights not renormalized. One layer parameter covers both: how many
        of a group's largest scores are summed (1 for V2, 2 for V3 and
        Nemotron-H).
      Decisions:
      - Group-limited selection is three parameters on `TNNetTopKGate`
        (group count, kept-group count, scores summed per group), not a new
        class: the selection call is the only line that differs (121109 and
        121416), the backward, the bias and the load counters are
        unchanged, and one group gives today's call. They sit on the parent
        because both the raw `TNNetTopKGate` (V2 rule; Nemotron-H with
        `norm_topk_prob = false`) and `TNNetBiasBalancedTopKGate` (V3 rule)
        need them. The Nemotron-H refusal of `n_group > 1`
        (neuralpretrained.pas:62769) becomes a caller of the same
        constructor arguments: subtask DV7.
      - The routed experts move to the expert banks, as in the Llama
        builder. The banks raise in `Backpropagate`, so a net from the
        DeepSeek builder no longer trains; no caller trains one (callers:
        `BuildFromPretrained` and four test sites). The routing gate itself
        still trains, in nets made by `TNNet.AddDeepSeekMoE`
        (neuralnetwork.pas:148207).
      - `TDeepSeekV2Config` and the `BuildDeepSeekV2*` / `ReadDeepSeekV2*`
        routines hold V3 data after this entry, so DV5 renames them to
        `TDeepSeekConfig`, `ReadDeepSeekConfigFromJSONFile`,
        `BuildDeepSeekFromSafeTensors[WithConfig|Ex]` without aliases
        (guide rule 2). Rename decided 2026-11-30, by delegation from
        the owner:
        callers reach the builder through `BuildFromPretrained`, whose
        signature does not change, and an alias would keep the wrong
        name alive.
      - `routed_scaling_factor` stays folded into the down rows of the
        routed experts, as today (66543).
      Reachable checkpoints, and the limit of this entry's value:
      - DeepSeek-V3 (671B parameters) fits no Colab machine.
      - moonshotai/Moonlight-16B-A3B-Instruct (RECALLED name; 16e9
        parameters by its name). Arithmetic: 64 GB as FP32, 32 GB as the
        BF16 download, about 17 GB as int8, about 9 GB as int4 (embedding
        and LM head stay int8). RECALLED and unverified: CPU High-RAM has
        about 51 GB of RAM, A100 High-RAM about 83 GB; the schu-colab
        documents name the classes (`--gpu L4|G4|T4|A100|H100|CPU`,
        `--high-mem`) and give no RAM or disk size. So int8 and int4 fit
        CPU High-RAM; FP32, and a float32 transformers run, need the 83 GB
        machine.
      - Not verified by any local file: that Moonlight's config says
        "deepseek_v3" (the installed `Kimi_K25Config` uses "deepseek_v3"
        for its text model, kimi_k25/configuration_kimi_k25.py:83-92, which
        is no proof for Moonlight). RECALLED: Moonlight ships a tiktoken
        tokenizer through its own Python class and has no `tokenizer.json`;
        if so, `TChatEngine` cannot load it and DV8 measures through an
        opt-in test fed with token ids.
      - If DV8 finds that Moonlight is not "deepseek_v3", does not fit, or
        differs in a way DV1-DV6 do not cover, this entry ends at pico
        parity (DV6, DV7) plus the tiny hub checkpoint of DV8 step 1, and
        that is then the whole value of the task. Selection with more than
        one group is used by no reachable real checkpoint in any case
        (Moonlight: RECALLED one group); it is proven at pico size only.
      Not planned, with the reason:
      - A borrowing twin, LoRA merge and `pOmitLMHead` for the DeepSeek
        builder: one predicate serves all three checks (118746-118762), so
        opening one opens all. `--prefill-window` therefore builds a second
        full net; DV8 runs without it.
      - An OpenCL kernel for group-limited selection: `cai_topk_gate`
        (neural.cl:7626) takes no group arguments; a routing gate with more
        than one group computes on the host (DV2).
      - A fused MLA layer that caches the latent: the per-head wiring is
        kept; DV8 records its tokens/s and KV-cache bytes.
      - `rope_interleave = false`, `num_key_value_heads <>
        num_attention_heads`, `attention_bias = true`, the multi-token
        prediction layers of DeepSeek-V3 (`model.layers.61.*`, v3:561): the
        reader or the unexpected-tensor check (66590) raises with the key
        in the message.
      - The DeepSeek-V3 pre-tokenizer of `tokenizer.json` (item (ii) of
        "neuralhftokenizer.pas pre_tokenizer leftovers" below) and a loader
        for a tiktoken `.model` file.
      Open questions, each written into the subtask that settles it: the
      five Moonlight facts (DV8 step 2); whether `DeepseekV3Config` accepts
      Moonlight's `config.json` (DV8 step 3); RAM and disk of the two
      machine classes (DV8 step 1); whether `NN.QuantizeWeightsInt4`
      converts a bank (DV3 first step); DeepSeek-V2 with `norm_topk_prob =
      true`: the reference does not renormalize at all (v2:101-116), the
      DeepSeek builder does (66346-66348), and no known V2 checkpoint sets
      it (RECALLED), so DV5 makes the reader raise for that combination.
      Ordering with other entries: FH7 and IA3 change the inside of the
      banks and DV3 only creates them, so either order works; the int8 rows
      of DV8 are measured again after IA3 only if the owner asks. "GGUF
      Feature B" keeps "deepseek2" out of scope; nothing here changes that.
      Colab: the "Colab procedure" paragraph of "GGUF Feature A" applies to
      DV8 with the differences stated there. Local subtasks DV1-DV7 run in
      this order; each ends with lazbuild -B and the default and -dAVX2
      suites passing under the 3 GB cap (DV2 also the PoCL suite). Fixture
      tools run with /home/bpsa/x/bin/python.
  - [ ] DV1. YaRN `mscale_all_dim` score scale in the DeepSeek builder.
        First step, to confirm the suspected defect: run
        `tools/deepseek_v2_yarn_tiny_fixture.py` with the installed
        transformers and compare the new `tiny_deepseek_v2_yarn_logits.json`
        with the committed one (`git diff --stat`, then the largest
        absolute difference). Equal within 1e-6: there is no defect; restore
        the file, write that here and close DV1. Different:
        `TestDeepSeekV2YarnMScaleLogitParity` fails on the new file, and the
        fix is: add `YarnMScaleAllDim: TNeuralFloat` (0 = absent) to
        `TRoPEScalingConfig` (neuralpretrained.pas:673), set where
        `ReadRoPEScalingFromJSONObject` reads the key (20079); move the
        nested `YarnGetMScale` (19928) to unit level; in the DeepSeek
        builder compute `Sqr(YarnGetMScale(Factor, YarnMScaleAllDim))` when
        the mode is YaRN and the field is non-zero (the condition of
        v2:290-293) and multiply the rows of `QContent` and `QRope` by it
        through a new `Scale` parameter of the nested `LoadRows` (66145).
        The fold is exact because the score is linear in q, and
        `TNNetScaledDotProductAttention.Create` (neuralnetwork.pas:4989)
        takes no scale. No other importer reads the new field. Extend the
        tool's own check (it asserts `attention_scaling` only) to assert
        that `model.model.layers[0].self_attn.scaling` differs from
        `qk_head_dim ** -0.5`. Test: `TestDeepSeekV2YarnMScaleLogitParity`
        passes on the regenerated fixture (mscale_all_dim 0.5, factor 4:
        scale 1.143) and asserts the scale value; `TestDeepSeekV2LogitParity`
        unchanged. Depends on: nothing.
  - [ ] DV2. Group-limited selection on the routing gate, and `CreateLayer`
        keeps the routing-gate parameters. `TNNetTopKGate.Create(TopCnt;
        pRenormalize = true; pGroupCnt = 1; pKeptGroupCnt = 1;
        pGroupScoreTopCnt = 1)` and `TNNetBiasBalancedTopKGate.Create(
        TopCnt; BiasSpeed; pGroupCnt = 1; pKeptGroupCnt = 1;
        pGroupScoreTopCnt = 2)` store them in `FStruct[2..4]` (0 and 1 both
        mean one group, so strings saved before this change load as
        today). New protected `TNNetTopKGate.MarkSurvivors(StartPos:
        integer; pBias: TNeuralFloatArrPtr)` replaces the two
        `NeuralMarkTopK` calls (121109, 121416): with one group it makes
        today's call; otherwise, per cell, it writes score + bias into a
        scratch array sized in `SetPrevLayer`, sums the `pGroupScoreTopCnt`
        largest of each group (`NeuralMarkTopK` on the group's slice),
        marks the `pKeptGroupCnt` best groups (`NeuralMarkTopK` on the
        group scores), sets the scratch entries of the other groups to
        `-MaxSingle`, and takes the top `TopCnt` of the scratch. No other
        line of `Compute` or `Backpropagate` changes. `SetPrevLayer`
        reports through `FErrorProc` (as 121749 does) a depth not divisible
        by the group count, fewer experts per group than
        `pGroupScoreTopCnt`, a kept-group count outside 1..group count, and
        `TopCnt` above kept groups x experts per group (the reference would
        select masked experts there, v3:162-164). `WillOpenCL` (120979)
        answers false with more than one group. `CreateLayer` (146792-146793
        and 147257-147258) passes `St[1] <> 1`, `St[2]`, `St[3]`, `St[4]`,
        which also fixes the lost raw flag. Rewrite the two class comments
        (17206-17227, 17302-17327) to state the parameters. Tests in
        TestNeuralNumerical.pas:
        `TestTopKGateGroupLimitedSelection` (one token, 8 scores in 4
        groups of 2: [0.9, 0.0 | 0.8, 0.0 | 0.6, 0.6 | 0.5, 0.55], keep 2
        groups, top 3. Plain top-3 is {0, 2, 4}. Summing 2 per group keeps
        groups 2 and 3 and selects {4, 5, 7} with weights 0.6 / 1.75, 0.6 /
        1.75, 0.55 / 1.75. Summing 1 per group keeps groups 0 and 1 and
        selects {0, 1, 2}. A second case on `TNNetBiasBalancedTopKGate`
        where a bias on expert 1 changes which groups are kept while the
        weights stay unbiased);
        `TestTopKGateGroupLimitedGradientCheck` (the body of
        `TestTopKGateGradientCheck`, 102728, with groups, raw and
        renormalized);
        `TestTopKGateLoadFromStringKeepsRawAndGroups` (both classes:
        `SaveToString` / `LoadFromString` gives the same structure string
        and the same output for a raw routing gate and for one with
        groups); in the OpenCL parity family (86744-86832) one case where a
        routing gate with groups under OpenCL gives the CPU output and
        counts a host forward (120994). Depends on: nothing.
  - [ ] DV3. The DeepSeek builder puts the routed experts on the expert
        banks. First step: read `SupportsInt4Weights` (neuralnetwork.pas:
        1356, 17967, 92652) and `TNNetLayerConcatedWeights.
        QuantizeWeightsInt4` (92657) and write here whether a bank converts
        to int4 or stays int8 under `--int4`. Then replace the per-expert
        loop (66349-66366) and the `ExpertGateUp` / `ExpertDown` arrays of
        `TDeepSeekV2BlockLayers` (66092) by the two statements of
        `BuildMixtralMoEBranch` (23157-23163): `TNNetMoEExpertBankGateUp.
        Create(NRoutedExperts, MoEIntermediateSize, MoESource, GateTopK,
        false).SetTrainable(pTrainable)` after `MoESource`, then
        `TNNetMoEExpertBankDown.Create(NRoutedExperts, HiddenSize)`;
        `SetTrainable` at construction is what lets an int8 build stream
        rows straight into codes (comment at 23153-23156). The sum becomes
        bank output + shared branch. Loading (66522-66545) becomes the
        row-block calls the Llama builder makes for the same tensor names
        (25252-25272): `up_proj` at neuron base E x 2I, `gate_proj` at E x
        2I + I, `down_proj` at E x H with `Scale = RoutedScalingFactor`.
        State in the builder's declaration comment (7921-7928) that the net
        is inference-only (decided 2026-11-30 by delegation from the owner: the Llama
        builder is inference-only for the same reason, and no caller
        trains a net from this builder). Tests: `TestDeepSeekV2LogitParity` and
        `TestDeepSeekV2YarnMScaleLogitParity` pass at 1e-4 with their
        structure assertions adapted and one added (exactly one bank pair,
        `TopK = 2`); `TestInt8QuantizedDeepSeekV2LogitDrift` passes with
        `MinQuantLayers` recounted and its comment corrected; new
        `TestDeepSeekV2StreamedDecodeMatchesFullForward`: a width-1 build
        driven by `TNNetStreamingDecoder` (the pattern at
        TestNeuralPretrained.pas:11234) gives, token by token, the rows of
        the full-width forward within 1e-4 on the fixture sequences.
        Depends on: nothing.
  - [ ] DV4. Low-rank query path, and "group_limited_greedy" for
        "deepseek_v2". Fixture: `tools/deepseek_v2_tiny_fixture.py` writes a
        second set `tiny_deepseek_v2_full.*` from the same code (its
        constants become arguments of `main`): `q_lora_rank` 6,
        `n_routed_experts` 8, `n_group` 4, `topk_group` 2,
        `num_experts_per_tok` 3, `topk_method` "group_limited_greedy". The
        tool asserts a gap > 1e-3 between the last kept and the first
        dropped group score and between the last selected and the first
        unselected expert, and at least 4 tokens whose expert set differs
        from plain top-k. Reader: `q_lora_rank` non-null sets
        `Config.QLoraRank` (65997-66002); `topk_method`
        "group_limited_greedy" sets `NGroup`, `TopKGroup` and one score
        summed per group (66013-66017). Builder: with `QLoraRank > 0` add
        `TNNetPointwiseConvLinear(QLoraRank)` after `NormedSource`, then
        `TNNetTokenRMSNorm(1e-6)` (the norm takes the class default eps,
        v2:330), and create `QContent` and `QRope` (66239-66244) after that
        norm; load `q_a_proj.weight` with `LoadLlamaLinearWeights`,
        `q_a_layernorm.weight` with `LoadLlamaRMSNormWeights`, and split
        `q_b_proj.weight` with the existing `LoadRows` calls (66443-66449)
        at input width `QLoraRank`; the DV1 scale applies to these rows.
        The routing gate gets the group arguments of DV2. The KV cache is
        not affected: the three new layers act per token on the query side,
        and the attention layers cache K and V only. Tests:
        `TestDeepSeekV2FullVariantLogitParity` (< 1e-4; one width-6
        `TNNetTokenRMSNorm` per block; the routing gate reports 4 groups;
        for at least 4 fixture tokens the non-zero outputs of the routing
        gate differ from the plain top-3 of its input, computed in the
        test); the DV3 streamed-decode body run on this fixture. Depends on
        DV2, DV3 (and DV1 when it changed code).
  - [ ] DV5. Version-neutral names, the "deepseek_v3" config reader, and
        the pico fixture. Rename as decided above (callers:
        TestNeuralPretrained.pas:6808, 6811, 18773, 18932,
        neuralpretrained.pas:119025, README.md:1477). New
        `tools/deepseek_v3_tiny_fixture.py` on the pattern of the V2 tool
        (it imports `hub_state_dict` from it): a random
        `DeepseekV3ForCausalLM` in float64 with eager attention and eager
        experts, 2 layers, `first_k_dense_replace` 1, `q_lora_rank` 6,
        `kv_lora_rank` 5, dn 6, dr 4, dv 6, 8 routed experts in 4 groups,
        `topk_group` 2, top 3, 2 shared experts, `norm_topk_prob` true,
        `routed_scaling_factor` 2.5, `e_score_correction_bias` set to
        seeded values of size about 0.3, `rope_scaling` null, config written
        by hand with the hub keys (`scoring_func`, `topk_method`
        "noaux_tc", `rope_theta`). The tool asserts: the hub-layout file
        loads back into the reference with equal logits (as the V2 tool
        does); the two gaps of DV4 on the biased scores; at least 4 tokens
        whose expert set differs from plain top-k of the biased scores; and
        that the logits move by more than 1e-3 when, one at a time, the bias
        is zeroed, `n_group` is set to 1, and `norm_topk_prob` is set to
        false. Reader: model_type "deepseek_v3" selects sigmoid scoring and
        two scores summed per group, with the defaults of v3cfg:90-102
        (`n_group` 8, `topk_group` 4, `norm_topk_prob` true,
        `routed_scaling_factor` 2.5, `first_k_dense_replace` 3,
        `n_shared_experts` 1); `scoring_func` and `topk_method`, when
        present, must be "sigmoid" and "noaux_tc" (RECALLED hub values;
        DV8 step 2 checks them); an absent `q_lora_rank` key is resolved by
        the builder from the presence of `q_a_proj.weight`. One routine
        `CheckMoEGroupConfig(NumExperts, TopK, NGroup, TopKGroup,
        ScoresPerGroup, ErrPrefix)` raises on the four conditions DV2
        lists. The reader raises for `rope_interleave = false`,
        `num_key_value_heads <> num_attention_heads`, and "deepseek_v2"
        with `norm_topk_prob = true`. Until DV6 the builder raises for
        `SigmoidScoring`. Tests: `TestDeepSeekV3ConfigFromJSONFile` (every
        field of the fixture config; the defaults from a config holding the
        required keys only; one assertion per refusal, on the message);
        all DeepSeek-V2 tests pass under the new names. Depends on DV4.
  - [ ] DV6. Build "deepseek_v3" and dispatch it. Builder: with
        `SigmoidScoring`, `TNNetSigmoid` replaces `TNNetPointwiseSoftMax`
        (66345); the routing gate is `TNNetBiasBalancedTopKGate.Create(
        NumExpertsPerTok, 0, NGroup, TopKGroup, 2)` when `NormTopKProb`,
        else the raw `TNNetTopKGate` with the same group arguments. Move
        the Nemotron-H block that loads `gate.e_score_correction_bias`
        (63242-63272: size check, copy into neuron 0, refusal of a non-zero
        bias on a raw routing gate) into `LoadMoESelectionBias(Reader,
        GateLayer, TensorName, NumExperts, ErrPrefix)`; the Nemotron-H
        importer and the DeepSeek builder both call it. An absent bias
        tensor leaves the zero bias. `BuildFromPretrained`: branch
        'deepseek_v3' beside 119016, the supported-types text
        (119164-119168), the declaration comment (18470-18475). Rewrite the
        interface header (7821-7873) and the comment at 119017-119024 to
        what the code then does (the second still calls YaRN with mscale
        unsupported). Lists: README.md:1477,
        examples/ChatTerminal/README.md:37, ChatTerminal.lpr:6. Tests:
        `TestDeepSeekV3LogitParity` (< 1e-4 against
        `tiny_deepseek_v3_logits.json`; one `TNNetBiasBalancedTopKGate`
        reporting 4 groups, a non-zero bias in neuron 0, one width-6 norm
        per block; for at least 4 fixture tokens the non-zero outputs of
        the routing gate differ from the plain top-3 of input + bias,
        computed in the test; the `BuildFromPretrained` route gives
        bit-equal logits); `TestInt8QuantizedDeepSeekV3LogitDrift`
        (`AssertInt8DriftPair`, 5e-2); the streamed-decode body on this
        fixture; `TestNemotronHMoELogitParity` and
        `TestNemotronHMoEPerBlockRoutingBias` unchanged. Depends on DV5.
  - [ ] DV7. Nemotron-H accepts `n_group > 1`. Same router code in the
        reference (models/nemotron_h/modeling_nemotron_h.py:723-747;
        defaults 1 / 1, configuration_nemotron_h.py:130-131). The reader
        replaces the refusal (62769-62771) by `n_group`, `topk_group` and
        `CheckMoEGroupConfig`; the builder passes them, with two scores per
        group, to both routing-gate constructors (63119-63124).
        `moe_latent_size` keeps raising. This `n_group` is the MoE key, not
        the Mamba `n_groups` of the open item under "OpenCL forward
        coverage". Fixture: `tools/make_pico_nemotronh_moe_fixture.py`
        writes a third set `tiny_nemotronh_moe_group.*` (8 routed experts,
        `n_group` 4, `topk_group` 2, top 3, non-zero bias) with the DV5
        assertions on gaps and differing expert sets. Test
        `TestNemotronHMoEGroupedRoutingLogitParity` (< 1e-4, and the
        differing-set assertion of DV6). Update the header comment
        (7215-7225). Depends on DV2, DV6.
  - [ ] DV8. Real checkpoint (Colab). Differences from the "Colab
        procedure": two machines, `schu-colab new NAME --gpu CPU
        --high-mem` for steps 1-3 and 5, `--gpu A100 --high-mem` for step 4
        (the GPU is not used; the class is chosen for its RAM); `pip:
        [torch, transformers, safetensors, tiktoken]`; build tests/RunTests
        only. Step 1: `free -g; nproc; lscpu; df -h /content` on both
        machines, numbers written here. Rehearsal on
        `bzantium/tiny-deepseek-v3` (named at v3cfg:25; size and tensor
        layout unverified): `BuildFromPretrained` loads it and its logits
        match the reference within 1e-4 on one sequence; if its file holds
        stacked expert tensors, record that and skip the rehearsal. Step 2:
        list the files of moonshotai/Moonlight-16B-A3B-Instruct and read
        `config.json` and `tokenizer_config.json` before the weights; write
        here model_type, `n_group`, `topk_group`, `rope_scaling`,
        `scoring_func`, `topk_method`, any key the reader does not know,
        the tokenizer files and the chat template. A value the reader
        refuses ends DV8 at this step with the value recorded, unless it
        is one of the keys DV5 reads. Step 3: new
        `tools/deepseek_v3_reference.py` loads the checkpoint with
        `DeepseekV3ForCausalLM` (if the class rejects the config, with the
        repository's own code and `trust_remote_code`, and records which),
        renders the user message "What is the capital of France?" with the
        checkpoint's chat template, and writes `reference.json`: prompt
        ids, 16 greedy ids (`do_sample=False`, `max_new_tokens=16`), the 5
        largest logits of the first generated position, dtype. On CPU
        High-RAM it runs in bfloat16. Step 4, the measurement that ends the
        subtask: on the A100 High-RAM machine the tool runs in float32, and
        the new opt-in test `TestDeepSeekV3RealCheckpointAgainstReference`
        (skipped unless `NEURAL_DEEPSEEKV3_DIR` is set, the
        `NEURAL_KOKORO82M_DIR` pattern; mode from
        `NEURAL_DEEPSEEKV3_MODE` = fp32 | int8 | int4, int4 set up as
        neuralchatengine.pas:2341-2342 and 2408 do) builds at width 1,
        feeds the prompt ids through `TNNetStreamingDecoder` with a cache
        of 2048 tokens and decodes 16 tokens by argmax. Acceptance: in fp32
        the 16 ids equal the float32 reference ids. The test prints load
        seconds, prefill and decode tokens/s, peak RSS (`ProcessStatusKB`,
        TestNeuralPretrained.pas:27096) and the KV-cache bytes. If `free
        -g` shows less than 75 GB on that machine, write the number here:
        the fp32 comparison is then not done and the entry states that
        parity on a real checkpoint is unproven. Step 5, recorded without
        an acceptance number: on CPU High-RAM the same test in int8 and in
        int4 against the bfloat16 reference - how many of the 16 ids are
        equal, tokens/s, peak RSS (expected from the arithmetic above:
        about 17 GB and 9 GB plus the cache). If step 2 found a
        `tokenizer.json`, also run `ChatTerminal DIR --greedy
        --max-new-tokens 16 --stats` in int8 and record the detected chat
        format and the reply; if not, record that `TChatEngine` cannot load
        this checkpoint. Write all numbers and `schu-colab cost` into this
        entry and the README row. Depends on DV6.

- [x] qwen3_5 checkpoints under `--int4 --gpu`: faster decode and prefill
      inside the OpenCL backend (plan written 2026-11-30; inference only,
      ChatTerminal / ChatServer through `TChatEngine`). Scope:
      `neural/neuralopencl.pas`, `neural/neural.cl` and the OpenCL paths of
      the layers; no CUDA, Vulkan, Metal or vendor library. No subtask
      changes or removes a CPU path.
      Terms of this entry. "kernel" = an OpenCL kernel of neural.cl (never a
      convolution kernel or a SIMD path). "launch" = one
      `clEnqueueNDRangeKernel`. "device" = a `cl_device_id`; data is "in
      OpenCL memory" or "in RAM". "checkpoint" = the files on disk, "net" =
      the loaded `TNNet`. "layer" = one `TNNetLayer`; "block" = one decoder
      layer of the checkpoint (14 to 22 layers). "LM head" = the last
      linear; "value head" = a head of `TNNetGatedDeltaNet`. "linear" = a
      `TNNetPointwiseConvLinear`. "codes" = the packed int4 weights in
      OpenCL memory; "block scale" = the FP32 scale of 32 codes (a Q4_0
      block, not a decoder block). "GEMV" = a linear at one token (`FNumBs`
      = 1), "GEMM" = a linear at a prefill window. "GDN" =
      `TNNetGatedDeltaNet`. "4B" = `Qwen/Qwen3.5-4B`, "0.8B" =
      `Qwen/Qwen3.5-0.8B`. "step" = one decoded token.
      State of the code, read on branch a20. This plan ran no program; every
      number below is either recorded in the repository (source given) or
      arithmetic from shapes (marked "derived").
      What the builder builds. `BuildLlamaFromTensorReaderWithConfig`
      (neuralpretrained.pas:24006) picks the token mixer per block with
      `LlamaLayerIsLinearAttn` (23746) from the config `layer_types`; the
      pattern is three "linear_attention" blocks, then one "full_attention"
      block. A linear-attention block is `BuildQwen35DeltaNetBranch` (23771):
      RMSNorm -> linear in_proj_qkv -> `TNNetDepthwiseConv1D` (causal, 4
      taps) -> `TNNetSiLU`; linear in_proj_zba from the same RMSNorm;
      `TNNetDeepConcat` -> `TNNetGatedDeltaNet` -> linear out_proj ->
      `TNNetSum`. A full-attention block (24352-24662) is RMSNorm -> linears
      q (double width, [query|gate]), k, v -> `TNNetSplitChannels` (query
      half) -> `TNNetHeadRMSNorm` on q and k -> `TNNetRotaryEmbedding` on q
      and k (partial rotary) -> `TNNetDeepConcat` + `TNNetFusedSDPA`
      (`AddGQAAttentionFromSources`) -> `TNNetSplitChannels` (gate half) ->
      `TNNetSigmoid` -> `TNNetCellMulByCell` -> linear o -> `TNNetSum`. Both
      block types end with RMSNorm -> linear gate|up -> `TNNetSwiGLU` ->
      linear down -> `TNNetSum` (24686-24726). The net ends with RMSNorm and
      the LM head (24743-24749). Config defaults for the GDN: 16 key heads,
      32 value heads, head dimensions 128 x 128, conv kernel 4
      (20632-20636).
      The 4B has 169 linears (commit 371ac134), which is 24 GDN blocks x 5 +
      8 attention blocks x 6 + the LM head, so 32 blocks. Derived from the
      recorded 4.84B parameters (commit 303403ba) and the shapes of commit
      39e37080: hidden size 2560, FFN width 9728, vocabulary 248320. QG3
      reads the real `config.json` of both checkpoints and corrects this.
      Corrected by QG3 (P6, read from both `config.json` on 2026-12-03):
      4B hidden size 2560, FFN width 9216 (not 9728), 32 blocks (24
      linear-attention + 8 full-attention), 169 linears, 508 layers; 0.8B
      hidden size 1024, FFN width 3584, 24 blocks (18 + 6), 127 linears,
      382 layers. Vocabulary 248320 and tied embeddings on both.
      Weight modes under `--int4`: `TNNet.QuantizeWeightsInt4`
      (neuralnetwork.pas:151991) converts every linear, LM head included
      (the tied-head route of `LoadEmbeddingAndLMHead`,
      neuralpretrained.pas:23372, writes Q4_0 rows too); `TNNetEmbedding`
      keeps its int8 table (152003).
      Decode path of one step, by reading. Every layer class of the path has
      an OpenCL forward and binds its source in OpenCL memory; the classes
      whose `FShouldOpenCL` is pinned false (RMSNorm, embedding, GLU,
      activation) take it because their source is already there
      (`PrevOutputOnOpenCL`). By reading, no layer of the path runs on the
      host; QG3 confirms it or lists the exceptions. Launch counts are for
      the 4B (derived):

      | Layer class (instances) | In OpenCL? | Kernel (neural.cl line) | Launches per step | Host<->OpenCL transfers per step | Where |
      | --- | --- | --- | --- | --- | --- |
      | `TNNetInput` (1) | no kernel | - | 0 | 1 upload, 4 bytes, non-blocking | neuralnetwork.pas:127126 |
      | `TNNetEmbedding` (1, int8 table) | yes | `cai_embedding_gather_int8` (3919) | 1 | 1 upload of the token rows, 4 bytes, blocking | 127353, 47210 |
      | `TNNetTokenRMSNorm` (65) and `TNNetHeadRMSNorm` (16) | yes | `cai_volume_norm` (2994) | 81 | none (gain uploaded when changed) | 91061, 43584 |
      | linear, int4 (169) | yes | `cai_dot_product_int4_splitk` (654) + `cai_dot_product_int8_splitk_reduce` (719) | 338 | none (B bound, codes resident) | 123656; neuralopencl.pas:3214-3251 |
      | `TNNetDepthwiseConv1D` (24) | yes | `cai_depthwise_conv1d_decode` (5337) | 24 | none (history resident, two buffers swapped) | 74939, 44562 |
      | `TNNetSiLU` (24), `TNNetSigmoid` (8) | yes | `cai_activation` (4253) | 32 | none | 119700 |
      | `TNNetDeepConcat` (32) | yes | `cai_deep_concat2` / `3` (5139, 5160) | 32 | none | 115092 |
      | `TNNetGatedDeltaNet` (24) | yes | `cai_gated_delta_net` (5406) | 24 | none (state resident) | 84207, 44903 |
      | `TNNetSum` (64) | yes | `cai_volume_sum` (4648) | 64 | none | 93964 |
      | `TNNetSwiGLU` (32) | yes | `cai_glu_gate` (3113) | 32 | none | 30444, 47291 |
      | `TNNetSplitChannels` (16) | yes | `cai_split_channels` (5079) | 16 | none | 115525 |
      | `TNNetRotaryEmbedding` (16) | yes | `cai_rope` (4102) | 16 | 16 uploads of the theta table (half the head width in floats each), every call | 57970, 47058-47065 |
      | `TNNetFusedSDPA` (8) | yes | `cai_sdpa_append_kv[_int8]` (5958, 7103), `cai_sdpa_decode_split[_int8]` (6133, 7181), `cai_sdpa_decode_merge` (6314) | 24 | none (KV cache resident) | 39816, 45497 |
      | `TNNetCellMulByCell` (8) | yes | `cai_cell_mul` (4679) | 8 | none | 65403 |
      | end of `TNNet.Compute` | - | - | 0 | 1 blocking download of the logits, vocabulary x 4 bytes (0.99 MB derived); the only queue drain of the step | 149068-149071 |

      About 690 launches, 18 small uploads and one download per step
      (measured by QG3: 692 launches on the 4B, 520 on the 0.8B; 18 uploads
      on the 4B, 14 on the 0.8B: RoPE theta x 16 / 12, input, embedding
      rows; one 0.95 MB logits download; every decode forward of every
      layer on OpenCL, none pulled, uploaded or stale?). After
      the forward the host runs `ArgMaxRow` over the logits (`--greedy`) or
      a copy, `RowSoftMax`, the processors and the sampler over the whole
      vocabulary (neuralchatengine.pas:3549-3563). The layer loop is the
      parallel scheduler unless `--serial` is given (2594), although every
      OpenCL layer of a shared queue runs on worker 0. Every helper kernel
      handle comes from `TNNet.GetKernel` (42636, 150930) and is shared by
      all layers of the class, so every launch sets all its arguments (8 for
      a norm, 22 for the GDN); only `TDotProductSharedKernel` keeps private
      handles with cached arguments (`BindSplitKInvariantArgs`,
      neuralopencl.pas:2957). The queue is created without
      `CL_QUEUE_PROFILING_ENABLE` (4251) and no code calls `clFlush`.
      The int4 path in OpenCL memory. `PrepareInt4DotCL`
      (neuralnetwork.pas:93610) uploads once: codes column-major,
      `packed[a + p*FNumAs]` (two codes per byte, low nibble first, biased by
      8), and one FP32 block scale per (row, 32 codes),
      `scales[a + blk*FNumAs]`; the block scales are 20% of the bytes a
      kernel reads. `ComputeResidentCodes` (neuralopencl.pas:3127) picks: a
      tiled GEMM from 16 columns on (`cai_dot_product_int4_tiled`, its
      `_splitk` twin, or `_tiled_block`: neural.cl:1740, 1764, 2105);
      otherwise the pair `cai_dot_product_int4_splitk` +
      `cai_dot_product_int8_splitk_reduce`. Pass 1 is one work-item per
      (row, slab): per 8 codes it issues 4 one-byte loads `FNumAs` apart and
      one `vload8` of B from global memory, accumulates in `float`,
      multiplies each block sum by its block scale; pass 2 sums the slabs
      and applies bias and `cai_fused_act`. `Int8SplitCount` (2799) sizes
      the slabs from `csInt4SplitK*` (1881-1883: 1024 threads per compute
      unit, slab >= 128 codes, <= 64 splits); the values are the int8 ones
      and no sweep of `NEURAL_INT4_SPLITK_*` (1928) is recorded.
      What the int8 path has and the int4 path lacks: (1) half B operands:
      subtasks FH4 and FH5 of the entry "`--experimental-fp16` finished"
      above, not planned again here; (2) a single-pass kernel
      (`cai_dot_product_int8`): int4 always launches two kernels, also at
      one slab (the LM head). Split-K, the tiled grids, fused bias and
      activation, resident codes and borrowed codes exist for both.
      Prefill. The default is `--prefill-window 0` (neuralchatengine.pas:
      822): one width-1 forward per prompt token, i.e. a step without the
      LM head. With `--prefill-window N` the width-N twin runs the tiled
      GEMMs, but `cai_gated_delta_net` runs its token loop inside one
      work-group per value head, so the GDN cost per token is the same at
      every window width.
      Recorded numbers (nothing else for this configuration was found in
      `docs/`, this file or `git log`):
      - L4, `--int4`, qwen3_5 (checkpoint not named; the L4 runs of that
        week used the 4.84B one): 21.2 ms per step, of which about 14.5 ms
        net forward (commit b25aa846); `TNNetSamplerTopP.GetToken` was
        3.8-4.2 ms of it, since rewritten, 13.6-15.4 -> 0.6-0.8 ms on the
        dev box (7dc7b1fe); no L4 number after the rewrite.
      - L4, 4.84B, int8, before split-K: about 84% of the forward GPU time
        in the linears (303403ba). The split-K commits (303403ba, 0142cfed)
        carry no speed number.
      - L4, 58 compute units, one tiled GEMM, int8 / int4 ms: 1024 x 2560 x
        16 columns 0.204 / 0.252; 1024 x 2560 x 64 0.204 / 0.252; 2560 x
        2560 x 64 0.201 / 0.248, "flat ~0.2 ms against a ~10 us weight-read
        floor" (076c1d0a, 39e37080). The tiled split-K and the block grid:
        "Not timed on a GPU yet" (39e37080, 451a6b5f).
      - Qwen3.8-27B, `--int4 --gpu`, RTX PRO 6000: decode 32.7 tok/s at a
        54-token context, 13.8 tok/s at 7880; prefill 46 ms per token
        without a window (docs/BATCHED-PREFILL-DESIGN.md section 1);
        prefill 23.1 tok/s at window 0, 79.5 at 64, 89.3 at 256, before
        the tiled GEMM (5957427b); decode forward 26.8 ms at 24 tokens of
        context and 65 ms at 7.9k before the split-row attention kernels,
        nothing after (docs/SDPA-DECODE-SPLIT-DESIGN.md section 1, which
        also gives "about 300 ns" per dependent loop iteration with a
        global load).
      - `--experimental-fp16`, int8 weights, a 27B checkpoint: +10.2%
        decode (owner's measurement, entry "`--experimental-fp16`
        finished").
      Tried and rejected here, not to be repeated: the 32-lane grid of the
      tiled GEMM (lost at every shape, 076c1d0a); a host-source OpenCL
      forward for RMSNorm, embedding, GLU and softmax (0.22x-0.77x of the
      CPU, the `FShouldOpenCL := false` comments, e.g. neuralnetwork.pas:
      90945); splitting the reduction of the column-major codes across the
      lanes of one row (each lane would stride `FNumAs` bytes: 303403ba);
      half arithmetic through `cl_khr_fp16` (the `--experimental-fp16`
      entry). PoCL miscompiles
      an integer division of the local id by a run-time value (48bf2f53):
      new kernels use shifts, masks or a second local dimension.
      Arithmetic that orders the candidates (derived, unverified). (1)
      Weight bytes per step on the 4B: about 3.6e9 codes in the blocks and
      0.64e9 in the LM head, at 0.5 byte plus 0.125 byte of block scale
      each: 2.6 GB, of which the LM head 0.4 GB. 2.6 GB in 14.5 ms is 180
      GB/s. The memory bandwidth of the L4 is not recorded here; if it is
      near its data-sheet figure (general GPU knowledge), the step on the
      4B is within a factor of two of the bandwidth floor and launch
      overhead is the smaller part. (2) On the 0.8B the weight bytes are
      about six times smaller and the launch count per block is the same,
      so launches and kernel latency are the larger part there. (3) The
      GDN kernel: with the default dimensions one lane walks 128 state
      rows twice per token, a dependent chain of 256 loads; at the 300 ns
      recorded for another kernel that is about 77 us per GDN layer per
      token, 1.8 ms per step over 24 layers, and the same per prefill
      token. Against the recorded 0.25 ms per tiled int4 GEMM, a 64-token
      window on the 4B spends about 42 ms in 168 GEMMs and about 118 ms in
      24 GDN scans. So for prefill the GDN is the first candidate, for
      decode on the 4B the bytes and the launches, on the 0.8B the
      launches.
      Rules for every subtask from QG4 on.
      Results: a subtask that only reorders a sum keeps each changed
      kernel within 1e-5 x max|reference| of the path it replaces, tested
      on PoCL with the new path switched off as the reference, and keeps
      the existing CPU-reference tests at their present tolerances
      (`TestInt4OpenCLParity`, `TestTiledGemmInt4OpenCLParity`,
      `TestInt8SplitKOpenCLParity`, `TestDepthwiseConv1DOpenCLParity`,
      `TestGatedDeltaNetOpenCLExtremeGates` in tests/TestNeuralNumerical.pas;
      `TestQwen35StreamedDecodeOpenCLParity`,
      `TestQwen35WindowedPrefillOpenCLParity`,
      `TestLlamaBorrowedTwinInt4OpenCLParity` in
      tests/TestNeuralPretrained.pas). At chat level the QG2 test, with the
      subtask's switch on against off, gives full argmax agreement,
      `MaxRelDrift` <= 1e-4 and an unchanged greedy reply. QG13 states its
      own tolerance. The OpenCL tests run on the PoCL device of the local
      box through `tests/run_suite_capped.sh opencl`; PoCL proves results,
      never speed. Each coding subtask ends with lazbuild -B and the cpu,
      avx2 and opencl suites passing.
      Switch: every new path has an environment override read once and an
      in-process setter (the pattern of `NEURAL_TILED_GEMM_MINCOLS` /
      `SetTiledGemmMinColumns`, neuralopencl.pas:895), so one binary runs
      both sides of an A/B.
      Speed: `tools/chat_ab_speed.py` (subtask RP1), median of three runs,
      on the 0.8B and the 4B, against the QG3 baseline and against the
      switch off. Metric: decode tok/s (`--greedy`) for decode subtasks,
      prefill tok/s for prefill subtasks.
      Skip rule: a subtask names the lines of the QG3 tables that justify
      it; when those lines are under 3% of the step (or of the prefill
      time) on both checkpoints, the subtask is not built and the entry
      records the share.
      Keep rule: the change stays when it measures >= 1.03 x on one
      checkpoint and >= 0.99 x on the other; otherwise the agent reverts it
      and records both numbers here.
      Colab: the "Colab procedure" paragraph of "GGUF Feature A" applies
      with these differences: machine `schu-colab new NAME --gpu L4` for
      every measurement of this entry (the GPU class of the recorded
      numbers above and of FH8); the recipe fetches the safetensors model
      folders `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-4B`; the builds are
      `lazbuild -B examples/ChatTerminal/ChatTerminal.lpi` and
      `examples/GemmBench`.
      Order with the entry "`--experimental-fp16` finished": QG7, QG8, QG9
      and QG13 edit the int4 kernels, `PrepareForComputeInt4` and
      `ComputeResidentCodes`, which FH3 and FH4 edit too (FH3 renames
      `PrepareInt8BOperand`); the other subtasks touch no code of FH1-FH9.
      Whichever of QG7 and FH4 lands second adds the half-B variant of the
      other's kernel, and FH8 measures `--int4` on the kernel that is the
      default then.
  - [x] QG1. The profile instruments reach the chat engine. (a) New flag
        `--profile-sync` (`TChatOptions`, `ParseArgs`
        neuralchatengine.pas:907, help text 686): `LoadModel` sets
        `TNNet.LayerProfiling` (neuralnetwork.pas:25775) on `NN`,
        `WindowNN` and `TailNN` after `EnableOpenCL` (2498-2515), and
        `GenerateFromIds` prints `TNNet.LayerGroupTimingReport`
        (129898) where it prints `LayerClassTimingReport` today (prefill
        3483-3525, decode 3778-3781). The group names come from a new
        routine built once per net, the pattern of
        examples/StyleGAN2Generate/StyleGAN2Generate.lpr:170-187: a linear
        is named `linear <neurons>x<input depth>` (the shapes separate
        in_proj_qkv, in_proj_zba, out_proj, gate|up, down, q, k, v, o and
        the LM head), every other layer keeps its class name. That report
        already drains the queue after each layer and prints time,
        uploads, downloads and the residency columns bound / pulled /
        uploaded / stale? / kept (`TNNetLayer.RunProfiled`, 155642). (b)
        Per-kernel event timing in neuralopencl.pas, off by default:
        `NEURAL_OPENCL_EVENT_PROFILE=1` / `SetOpenCLEventProfiling`.
        `TEasyOpenCL.CreateCommandQueue` (4242) then passes
        `CL_QUEUE_PROFILING_ENABLE`; the six `RunKernel*` routines
        (4677-4809) ask for the event and store it with its `cl_kernel` in
        a ring of the queue owner, allocated once with the queue (a full
        ring forces a `Finish`); `TEasyOpenCL.Finish` (4870) reads
        `clGetEventProfilingInfo` (QUEUED, START, END) of each stored
        event, adds them to a fixed per-kernel-name table
        (`clGetKernelInfo`, `CL_KERNEL_FUNCTION_NAME`) and releases the
        event. `OpenCLKernelProfileReport()` returns the table: kernel,
        launches, execution time (END - START), wait (START - QUEUED);
        `ClearOpenCLKernelProfile()` zeroes it. `--profile` prints it
        under the decode and the prefill report when it is not empty. (c)
        `TChatEngine.LastProfileReport` holds the printed text, so a test
        can read it. (d) `tools/chat_ab_speed.py` takes environment
        variables per flag set and also reports the prefill tok/s of the
        `[stats] input:` line. Tests: `TestOpenCLEventProfileCounts` in
        TestNeuralNumerical.pas beside `TestLayerProfilingOpenCLCounts`
        (77293): N forwards of a two-linear net give N launches per
        kernel name and a positive execution time; with the switch off
        the report is empty and the queue has no profiling flag.
        `TestQwen35ChatProfileSyncReport` in TestNeuralPretrained.pas
        (`MakeQwen35ChatModelDir`, 13444; `--gpu --profile-sync
        --greedy`): `LastProfileReport` has one `linear` group per shape,
        the residency table, and `cai_gated_delta_net` with 6 x steps
        launches. Depends on RP1.
        Done 2026-12-03: (a) `--profile-sync`, `LinearShapeGroupNames`
        (neuralchatengine.pas), `NNGroupNames` / `WindowGroupNames` /
        `TailGroupNames`; (b) `OpenCLEventProfiling`,
        `SetOpenCLEventProfiling`, `OpenCLKernelProfileTable`,
        `OpenCLKernelProfileReport(PassCount)`, `ClearOpenCLKernelProfile`
        and `TEasyOpenCL.EnqueueKernel` (neuralopencl.pas); (c)
        `LastProfileReport`; (d) `chat_ab_speed.py --env` (n-th --env goes
        with the n-th --flags) and the prefill tok/s. Differences from the
        plan: (1) `--profile-sync` implies `--profile`; under it the group
        report replaces the class report (prefill and decode). (2) The six
        `RunKernel*` call one `EnqueueKernel`; with event timing off it is
        the old call plus one `Length` test. (3) A full ring (4096 events
        per queue owner) waits for its events (`clWaitForEvents`) instead of
        a `Finish`; `Finish` reads the ring as planned. (4) The table and
        `ClearOpenCLKernelProfile` read the events still waiting in every
        ring (a list of profiled queue owners), so a report misses no
        launch; each stored event retains its `cl_kernel`. (5) The kernel
        table is process-wide: the prefill prints one table for all its nets
        ("per pass" = per prompt token). (6) The unit test compares N
        forwards against N x the launches of one forward (two linears can
        share a kernel name). Tests on Colab L4 (session qg-l4b):
        `TestOpenCLEventProfileCounts` and `TestQwen35ChatProfileSyncReport`
        pass; cpu 4101 tests, 0 failures, 143 s; avx2 4101, 1 failure,
        135 s; opencl 4101, 6 failures, 170 s; the same 7 tests as before
        QG1. Real check, 0.8B, `--int4 --gpu --greedy --stats`, default
        prompt of chat_ab_speed.py (18 tokens), 256 tokens: with `--profile`
        and `NEURAL_OPENCL_EVENT_PROFILE=1` the per-kernel table prints:
        520 launches per decode step (518 per prefill token), kernel
        execution 5.56 ms per step; `cai_dot_product_int4_splitk` 127.0
        launches per step, 56.8% of execution, 24.9 us per launch;
        `cai_dot_product_int8_splitk_reduce` 127.0, 11.0%;
        `cai_volume_norm` 61.0, 7.0%; `cai_gated_delta_net` 18.0, 6.0%,
        18.6 us per launch. Decode under event timing 82.6 tok/s (events
        serialize the queue). With `--profile-sync` the group table and
        the residency table print: 382 layers, 97792 decode forwards all on
        OpenCL, 9.53 ms per step (102.1 tok/s), 256 downloads 242.5 MB
        outside the layer rows (the logits); the prefill uploaded 553 / 267.1
        MB inside the layer rows (not looked into; QG3). Event timing off:
        `chat_ab_speed.py` 5 runs 167.4 / 175.0 / 182.9 / 180.0 / 185.3,
        median 180.0 tok/s, under the 187.2 of RP1; the binary built from
        the HEAD sources, interleaved on the same session (3 x 2 runs per
        side): HEAD 175.9 / 173.6 / 180.5, QG1 178.2 / 178.1 / 178.8, so
        the instruments cost nothing when off and the session ran about 4%
        slower than at RP1. Observed, not looked into: most group totals
        print as whole milliseconds (19.00, 214.00, 38.99 ms), so the layer
        timer seems millisecond-grained and the ms per pass of a small group
        is coarse.
  - [x] QG2. A qwen3_5 fixture that int4 accepts, and the chat-level
        test every later subtask extends. The rows of `tiny_qwen3_5` are 8
        wide and `QuantizeWeightsInt4` refuses a row that is not a
        multiple of 32 (neuralnetwork.pas:92686), so no test runs a
        qwen3_5 net with int4 linears today. Extend
        `tools/qwen3_5_tiny_fixture.py` with a second output
        `tiny_qwen3_5_w32.*`: hidden 32, FFN 64, 2 heads of 16 (1 KV
        head), 2 key heads and 4 value heads of 8 x 8, 4 blocks
        (L L L F), a vocabulary that covers every id of
        `tiny_bpe_split_qwen35_tokenizer.json`; every linear input is then
        a multiple of 32. Test `TestQwen35ChatInt4OpenCLAgreement` in
        TestNeuralPretrained.pas (`MakeChatModelDir('qwen3_5_w32')`,
        `RunChatLogitAgreement` of RP1): `--int4 --gpu` against itself
        (drift 0); `--int4 --gpu --prefill-window 4` against `--int4
        --gpu` (`MaxRelDrift` < 1e-4, full argmax agreement); the int4
        layer count equals the number of linears and every linear reports
        `ForwardGPUCnt` > 0; `--int4 --gpu` against `--int4 --cpu` prints
        its drift without a limit (the CPU int4 forward multiplies int8
        input codes, the OpenCL one FP32 inputs: entry
        "`--experimental-int8-input` finished"). Depends on RP1.
        Done 2026-12-03: `tools/qwen3_5_tiny_fixture.py` is now one routine
        `write_fixture` called twice; the session (transformers 5.24.0,
        torch 2.14.1) wrote `tiny_qwen3_5.safetensors` and its config byte
        for byte as committed. Its logits json differed by md5, so the
        committed copy stays. New `tests/fixtures/tiny_qwen3_5_w32.safetensors`
        (280648 bytes, 58 tensors) and `_config.json` (905 bytes): 4 blocks
        (L L L F), hidden 32, FFN 64, 2 heads of 16 (1 KV head), GDN 2 key
        heads and 4 value heads of 8 x 8, vocabulary 400, max positions 64.
        Projections have std 0.1, so each linear has the same gain as the
        8-wide fixture at 0.2. HF float32 against the float64 oracle: drift
        7.5e-6. No logits json is written (no test reads one).
        `TestQwen35ChatInt4OpenCLAgreement` (TestNeuralPretrained.pas): an
        `--int4 --gpu --prefill-window 4` engine fed 1 window. The net has
        22 linears and the window twin 22; every linear is int4 and has
        `ForwardGPUCnt` > 0 (the twin's LM head excepted:
        `StepForwardToHidden` stops before it). Results over 7 prompt ids,
        16 tokens, 4 positions, `--ctx 32`: `--int4 --gpu` against itself
        MaxRelDrift 0, 4/4, FirstFreeRunDiff 16/16; `--prefill-window 4`
        against no window MaxRelDrift 0, 4/4, 16/16; `--int4 --gpu` against
        `--int4 --cpu` MaxRelDrift 1.37e-1, 4/4, 12/16 (printed, not
        limited). A later subtask adds its switch as one line in the
        test, `AssertAgreement('QGn name', [], [], @Getter, @Setter)`. The
        nested `AssertAgreement` asserts MaxRelDrift <= 1e-4, full argmax
        agreement and the unchanged greedy reply. Differences from the plan:
        `RunChatLogitAgreement` has two optional parameters,
        `SwitchGetter: TChatSwitchGetter` and `SwitchSetter:
        TChatSwitchSetter` (procedure types `function(): boolean` and
        `procedure(pValue: boolean)`). It loads the reference with the
        switch off and the candidate with it on, then restores the switch.
        The window case also asserts the unchanged greedy reply. Tests on
        Colab L4 (qg-l4b): the new test passes alone (opencl). cpu 4102
        tests, 0 failures, 143 s; avx2 4102, 1 failure, 136 s; opencl 4102,
        6 failures, 170 s. The failures are the same 7 tests as before QG1.
  - [x] QG3. Baseline and profile on an L4 (Colab measurement, no code).
        For the 0.8B and the 4B, `ChatTerminal MODEL -p PROMPT --int4
        --gpu --max-new-tokens 256 --stats`, median of three: decode tok/s
        with `--greedy` and with the checkpoint's default sampler; prefill
        tok/s of one 2000-token prompt at `--prefill-window` 0, 16, 64 and
        256. Then the tables this entry is ordered by, per checkpoint, for
        decode and for the window-64 prefill. P1, per kernel
        (`--profile` with `NEURAL_OPENCL_EVENT_PROFILE=1`): launches per
        step, execution us, wait us, share of the step. P2, per group
        (`--profile-sync`): ms per step, share, uploads and downloads
        (count and bytes), bound / pulled / uploaded / stale? / kept. P3,
        host: the `--stats` phase line (forward, softmax, processors,
        sampler, emit, other), the sum of the unsynchronized `--profile`
        rows (host time spent enqueuing) and its "OpenCL queue drain"
        line. P4, per linear group: bytes of codes and block scales
        (from the shapes) divided by the execution time of its kernels, in
        GB/s; the LM head row is the bandwidth reference. P5, A/B without
        code: `--serial`; `NEURAL_INT4_SPLITK_THREADS` 256, 512, 2048,
        4096, `_MINSLAB` 32, 64, 256, `_MAXSPLITS` 16, 32; for the prefill
        `NEURAL_TILED_GEMM_SPLITK=0` and `NEURAL_TILED_GEMM_GRID=large`,
        `block`. P6, facts: `layer_types`, hidden size, FFN width, GDN
        head counts and dimensions, vocabulary of both `config.json`
        files; `CL_DEVICE_MAX_COMPUTE_UNITS`; the build log if a kernel
        did not build. Ends when the tables stand in this entry, the P1
        execution plus wait times add up to the "forward" of P3 within
        10%, every later subtask is marked "build" or "skipped: share x%"
        by the skip rule, and `schu-colab cost` is recorded. Depends on
        QG1.
        Done 2026-12-03 (Colab L4 session qg-l4b, binary
        `lazbuild -B examples/ChatTerminal/ChatTerminal.lpi` of the a20 tree
        with QG1 and QG2; no source change). Scripts kept for repeats:
        `tools/qg3_runs.py` (interleaved runs, every stderr log kept, min /
        median / max / spread), `tools/qg3_prompt.py` (the long prompt:
        2007 tokens of text, 2015 with the template, same count on both
        tokenizers), `tools/qg3_profile.sh MODEL OUTDIR PROMPT_FILE` (the
        six profile runs of P1 to P3). Logs on the session under
        `/content/qg3/`. Prompt of every decode run: the 18-token default
        of `chat_ab_speed.py`, 256 new tokens. Prefill runs: the long
        prompt, `--max-new-tokens 16` (the prefill tok/s does not depend
        on it). The checkpoint folders have no `generation_config.json`,
        so "default sampler" is top-p 0.2 + repetition penalty 1.05.
        Run-to-run spread (7 runs each, `--int4 --gpu`, greedy and sampler
        interleaved, one process per run), decode tok/s:

        | Checkpoint, flags | runs | min | median | max | spread |
        | --- | --- | --- | --- | --- | --- |
        | 0.8B `--greedy` | 169.0 171.9 177.5 177.7 173.8 174.7 174.3 | 169.0 | 174.3 | 177.7 | 5.0% |
        | 0.8B default sampler | 158.6 155.0 155.1 156.9 154.8 154.0 151.1 | 151.1 | 155.0 | 158.6 | 4.8% |
        | 4B `--greedy` | 63.5 63.2 63.4 63.4 63.3 63.2 63.3 | 63.2 | 63.3 | 63.5 | 0.5% |
        | 4B default sampler | 7 runs | 60.7 | 60.8 | 60.9 | 0.3% |

        Noise against the keep rule (derived from the 7 runs, normal
        approximation): one 0.8B run has a standard deviation of 1.75%; a
        ratio of two medians of 3 then has about 1.8%, so 1.03x on the
        0.8B can NOT be told from noise with a median of three (a true
        1.00x reads >= 1.03x in about 5% of A/Bs, a true 1.03x reads below
        it in half). A 3% difference is 2 standard deviations at 5
        interleaved runs per side and 3 standard deviations at 10. On the
        4B one run has 0.17%, so a median of three suffices there. The
        keep rule is unchanged; the owner decides the run count. Across
        the day (same session, earlier agents) the 0.8B moved from 187.2
        to 167 tok/s, so only interleaved runs of the same hour compare.
        Baseline (median of the runs listed; prefill: 3 runs, interleaved
        over the four windows, 2015-token prompt):

        | | 0.8B | 4B |
        | --- | --- | --- |
        | decode `--greedy`, tok/s (7 runs) | 174.3 | 63.3 |
        | decode default sampler, tok/s (7 runs) | 155.0 | 60.8 |
        | prefill window 0, tok/s | 228.9 (228.6-233.8) | 72.6 (72.5-72.7) |
        | prefill window 16, tok/s | 1692.4 (1691.0-1698.1) | 539.2 (536.5-541.0) |
        | prefill window 64, tok/s | 2093.6 (2087.0-2113.3) | 594.5 (591.8-599.2) |
        | prefill window 256, tok/s | 2142.6 (2135.7-2158.6) | 664.7 (664.2-668.4) |
        | window 64 / window 0 | 9.15 x | 8.19 x |

        P1, decode, per kernel, one run each (`--profile`,
        `NEURAL_OPENCL_EVENT_PROFILE=1`, `--greedy`, 256 steps). "exec" =
        END - START per step; "wait/launch" = mean START - QUEUED of one
        launch (the waits of queued launches overlap, so a per-step sum of
        waits is no time share: 5.5 ms per step on the 0.8B, 1443 ms on the
        4B); share = of the summed exec. Kernel exec per step 5.49 ms
        (0.8B) and 15.98 ms (4B); decode under event timing 89.0 and 48.8
        tok/s.

        | Kernel | 0.8B launches/step | 0.8B exec us/step | 0.8B wait/launch us | 0.8B share | 4B launches/step | 4B exec us/step | 4B wait/launch us | 4B share |
        | --- | --- | --- | --- | --- | --- | --- | --- | --- |
        | `cai_dot_product_int4_splitk` | 127 | 3141 | 7.2 | 57.2% | 169 | 12680 | 2062 | 79.4% |
        | `cai_dot_product_int8_splitk_reduce` | 127 | 601 | 20.4 | 10.9% | 169 | 853 | 2124 | 5.3% |
        | `cai_volume_norm` | 61 | 381 | 5.8 | 6.9% | 81 | 640 | 2086 | 4.0% |
        | `cai_gated_delta_net` | 18 | 333 | 5.8 | 6.1% | 24 | 475 | 1959 | 3.0% |
        | `cai_sdpa_decode_split_int8` | 6 | 215 | 5.8 | 3.9% | 8 | 297 | 2144 | 1.9% |
        | `cai_volume_sum` | 48 | 194 | 6.6 | 3.5% | 64 | 239 | 2090 | 1.5% |
        | `cai_activation` | 24 | 103 | 5.8 | 1.9% | 32 | 123 | 2044 | 0.8% |
        | `cai_depthwise_conv1d_decode` | 18 | 97 | 6.0 | 1.8% | 24 | 121 | 1991 | 0.8% |
        | `cai_glu_gate` | 24 | 91 | 14.3 | 1.7% | 32 | 123 | 2117 | 0.8% |
        | `cai_deep_concat2` | 18 | 81 | 5.8 | 1.5% | 24 | 90 | 1973 | 0.6% |
        | `cai_split_channels` | 12 | 73 | 5.8 | 1.3% | 16 | 113 | 2262 | 0.7% |
        | `cai_rope` | 12 | 55 | 5.8 | 1.0% | 16 | 62 | 2197 | 0.4% |
        | `cai_sdpa_append_kv_int8` | 6 | 38 | 5.8 | 0.7% | 8 | 45 | 2162 | 0.3% |
        | `cai_sdpa_decode_merge` | 6 | 34 | 29.4 | 0.6% | 8 | 47 | 2166 | 0.3% |
        | `cai_deep_concat3` | 6 | 26 | 5.8 | 0.5% | 8 | 30 | 2177 | 0.2% |
        | `cai_cell_mul` | 6 | 22 | 21.9 | 0.4% | 8 | 30 | 2158 | 0.2% |
        | `cai_embedding_gather_int8` | 1 | 8 | 6.0 | 0.1% | 1 | 10 | 6.1 | 0.1% |
        | TOTAL | 520 | 5492 | | 100% | 692 | 15977 | | 100% |

        The waits say: on the 4B the host runs about 2 ms ahead of the
        OpenCL device (GPU-bound); on the 0.8B a launch waits 6 us, so the
        device runs nearly as soon as the host enqueues.
        P1, prefill at `--prefill-window 64`, the whole 2015-token prompt
        (31 windows of 64, 1 tail window of 16, 14 single steps), exec ms
        in total, one run each; summed exec 686.5 ms (0.8B), 2719.9 ms
        (4B); prefill under event timing 1793.4 and 568.0 tok/s:

        | Kernel | 0.8B launches | 0.8B exec ms | 0.8B share | 4B launches | 4B exec ms | 4B share |
        | --- | --- | --- | --- | --- | --- | --- |
        | `cai_gated_delta_net` | 828 | 294.1 | 42.8% | 1104 | 478.5 | 17.6% |
        | `cai_dot_product_int4_tiled_splitk` | 4032 | 219.2 | 31.9% | 4384 | 950.8 | 35.0% |
        | `cai_dot_product_int4_tiled` | 0 | 0 | 0% | 992 | 875.1 | 32.2% |
        | `cai_dot_product_int8_splitk_reduce` | 5796 | 35.7 | 5.2% | 6736 | 55.8 | 2.1% |
        | `cai_dot_product_int4_splitk` | 1764 | 34.6 | 5.0% | 2352 | 153.6 | 5.6% |
        | `cai_sdpa_flash_int8` | 192 | 28.9 | 4.2% | 256 | 73.8 | 2.7% |
        | `cai_volume_norm` | 2806 | 17.8 | 2.6% | 3726 | 35.3 | 1.3% |
        | `cai_volume_sum` | 2208 | 9.2 | 1.3% | 2944 | 17.8 | 0.7% |
        | `cai_deep_concat2` | 828 | 9.1 | 1.3% | 1104 | 9.1 | 0.3% |
        | `cai_depthwise_conv1d_decode` | 828 | 6.8 | 1.0% | 1104 | 11.5 | 0.4% |
        | the 10 other kernels | 4522 | 31.2 | 4.5% | 6014 | 58.4 | 2.1% |

        The 992 `cai_dot_product_int4_tiled` launches of the 4B are the
        gate|up linear (32 x 31 windows): 882 us per launch.
        P2 (`--profile-sync`), decode, ms per step of each group with the
        queue drained after every layer (forward 9.32 ms per step on the
        0.8B, 21.70 on the 4B, against 5.14 and 15.68 unsynchronized):
        0.8B: linear 7168x1024 (gate|up) 0.96 ms, 11.4%; linear 1024x2048
        (out_proj + o) 0.80, 9.5%; linear 1024x3584 (down) 0.75, 8.9%;
        LM head 248320x1024 0.73, 8.7%; `TNNetTokenRMSNorm` 0.58, 7.0%;
        linear 6144x1024 (in_proj_qkv) 0.56, 6.7%; `TNNetSum` 0.49, 5.8%;
        linear 2080x1024 (in_proj_zba) 0.48, 5.7%; GDN 0.46, 5.5%;
        `TNNetFusedSDPA` 0.39, 4.6%; concat 0.31; split 0.30; linear
        512x1024 (k, v) 0.25; conv 0.23; SwiGLU 0.21; RoPE 0.21; linear
        4096x1024 (q) 0.20; SiLU 0.15; head norm 0.12; sigmoid 0.07;
        embedding 0.06; cell mul 0.04; input 0.02. 4B: linear 18432x2560
        (gate|up) 4.56 ms, 22.4%; linear 2560x9216 (down) 2.79, 13.7%;
        linear 8192x2560 (in_proj_qkv and q, one shape) 2.30, 11.3%; LM
        head 248320x2560 1.77, 8.7%; linear 2560x4096 (out_proj + o) 1.44,
        7.1%; `TNNetTokenRMSNorm` 1.23, 6.0%; linear 4160x2560
        (in_proj_zba) 1.12, 5.5%; `TNNetSum` 0.87, 4.3%; GDN 0.64, 3.2%;
        `TNNetFusedSDPA` 0.48, 2.4%; conv 0.45; linear 1024x2560 (k, v)
        0.43; split 0.39; concat 0.37; RoPE 0.36; SwiGLU 0.34; SiLU 0.29;
        head norm 0.21; cell mul 0.10; sigmoid 0.10; embedding 0.07;
        input 0.04. Transfers per decode step: 14 uploads (0.8B; RoPE 12
        x 2.5 KB average, input, embedding rows) and 18 (4B; RoPE 16 x 5 KB
        average); one 0.95 MB logits download outside the layer rows.
        Residency (both checkpoints, decode and prefill): every forward
        bound and kept, except `TNNetInput` (no source); pulled 0,
        uploaded 0, stale? 0. P2, window-64 twin (31 windows): 0.8B GDN
        9.42 ms per window, 39.1%; linears together 36.9%; SDPA 5.1%;
        conv 4.0%. 4B linear 18432x2560 28.45 ms per window, 32.7%; GDN
        15.55, 17.9%; down 13.2%; 8192x2560 12.2%; 2560x4096 6.2%;
        4160x2560 5.1%; SDPA 4.2%. During the windowed prefill the
        twins also moved data outside the layer rows (callers and other
        nets): 0.8B up 932 / 70.4 MB, down 168 / 62.2 MB; 4B up 1360 /
        182.4 MB, down 352 / 163.7 MB. Not traced here; QG5 reads it.
        The P2 timer: `TNNetLayer.RunProfiled` (neuralnetwork.pas:155642)
        and the 560 `Compute` bodies time with `Now()`, whose FPC Unix
        clock has millisecond resolution, so each forward is charged 0,
        1, 2 ... whole ms and a group total is a whole number of ms. Over
        thousands of forwards the totals are unbiased but noisy (derived: a
        group of 6144 forwards at 0.03 ms has about 7% error), so the shares of
        this entry come from P1; P2 serves for the transfers, the
        residency and a rough per-group split. Not fixed: a high
        resolution clock needs a per-platform routine (not a few lines),
        and the 560 `Compute` bodies would keep the coarse clock.
        The 553 uploads / 267.1 MB that QG1 saw in the layer rows of the
        18-token prefill (0.8B; 4B 725 / 667.5 MB): `TNNetEmbedding` 19 /
        243.4 MB (4B 607.2 MB) is the int8 embedding table, uploaded once
        by `TNNetEmbeddingCL.EnsureTableResident` (neuralnetwork.pas:47204)
        at the first forward of the process, plus one token-row upload per
        forward; GDN 72 / 18.0 MB (4B 96 / 48.0) is the recurrent state
        (`TNNetRecurrentScanCL.EnsureStateOnOpenCL`, 44726, after
        `ResetState` marks it written on RAM) plus three parameter
        vectors per layer, once; `TNNetDepthwiseConv1D` 54 / 3.4 MB
        (history `UploadHistory` 75005, weights, bias), once; one upload
        per linear (24 + 24 + 24 + 18 + 18 + 12 + 6 = 126, 1.5 MB: the
        bias, first forward); 49 RMSNorm and 12 head-norm gains, once; 12
        RoPE theta tables per token (204, every call, 47065); one input and
        one token-row upload per token. None of them reads
        `LayerProfiling`, so they happen without `--profile-sync` too; the
        unsynchronized run has no counter that prints them. Per step only
        the RoPE, input and token-row uploads repeat; the 243 / 607 MB
        table upload falls into the first turn's TTFT (P2: 55 ms of the
        18-token prefill on the 0.8B, 136 ms on the 4B).
        P3, host. `--stats` decode phase line (ms per step, `--greedy`,
        the `--profile` run): 0.8B forward 5.14, softmax 0.00, processors
        0.00, sampler 0.20, emit 0.02, other 0.00, step 5.35; 4B forward
        15.68, sampler 0.16, emit 0.02, step 15.86. Default sampler
        (median run of the spread): 0.8B forward 5.4, softmax 0.60,
        processors 0.06, sampler 0.34, step 6.45 (host phases 1.0 ms,
        16% of the step); 4B forward 15.38, softmax 0.61, processors 0.07,
        sampler 0.34, step 16.43 (6%). Unsynchronized `--profile` rows
        (host time spent enqueuing; the same ms clock as P2) and drain, per
        decode step: 0.8B rows 3.86 ms, queue drain 0.88 ms, forward wall
        4.75 ms; 4B rows 5.59 ms, drain 9.41 ms, forward wall 15.01 ms.
        Window-64 prefill, the width-64 twin over 31 windows: 0.8B rows
        261.0 ms, drain 350.0 ms, wall 611.0 ms; 4B rows 759.0 ms, drain
        1788.0 ms, wall 2547.0 ms. End condition: the P1 execution alone
        matches the P3 forward (0.8B 5.49 against 5.14 ms, +7%; 4B 15.98
        against 15.68 ms, +2%; event timing slows the queue, so exec is a
        slight overcount); execution plus summed wait does not, since the
        wait of queued launches overlaps (see P1).
        P4, linear groups, decode. Bytes = rows x inputs x 0.625 (half a
        byte of code + 4 bytes of block scale per 32 codes) x instances;
        time = the P2 ms per step (drain and launch included, so a lower
        bound on GB/s). Then an exact pair from P1: the LM head runs in
        decode and not in a width-1 prefill step, so its exec is the
        decode int4 splitk + reduce exec minus that of a prefill token.

        | Group (instances) | MB per step | P2 ms | GB/s |
        | --- | --- | --- | --- |
        | 0.8B LM head 248320x1024 (1) | 158.9 | 0.73 | 218 |
        | 0.8B 7168x1024 gate/up (24) | 110.1 | 0.96 | 115 |
        | 0.8B 6144x1024 in_proj_qkv (18) | 70.8 | 0.56 | 126 |
        | 0.8B 1024x3584 down (24) | 55.1 | 0.75 | 73 |
        | 0.8B 1024x2048 out_proj, o (24) | 31.5 | 0.80 | 39 |
        | 0.8B 2080x1024 in_proj_zba (18) | 24.0 | 0.48 | 50 |
        | 0.8B 4096x1024 q (6) | 15.7 | 0.20 | 79 |
        | 0.8B 512x1024 k, v (12) | 3.9 | 0.25 | 16 |
        | 4B LM head 248320x2560 (1) | 397.3 | 1.77 | 224 |
        | 4B 18432x2560 gate/up (32) | 943.7 | 4.56 | 207 |
        | 4B 2560x9216 down (32) | 471.9 | 2.79 | 169 |
        | 4B 8192x2560 in_proj_qkv, q (32) | 419.4 | 2.30 | 182 |
        | 4B 2560x4096 out_proj, o (32) | 209.7 | 1.44 | 146 |
        | 4B 4160x2560 in_proj_zba (24) | 159.7 | 1.12 | 143 |
        | 4B 1024x2560 k, v (16) | 26.2 | 0.43 | 61 |

        From P1 exec: 0.8B LM head 0.68 ms, 233 GB/s; the 126 block
        linears 311.0 MB in 3.06 ms per token (splitk 2.47 + reduce 0.59),
        102 GB/s (0.44 of the LM head). 4B LM head 1.80 ms, 221 GB/s; the
        168 block linears 2230.7 MB in 11.73 ms (10.91 + 0.82), 190 GB/s
        (0.86 of the LM head). Weight bytes per 4B step 2.63 GB (derived),
        in a 15.68 ms forward: 168 GB/s overall. So the 4B decode is
        bandwidth-bound and the 0.8B GEMVs are latency-bound.
        P5, A/B without code (`tools/qg3_runs.py`, all sides of one
        checkpoint interleaved round by round within one hour; decode:
        `--int4 --gpu --greedy`, 18-token prompt, 256 tokens, 0.8B 5
        rounds, 4B 3 rounds; prefill: `--prefill-window 64`, the
        2015-token prompt, 3 rounds). Median tok/s and ratio to the base:

        | Side | 0.8B decode | ratio | 4B decode | ratio |
        | --- | --- | --- | --- | --- |
        | base (defaults: 1024 / 128 / 64) | 183.9 | 1.000 | 62.6 | 1.000 |
        | `--serial` | 184.2 | 1.002 | 63.0 | 1.006 |
        | `NEURAL_INT4_SPLITK_THREADS=256` | 177.3 | 0.964 | 41.6 | 0.665 |
        | `_THREADS=512` | 184.1 | 1.001 | 56.4 | 0.901 |
        | `_THREADS=2048` | 186.1 | 1.012 | 60.5 | 0.966 |
        | `_THREADS=4096` | 184.8 | 1.005 | 62.6 | 1.000 |
        | `NEURAL_INT4_SPLITK_MINSLAB=32` | 185.3 | 1.008 | 62.8 | 1.003 |
        | `_MINSLAB=64` | 183.7 | 0.999 | 62.9 | 1.005 |
        | `_MINSLAB=256` | 171.1 | 0.930 | 61.9 | 0.989 |
        | `NEURAL_INT4_SPLITK_MAXSPLITS=16` | 182.1 | 0.990 | 61.7 | 0.986 |
        | `_MAXSPLITS=32` | 184.1 | 1.001 | 62.8 | 1.003 |

        | Side, window-64 prefill | 0.8B prefill | ratio | 4B prefill | ratio |
        | --- | --- | --- | --- | --- |
        | base (auto split-K, auto grid) | 2097.9 | 1.000 | 592.9 | 1.000 |
        | `NEURAL_TILED_GEMM_SPLITK=0` | 1392.8 | 0.664 | 473.8 | 0.799 |
        | `NEURAL_TILED_GEMM_GRID=large` | 2095.7 | 0.999 | 593.8 | 1.002 |
        | `NEURAL_TILED_GEMM_GRID=block` | 1349.0 | 0.643 | 399.0 | 0.673 |

        No side passes the keep rule (>= 1.03x on one checkpoint and >=
        0.99x on the other); the closest are `_THREADS=2048` (1.012 /
        0.966), `_MINSLAB=32` (1.008 / 1.003) and `--serial` (1.002 /
        1.006), all inside the 0.8B noise above. The present defaults
        stand.
        P6, facts (`config.json`, `text_config`): both checkpoints
        `layer_types` = 3 x "linear_attention" then "full_attention",
        repeated; head dimension 256, `partial_rotary_factor` 0.25,
        `rope_theta` 1e7, conv kernel 4, GDN key and value head
        dimensions 128 x 128, vocabulary 248320, `tie_word_embeddings`
        true, `max_position_embeddings` 262144. 0.8B: hidden 1024, FFN
        3584, 24 blocks (18 L + 6 F), 8 attention heads / 2 KV heads, GDN
        16 key heads / 16 value heads; 127 linears, 382 layers, 520
        launches per step. 4B: hidden 2560, FFN 9216, 32 blocks (24 L + 8
        F), 16 attention heads / 4 KV heads, GDN 16 key heads / 32 value
        heads; 169 linears, 508 layers, 692 launches per step. NVIDIA L4:
        `CL_DEVICE_MAX_COMPUTE_UNITS` 58, max work-group size 1024,
        global memory 22.03 GiB. Every kernel built (no build log printed
        in any run). The 4B loads and runs under `--int4 --gpu`.
        Largest single term: decode, `cai_dot_product_int4_splitk` on both
        (57.2% / 79.4% of the kernel exec); window-64 prefill, 0.8B
        `cai_gated_delta_net` (42.8%), 4B `cai_dot_product_int4_tiled_splitk`
        (35.0%; with `cai_dot_product_int4_tiled` the tiled GEMMs are 67%).
        Skip rule, decided here: QG4 skipped (its lines, the int4 GEMV
        and tiled kernels, are far above 3%, but QG4 builds a sub-step
        only for an A/B of P5 that passed the keep rule, and none did);
        QG5 skipped: share 2.5%
        / 1.8% (the P2 RoPE row with its kernel; P1 `cai_rope` 1.0% /
        0.4%; no layer pulled, uploaded or stale?); QG6 build (host enqueue
        3.86 of 5.35 ms on the 0.8B, 72%; 5.59 of 15.86 ms on the 4B, 35%;
        but the 6 us launch wait on the 0.8B and the 0.88 ms drain say the
        driver already runs kernels while the host enqueues); QG7 build
        (`cai_dot_product_int8_splitk_reduce` 10.9% / 5.3%); QG8 build (0.8B
        block linears at 0.44 of the LM head GB/s, five of seven groups
        under half in P4); QG9 build (`cai_volume_sum` 3.5% / 1.5%); QG10
        build (`cai_activation` + `cai_split_channels` + `cai_cell_mul`
        3.6% / 1.7%; each alone under 3%); QG11 build (host enqueue 72% /
        35% of the step, rule 10%); QG12 build (GDN decode 6.1% / 3.0%,
        window-64 prefill 42.8% / 17.6%); QG13 build (4B LM head 224 GB/s,
        the three largest GEMVs 207 / 182 / 169 GB/s, within 25%); QG14
        build (window 64 / window 0 = 9.15x / 8.19x >= 1.5x).
        `schu-colab cost`: not read (the helper rule forbids calling
        `schu-colab`); the main session records it.
        Differences from the plan: decode speeds are medians of 7 (the
        spread), not 3; the prefill runs use 16 new tokens, not 256; P1 has
        a wait-per-launch column instead of a wait share; P4 times come from
        P2 (per group) and from P1 by subtraction (LM head and all blocks),
        since the event table is per kernel name, not per layer.
  - [x] QG4. Defaults follow the A/Bs of P5. Each sub-step only when its
        A/B passed the keep rule: `csInt4SplitK*` (neuralopencl.pas:
        1881-1883) take the best measured triple; `LoadModel`
        (neuralchatengine.pas:2594) selects the serial layer loop when
        OpenCL is on and `--serial` was not given (new flag `--parallel`
        keeps today's loop); `csTiledGemmSplitKAuto` or the grid rule
        (`AutoTiledGemmCodesGrid`, 905) changes if the prefill A/B says
        so. Tests: `TestInt4OpenCLParity` and
        `TestTiledGemmCodesAutoGrid` with the expectations of the new
        constants; a notice assert for the loop choice in
        `TestQwen35ChatInt4OpenCLAgreement`. Measurement: decode and
        prefill tok/s against QG3. Depends on QG3.
        Skipped 2026-12-03: share above 3% (int4 kernels 57-79% of the
        decode step), but no A/B of QG3 P5 passed the keep rule, so no
        sub-step has a value to set; the defaults stand.
        Group (a), transfers and host fallbacks.
  - [x] QG5. No upload per step on the decode path, and the exceptions of
        P2. `TNNetRoPECL.Rotate` (neuralnetwork.pas:47043) copies the
        theta table and uploads it on every call (47058-47065,
        `EnsureWriteBuffer` with its default `DoWrite`): it takes a
        `pThetaChanged` parameter the way `TNNetTokenNormCL.Normalize`
        takes `pWeightsDirty` (43586, 43609), and `TNNetRotaryEmbedding`
        (57970) passes true only after it rebuilt the table. Each layer
        class that P2 shows with pulled, uploaded or stale? above 0 is
        fixed by the rules of section "OpenCL forward coverage" (bind the
        resident source, leave the result in OpenCL memory); a class that
        needs a new kernel becomes its own subtask QG5b, written into this
        entry. Justified by P2 upload counts. Expected, unverified: 16
        fewer enqueued writes per step on the 4B; time unknown. Test:
        `TestRoPEOpenCLThetaUploadedOnce` beside
        `TestRoPEOpenCLExtremeInputs` (TestNeuralNumerical.pas:92225):
        after the first of 5 forwards with a resident source
        `OpenCLProcessTransferTotals` shows no further upload, the output
        equals the CPU output at the tolerance of that test, and a rebuilt
        table uploads once. Measurement: decode tok/s. Depends on QG3.
        Skipped 2026-12-03: share 2.5% (0.8B) / 1.8% (4B), the P2 RoPE row
        with its kernel (P1 `cai_rope` 1.0% / 0.4%); P2 shows no layer
        pulled, uploaded or stale?.
        Group (c), launch count, first part.
  - [x] QG6. `clFlush` cadence. No code calls `clFlush`; the first
        blocking call of a step is the logits download, so whether the
        driver starts kernels while the host still enqueues is the
        driver's choice. This rests on general OpenCL knowledge, not on
        anything recorded here, so acceptance is the measured number
        only. `TEasyOpenCL` counts launches on the queue owner and calls
        `clFlush(FCommands)` every N (`NEURAL_OPENCL_FLUSH_EVERY`, 0 =
        never = today). Justified by P3 when host enqueue time plus queue
        drain is close to the forward time (no overlap) and by the wait
        column of P1. Test: `TestOpenCLFlushEveryKeepsResults`
        (TestNeuralNumerical.pas): the net of `TestInt4OpenCLParity` with
        N = 1 gives bit-equal output. Measurement: N = 1, 4, 16; the best
        N that passes the keep rule becomes the default, else the code is
        removed. Depends on QG3.
        QG3 2026-12-03: build (host enqueue 72% / 35% of the step). The 6
        us launch wait on the 0.8B says the driver already runs kernels
        while the host enqueues.
        Done 2026-12-04: built, measured, failed the keep rule, removed (no
        QG6 code stays in the tree; no test written). What was built:
        `TEasyOpenCL.EnqueueKernel` counted the launches on the queue owner
        and called `clFlush(FCommands)` every N (`NEURAL_OPENCL_FLUSH_EVERY`
        / `OpenCLFlushEvery` / `SetOpenCLFlushEvery`, 0 = never). Measured
        (Colab L4, qg-l4c, one binary on tree 24391155 + this change,
        `tools/qg3_runs.py`, sides interleaved, `--int4 --gpu --greedy`;
        logs `/content/qg6/`), tok/s min / median / max, ratio of medians
        against N = 0:
        0.8B decode, 18-token prompt, 256 tokens, 5 runs per side: N = 0
        147.7 / 186.3 / 195.6; N = 1 155.3 / 169.7 / 175.1 (0.911 x); N = 4
        175.6 / 183.6 / 186.3 (0.986 x); N = 16 156.0 / 193.5 / 196.6
        (1.039 x, the N = 0 side had one run at 147.7). N = 16 again, 10
        runs per side: N = 0 188.6 / 195.6 / 202.4, N = 16 184.1 / 191.4 /
        198.6 (0.979 x; N = 16 lower in 9 of 10 rounds).
        0.8B prefill, 2015-token prompt, default window 64, 16 new tokens, 5
        runs: N = 0 2377.8 / 2397.6 / 2406.2; N = 1 2309.6 / 2355.6 /
        2366.6 (0.982 x); N = 4 2363.8 / 2383.4 / 2386.3 (0.994 x); N = 16
        2333.7 / 2394.8 / 2403.3 (0.999 x).
        4B (3 runs per side, run although no N passed on the 0.8B, to see
        whether the 4B alone reaches 1.03 x): decode N = 0 68.7 / 68.9 /
        69.2, N = 4 68.7 / 68.7 / 69.0 (0.997 x), N = 16 68.4 / 68.7 / 68.9
        (0.997 x); prefill N = 0 653.0 / 653.5 / 656.9, N = 4 654.7 / 655.8
        / 656.0 (1.004 x), N = 16 655.0 / 656.5 / 660.5 (1.005 x).
        Keep rule failed for every N on decode and on prefill (best: 1.005 x
        on the 4B prefill). The flushes cost on the 0.8B (N = 1: 0.911 x),
        which agrees with the QG3 P1 wait column: the NVIDIA driver already
        submits the launches while the host enqueues. Suites not run: the
        tree is the committed tree again (`git status` clean);
        `lazbuild -B ChatTerminal.lpi` of it exit 0 on the session.
        Group (b), the int4 kernels.
  - [x] QG7. One launch per int4 GEMV. New kernel
        `cai_dot_product_int4_gemv` in neural.cl beside
        `cai_dot_product_int4_splitk` (654): a two-dimensional work-group
        of 32 lanes along the rows by S lanes along the slabs (S a power
        of two, at most 32). Lane (a, s) sums slab s of row a exactly as
        pass 1 does (same loads, same block-scale fold), writes the
        partial to `__local` memory, and after one barrier the lanes with
        s = 0 add the S partials, add the bias, apply `cai_fused_act` and
        store the result. Lanes that share s and are consecutive in the
        first local dimension read consecutive bytes, as the work-items
        of pass 1 do; this is not the rejected split across the lanes of
        one row. S = 1 is the missing single-pass kernel. In
        neuralopencl.pas: `TDotProductSharedKernel.PrepareInt4Gemv` binds
        a private handle and caches its fixed arguments (the pattern of
        `PrepareSplitK` 2831 and `BindSplitKInvariantArgs` 2957);
        `ComputeResidentCodes` (3214-3251) launches it when `FInt4Ready`,
        `FNumBs` = 1 and `KernelMaxWorkGroupSize` admits 32 x S, with S
        from `Int8SplitCount` rounded to a power of two; otherwise the
        present pair runs, as it does for 2 to 15 columns. Switch
        `NEURAL_INT4_GEMV`; test hook `Int4GemvLaunchCount`. Justified by
        the P1 rows `cai_dot_product_int8_splitk_reduce` (execution plus
        wait) and the wait of `cai_dot_product_int4_splitk`. Expected,
        unverified: 169 of about 690 launches per step go away on the 4B,
        and the partial buffer leaves global memory; whether the lanes of
        a warp follow the first local dimension on the NVIDIA driver is
        general GPU knowledge, so the measured number decides. Test
        `TestInt4GemvOpenCLParity` beside `TestInt4OpenCLParity`
        (TestNeuralNumerical.pas:82556): its decode shape and its
        one-slab shape, a row count that is not a multiple of 32, bias
        and ReLU; the hook moved; result within 1e-5 x max|reference| of
        the pair and inside that test's tolerance to its FP32 twin; a
        2-column input does not take the kernel. QG2 test with the switch
        on and off. Measurement: decode tok/s. Depends on QG3.
        QG3 2026-12-03: build (reduce 10.9% / 5.3% of the decode exec).
        Done 2026-12-03: built, measured, failed the keep rule, reverted
        (no QG7 code stays in the tree). What was built: the kernel as
        planned, with the slab loop of `cai_dot_product_int4_splitk` moved
        into a shared `cai_int4_slab_sum`; `PrepareInt4Gemv` (private
        handle, cached arguments, `__local` partials as a kernel argument);
        switch `NEURAL_INT4_GEMV` / `Int4GemvEnabled` / `SetInt4Gemv`; S
        override `NEURAL_INT4_GEMV_SLABS`; hook `Int4GemvLaunchCount`;
        `TestInt4GemvOpenCLParity`; the QG2 line `AssertAgreement('QG7 int4
        GEMV', ...)`. Difference from the plan: the NVIDIA driver gives this
        kernel a work-group limit (`KernelMaxWorkGroupSize`) between 256 and
        511, so 32 x 16 and 32 x 32 are refused; instead of falling back to
        the pair, S was halved until it fit, so S <= 8 on the L4. The auto S
        (`Int8SplitCount` rounded to a power of two) is 8 for every block
        linear of both checkpoints after that cap (it asked for 16 or 32 on
        the 1024-, 2560- and 4160-row shapes) and 1 for the LM head.
        Tests on Colab L4 (qg-l4b), with the change: `TestInt4GemvOpenCLParity`
        passes (6 shapes x auto + forced S 1/2/4/8/16/32: GEMV against the
        pair max |diff| <= 4.8e-7 at max |ref| 1.9, against the FP32 twin
        <= 2.1e-6; 2 columns take the pair); `TestQwen35ChatInt4OpenCLAgreement`
        passes, QG7 case MaxRelDrift 0, 4/4, 16/16 (the fixture's FSize 32/64
        gives S = 1 on both sides). Greedy replies of the real checkpoints
        with the switch on and off: 0.8B identical; 4B differs from word 32
        of 527 (sum order changed with S; not a parity failure).
        Launches per decode step (QG1 table, `--profile`,
        `NEURAL_OPENCL_EVENT_PROFILE=1`, `--greedy`, 256 steps): 0.8B 520 ->
        393, 4B 692 -> 523; the reduce rows are gone. Kernel exec per step:
        0.8B 5.48 -> 5.87 ms; 4B 16.02 -> 18.10 ms. Per launch: 0.8B GEMV
        33.3 us against splitk 24.6 + reduce 4.8 = 29.4 us; 4B GEMV 92.8 us
        against 75.1 + 5.2 = 80.3 us. So the one launch costs more than the
        pair it replaces: S <= 8 leaves fewer work-items in flight than the
        pair's 16 to 58 slabs.
        Speed (`tools/qg3_runs.py`, `--int4 --gpu --greedy`, 18-token prompt,
        256 tokens, one binary, sides interleaved in the same hour), decode
        tok/s min / median / max:
        0.8B (10 runs per side): switch off 176.5 / 181.7 / 186.3; on, auto S
        174.4 / 175.3 / 175.7 (0.965x); on, S 4 128.3 / 128.8 / 129.3
        (0.709x); on, S 2 80.0 / 80.2 / 80.6 (0.442x).
        4B (3 runs per side): off 62.9 / 62.9 / 62.9; on, auto S 53.3 / 53.4 /
        53.4 (0.849x); on, S 4 41.5 / 41.5 / 41.6 (0.660x).
        S 16 and 32 cannot run (the driver refuses the work-group), so no
        larger S was measured. Keep rule (>= 1.03x on one checkpoint, >= 0.99x
        on the other): failed, 0.965x / 0.849x at the best S. Reverted:
        neural.cl, neuralopencl.pas, neuralnetwork.pas and both test files
        are as before QG7. After the revert, on the session: `lazbuild -B`
        ChatTerminal exit 0; cpu 4102 tests 0 failures 141 s; avx2 4102 / 1
        135 s; opencl 4102 / 6 168 s; the same 7 tests as before QG1. QG8
        builds on this kernel, so it has no base now.
  - [x] QG8. Not built 2026-12-03: it extends the QG7 kernel, and QG7
        failed the keep rule (0.965 x on the 0.8B, 0.849 x on the 4B) and
        was reverted. The idea (four rows per lane, `cai_codes_load4`)
        can still be tried on `cai_dot_product_int4_splitk` itself; that
        would be a new subtask. Original text:
        Four rows per lane in the GEMV kernel. The tiled GEMMs read
        four consecutive rows as one `uchar4` per code pair, so a warp
        reads 128 contiguous bytes (commit fdde6fc6), and that grid won
        at every measured window shape (076c1d0a); the GEMV kernels issue
        one-byte loads. Give the body of QG7 a rows-per-lane constant (1
        or 4; `cai_codes_load4`, neural.cl:1186, is the loader to reuse)
        and a second entry point `cai_dot_product_int4_gemv4`; the host
        picks by `NEURAL_INT4_GEMV_ROWS` (1, 4). The thread count drops
        by four at equal S, so S is sized for the same thread target.
        Justified by P4: only when the GEMV groups run below half the
        GB/s of the LM head row (latency-bound, not bandwidth-bound).
        Expected, unverified: a quarter of the load instructions per
        code; no number exists for a GEMV. Test: `TestInt4GemvOpenCLParity`
        runs every shape at both values, including 1 to 3 owned rows in
        the last lane. Measurement: decode tok/s at 1 and 4; the default
        follows the keep rule. Depends on QG7.
        QG3 2026-12-03: build (0.8B block linears at 0.44 of the LM head
        GB/s; five of seven groups under half).
        Group (c), launch count, second part.
  - [x] QG9. Changed 2026-12-03, because QG7 was reverted: the residual
        add goes into `cai_dot_product_int8_splitk_reduce` (pass 2 of the
        present pair, which already adds the bias and applies
        `cai_fused_act`), not into the QG7 kernel; wherever the text
        below says "takes the QG7 kernel", read "takes the split-K pair
        at `FNumBs` = 1". The same holds for QG10, and QG13 covers the
        present kernels only. Original text:
        A producer writes its consumer's output: linear + residual
        add. Today `TNNetSum` launches `cai_volume_sum` over two resident
        buffers (neuralnetwork.pas:93964), 64 launches per step on the
        4B. Mechanism on `TNNetLayer`, planned once at `EnableOpenCL` and
        only for inference nets: when a `TNNetSum` has two sources, the
        later one is an int4 linear that takes the QG7 kernel and has no
        other reader, and the earlier one is the residual stream, the
        linear records the sum as its fused consumer. Its launch then
        gets the residual buffer as an extra argument
        (`cai_dot_product_int4_gemv` adds it after `cai_fused_act`) and
        the sum's output buffer as its result buffer; the sum launches
        nothing and only sets its residency flags. The linear's own
        output is then not materialized: `ForceOutputOnRAM` (154192) on
        it reports through `FErrorProc`, and `TNNet.LayerProfiling` turns
        the fusion off, so `--profile-sync` still times every layer.
        First step: read `TNNet.PlanOutputSlotsByLiveness` (151151),
        `AdoptOpenCLOutputBuffer` and `ForceOutputOnRAM`, which this plan
        read only in part, and confirm a producer can write a buffer its
        consumer owns; if the shared output slots forbid it, stop and
        record why. Window nets keep the separate sum (the tiled kernels
        get no extra argument). Switch `NEURAL_OPENCL_FUSE_RESIDUAL`.
        Justified by the P1 row `cai_volume_sum` (execution plus wait).
        Expected, unverified: 64 fewer launches per step on the 4B. Test
        `TestInt4GemvResidualFusionOpenCLParity`
        (TestNeuralNumerical.pas): input -> RMSNorm -> int4 linear -> sum
        with the input -> int4 linear -> sum; with the switch on the
        event profile of QG1 counts 0 `cai_volume_sum` launches, the
        output is within 1e-6 of the switch-off output, a second reader
        of the linear prevents the fusion, and a host read of a fused
        linear reports the error. QG2 test on and off. Measurement:
        decode tok/s. Depends on QG7.
        QG3 2026-12-03: build (`cai_volume_sum` 3.5% / 1.5%).
        Done 2026-12-04: kept (keep rule passed). Bound first (derived): the
        fusion removes every `cai_volume_sum` of a decode step, 48 on the 0.8B
        (24 blocks x 2) and 64 on the 4B; 48 x (4.4 us host launch + 4.0 us
        exec) = 0.40 ms of the 5.35 ms step (up to 1.08 x) if host and device
        add, 0.21 ms (1.04 x) if they overlap; on the 4B 64 x 3.7 us exec =
        0.24 ms of 15.86 (1.5%). Built: `cai_dot_product_int8_splitk_reduce`
        takes `UseResidual` and `FResidual` (arguments 9, 10) and adds the
        residual after `cai_fused_act`; the tiled merge binds 0 / NULL once;
        the `_h` twin is unchanged. `TDotProductSharedKernel.ComputeInt4Residual`
        runs `ComputeResidentCodes` with a residual and a target buffer; only the
        FP32 split-K pair uses them (arguments 5, 9, 10 set only when they
        change), so a window on a tiled grid returns False and writes its own
        output. `TNNet.PlanOpenCLResidualFusion` (EnableOpenCL, both variants,
        before `PlanOpenCLOutputSharing`; cleared by DisableOpenCL) links a
        two-source `TNNetSum` of an inference net to the later source (by layer
        index, either position: the qwen builder lists the linear first) when it
        is a `TNNetConvolution`, not `OutputPinned`, read by the sum alone
        (readers counted once each), and the other source is an ancestor of it.
        Per forward `TNNetLayer.FusedResidualOperands` also requires the switch,
        no `LayerProfiling`, the sum's `WillOpenCL` conditions, the residual
        bindable, and one queue for the three. The fused linear sets no
        residency flag; `ForceOutputOnRAM` on it reports through `FErrorProc`.
        The sum then launches nothing (`FusedResidualWritten`). Switch
        `NEURAL_OPENCL_FUSE_RESIDUAL` / `OpenCLFuseResidual` /
        `SetOpenCLFuseResidual` (neuralopencl.pas; default on); test hook
        `TNNet.OpenCLResidualFusionCount`.
        Differences from the plan. (1) The residual goes into the reduce of the
        present pair, as the "Changed" note says; it works at any column count
        on that pair, not only `FNumBs` = 1. (2) The sum's own `FOutputBuffer`
        is the target, so `PlanOutputSlotsByLiveness` is unchanged; the comment
        on `PlanOpenCLResidualFusion` gives why that buffer is free when the
        linear runs. (3) A first build left `TNNetSum.WillOpenCL` false for a
        fused sum, so the parallel scheduler gave it to a CPU worker: 0.8B
        decode 119.7 against 183.4 tok/s (0.65 x; `TNNetSum` 62 us per forward
        in the `--profile` rows). `WillOpenCL` now returns true for it, so it
        stays on worker 0.
        Tests (Colab L4, qg-l4b): `TestInt4GemvResidualFusionOpenCLParity`
        (TestNeuralNumerical.pas; 256 wide, input -> RMSNorm -> int4 linear ->
        sum with the input -> int4 linear -> sum, 3 timed passes): switch off 6
        `cai_volume_sum` launches, on 0, 6 reduce launches, max|on - off| 0
        (max|off| 4.97), the host read of a fused linear returns false and is
        reported; with a second reader of the first linear 1 fusion planned and 3
        `cai_volume_sum` launches, max|on - off| 0.
        `TestQwen35ChatInt4OpenCLAgreement` case 'QG9 residual fusion':
        MaxRelDrift 0, 4/4, 16/16. Suites: cpu 4105 tests 0 failures 141 s;
        avx2 4105 / 1 134 s; opencl 4105 / 6 170 s; the same 7 known tests.
        `lazbuild -B ChatTerminal.lpi` exit 0. Real check, 0.8B `--int4 --gpu
        --greedy`, event profile: 520 -> 472 launches per decode step, 0
        `cai_volume_sum`, reduce exec 4.74 -> 4.89 us per launch.
        Speed (`tools/qg3_runs.py`, one binary, on = default against off =
        `NEURAL_OPENCL_FUSE_RESIDUAL=0`, interleaved, `--int4 --gpu --greedy`,
        18-token prompt, 256 tokens), decode tok/s min / median / max:
        0.8B, 10 runs per side: on 192.0 / 193.9 / 197.1, off 183.1 / 184.3 /
        188.2, 1.052 x (step 5.14 against 5.41 ms).
        4B, 3 runs: on 68.3 / 68.3 / 68.3, off 67.6 / 67.6 / 67.7, 1.010 x.
        Keep rule: 1.052 x and 1.010 x.
        For QG10 (derived, unverified): QG9 saved 0.27 ms for 48 launches on
        the 0.8B, 5.6 us per launch. QG10 removes per step (a) one
        `cai_activation` (SiLU) per GDN block and (b) one `cai_split_channels`
        and one `cai_activation` (sigmoid) per attention block: 18 + 12 = 30 on
        the 0.8B, 24 + 16 = 40 on the 4B. At 5.6 us that is 0.17 ms of 5.14 ms
        on the 0.8B, about 1.03 x, at the keep line and inside the run-to-run
        noise; on the 4B (bound by the GPU) the removed exec is about 0.2 ms of
        14.6 ms (P1 rows), about 1.01 x.
        Changed 2026-12-04, after the review of commit 1af0cf3c. (1) Wrong
        result fixed: `TNNetSum.AppendInputLayers` also lists the sum's
        `FPrevLayer` (the layer added before it, possibly an unrelated branch
        M), so with `ShareOpenCLOutputsByLiveness` the liveness plan could give
        the sum the slot of a layer H read only by M; the fused write landed
        there when the linear ran and H overwrote it. `PlanOpenCLResidualFusion`
        now fuses only when every input the sum lists is the linear or an
        ancestor of it (the residual among them). New case of
        `TestInt4GemvResidualFusionOpenCLParity` (the reviewer's net: Input; R,
        L linears; H after Input; M; S = Sum([L, R]); Sum([S, M]); sharing on):
        0 fusions planned and the result equal to the unfused one (max|diff| 0,
        max|off| 1.88). With the new check removed it fails: 1 fusion planned,
        max|diff| 2.32. (2) The fusion is opt-in per net: property
        `TNNet.FuseOpenCLResidualSums` (default false, read by the plan at
        `EnableOpenCL`; `NEURAL_OPENCL_FUSE_RESIDUAL=0` still turns it off). Its
        contract: no caller reads the output of a fused linear unless that layer
        is `OutputPinned` before `EnableOpenCL`, and no layer between the linear
        and its sum reads the sum's previous-pass output. Reason: callers that
        read an arbitrary layer (early-exit drafting and DoLa in
        neuraldecode.pas, `ComputeFromLayerOutput`, a partial `Compute`) would
        get the `FErrorProc` error. `TChatEngine.LoadModel` sets it on the main
        net only (the window and tail twins run the tiled grid, which never
        fuses). Checked in the chat path: `TChatEngine` and
        `TNNetStreamingDecoder` read only the last layer and `HiddenLayer`
        (the LM head's input, the final norm; the last layer with
        `--omit-lm-head`), and `StepForwardToHidden` stops at that layer; no
        chat code calls the early-exit or DoLa decoders; `--profile-sync` sets
        `LayerProfiling`, which turns the fusion off. So no fused linear is read
        there. (3) `TNNet.RegisterLayer` (every `AddLayer` / `AddLayerAfter`)
        drops the plan of a net that has one; no re-plan. Tests: the QG9 test
        sets the property; `TestQwen35ChatInt4OpenCLAgreement` asserts
        `OpenCLResidualFusionCount` > 0 on the chat net.
        Measured (Colab L4, qg-l4c, one binary, on = default against off =
        `NEURAL_OPENCL_FUSE_RESIDUAL=0`, interleaved, `--int4 --gpu --greedy`,
        18-token prompt, 256 tokens), decode tok/s min / median / max: 0.8B, 10
        runs per side: on 192.6 / 195.6 / 198.0, off 182.9 / 184.7 / 187.0,
        1.059 x (step 5.08 against 5.41 ms); 4B, 3 runs: on 67.5 / 67.6 / 67.6,
        off 67.1 / 67.2 / 67.2, 1.006 x. 0.8B reply of 96 tokens identical on
        and off, no error text. 'QG9 residual fusion': MaxRelDrift 0, 4/4,
        16/16. `lazbuild -B ChatTerminal.lpi` exit 0. Suites: cpu 4105 tests 0
        failures 140 s; avx2 4105 / 1 133 s; opencl 4105 / 6 169 s; the same 7
        known tests.
  - [x] QG10. The same mechanism for two more pairs. (a)
        `TNNetDepthwiseConv1D` + `TNNetSiLU` of the GDN branch:
        `cai_depthwise_conv1d_decode` (neural.cl:5337) takes an `ActFN`
        argument applied through `cai_fused_act` (opcode 4, the one
        `cai_gated_delta_net` uses for SiLU, 5544) and writes the SiLU
        layer's buffer (`TNNetDepthwiseConv1DCL.ComputeDecode`,
        neuralnetwork.pas:44562). (b) the output gate of an attention
        block, `TNNetSplitChannels` -> `TNNetSigmoid` ->
        `TNNetCellMulByCell` (neuralpretrained.pas:24645-24651):
        `cai_cell_mul` (4679) takes a channel offset, a row stride and an
        activation opcode for its B operand and reads the gate half
        straight from the q linear's buffer; the split and the sigmoid
        are planned out when the product is their only reader
        (`TNNetCellMulByCell.ComputeOpenCL`, 65403). Justified by the P1
        rows `cai_activation`, `cai_split_channels`, `cai_cell_mul`.
        Expected, unverified: 24 + 16 fewer launches per step on the 4B.
        Tests: `TestDepthwiseConv1DOpenCLParity` (81085) gains the fused
        decode case against conv then SiLU on the CPU;
        `TestQwen35StreamedDecodeOpenCLParity` (12503) with the switch on
        and off, and a launch count assert through the event profile.
        Measurement: decode tok/s. Depends on QG9.
        QG3 2026-12-03: build (the three rows together 3.6% / 1.7%).
        Done 2026-12-04: (a) built, measured, failed the keep rule, reverted;
        (b) not built. Launch counts first (Colab L4, qg-l4c, 0.8B `--int4
        --gpu --greedy`, 256 tokens, `--profile` with
        NEURAL_OPENCL_EVENT_PROFILE=1): per decode step 472 launches;
        `cai_activation` 24 (18 SiLU after the GDN conv, 6 gate sigmoids,
        4.37 us exec each), `cai_split_channels` 12 (6 gate splits, 6 query
        slices, 6.02 us), `cai_depthwise_conv1d_decode` 18, `cai_cell_mul` 6.
        So (a) removes 18 launches and (b) 12 (6 split + 6 sigmoid), as the
        QG9 note derived. Neither producer is an int4 linear: (a) fuses into
        the conv decode kernel, and (b)'s q linear has a second reader (the
        query slice), so the split-K reduce cannot take either.
        Built for (a): `cai_depthwise_conv1d_decode` argument 10 `FActFN`
        (`cai_fused_act` on the output); `TNNetDepthwiseConv1DCL.ComputeDecode`
        takes the opcode and a target buffer; the plan (QG9's, renamed
        `PlanOpenCLOutputFusion`, under `FuseOpenCLResidualSums`) links a
        `TNNetSwish` to its `FPrevLayer` when that is a `TNNetDepthwiseConv1D`
        read by it alone, not pinned, no previous-pass reader of the SiLU, every
        SiLU input the conv or an ancestor of it; the SiLU keeps its own buffer
        under `ShareOpenCLOutputsByLiveness` (otherwise the liveness plan gives
        it the conv's source slot, and the decode kernel's history work-items
        read FX rows the fused write overwrites); per forward: switch
        `NEURAL_OPENCL_FUSE_ACTIVATION`, no `LayerProfiling`, one queue, target
        not the source; the SiLU's `WillOpenCL` true when written.
        Tests (Colab L4): new `TestDepthwiseConv1DSiLUFusionOpenCLParity` OK
        (37 s): decode on against full CPU forward max|diff| 6.0e-8, on against
        off 0; switch off / LayerProfiling steps fall back (3 of 9
        `cai_activation` launches), host read of the fused conv reported, a
        second reader plans 0 fusions, shared outputs case on against off 0
        with 0 `cai_activation` launches. Event profile on the 0.8B: 472 -> 454
        launches per step, 0 SiLU launches; replies identical on and off.
        Speed (`tools/qg3_runs.py`, one binary, on against
        NEURAL_OPENCL_FUSE_ACTIVATION=0, interleaved, 18-token prompt, 256
        tokens), decode tok/s min / median / max: 0.8B, 10 runs: on 181.0 /
        195.6 / 200.3, off 172.9 / 192.4 / 196.5, 1.017 x (about 4.7 us per
        removed launch); 4B, 3 runs: on 68.4 / 68.5 / 68.5, off 68.2 / 68.4 /
        68.6, 1.001 x. Keep rule failed (1.017 x and 1.001 x); every code and
        test change reverted, the tree is at 7ab803ad again plus this note.
        (b) not built: at 4.7 us per launch its 12 launches add about 0.06 ms
        of 5.2 ms, so (a) + (b) is about 1.028 x on the 0.8B and about 1.00 x
        on the 4B, under the keep line on both; and it needs a three-layer
        plan (the split and the sigmoid skip, the q linear's buffer kept live
        until the product).
        Suites not run: the change was reverted to the committed tree.
  - [x] QG11. Private kernel handles with cached arguments for the helper
        kernels. A helper takes the net-wide handle of its kernel name,
        so it sets every argument on every launch; `TNNetKernelCL`
        (neuralnetwork.pas:42631) gets an option to clone a private
        handle through `CreateKernel`, and the helpers of the decode path
        (`TNNetTokenNormCL` 43584, `TNNetDepthwiseConv1DCL` 44562,
        `TNNetGatedDeltaNetCL` 44903, `TNNetGLUGateCL` 47291, the sum,
        concat, split and activation launches) set the arguments that
        change, as `BindSplitKInvariantArgs` does. Justified by P3: only
        when the host enqueue time is 10% of the step or more. Expected,
        unverified: about 6000 `clSetKernelArg` calls per step on the 4B
        become a few hundred; the cost of one call on the NVIDIA driver
        is not recorded here. Test: `TestOpenCLPrivateHelperKernels`
        (TestNeuralNumerical.pas): two RMSNorm layers of different widths
        in one net alternate for 5 forwards and match the CPU (a shared
        handle with cached arguments would fail it); existing parity
        tests unchanged. Measurement: decode tok/s and the P3 enqueue
        time. Depends on QG3.
        QG3 2026-12-03: build (host enqueue 72% / 35% of the step).
        Not built 2026-12-04: the skip rule says build (QG12 changed only
        the GDN kernel, not the host enqueue), but a measurement of the
        mechanism itself bounds its gain under 1%, far below the 1.03 x of
        the keep rule. Microbenchmark on the session (C program
        `/content/qg11/argbench.c`, NVIDIA L4 driver, one kernel with the 9
        arguments of `cai_activation`, 20000 launches of 1024 work-items,
        3 runs): `clSetKernelArg` 7.9 to 9.4 ns per call;
        `clEnqueueNDRangeKernel` with no argument set 4.30 to 4.42 us per
        launch; 9 arguments set to the same values, then the launch, 4.41
        to 4.48 us; 9 arguments with changing values (two buffers
        alternated, as a shared handle sees them), then the launch, 4.49 to
        4.55 us. So setting every argument costs at most 0.19 us per launch
        (largest difference to a no-argument run of the same process).
        Helper launches per decode step (every launch but the int4 pairs,
        which already cache their arguments, QG3 P1): 266 on the 0.8B, 354
        on the 4B. Upper bound of the saving (derived): 266 x 0.19 = 51 us
        of the 5.35 ms step (0.9%); 354 x 0.19 = 67 us of 15.86 ms (0.4%),
        and on the 4B the host runs about 2 ms ahead of the GPU (QG3 P1
        wait), so a host saving does not shorten its step. The launch call
        itself, about 4.4 us x 520 = 2.3 ms of the 3.86 ms host enqueue on
        the 0.8B (derived), goes down only with fewer launches (QG9, QG10).
        No code of QG11 is in the tree.
        Group (e), the GDN, which is also the prefill subtask.
  - [x] QG12. Shorter dependent chain in `cai_gated_delta_net`
        (neural.cl:5406). The work-group is 256 lanes per value head
        (`cLocalSize`, neuralnetwork.pas:44911); with 128 value columns
        half of the lanes idle in the delta rule, and each active lane
        runs the 128-row loop twice (5515, 5518-5524), reading the state
        from global memory both times (the comment at 5395-5397 says each
        element is read once). New launch shape: the first local
        dimension is the power of two that covers the larger head
        dimension (128 at the defaults), a second local dimension holds T
        slabs over the state rows (T a power of two, a slab of at most 32
        rows, the product at most 1024 and the kernel's work-group limit;
        the scratch check `csMaxHeadLocalFloats`, 84160, grows by T x
        value columns). Lane (e, s) sums its slab of S^T kn into `__local`
        memory, one barrier, every lane reads the column total, then
        updates its slab of the state from the values it kept in a fixed
        private array and writes its part of the read-out, reduced the
        same way. The token loop, the gates and the norm stay as they
        are. Switch `NEURAL_GDN_SLABS` (1 = today's shape). Justified by
        the P1 row `cai_gated_delta_net`, decode and prefill. Expected,
        unverified: at T = 8 a lane issues 16 dependent loads per token
        instead of 256 and each state element is read once; by the
        arithmetic above that is the
        largest prefill term at window 64 and about 1.8 ms of a 4B
        decode step, if the 300 ns of the attention design note carries
        over to this kernel and GPU. Test `TestGatedDeltaNetOpenCLSlabParity`
        beside `TestGatedDeltaNetOpenCLExtremeGates`
        (TestNeuralNumerical.pas:92444): 2 key heads, 4 value heads, 64 x
        32, a 9-token scan and 6 decode steps, T = 1, 2 and 4: within
        1e-5 x max|reference| of T = 1 and inside the CPU tolerance of
        the existing GDN OpenCL tests; `TestQwen35WindowedPrefillOpenCLParity`
        (11830) and the QG2 test on and off. Measurement: prefill tok/s
        at window 64 and decode tok/s. Depends on QG3.
        QG3 2026-12-03: build (decode 6.1% / 3.0%, window-64 prefill
        42.8% / 17.6%).
        Done 2026-12-04: kept (keep rule passed). New kernel
        `cai_gated_delta_net_slabs` in neural.cl beside
        `cai_gated_delta_net` (unchanged): local (L0, T), L0 the power of
        two >= the larger head dimension, global (L0, T x value heads).
        Lane (e, s) keeps rows [s*R, s*R+R) of state column e in a private
        array (R = ceil(Dk/T) <= `CAI_GDN_MAX_SLAB_ROWS` = 64) for the
        whole scan, so the state is read and written once per launch
        instead of twice per token; the T partials of S^T kn and of the
        read-out add up in local memory. Host: `TNNetGatedDeltaNetCL`
        creates a second handle, `SlabCount` picks T (auto: the fewest
        slabs of at most 64 rows, at least 2; falls back to T = 1, the old
        kernel, when the T is not a power of two, R > 64, L0 x T exceeds
        `KernelMaxWorkGroupSize` or the device limit, or the local memory
        does not fit), `Compute` launches the chosen shape. Switch
        `NEURAL_GDN_SLABS` / `GatedDeltaNetSlabs` / `SetGatedDeltaNetSlabs`
        (neuralopencl.pas; 0 = auto, 1 = old shape, n = ask for T = n); test
        hook `TNNetGatedDeltaNet.OpenCLScanSlabCount`.
        Differences from the plan. (1) The NVIDIA driver on the L4 gives
        both kernels `KernelMaxWorkGroupSize` 256 (the old one too), so at
        L0 = 128 only T = 2 runs; T = 4, 8, 16 fall back to T = 1. Hence a
        slab of 64 rows (not 32) and T = 2 (not 8) on both checkpoints. (2)
        The state stays in registers across all tokens of the launch (the
        plan reread it per token); the private array spills nothing
        (`KernelPrivateMemSize` 0). (3) A first build shared one inline body
        between both kernels: `cai_gated_delta_net` then took 651 instead of
        268 us per window launch (0.8B), so the old kernel is restored
        byte for byte and the slab kernel is a separate body (the q/k
        norm, gates and read-out are repeated). (4) The QG2 case uses a
        boolean pair local to the test (`GatedDeltaNetSlabsOn` /
        `SetGatedDeltaNetSlabsOn`: on = auto, off = 1).
        Tests (Colab L4, qg-l4b): `TestGatedDeltaNetOpenCLSlabParity` (2
        key heads, 4 value heads, 64 x 32, 9-token scan, 6 decode steps):
        T = 2 max|diff| vs T = 1 2.9e-7, T = 4 3.9e-7 (max|ref| 1.14, limit
        1.1e-5); max rel diff vs CPU <= 5.0e-7 (limit 1e-4).
        `TestQwen35ChatInt4OpenCLAgreement` case 'QG12 GDN slabs':
        MaxRelDrift 9.29e-7, 4/4, 16/16; the fixture's 8 x 8 heads take
        T = 2 (L0 = 8, 16 lanes), so the chat case runs the slab kernel
        (the drift is not 0). `TestQwen35WindowedPrefillOpenCLParity`,
        `TestGatedDeltaNetOpenCLExtremeGates`,
        `GatedDeltaNetDecodeResidentOpenCLParity`,
        `GatedDeltaNetWideHeadOpenCLParity` pass (they now run the slab
        kernel by default). `TestQwen35ChatProfileSyncReport` counted the
        row `cai_gated_delta_net`; it now sets the switch to auto and
        counts `cai_gated_delta_net_slabs` (before that change the opencl
        suite had 7 failures, this test the seventh). Suites: cpu 4103
        tests 0 failures 141 s; avx2 4103 / 1 135 s; opencl 4103 / 6 167 s;
        the same 7 known tests. `lazbuild -B ChatTerminal.lpi` exit 0.
        Speed (`tools/qg3_runs.py`, one binary, on = default against off =
        `NEURAL_GDN_SLABS=1`, interleaved, `--int4 --gpu --greedy`), tok/s
        min / median / max:
        0.8B prefill, 2015-token prompt, default window 64, 10 runs per
        side: on 2309.6 / 2326.9 / 2341.9, off 2122.2 / 2139.2 / 2147.1,
        1.088 x (TTFT 0.872 against 0.948 s).
        0.8B decode, 18-token prompt, 256 tokens, 10 runs: on 178.3 /
        182.5 / 185.5, off 181.2 / 183.7 / 187.0, 0.993 x.
        4B prefill, 3 runs: on 613.7 / 614.6 / 615.7, off 595.9 / 596.2 /
        596.6, 1.031 x (TTFT 3.293 against 3.394 s).
        4B decode, 3 runs: on 63.4 / 63.5 / 63.5, off 63.6 / 63.7 / 63.7,
        0.997 x.
        Keep rule on the prefill metric: 1.088 x and 1.031 x; decode at or
        above 0.99 x on both.
        GDN row of the QG1 event profile (`--profile`,
        `NEURAL_OPENCL_EVENT_PROFILE=1`, one run each), off -> on:
        0.8B window-64 prefill, 1098 launches: 294.9 -> 209.0 ms, 268.6 ->
        190.3 us per launch, share of kernel exec 39.4% -> 31.4%; 0.8B
        decode (`--prefill-window 0`, 256 steps, 18 launches per step):
        18.44 -> 15.77 us per launch, 6.0% -> 5.2%. 4B window-64 prefill,
        1464 launches: 464.7 -> 339.0 ms, 317.4 -> 231.6 us per launch,
        16.4% -> 12.4%; 4B decode (24 per step): 19.62 -> 20.17 us per
        launch, 2.9% -> 3.0% (slower by 0.55 us x 24 = 13 us per step).
        Not tried: splitting a head's columns over several work-groups
        (more work-groups than the 16 / 32 heads on 58 compute units),
        which needs the gated RMSNorm in a second launch.
        Changed 2026-12-04 (review of QG12): `TNNetGatedDeltaNetCL.SlabCount`
        returns T = 1 (the old kernel) for a requested T below 0 or above
        `csGatedDeltaNetMaxSlabs` = 64 before it multiplies; before,
        `NEURAL_GDN_SLABS=1073741824` made `Lanes` and `LocalFloats` wrap and
        the launch failed. 0 stays auto. No new test. Session check, 0.8B,
        `--int4 --gpu --greedy`, 24 tokens, `NEURAL_GDN_SLABS=1073741824`:
        runs, no error, decode 175.6 tok/s (auto: 174.2). Suites after the
        change: cpu 4103 tests 0 failures 141 s; avx2 4103 / 1 133 s;
        opencl 4103 / 6 168 s; the same 7 known tests.
        Group (b), bytes.
  - [x] QG13. Block scales stored as half in OpenCL memory. The block
        scales are 4 of the 20 bytes a kernel reads per 32 codes; as
        half they are 2 of 18. `PrepareForComputeInt4` (neuralopencl.pas:
        1588) uploads the FP32 scales to a temporary buffer and narrows
        them once with `cai_f32_to_half` (neural.cl:4081; the host has
        no half type, `csHalfSize`); `cai_dot_product_int4_splitk` (707),
        the QG7 kernels, `cai_codes_int4_body` (1660) and
        `cai_block_store_a` (1920) read them through `vload_half`.
        Results change: a Q4_0 tensor of a `.gguf` checkpoint stores its
        scales as half already and stays exact; a row the loader
        quantized gets each block scale rounded by at most 4.9e-4
        relative while the half is normal (scale 6.1e-5 to 65504); below
        that a subnormal half keeps fewer bits (about 2% near 1e-6), a
        block scale under 6e-8 becomes 0 and one above 65504 becomes inf
        (see "Changed 2026-12-04" below: such a layer now keeps FP32). Tolerance,
        stated instead of the general rule: kernel tests within 1e-3 x
        max|reference| of the FP32-scale path; `TestChatReducedPrecisionRealCheckpoint`
        (RP1) on the 0.8B, switch on against off, argmax equal at 32 of
        32 positions and `MaxRelDrift` <= 2e-3. Switch
        `NEURAL_INT4_HALF_SCALES`, default off while the subtask is
        measured. Decided 2026-11-30: the drift limit is the one stated
        here (32 of 32 argmax, `MaxRelDrift` <= 2e-3). When the limit and
        the keep rule both hold, `--experimental-fp16` turns the half
        scales on and the environment switch is removed, so one flag
        covers all half-precision storage in OpenCL memory and the
        default `--int4 --gpu` results stay equal to today's. When
        either fails, the change is reverted. Justified by P4: only when the LM head and
        the larger GEMVs run within 30% of one another in GB/s
        (bandwidth-bound). Expected, unverified: 10% fewer bytes per
        step, so at most 10% of the bandwidth-bound share. Tests:
        `TestInt4HalfScalesOpenCLParity` (the shapes of
        `TestInt4OpenCLParity` and `TestTiledGemmInt4OpenCLParity`, one
        row with a scale under 6e-8). Measurement: decode tok/s on the
        4B, prefill tok/s at window 64. Depends on QG7 and RP1.
        QG3 2026-12-03: build (4B GEMVs 169-207 GB/s against the LM head
        224 GB/s, within 25%).
        Done 2026-12-04: kept (keep rule and drift limit passed); now behind
        `--experimental-fp16` under `--int4`, the environment switch removed.
        Built: kernels `cai_dot_product_int4_splitk_hs` (a separate body, the
        FP32-scale kernel is unchanged), `cai_dot_product_int4_tiled_hs`,
        `_tiled_hs_splitk`, `_tiled_hs_block` (the inline bodies
        `cai_codes_int4_body` and `cai_block_load_a` take a compile-time
        `ScalesHalf` and read 4 scales with `vload_half4`).
        `PrepareForComputeInt4(..., pHalfScales)` uploads the FP32 scales to a
        staging buffer, narrows them once with `cai_f32_to_half` and waits
        (`Finish`, a borrower may ride another queue); `FHalfBlockScales`
        picks the `_hs` kernel names, follows the owner in `RetainCodesOf`
        and must match in `CanBorrowCodesKeepingBuffers`.
        `PrepareInt4DotCL` passes `TNNet.OpenCLFP16`; the chat engine no
        longer ignores `--experimental-fp16` under `--int4` (notice, `--help`,
        README row). Test hooks `TDotProductSharedKernel.HalfBlockScales`,
        `TNNetLayer.OpenCLHalfBlockScales`.
        Measured with the switch first built as `NEURAL_INT4_HALF_SCALES`
        (one binary, interleaved, `tools/qg3_runs.py`, `--int4 --gpu
        --greedy`; logs `/content/qg13/m/`), tok/s min / median / max:
        4B decode, 3 runs: off 63.8 / 63.9 / 63.9, on 68.1 / 68.1 / 68.3,
        1.066 x. 0.8B decode, 10 runs: off 182.5 / 185.2 / 187.4, on 181.9 /
        186.6 / 188.7, 1.007 x. Prefill, 2015-token prompt, default window
        64: 4B (3 runs) off 629.2 / 629.4 / 632.1, on 648.2 / 649.7 / 651.1,
        1.032 x; 0.8B (5 runs) off 2336.4 / 2347.3 / 2358.3, on 2336.4 /
        2350.1 / 2363.8, 1.001 x. After the switch became the flag, 4B decode
        (3 runs): no flag 63.3 / 63.5 / 63.6, `--experimental-fp16` 67.7 /
        68.1 / 68.2, 1.072 x.
        QG1 event profile (`--prefill-window 0`, 256 steps, one run each),
        int4 GEMV pass 1 per launch off -> on: 4B 75.01 -> 68.66 us (-8.5%;
        share of kernel exec 79.2% -> 77.8%, kernel exec per step 23.13 ->
        21.56 ms under event timing); 0.8B 24.74 -> 23.54 us. The reduce
        pass is unchanged (5.14 / 5.11 us).
        Results. `TestInt4HalfScalesOpenCLParity` (new, TestNeuralNumerical
        .pas): 11 pointwise shapes of `TestInt4OpenCLParity` /
        `TestTiledGemmInt4OpenCLParity`, every path (split-K pair, large and
        block grid, forced tiled K-split), half against FP32 scales max
        |diff| 1.3e-4 to 6.9e-4 at max|ref| 0.77 to 2.95 (at most 3.2e-4
        x max|ref|, limit 1e-3 x); the same tiled launch counts and lanes on
        both sides; row 1 has weights of about 1e-7 (block scale about
        1.25e-8), which half rounds to 0: that row equals the bias exactly
        under identity and ReLU. RP1 `TestChatReducedPrecisionRealCheckpoint`,
        `--int4 --gpu` against `--int4 --gpu --experimental-fp16`, 32
        positions, 128 tokens: 0.8B MaxRelDrift 0, argmax 32/32, free run
        128/128; 4B the same (0, 32/32, 128/128). Why 0: the loader's Q4_0
        scale is the block's extreme bf16 value divided by -8
        (`TNNetVolumeQuant4.QuantizeRow`), and a bf16 value / 8 fits a half
        exactly while it stays in the half normal range, so for these bf16
        checkpoints the narrowing loses nothing. QG2 case 'QG13 int4 half
        scales' (`['--experimental-fp16']` as the candidate flag) on the
        random FP32 fixture: MaxRelDrift 1.73e-3 (limit 2e-3), argmax 4/4,
        greedy reply 15 of 16 tokens equal.
        Differs from the plan: (1) the QG7 kernels do not exist (reverted).
        (2) the QG2 case checks the QG13 tolerance (drift <= 2e-3, argmax),
        not the general one; `AssertAgreement` got the optional arguments
        `MaxDrift` and `CheckReply`, and the reply is printed, not checked,
        because the fixture's reply differs at token 16 of 16. (3) the 3x3
        convolution shapes of `TestInt4OpenCLParity` are left out (same
        kernels, im2col B operand).
        Suites on the final tree (session, `run_suite_nocg.sh`): cpu 4104
        tests 0 failures 141 s; avx2 4104 / 1 133 s; opencl 4104 / 6 168 s;
        the same 7 known tests. `lazbuild -B ChatTerminal.lpi` exit 0.
        Changed 2026-12-04 (after review): half scales are on by default
        under `--int4 --gpu` and apply to a layer only when every block
        scale is exact in half, so results equal the FP32 scales.
        Review defects removed: (1) `--experimental-fp16` under `--int4` had
        set `TNNet.OpenCLFP16`, which turned on half activations in every
        layer left int8; (2) a scale outside the half normal range was
        narrowed silently. Built: `BlockScalesExactInHalf` (neuralopencl.pas;
        zero, or FP32 exponent 113..142 with the 13 low mantissa bits zero;
        half subnormals count as not exact, so the result does not depend
        on the device's denormal handling); `PrepareForComputeInt4` keeps
        FP32 scales unless it holds for all scales of the layer. Switch
        `NEURAL_INT4_HALF_SCALES` (0 = off) with `Int4HalfBlockScales` /
        `SetInt4HalfBlockScales`; `PrepareInt4DotCL` passes the switch, not
        `OpenCLFP16`. The chat engine code and texts of `--experimental-fp16`
        are as before 303d5f43 (ignored under `--int4`); a startup notice
        "[--int4 with --gpu: block scales stored as half in N of M int4
        layers ...]"; one sentence in the `--int4` row of the ChatTerminal
        README. Tool `tools/qg13_scale_check.py` lists the tensors with a
        block scale outside the half normal range.
        Counts (notice): 4B 169 of 169 layers half; 0.8B 126 of 127 (the
        one left FP32 is layer 0 `in_proj_qkv`: 448 of 196608 blocks have a
        scale under 2^-14, down to 1.5e-38). On the 4B only the visual
        tower's `linear_fc1` tensors have such blocks, and chat does not
        load them.
        Measured (one binary, interleaved, `tools/qg3_runs.py`, `--int4
        --gpu --greedy`, 256 tokens, on = default against
        `NEURAL_INT4_HALF_SCALES=0`; logs `/content/qg13b/`), decode tok/s
        min / median / max: 4B, 3 runs: off 63.5 / 63.6 / 63.7, on 68.0 /
        68.2 / 68.3, 1.072 x. 0.8B, 10 runs: off 178.7 / 180.3 / 185.1, on
        180.0 / 181.6 / 185.1, 1.007 x. Keep rule passed. The greedy reply
        (256 tokens) is identical in all 6 runs on the 4B and all 20 on the
        0.8B.
        Tests. `TestInt4HalfScalesOpenCLParity`: `BlockScalesExactInHalf` on
        15 bit patterns; the 11 shapes with bf16 weights and an all-zero row
        1: on reports half scales, off FP32, the same tiled launches and
        lanes, outputs equal (max |diff| = 0 required; the `_hs` kernels do
        the same float operations on the same values), the zero row equals
        the bias; then row 1 with a scale of about 1.25e-6 (subnormal
        range), 1.25e-8 and 1.25e5, on the split-K pair and the tiled
        kernels: on reports FP32 scales and equals off. QG2 case
        'QG13 int4 half scales' in the standard form
        (`@Int4HalfBlockScales`, `@SetInt4HalfBlockScales`, drift <= 1e-4,
        reply checked); the fixture's random FP32 weights give no exact
        scale, so the test rounds its copy of `tiny_qwen3_5_w32` to bf16
        (16 low bits cleared) and asserts through `OpenCLHalfBlockScales`
        that every linear of the net and the window twin has half scales;
        `AssertAgreement` lost `MaxDrift` / `CheckReply`. Results: the
        parity test max |diff| 0 on all 44 path comparisons; QG13 case
        MaxRelDrift 0, argmax 4/4, reply 16/16.
        Suites (session, `run_suite_nocg.sh`): opencl 4104 tests 6 failures
        168 s; cpu 4104 / 0 140 s; avx2 4104 / 1 133 s; the same 7 known
        tests. `lazbuild -B ChatTerminal.lpi` exit 0 (22.0 s).
        Group (d), prefill default.
  - [x] QG14. Default prefill window under `--gpu`. Today a prompt is
        prefilled one token per forward unless the user passes
        `--prefill-window` (neuralchatengine.pas:822); the recorded gain
        of a window on a 27B is 23.1 -> 79.5 tok/s at 64 (5957427b).
        With the QG3 numbers (prefill tok/s, twin build time, OpenCL
        bytes of the twins from `[stats]`), set the default for
        OpenCL runs of model types that can borrow weights
        (`PretrainedModelTypeCanBuildWeightTwin`, 2362). Decided
        2026-11-30: N = 64 (the recorded 27B run gives 3.4 x at 64 and
        only 12% more at 256, for four times the window). Build it when
        QG3 measures prefill tok/s at window 64 >= 1.5 x window 0 on
        both checkpoints on the L4; otherwise record the numbers and
        drop QG14. `LoadModel` (2220-2231, 2361) sets it
        when the flag was not given, `--prefill-window 0` keeps the
        single steps, the notice and the README row
        (examples/ChatTerminal/README.md:182) state the default. Test:
        `TestQwen35ChatInt4OpenCLAgreement` gains the no-flag case (the
        twin exists, reply equal to `--prefill-window 0`) and
        `TestQwen35ChatCheckpointFlagErrors` keeps its cases.
        Measurement: prefill tok/s of the 2000-token prompt without the
        flag, against QG3. Depends on QG3 (after QG12 if QG12 was built).
        QG3 2026-12-03: build (window 64 / window 0 = 9.15x / 8.19x).
        Done 2026-12-03: `DefaultChatOptions` sets `PrefillWindow` -1
        (not given). `LoadModel` now picks the OpenCL device before the
        build (it needs to know whether OpenCL is on; `EnableOpenCL` still
        runs after the build) and reads `model_type` there; with the flag
        not given, OpenCL on, `PretrainedModelTypeCanBuildWeightTwin` true
        and 64 below the context it sets `csDefaultPrefillWindowOpenCL` =
        64 and, unless `--prefill-tail-window T` was given, no tail twin
        (T = 1); otherwise 0. A notice states the default (or why there
        is none). `--prefill-window 0` keeps the single steps; an explicit
        N is unchanged. `--help` (`PrintChatOptionsHelp`, shared by
        ChatTerminal and ChatServer) and the two README rows
        (examples/ChatTerminal/README.md `--prefill-window`,
        `--prefill-tail-window`) state it; ChatServer sets nothing of its
        own. `tools/qg3_runs.py` now keeps stdout (`.out`) and reports
        TTFT.
        Differs from the plan: (1) no tail twin under the default. The
        first build kept the auto tail twin (16); the 18-token prompt then
        got slower on the 0.8B, TTFT 0.230 s against 0.169 s at
        `--prefill-window 0` (5 runs each; 17 tokens = 1 tail window + 1
        step, the tail twin's first forward costs about 60 ms), while
        `--prefill-window 64 --prefill-tail-window 1` took 0.113 s. On the
        2015-token prompt the tail twin gained nothing on the 0.8B (3 runs:
        2129.0 tok/s without, 2115.5 with) and cost 2.5 s of twin build,
        296 MiB of OpenCL memory and 349 MB of host memory. (2) no test
        added (owner's instruction). Test run: `RunTestsCL` with a
        temporary line (session copy only, removed) that printed each
        default-window hit: 0 hits in 4102 tests, so no existing test
        builds a twin because of the default (the GPU engine tests use
        `--ctx` 32 or below 64, or `--cpu`).
        Suites on the final tree (session, `run_suite_nocg.sh`): cpu 4102
        tests 0 failures 141 s; avx2 4102 / 1 (the known
        `TestStreamingDecoderT5AndALiBiCacheModes`) 133 s; opencl 4102 / 6
        (the 6 known) 168 s. `lazbuild -B ChatTerminal.lpi` exit 0.
        Measurements, final binary, `--int4 --gpu --greedy`, interleaved
        (`tools/qg3_runs.py`, logs `/content/qg14/b/`); 2015-token prompt,
        16 new tokens; median (min-max):

        | Checkpoint, side | runs | prefill tok/s | TTFT s |
        | --- | --- | --- | --- |
        | 0.8B no flag (default) | 5 | 2126.7 (2117.8-2133.5) | 0.953 (0.950-0.957) |
        | 0.8B `--prefill-window 0` | 5 | 237.8 (233.3-238.1) | 8.477 (8.466-8.640) |
        | 0.8B `--prefill-window 64` (tail 16) | 5 | 2120.0 (2100.1-2126.7) | 0.955 (0.953-0.965) |
        | 4B no flag (default) | 3 | 587.5 (582.4-592.2) | 3.444 (3.418-3.474) |
        | 4B `--prefill-window 0` | 3 | 73.0 (72.3-73.1) | 27.620 (27.549-27.865) |
        | 4B `--prefill-window 64` (tail 16) | 3 | 598.2 (597.6-605.5) | 3.383 (3.342-3.386) |

        Default against window 0: 8.94 x (0.8B), 8.05 x (4B) prefill
        tok/s; TTFT 8.48 -> 0.95 s and 27.62 -> 3.44 s. Default against
        explicit 64: 1.003 x (0.8B), 0.982 x (4B: the 31-token leftover
        goes as 31 single steps instead of 1 tail window + 15, +61 ms).
        18-token prompt, 256 new tokens: 0.8B TTFT 0.114 s (0.111-0.118)
        default against 0.168 s (0.167-0.172) window 0, decode 183.7
        against 181.1 tok/s (5 runs); 4B 0.299 s against 0.433 s, decode
        63.0 against 62.9 tok/s (3 runs). Both sides feed the 17 tokens as
        single steps on the width-1 net, so the faster default is not
        explained here (not traced). Greedy reply text: identical, default
        against window 0, on both checkpoints, in every run of the
        2015-token prompt (16 tokens), one run of 128 tokens, and every
        run of the 18-token prompt (256 tokens).
        Cost of the twin (read from the notices and `nvidia-smi` peak of
        the whole device, one run each): build 2.3 s (0.8B; model load
        3.4 s, GPU upload 1.5 s) and 5.4-5.8 s (4B; load 13.7 s, upload
        3.9 s), so the 4B load grows by about 5.5 s; host memory of the
        twin 618.7 MB (0.8B), 1536.2 MB (4B); OpenCL peak 1756 against
        1188 MiB (0.8B, +568) and 5722 against 4232 MiB (4B, +1490), far
        under the L4's 22.03 GiB.
        Review 2026-12-03: fixed (1) the load notice, `--help` and the two
        README rows no longer say the twin "costs its activations only":
        they name its activations, its second KV cache for the whole
        context and the `SwitchTo` copy; (2) `--prefill-tail-window T` with
        T >= 64 under the default window now says 64 is the default under
        `--gpu` and to pass `--prefill-window N` above T (checked on the
        session); (3) the `csDefaultPrefillWindowOpenCL` comment lost its
        numbers; (4) tools/qg3_profile.sh: `--prefill-window 0` on the
        `dec_*` runs, `NEURAL_QG3=1` removed; (5)
        `TestChatReducedPrecisionRealCheckpoint` puts `--prefill-window 0`
        after `--ctx 512` on both sides. Suites (session): cpu 4102 / 0
        143 s, avx2 4102 / 1 133 s, opencl 4102 / 6 167 s (the 7 known);
        `lazbuild -B ChatTerminal.lpi` exit 0.
        Measured, `--int4 --gpu --greedy --stats`, default against
        `--prefill-window 0`, interleaved, 3 runs per side, all runs within
        1% of each other (medians):
        Qwen2.5-1.5B-Instruct (pure attention, 28 KV layers, default
        context 32768): host peak RSS 3602 against 2236 MB (+1366); twins
        899.5 MB (notice); OpenCL peak (`nvidia-smi`) 2906 against 1928 MiB
        (+978); load 5.8 s + twin 3.3 s + upload 2.0 s against 5.8 + 1.9 s;
        2018-token prompt prefill 1332.2 against 140.5 tok/s, TTFT 1.522
        against 14.363 s.
        Second turn of 118 new tokens after a first turn of 6056 prompt
        tokens + 16 reply tokens (ChatTerminal REPL fed on stdin): 1.5B
        TTFT 0.692 against 0.961 s (live-cache resume, 6071 reused; peak
        OpenCL 3022 against 1932 MiB); Qwen3.5-4B (5811-token first turn,
        5826 reused, checkpoint resume) 1.181 against 1.747 s, peak RSS
        6832 against 5866 MB, OpenCL 5776 against 4336 MiB. The default
        stays faster on the second turn on both checkpoints.
      Result of the entry, measured 2026-12-04 (Colab L4, session qg-l4c;
      tree of commit 24391155, QG6 removed, so the tree equals that commit;
      `lazbuild -B ChatTerminal.lpi`; `tools/qg3_runs.py`, the two sides
      interleaved round by round in the same hour; logs
      `/content/qg6/close/`). Flags of both sides: `--int4 --gpu --greedy`.
      Side "all on": the defaults (prefill window 64, QG12 GDN slabs, QG13
      half block scales, QG9 residual fusion). Side "all off":
      `--prefill-window 0` and `NEURAL_GDN_SLABS=1`
      `NEURAL_INT4_HALF_SCALES=0` `NEURAL_OPENCL_FUSE_RESIDUAL=0` (checked in
      the code: an explicit 0 keeps one token per forward and no twin is
      built; slabs 1 = the old kernel; the notice printed "half in 0 of 127 /
      169 int4 layers"; the fusion switch tests `<> '0'`). QG6 left no
      switch. Decode: the 18-token prompt, 256 new tokens; prefill and TTFT:
      the 2015-token prompt of `tools/qg3_prompt.py`, 16 new tokens. Values
      min / median / max; ratio = median on / median off (for TTFT, off / on).

      | 0.8B | runs per side | all on | all off | ratio |
      | --- | --- | --- | --- | --- |
      | decode tok/s | 10 | 183.5 / 188.4 / 197.8 | 171.5 / 181.8 / 185.1 | 1.036 x |
      | prefill tok/s, 2015 tokens | 5 | 2341.9 / 2363.8 / 2391.9 | 213.8 / 230.7 / 233.7 | 10.25 x |
      | TTFT s, 2015 tokens | 5 | 0.848 / 0.858 / 0.866 | 8.623 / 8.737 / 9.429 | 10.18 x |
      | TTFT s, 18 tokens (decode runs) | 10 | 0.108 / 0.113 / 0.118 | 0.166 / 0.169 / 0.179 | 1.50 x |
      | peak host RSS MB, 2015 tokens | 1 | 2322.8 | 1588.5 | +734.3 MB |
      | peak GPU memory MiB, 2015 tokens | 1 | 1688 | 1188 | +500 MiB |

      | 4B | runs per side | all on | all off | ratio |
      | --- | --- | --- | --- | --- |
      | decode tok/s | 3 | 68.3 / 68.5 / 68.7 | 63.7 / 63.7 / 63.8 | 1.075 x |
      | prefill tok/s, 2015 tokens | 3 | 650.9 / 653.3 / 653.5 | 73.0 / 73.1 / 73.3 | 8.94 x |
      | TTFT s, 2015 tokens | 3 | 3.097 / 3.098 / 3.109 | 27.509 / 27.566 / 27.594 | 8.90 x |
      | TTFT s, 18 tokens (decode runs) | 3 | 0.281 / 0.283 / 0.283 | 0.432 / 0.432 / 0.439 | 1.53 x |
      | peak host RSS MB, 2015 tokens | 1 | 6673.9 | 5728.3 | +945.6 MB |
      | peak GPU memory MiB, 2015 tokens | 1 | 5412 | 4232 | +1180 MiB |

      Memory: one extra run per side per checkpoint (2015-token prompt, 16
      tokens); host RSS = `ru_maxrss` of the child process, GPU = the largest
      `nvidia-smi` "memory used" of the whole device, sampled every 0.2 s.
      The extra memory of "all on" is the width-64 twin (QG14). Reply text
      (the stdout lines after the `[sampling:` notice): identical in all
      runs of both sides, per checkpoint and prompt (0.8B: 20 of 20 decode
      runs, 10 of 10 prefill runs; 4B: 6 of 6 and 6 of 6).
      Considered and left out:
      - Half B operand for the int4 kernels: FH4 and FH5 of the entry
        "`--experimental-fp16` finished". By bytes it should matter less
        for a GEMV than for a GEMM (one B column of `FSize` floats, read
        by every row, stays in the cache); FH8 measures it.
      - Row-major copy of the codes for a GEMV with one work-group per
        row: a second copy of the weights in OpenCL memory, or new tiled
        kernels for the other layout.
      - One projection for in_proj_qkv + in_proj_zba, or for q + k + v
        (same source, one GEMV instead of two or three): changes the
        graph the builder makes, the loaders and the weight borrowing,
        for one launch per block after QG7.
      - `TNNetSwiGLU` folded into the B staging of the down linear: every
        work-group would recompute the gate; revisit only if P1 shows
        `cai_glu_gate` above the skip threshold after QG9.
      - Argmax, top-k or softmax of the logits in OpenCL memory
        (`TNNet.KeepLastOutputOnOpenCL` exists, neuralnetwork.pas:25766):
        the download is 0.99 MB per step, and the existing selection
        kernels are one serial work-item per token (`cai_topk_values`,
        `cai_token_max_score`); a split argmax kernel is worth planning
        only if P2 and P3 show the download plus the host phases above
        the skip threshold.
      - Host sampler work (softmax over the whole vocabulary before a
        top-k or top-p sampler): CPU code, outside this entry; P3 gives
        the number that would justify its own entry.
      - Chunked (parallel over tokens) gated delta rule for prefill:
        item "`TNNetDeltaNet`, `TNNetGatedLinearAttention`, ..." of
        section "OpenCL forward coverage" and the chunked forward tasks
        it waits for; QG12 is the cheaper step and QG3 after QG12 says
        whether the scan is still the largest prefill term.
      - Weights in fewer bits, pruning, distillation, a smaller LM head:
        need training or change results beyond any tolerance here.
      - Larger tiled GEMM tiles, FP32-weight kernels, the MoE banks
        (`qwen3_5_moe`): not on the path of a dense qwen3_5 checkpoint
        under `--int4`, or already swept by P5.
      Open questions: the real dimensions of the two checkpoints (P6);
      the memory bandwidth of the L4 and the cost of one launch and of
      one `clSetKernelArg` on its OpenCL driver (P1, P3, P4); whether
      that driver accepts 1024-lane two-dimensional work-groups for QG7
      and QG12 (`KernelMaxWorkGroupSize` decides at run time; the pair
      and T = 1 are the fallbacks); whether `Qwen/Qwen3.5-4B` is ungated
      under that name. The default N of QG14 (64) and the drift limit of
      QG13 (2e-3) were decided on 2026-11-30 and are stated in those
      subtasks.

## Suspected defects

Reported on 2026-11-30 by the planning agents that wrote the high priority
entries. The agents read code only: no agent ran a test or a program, and the
file:line values are the agents' and were not re-checked. Each item names the
subtask that settles it.

Suspected, unconfirmed:

- [ ] Qwen2 q/k rows from a llama.cpp `.gguf`. `BuildFromGGUFEx`
      (neuralpretrained.pas:25797) calls `RegisterRowDeinterleave` on the q/k
      rows and biases of "qwen2", and `SaveLlamaToGGUFEx` permutes them on
      write, so `TestBuildFromGGUFQwen2RoundTrip` passes either way. If
      llama.cpp's converter permutes q/k rows only for "llama", a real Qwen2.5
      `.gguf` loads with scrambled q/k rows. Unconfirmed because no GGUF test
      reads a file llama.cpp wrote. Settled by GA5.
- [ ] Half overflow in the split-K partials. `cai_dot_product_int8_splitk_h`
      (neural.cl) stores raw slab sums as half. By arithmetic a sum can exceed
      65504 and become infinite when activations are large (about |b| > 4
      with same-sign terms at the smallest slab). Settled by FH2, which writes
      the test first.
- [ ] `LoadFromGGUF` "llama" tokenizer path. neuralhftokenizer.pas:3083 sets
      `FUnigram := true` for every "llama" file. llama.cpp writes "llama" for
      SentencePiece BPE vocabularies (TinyLlama, Mistral, Gemma), so their ids
      may differ from the ids `LoadSentencePieceModel` gives. Settled by GA4
      and GA5.
- [ ] YaRN attention scale in the DeepSeek builder.
      `BuildDeepSeekV2FromSafeTensorsWithConfig` (neuralpretrained.pas:66300)
      uses the plain 1/sqrt(dn+dr) scale; the installed transformers reference
      multiplies it by `yarn_get_mscale(factor, mscale_all_dim)^2`. For
      V2-Lite (recalled: factor 40, `mscale_all_dim` 0.707) the attention
      logits would be 1.59 times too small. The YaRN fixture (2026-06-13) is
      older than the installed transformers (2026-09-23), so the passing test
      may reflect older reference behaviour. Settled by DV1.
- [ ] DebertaReranker and Rerank on a real `tokenizer.json`. The transformers
      converter emits a `Precompiled` normalizer and a `WhitespaceSplit`
      pre-tokenizer for these tokenizers, and `TNeuralHFTokenizer` raises on
      both, so the two examples may raise on a real checkpoint. Inferred from
      the converter source, not observed. Settled by PC6.
- [ ] Idle lanes in `cai_gated_delta_net`. The comment at neural.cl:5395-5397
      says the kernel reads each state element once per token; the code at
      5515 and 5521 reads it twice, and with 256 lanes and 128 value columns
      half the lanes idle in the delta rule. The result is correct; the cost
      is speed. Unconfirmed on a GPU. Settled by QG3 and QG12.

Confirmed by reading the code, not reproduced by a run:

- [ ] `TNNet.CreateLayer` drops the no-renormalize flag of `TNNetTopKGate`.
      neuralnetwork.pas:146792 and 147257 call `TNNetTopKGate.Create(St[0])`
      and ignore `St[1]`. A saved DeepSeek-V2 net (`norm_topk_prob=false`)
      reloads with renormalizing routing gates and gives different logits.
      `TestTopKGateLoadFromString` covers the default only. Fixed by DV2.
- [ ] `Replace` normalizer with a regex. In `AddNormalizer`
      (neuralhftokenizer.pas) any `{"Regex": ...}` pattern other than `\s+`
      takes the literal branch with an empty pattern: it replaces nothing and
      reports no error. Fixed by PC3, which makes it raise.
- [ ] `LoadSentencePieceModel` ignores `remove_extra_whitespaces`. Repeated,
      leading or trailing spaces give wrong ids. Fixed by PC5.
- [ ] The Whisper builder loads only `DecSeqLen` decoder position rows. A
      width-1 Whisper decoder would read past the position table at any
      position above 0. No program builds a width-1 Whisper decoder today.
      Fixed by WT3.
- [ ] `TNNetGGUFReader` does not decode BF16. `GGMLTypeName` names the dtype
      and `LoadTensorFlat` raises on it. Recorded in the state-of-code list of
      GGUF Feature A; no subtask adds the decode.
- [ ] int8 input uses one scale for the whole input volume. The codes of one
      token depend on which other tokens share its prefill window. Fixed by
      IA2 (one scale per token for pointwise layers).
- [ ] The help text, notice and README row of `--experimental-int8-input` say
      that layers other than convolutions still run int8 x FP32. Every linear
      of the Llama, GPT-2 and Mamba builders is a `TNNetPointwiseConvLinear`,
      a `TNNetConvolution` descendant, and already takes the int8 x int8 path
      under `--cpu` (commit 371ac134 records 169 such layers on Qwen3.5-4B).
      Fixed by IA1, which adds the test.
- [ ] `TNNetRoPECL.Rotate` (neuralnetwork.pas:47058-47065) copies and uploads
      the theta table on every call. The result is correct; the cost is 16
      enqueued writes per decoded token on qwen3_5. Fixed by QG5.
- [ ] ChatTerminal `--profile` prints `LayerClassTimingReport` without
      `LayerProfiling`, so all OpenCL kernel time lands in one "OpenCL queue
      drain" line. Fixed by QG1.

Measured on 2026-12-03, Colab NVIDIA L4, tree before any QG change (the OpenCL
suite had run only on PoCL before). The tests fail there; whether the limit or
the code is wrong is not examined:

- [ ] opencl, `TestRoPEOpenCLExtremeInputs`: RoPE at position 32760, max
      |diff| 1.899e-3 against a limit of 1e-4 (19 times the limit).
- [ ] opencl, `TestTiledGemmInt8OpenCLParity`: case "TiledGemmInt8 fp16 64
      col 1003x130 relu bias", max |diff| 4.959e-4, limit 1.810e-4.
- [ ] opencl, `FusedSDPAFlashCausalOpenCLParity`: causal L=1000 T=16, max
      |diff| 3.07e-5, limit 1e-5.
- [ ] opencl, `FusedSDPANonCausalOpenCLParity`: non-causal Hq=2 Hkv=2 Dk=16
      L=20 T=60, resident, max |diff| 2.298e-4, limit 1.998e-4.
- [ ] opencl, `TestActivationOpenCLExtremeInputs`: Sin at scale 1000, max
      relative diff 1.276e-4, limit 1e-4.
- [ ] opencl, `TestBicubicUpsampleBackwardOpenCLParity`: max |diff|
      1.4305e-6, limit 1e-6.
- [ ] avx2, `TestStreamingDecoderT5AndALiBiCacheModes`: "T5 FP32 width 1"
      expects exactly 0 and gets 6.7055e-8.
- [ ] `tests/run_suite_capped.sh` cannot run on a Colab session:
      `systemd-run --user --scope` fails there ("Failed to connect to bus").
      The QG agents use a session-only copy without the cgroup cap.
- [ ] `TNNetLayer.RunProfiled` (neuralnetwork.pas, about line 155642): most
      group totals of `--profile-sync` print as whole milliseconds (19.00,
      214.00 ms), so the layer timer appears to tick in milliseconds.
      Reported by the QG1 agent, not examined.

## Bugs

- [x] Done in 8ae769da (`TNNetDeformableConv` overrides `WinogradEnabled` to
      false and ignores `EnableWinograd`; saved format unchanged) and b0f22446
      (it refuses the chunk path). Latent trap: `TNNetDeformableConv`
      packs has-mask (bit 0), Dilation-1 and WeightGroups-1 into `FStruct[7]`,
      but the inherited `TNNetConvolution.WinogradEligible` reads
      `FStruct[7] = 1` as "Winograd on", so a 3x3 / stride 1 / dilation 1
      deformable layer with a mask source looks Winograd-eligible to inherited
      code. Inherited consumers: `ChunkEligible`, `ShouldOpenCLIm2Col`,
      `ShouldOpenCLImplicitConv`, `ComputeOpenCL` and `CanShareOpenCLOutput`;
      the deformable layer overrides only the last (to false). Check whether
      the inherited `ChunkEligible` can route a deformable layer into the
      plain conv chunk path at all. Options: override `WinogradEligible` (and
      `ChunkEligible`) to false in `TNNetDeformableConv`, or move the packed
      field to a free slot.
- [ ] Possible trap (not changed, awaits user decision): `TVolume.Copy`
      (neural/neuralvolume.pas) calls `ReSize` only when `Size` differs,
      so copying a 2048x512x1 volume into a 1024x1024x1 one keeps the
      destination's 1024x1024 shape. `PasteInpaintCrop` (ecd33dfb) resizes its
      destination first to avoid it. Options: compare SizeX/SizeY/Depth there
      (cheap, but a hot call), or a separate `CopyWithShape`; audit callers that
      rely on the current behaviour before changing it.

- [ ] Possible trap (not changed, awaits user decision; found during fcfbfa66):
      FPC's `genrand_MT19937` reseeds when `RandSeed <> OldRandSeed`, then sets
      `RandSeed := not RandSeed` and stores that as `OldRandSeed`. Code that saves
      `RandSeed` and restores it afterwards (about 40 sites in neural/) restores a value equal to `OldRandSeed`, so the next draw
      CONTINUES the old Mersenne Twister state instead of replaying the seed;
      "same seed" noise can then differ by call order (it broke
      `TestQwenImage21Img2ImgKeepLoaded` once). Options: restore with `RandSeed :=
      Saved` followed by an explicit reseed, or a private seeded generator for
      latent noise. Audit the call sites first. `RestartRandSeed(Seed)`
      (neuralvolume.pas, 37b3922a) forces the reseed and
      `MakeInitialLatents` uses it; the other save/restore sites in neural/
      are unchanged and could switch to it.
- [ ] Possible defect (not fixed, awaits user decision): dense `TNNetSpectralNorm`
      (neural/neuralnetwork.pas) keeps the inherited FC weight delta
      (gradient w.r.t. w_eff) without the 1/sigma factor its conv sibling now
      applies; its declaration comment calls this intended, but dL/dW =
      (1/sigma) dL/dw_eff under the same constant-sigma rule.
- Moved to "High priority tasks" at the top of this file: SentencePiece `precompiled_charsmap` (PC1-PC7).

## Web UI (`webui/`) — open defects and untested paths

Recorded on 2026-12-14, at the end of the work that added `webui/` (commits
4e2af55f to a9c76329). The read-only review agents found these by reading
code; file:line values are the agents' and were not re-checked unless an item
says so. Every web UI check so far used tiny random-weight fixtures behind a
local stand-in for huggingface.co: no real checkpoint was downloaded, loaded
or run by `WebUIServer`, and the full `tests/RunTests` was not run.

### Defects in `neural/` found during the web UI work

- [ ] MusicGen guidance silently off. `TMusicGenModel.GenerateEx`
      (neuralpretrained.pas, about 41657-41693): with guidance above 1,
      `UseCache = false` and `TopK > 0`, the sampled path never blends the
      unconditional logits. Confirmed by reading; predates the web UI. The web
      UI keeps the KV cache on and never reaches it; `MusicGenText --no-cache`
      does.
- [ ] `TMusicGenModel.EnsureStepDecoder` (neuralpretrained.pas, about
      41142-41150; the unconditional twin likewise) assigns `FStepDecoder`
      before `CopyWeights`. An exception there (out of memory) leaves a twin
      with zero weights that later calls reuse silently.
      `TMusicGenSession.LoadTextEncoder` (neuralmusicgensession.pas, about
      462-466) sets `FTextEncoderTokenCount` before `EnableOpenCL`. Fix: build
      into a local variable and assign last.
- [ ] `THubFetcher` (neuralhfhub.pas) does not detect a truncated body when
      the server sends no `Content-Length`. Predates the web UI.
- [ ] `THubFetcher` sends the Authorization token to the redirect (CDN) host
      as well. Predates the web UI. `HubCreateClient`
      (`neural/neuralhfhub.pas` 536-550) adds `Authorization: Bearer
      <HF_TOKEN>` with `AllowRedirect := True`, and `fphttpclient` keeps that
      header on every redirect, to any host and scheme; the download GET in
      `THubFetcher.FetchToPath` (686) and the web UI's Hub checks use that
      client. Checked again 2026-12-14.
- [ ] `THubFetcher` has no byte-range resume: an interrupted download deletes
      `<file>.part` and restarts that file from byte 0 (a 3.4 GB UNet stopped
      at 90% starts over). The page says so ("the file in progress starts
      again").
- [ ] `TChatEngine.LoadModel` has no cancel point: Stop during a chat load,
      and Ctrl+C during a load, wait until the load ends.
- [ ] `TQwenImage21VaeDecoder.Create` opens a single-file VAE only. If a
      Qwen-Image repository shards `vae/`, the load fails. Unconfirmed for the
      real `Qwen/Qwen-Image-2.1` layout.

### Performance and memory (need a run with real checkpoints)

- [ ] `TMusicGenSession` re-reads the T5 encoder and the MusicGen decoder from
      disk whenever the prompt's token count or the clip length changes
      (neuralmusicgensession.pas, about 452 and 498): both nets are built for
      an exact token count, so almost every new prompt pays it, roughly 3 GB
      read for `musicgen-small`. `BuildT5FromSafeTensors` also builds and
      frees the T5 decoder each time. Not measured. Options: rebuild the
      structure and copy weights from the net in memory, or keep the weight
      volumes and rebind them.
      Measured 2026-12-14 (Colab L4, OpenCL): two 5 s clips on one server,
      "calm piano" then "fast drums" (same length, other seed). The first
      took 79.9 s with 30.5 s of load; the second 84.1 s, of which 34.2 s
      went to the phases "Reading the T5 text encoder" and "Reading the
      MusicGen decoder", so the second request saved nothing.
- [ ] `ram_bytes` in the catalogue (`webui/catalogue/<task>/<group>.json`) is unmeasured. Stable Diffusion
      1.5 carries the size of its FP32 weights (4266665305, a lower bound;
      the page says "at least about"). Qwen-Image 2.1 carries 13600000000,
      from the 12.7 GB measured in `examples/QwenImage/README.md` with int4,
      OpenCL and 12 threads; a CPU-only peak was never measured. The six chat
      and speech figures (2.5e9, 7e9, 14e9, 7.5e9, 5e9, 0.7e9) have no
      recorded source. Music's need is unknown: with guidance on, the decoder
      weights are held up to three times, plus T5 and EnCodec. Measure peak
      RSS per entry and replace the figures.
- [ ] The web UI loads Stable Diffusion with `LoadComponents` in FP32 and keeps
      every component (about 4.2 GB of weights plus activations). On a 4 GB
      machine Generate most likely swaps heavily or the kernel kills
      `WebUIServer`; the page asks "Try anyway" first. Owner decision: a
      build-per-stage mode and/or `UNetInt8` for low-memory machines.
      Since 2026-12-14 the web UI sets `UNetInt8` and `TextEncoderInt8`
      (owner's decision); the VAE decoder stays FP32. After the 2026-12-15
      fix the 256 x 256 peak fell from 17.03 to 7.23 GB (which stage sets it
      now was not identified; see "Stable Diffusion 1.5 at 512 x 512" under
      "Found with real models").
- [ ] PNG output is 16 bits per channel (`TFPWriterPNG.WordSized` defaults to
      true in FPC 3.2.2), which doubles every image file. Owner decision:
      `WordSized := false` in `SaveImageFromVolumeIntoPNGFile` changes the
      bytes, not the pixels, of every `.png` the library writes.
- [ ] `FolderByteCount` over a large hub cache (called by
      `TWebUICheckpointCatalogue.RescanAll`, `webui/server/uwebuicheckpoints.pas`
      about 3237) may make `GET /api/checkpoint-states` slower than the page's
      10 s timeout. Not measured. (The list endpoint `GET /api/checkpoints` was
      removed; the page reads `GET /api/catalogue` once and the states apart.)

### Defects and limits in `webui/`

- [ ] Static-file containment (`uwebuihttp.pas`) does not resolve symbolic
      links: a link inside the client folder or `<data-dir>/outputs/` is
      served. No request can create one.
- [ ] With `--host 0.0.0.0`, a browser that uses the machine's LAN address
      gets 403: the Host check accepts only the loopback names and the literal
      `--host` value.
- [ ] A reply body over 2 GiB is refused (`Content-Length` is an Integer in
      fcl-web 3.2.2).
- [ ] A non-streamed chat reply notices a closed connection only when the
      generation has finished.
- [ ] Chat: if another browser tab deletes the conversation this tab is
      streaming into, later saves bring it back. With `reasoning` true, text
      shows as the answer until `</think>` arrives.
- [ ] Chat asks the memory question on Send only, not on regenerate or edit.
- [ ] Music has no "Reuse settings" action (Image has one); `info.seed` and the
      settings are stored with each clip.
- [ ] Qwen-Image phase line can say "OpenCL on ..." when arming later fails:
      arming happens per image and a failure only writes to stdout.
- [ ] A queued job shows as "generating" with "Starts after ...", because
      whether it needs a load is known only when it runs.
- [ ] The vendored libraries reference source maps that are not shipped
      (developer-tools noise only; removing the references would change the
      sha256 values recorded in `webui/client/vendor/VENDORED.md`).

### Structure (rules 3, 4 and 5 of the coding guide)

- [ ] `uwebuicheckpoints.pas` knows every feature: Kokoro voice naming, music
      limits and defaults, image families and geometry. Move them into
      `uwebuispeech`, `uwebuimusic` and `uwebuiimage` behind a per-family hook
      that a feature registers.
- [ ] The OpenCL "select a device and describe it" block exists in
      `uwebuiimage.pas` (about 316-342), `neuralmusicgensession.pas` (about
      336-360) and `neuralkokorosession.pas`. One helper in `neural/`.
- [ ] `neuralpretrained.pas` (about 19208 and 119872) keeps its own list of
      shard-index suffixes and weight layouts; `neuralhfhub.pas` now exports
      `HubModelWeightLayouts`, `HubIsShardIndexName` and `HubIndexShardPaths`.

### Licences

- [ ] `facebook/encodec_32khz`, which the `musicgen-small` entry downloads,
      states no licence on its huggingface.co page (read 2026-12-14).
- [ ] The list of uses that CreativeML OpenRAIL-M forbids was not read from
      the licence page; the page shows only "harmful or illegal uses are
      forbidden". Owner decision: whether outputs made with the
      non-commercial models (Qwen2.5 3B, MusicGen Small, Qwen-Image 2.1) need
      a note of their own.

### Found with real models (Colab L4, 2026-12-14)

Measured with `WebUIServer` built from this tree on a Google Colab VM: NVIDIA
L4 (23 GB), 12 threads, 53 GB of RAM, OpenCL on "NVIDIA CUDA / NVIDIA L4".
Chat runs used the page defaults (int4, graphics card on, prefill window 16,
tail 0) unless an item says otherwise. Peak RSS is `VmHWM` of a fresh server
per model; GPU memory is `nvidia-smi` sampled every 0.5 s. The two VM test
patches named below were never applied to this tree.

- [ ] Stable Diffusion 1.5 does not load: the VAE of
      `stable-diffusion-v1-5/stable-diffusion-v1-5` uses diffusers' old
      attention names (`decoder.mid_block.attentions.0.query`, `key`, `value`,
      `proj_attn`; diffusers renames them when it loads), and
      `LoadVaeAttention` (`neural/neuralpretrained.pas`, about 79553) reads
      only `to_q`, `to_k`, `to_v` and `to_out.0`. Steps: download
      `stable-diffusion-1.5` (the recommended image model), press Generate.
      After 29.7 s the page says "The image was not made. Stable Diffusion 1.5
      could not be loaded (Llama import: missing tensor
      "decoder.mid_block.attentions.0.to_q.weight".). If its files are
      damaged, delete it on the Models screen and download it again." The
      sentence misleads twice: "Llama import:" for an image decoder, and the
      advice to download again, which cannot help. Fix idea, tested on the VM
      (patch 1): in `LoadVaeAttention`, before the reads, rename each old
      tensor (`.weight` and `.bias`) to its new name with
      `Reader.RenameTensor` when the old name exists and the new one does not;
      the load then goes on.
- [x] Stable Diffusion 1.5 at 512 x 512 needed more than 53 GB of RAM: with
      patch 1, while the phase was "Reading the image decoder", RSS rose from
      19.9 GB to 55.5 GB and the kernel's out-of-memory killer ended
      `WebUIServer` (cgroup `memory.events` `oom_kill 1`); `VaeTileSize := 256`
      (VM patch 2) did not help, and int8 did not change it.
      Cause (read in the code): `BuildVaeDecoder` attached the layers of
      `AddVaeResnetBlock` and `AddVaeAttention` (and the bare GroupNorm, SiLU,
      upsample and scale layers) as trainable and made them inference-only
      only after the last layer. So each layer sized `OutputError` and
      `OutputErrorDeriv` at its full output size during the build, and each
      3x3 convolution of a resnet block sized its trainable im2col
      (`FInputPrepared`, 9 x input channels per output position), which
      `SetTrainable(false)` never frees, and that an OpenCL forward gathers on
      the graphics card instead.
      `LoadComponents` also built the decoder for the whole latent grid
      when `VaeTileSize` asked for tiles.
      Fixed 2026-12-15 in `neural/neuralpretrained.pas`: `AddVaeResnetBlock`
      and `AddVaeAttention` take `pTrainable`, and `BuildVaeDecoder` and
      `BuildVaeEncoder` attach every layer inference-only except two groups:
      the input layer, and the layers `TNNet.AddMultiHeadSelfAttention` adds
      in the mid attention (it has no trainable parameter), which
      `AddVaeAttentionWithNorm` makes inference-only right after the call;
      `BuildVaeDecoder`, `BuildSDUNet` and `BuildSDUNetFromSafeTensorsWithLayout`
      take `pShareHostOutputs` (set before the first layer); `TStableDiffusionPipeline.ShareHostOutputs` (default true,
      `NEURAL_SHARE_HOST_OUTPUTS=0` turns it off) turns
      `TNNet.ShareHostOutputsByLiveness` on for the UNet (off for a run with
      DeepCache, whose suffix forwards it refuses) and the VAE decoder;
      `ReleaseComponent` calls `ReleaseHostOutputs` on a kept net after its
      stage; `AcquireVaeDecoder` and `AcquireVaeEncoder` build the net of
      one tile when `VaeTileSize` tiles the image (`VaeNetGridFor`; tiling
      stays off by default).
      Measured through the web UI on the Colab L4 (OpenCL on, 25 steps, seed
      42, patch 1 applied): a fresh server's 256 x 256 image peaked at 17.03
      GB before and 7.23 GB after (`VmHWM`), with byte-identical pixels; the
      same server then made a 512 x 512 image in 37 s at a peak of 14.81 GB
      (a picture of an astronaut on a horse). Not measured: a 512 x 512 image
      on a fresh server, and a CPU-only run.
- [x] Stable Diffusion images depended on what the process ran before
      (found and fixed 2026-12-15): `MakeInitialLatents` set `RandSeed := Seed`,
      which FPC 3.2.2 does not reseed when its last-seed marker already equals
      Seed. `TestStableDiffusionPanoramaOneWindowParity` sets `RandSeed := 7`
      and does not restore it; after it and the 6 tests that follow it,
      `Generate` with seed 7 kept drawing from an old stream (two calls of one
      fresh `tiny_sd15` pipeline gave pictures up to 1.0 apart, both differing
      from a fresh process). Fix: `RestartRandSeed(Seed)`, as the Qwen-Image
      2.1 initial latents already do. Not fixed, same pattern: the Marigold
      ensemble noise (`RandSeed := Seed` in `neuralpretrained.pas`) and the
      seeded draws in `neuralnetwork.pas` (`if FSeed <> 0 then RandSeed :=
      FSeed`, `RandSeed := FSeed`).
- [ ] Stable Diffusion memory left after the 2026-12-15 fix (read in the code,
      not measured unless said):
      - [ ] A fresh server reaches 6.6 GB at the end of "Reading the image
            network" (UNet) for 256 x 256, with int8 weights of about 0.9 GB
            for the UNet's 860M parameters. Where the rest goes (the FP32 read
            before `QuantizeWeightsInt8`, the tensor reader, heap kept after
            frees) was not traced. Most likely explained by the FP32 UNet
            build (FP32 rows plus `FConcatedWeights`, about 2 x 3.4 GB by
            layer sizes), which "Stable Diffusion memory, second task" step 2
            removed; the web UI at 256 x 256 was not measured again.
      - [ ] `AddSDResnetBlock`, `AddSDBasicTransformerBlock`,
            `AddSDTransformer2D` and `BuildSDUNet` attach their weightless
            layers (GroupNorm, SiLU, FiLM, Sum, split, concat, attention,
            reshape, upsample) as trainable, so during the UNet build each
            sizes `OutputError` and `OutputErrorDeriv` at its output size
            until the final `SetTrainable` frees them, and its output is not
            released by the sharing plan while it builds. The VAE fix
            (inference-only before attach) would apply here too.
      - [ ] On the CPU (no OpenCL), `TNNetConvolution` keeps its forward
            scratch per layer after each pass: the im2col `FInputPrepared`,
            the padded `FInputCopy`, `FOutputRaw` and `FBiasOutput`, all at
            full size. `ShareHostOutputsByLiveness` shares `FOutput` only. For
            the VAE decoder at 512 x 512 the im2col alone adds up to roughly
            20 GB by layer sizes. On OpenCL the im2col is gathered on the
            graphics card.
      - [x] The VAE encoder (image to image, inpainting) does not share
            outputs: `EncodeVaeImage` and `TiledVaeEncode` read the two layers
            before the last after `Compute`; they would need `OutputPinned`.
            Out of date (checked 2026-12-15): `BuildVaeEncoderNet` pins
            quant_conv and the mean split, and `EncodeVaeImage` sets
            `ShareHostOutputsByLiveness` from `ShareHostOutputs`; since step 3
            of the second task the encoder also shares on the card.
      - [ ] The text encoder does not share outputs (77 tokens; small).
      - [ ] The VQ-VAE builders call `AddVaeResnetBlock` and `AddVaeAttention`
            without `pTrainable` (same build-time cost; not on the Stable
            Diffusion path).
      - [ ] Behaviour change: a `VaeTileSize` that is not a multiple of the
            VAE scale factor now raises at `LoadComponents`, not at decode.
- [ ] Stable Diffusion memory, second task (2026-12-15):
      - [x] Step 1: attention maps only when read. Each UNet attention head
            is a `TNNetScaledDotProductAttention`; its `SetPrevLayer` sized
            `FAttn` (SeqLen x SeqLen FP32) per head, although the OpenCL flash
            forward never uses it: about 2.9 GB at 512 x 512 and 14 GB at
            768 x 768 by layer sizes. Now, for that exact class
            (`AttentionWeightsSizedPerForward`), `SetPrevLayer` leaves `FAttn`
            at 1 element; the host forwards (`Compute`, `ComputeOpenCL`) size
            it first and, on an inference-only layer without
            `KeepAttentionWeights`, `FreeUnreadAttentionWeights` collapses it
            after the forward (the flash and tiled forwards collapse it too).
            Trainable layers keep it for `Backpropagate`; SAG and
            Prompt-to-Prompt set `KeepAttentionWeights` and keep theirs. The
            subclasses and `TNNetFusedSDPA` size it as before. The
            cross-attention map (`TNNetCrossAttention`, 77 x SeqLen per head,
            about 66 MB at 512 x 512 for the 128 heads) was left alone.
            Covered by `TestAttentionWeightsOnDemand`. Measured with the
            StableDiffusion example on the Colab L4 (int8 UNet, OpenCL, seed
            42, 25 steps, 512 x 512): peak host memory (`ru_maxrss`) 10.68 GB
            before, 8.02 GB after; card peak 5494 MiB both; 54 s both; the
            same picture byte for byte (the very first run of the unchanged
            build, just after the web UI server stopped, gave pixels up to 1
            level apart; a second run of that build matched the changed one).
            512 -> 768 with the high res fix after the change: 13.32 GB host,
            14736 MiB card, 124 s (one-shot run, no `--repeat`; the 20.3 GB
            card peak above came from the kept-components path, `--repeat 2`,
            20 steps, so the two are not comparable). Not measured: the web
            UI. `Backpropagate` now reports through `FErrorProc` and skips
            the backward when the map is smaller than the sequence needs (no
            host forward since `SetPrevLayer` or `EndIncrementalDecode`, or
            `SkipAttentionScores` on). Both cases of
            `TestAttentionWeightsOnDemand` (CPU and OpenCL, flash path asserted
            through `WillOpenCL` and `ForwardGPUCnt`) were compiled with
            `-dOpenCL` and passed on the L4 (1/1 in 0.29 s).
            `EnableTiledForward` with `KeepAttentionWeights` on now leaves a
            1-element map after a tiled forward (no caller in the tree does
            this).
      - [ ] Open, not measured: the per-forward cost on the CPU. An
            inference-only layer of the exact base class allocates its map
            (zero-filled by `SetLength`), uses it and frees it on every host
            forward. Paths that go there: the Whisper encoder (1500 frames),
            the Bart / Marian / Pegasus stacks, ModernBert, EmbeddingGemma,
            Moonshine, SeamlessM4T, BLIP, the per-head LLM builders on
            forwards without the KV cache, the SD UNet and VAE attention on
            CPU-only runs, and OpenCL forwards that cannot take the flash
            kernel (`ComputeOpenCL`). A later remedy: one scratch map shared
            per net.
      - [ ] `TNNetFusedSDPA` still sizes `FAttn` for all its heads in
            `SetPrevLayer` (LLM prefill on OpenCL does not read it).
      - [x] Step 2: int8 UNet and text encoder weights while reading the
            file. Before, with `UNetInt8`, `AcquireUNet` built the UNet
            (`BuildSDUNet`) with all weights in FP32 and only then ran
            `QuantizeWeightsInt8`; each FP32 convolution and linear layer also
            held its concatenated weight copy (`FConcatedWeights`), so the
            load went through roughly twice the 3.4 GB of FP32 UNet weights.
            The text encoder (`BuildClipTextTower`) did the same. Now both
            builders take `pQuantizeInt8` and reuse the mechanism the Llama /
            Qwen-Image importers use: `TNNet.BuildQuantInt8` set before the
            first layer (layers start as int8 tables), `LoadLlamaLinearWeights`
            streams linear rows straight into int8, and a
            `QuantizeWeightsInt8` sweep after each loaded block quantizes the
            convolutions `LoadVaeConv` filled in FP32. The time MLP's first
            layer takes the FP32 route (its columns are swapped after load).
            The int8 codes and scales are the same as before: covered by
            `TestSDInt8BuiltWhileLoading` (tiny_sd15 UNet and text encoder,
            plain and with the `tiny_sd15_lora` PEFT file merged at load;
            through `AssertInt8StreamCodeParity`, now also comparing biases,
            which layers are int8 and the rows of layers both keep in FP32;
            plus the dequantized UNet rows and the text output, bit for bit).
            `BuildSDUNet` and `BuildClipTextTower` refuse `pTrainable` with
            `pQuantizeInt8` (`CheckInt8BuildInferenceOnly`). The fixture is
            F32, and so is the SD 1.5 UNet file on the VM: the direct-int8
            route from F16 / BF16 checkpoints was not compared bit for bit.
            Measured with the StableDiffusion example on the Colab L4 (seed 42,
            25 steps, 512 x 512, `--int8 --gpu`, two runs, both the same):
            peak host memory 8.02 GB -> 5.51 GB, card peak 5494 MiB both,
            "load UNet" 21.2 s -> 12.1 s, total 52.8 s -> 43.2 s, picture
            byte for byte the same as step 1's (md5 3ffbe9cf...). Not changed:
            the ControlNet weight owner (`TStableDiffusionControlNet`) still
            quantizes after an FP32 build; the token embedding of the text
            encoder is read in FP32 and quantized by the first sweep, and
            `LoadClipEmbeddingTable` holds a second FP32 copy of the table in
            its read buffer, so about 300 MB peak there for SD 1.5. Not run: the web UI (its server binary was
            not rebuilt), LoRA / offset-noise UNet files, SDXL.
      - [x] Step 3: card-side output sharing for the UNet and the VAE.
            Nothing blocked it; it was not done. `TNNet.PlanOpenCLOutputSharing`
            (neuralnetwork.pas) runs inside `EnableOpenCL`, so the flag must be
            set before arming; it needs the shared kernel; it gives a
            net-owned buffer by liveness only to layers whose
            `CanShareOpenCLOutput` is true (convolutions on `FDotCL` without
            Winograd, gather-copy layers, `TNNetConcatOpenCLBase` and
            `TNNetIdentity` descendants with their own OpenCL output buffer,
            split, token RMSNorm) and keeps private the last layer,
            unread layers, previous-pass reads and `OutputPinned` layers
            (`PlanOutputSlotsByLiveness`, the same pin rules as the host
            plan). `PrepareForwardPass` refuses a forward from a layer > 0
            while OpenCL slots exist, so DeepCache must stay out; pinning a
            layer after arming raises. Readers after the pass in the
            pipeline: the UNet output (last layer), the VAE output (last
            layer), the VAE encoder's quant_conv and mean split (pinned before
            arming); ControlNet / T2I residuals and the timestep / text inputs
            are inputs written before the pass; SAG / PAG / Prompt-to-Prompt
            read attention maps (`FAttn`), not layer outputs. Changed in
            `neural/neuralpretrained.pas`: new
            `TStableDiffusionPipeline.ShareOpenCLOutputs` (OpenCL builds;
            default `DefaultShareOpenCLOutputs`, i.e. true unless
            `NEURAL_OPENCL_SHARE_OUTPUTS=0`, the switch Qwen-Image and Kokoro
            already read, now through that one function); `PrepareComponent`
            sets `ShareOpenCLOutputsByLiveness` before `EnableOpenCL`;
            `AcquireUNet` turns it off when `DeepCacheInterval > 1` and
            rebuilds a kept UNet armed the other way
            (`FUNetSharesOpenCLOutputs`); `AcquireVaeDecoder` and
            `AcquireVaeEncoder` turn it on and, like `AcquireUNet`, rebuild a
            kept net armed the other way, so toggling the property on a kept
            pipeline applies to all three. Behaviour change: on a kept
            pipeline a change of `DeepCacheInterval` across 1 now frees and
            rebuilds the UNet from its kept weight owner (its weights are
            uploaded to the card again). New test hooks
            `LoadedVaeDecoder` / `LoadedVaeEncoder`. `ShareHostOutputs` and
            `NEURAL_SHARE_HOST_OUTPUTS` stay host-only: the two plans are
            independent in `TNNet`, and the card-side switch already existed.
            Covered by `TestStableDiffusionShareOpenCLOutputsImageIdentical`
            (-dOpenCL; kept tiny_sd15 pipelines on and off: plain, high res
            fix, DeepCache toggled, then the property turned off on the kept
            shared pipeline; images and `EncodeVaeImage` latents equal to 0
            difference; the UNet shares on the card except under DeepCache,
            the kept 16 x 16 VAE decoder and encoder share, and after turning
            the property off none of the three does); passed on the L4, as did
            `TestStableDiffusionShareHostOutputsImageIdentical` (run before the
            VAE rebuild-on-toggle change, not after). Measured with
            the StableDiffusion example on the Colab L4 (seed 42, 25 steps,
            `--int8 --gpu`): 512 x 512, two runs: card peak 5494 -> 3768 MiB,
            host peak 5.51 GB both, 42.6 / 42.7 s (43.2 s before), picture md5
            3ffbe9cf... both (unchanged). 512 -> 768 (`--highres-scale 1.5`):
            card 14736 -> 6958 MiB, host 13.32 -> 10.80 GB (step 2 is in that
            difference too), 124 -> 104 s, the same picture byte for byte as
            step 1's run. 512 -> 1024 (`--highres-scale 2`): finished, card
            peak 10840 MiB, host peak 18.17 GB, 150.7 s, picture not flat.
            Not run: the web UI kept-components path, CPU-only builds beyond
            compiling the plain test program, ControlNet / IP-Adapter / GLIGEN
            on OpenCL with sharing.
      - [x] Step 4: smaller VAE tiles on failure (built); tiles above 512
            measured, then left out. Where the peaks of a large picture
            come from after steps 1-3 (StableDiffusion example on the Colab
            L4, seed 42, 25 steps, `--int8 --gpu`, host RSS and card memory
            sampled per phase line): 512 -> 768 (`--highres-scale 1.5`),
            host peak 10.78 GB while the 768 UNet loads, 9.61 GB in the
            phase that builds and runs the 768 VAE encoder, 6.67 GB in
            denoising, 3.08 GB in the 768 VAE decode; card peak 6958 MiB in
            denoising, 5896 MiB in the VAE decode, 3238 MiB in the VAE
            encode. 512 -> 1024 with a trial automatic mode (VAE in tiles of
            the VAE's `sample_size`, 512, above that size): host peak 18.10 GB
            while the 1024 UNet loads, 12.14 GB in denoising, 4.60 GB in the
            tiled VAE encode, 1.67 GB in the tiled VAE decode; card peak
            10840 MiB in denoising, 3002 MiB in the tiled decode; 136.3 s;
            overall host 18.15 GB and card 10840 MiB against 18.17 GB and
            10840 MiB of step 3. So the UNet, not the VAE, sets both peaks;
            tiling the VAE above 512 left the peaks where they were and
            changed the picture (against step 3's 1024 picture: largest pixel
            difference 220 of 255, mean 2.85, 5.6 % of values more than 8
            apart; not separated into the tiled encode, the tiled decode and
            the 1-level build difference noted below). The automatic mode
            was therefore removed again; pictures are unchanged unless a VAE
            pass fails. Built: `DecodeLatents` and `EncodeVaeImage` run
            one attempt (`DecodeLatentsAtTileCells`,
            `EncodeVaeImageAtTileCells`) and catch the `ENeuralOpenCLFailure`
            its checks raise (`CheckOpenCLFailures`; any counted OpenCL
            failure, not only out of memory). Each starts with a check of
            its own: inside an outer watch (an encode within `Denoise`,
            `DenoiseEdit`, `TStableDiffusionICLight.Relight`) that check
            raises a failure of an earlier stage instead of retrying it; as
            the outermost watch (a direct call, or from `GenerateFromEmbeds`,
            whose `Denoise` checks at its end) `BeginOpenCLWatch` has just
            taken the mark, so it finds nothing. On a failure
            `FreeNetsAndHalveVaeTile` frees the kept nets the existing way
            (`ReleaseSizeBoundNets`: UNet, VAE decoder and encoder) unless a
            running `Denoise` or inversion holds the UNet (new
            `FUNetHoldCount`; then only the VAE nets), and halves the tile
            (`HalvedVaeTileCells`: after one pass, half the longer side
            fitted to the shorter; after a tiled pass, half the tile); the
            attempt runs again. Below `VaeScaleFactor` latent cells (64
            pixels for SD 1.5; a chosen floor, not a limit of the VAE or of
            any machine) the exception goes out as before. `VaeTileSize`
            keeps its value. `CheckOpenCLFailures` already moves the failure
            mark when it raises, so the next stage does not see the failed
            calls. Cost for the next picture of a kept pipeline (the web UI)
            after a retry: its UNet and the one-pass VAE decoder are built
            again from their kept weight owners and uploaded to the card
            again. In the high res fix the base decode runs after pass 1's
            `Denoise`, and `GenerateFromEmbeds` calls `ReleaseSizeBoundNets`
            right after it anyway (pass 2 builds its UNet at the new size),
            so freeing the UNet there costs nothing. The two retry loops
            (decode, encode) stay separate: folding them would need a
            callback type this unit does not have (no nested procedure
            variables). Covered by `TestStableDiffusionVaeRetryInSmallerTiles`
            (-dOpenCL, no device needed: a buffer asked of no context counts
            the failure; tiny_sd15, 24 x 16): `HalvedVaeTileCells` cases; on a
            pipeline without kept nets one decode failure gives the
            12-pixel-tile picture bit for bit, the next decode is one pass
            again bit for bit, three failures raise, `VaeTileSize` stays 0;
            on a kept pipeline (`LoadComponents`) one decode failure gives
            the same 12-pixel-tile picture and keeps a 6-cell decoder, and
            the next decode is one pass bit for bit with a 12-cell kept
            decoder again; one `EncodeVaeImage` failure (forced while its
            net loads) gives the 12-pixel-tile latents bit for bit. Not
            covered: that the kept UNet was freed (no test hook), the hold
            count, a real out-of-memory retry on a card. 512 x 512 with the
            new build: md5 88d943f7..., the same as the unchanged source
            (`HEAD` before this step) built on the VM today; not the
            3ffbe9cf... of the step 3 runs (see the open point below). Not
            run: 512 -> 1024 with the final build (no VAE failure there, so
            the same path as before), the web UI.
      - [ ] Open: the same source gives two pictures one pixel level apart
            on this machine (Colab L4, 512 x 512, seed 42, 25 steps,
            `--int8 --gpu`); cause not traced. md5 88d943f7... and
            3ffbe9cf... (largest difference 1 level). Step 1's first run
            (/content/t/attn/sd-before.png, 08:46) is 88d943f7..., the same
            bytes as today's; step 1's later runs and all step 2 and step 3
            runs (sd-before2, sd-after, sd-after2, sd-i8a, sd-i8b,
            sd-sc512a, sd-sc512b) are 3ffbe9cf.... Today (2026-12-15) six
            runs, of HEAD's source and of this step's, all gave
            88d943f7....
      - [ ] Open: the host and card peaks of the high res fix come from its
            UNet (load and denoising at the large size).
      - [ ] Open: the VAE encoder's host outputs are not shared while it is
            built (`BuildVaeEncoderNet` takes no `ShareHostOutputs`, the
            decoder's builder does); the 768 encode phase reached 9.61 GB.
            Not investigated further.
      - [ ] Open: nothing tells the caller that a VAE pass was retried in
            tiles (only the OpenCL ERROR lines are printed).
- [ ] The page says nothing when the server process dies during a job. In the
      Stable Diffusion run above the kernel killed `WebUIServer`; the server
      log has no line about it, and the page kept showing the job as running
      with no message. The page could notice that the server stopped
      answering and say so (what happened, and to start the program again).
- [ ] MusicGen small (300M parameters) peaks at 19.7 GB of RAM for one 8 s
      clip at the defaults (GPU 4,038 MiB) and still holds 19.2 GB after
      `POST /api/unload`. The catalogue gives no `ram_bytes` for it, so the
      page warns nobody; on a 16 GB computer it cannot run. Not investigated.
- [ ] Memory is not given back after a model is unloaded (RSS, shown as
      "Memory: x of 53 GB" in the status line): SmolLM2 1.7B 4.32 -> 3.01 GB,
      Qwen2.5 3B 5.09 -> 3.88 GB, Qwen3.5 4B 6.55 -> 3.89 GB, Stable
      Diffusion 1.5 (int8) 17.1 -> 6.1 GB, MusicGen small 19.7 -> 19.2 GB.
      The kept memory is reused, not lost: after MusicGen and Qwen-Image had
      run, RSS stayed at 18.54 GB with nothing loaded; four cycles of loading
      and unloading Qwen2.5 0.5B gave 18.74 GB loaded and 18.54 GB unloaded
      every time (no growth). The memory is only not returned to the system,
      so the status line overstates what the program uses.
- [ ] Chat answers lose single line breaks: a four-line poem, or "Red\nGreen\nBlue"
      for "one per line", shows as one paragraph. Cause:
      `webui/client/js/chat.js:491` calls `marked.parse` with `breaks: false`,
      and no `white-space` rule keeps the breaks.
- [ ] Qwen-Image 2.1: the provider's size is refused. Its model card's
      text-to-image example uses 2048 x 2048; the web UI takes 1024 as the
      native side (`csWebUIImageFamilies`, `webui/server/uwebuicheckpoints.pas`
      about 780-787: `NativeSide: 1024`), offers at most 1024 x 1024, and the
      API answers 400 `size_too_large` for 2048 x 2048. Owner decision.
- [ ] Page defaults that differ from the providers' recommended settings
      (model cards, read 2026-12-14): Stable Diffusion 1.5 25 steps against
      50 (`pipe(prompt)`); Qwen-Image 2.1 18 steps and 1024 x 1024 against 40
      steps and 2048 x 2048; MusicGen small 10 s against `duration=8`. Kokoro
      matches (voice `af_heart`, speed 1). Owner decision.
      Sampler: by the owner's decision the Stable Diffusion 1.5 entry's
      default sampler is now DPM++ 2M with Karras sigmas
      (`webui/catalogue/image/stable-diffusion-1.5.json` `defaults`); the
      card's `pipe(prompt)` runs its own PNDM. The default steps stay 25.
- [ ] Qwen3.5 0.8B and 4B have no `generation_config.json` on the Hub, so
      `/api/chat/defaults` gives the built-in fallback (temperature 1.0, top-p
      0.2, repetition penalty 1.05); the Qwen3.5 card recommends temperature
      1.0, top-p 1.0, top-k 20, presence penalty 2.0 (non-thinking). SmolLM2
      and TinyLlama get the same fallback. Answers were still sensible.
- [ ] A load that fails because of the prefill window quotes command-line
      flags: with `--ctx 48` and window 64 the page says "... could not be
      loaded with the Prefill window under Speed and memory (--prefill-window
      64: must be below the context of 48 tokens (raise it with --ctx N, or
      pick a smaller window)). ..." The page user cannot see or set
      `--prefill-window` or `--ctx`.
- [ ] A download that waits behind another shows "Downloading · 0%" in its
      pane and row, while Activity says "Waiting · Starts after ...".
- [ ] Sizes are binary units labelled MB and GB (`webui/client/js/webui.js`
      17-18: `MB = 1024 * 1024`): the Qwen2.5 0.5B download (995,137,675
      bytes, "988 MB" on Hugging Face) shows as "949 MB", 56.9 GB of RAM as
      "53 GB". The add dialog does the same ("Download size 692 MB" for
      725,784,210 bytes).
- [ ] `GET /api/settings` keeps `graphics_card.detail` "OpenCL on NVIDIA CUDA
      / NVIDIA L4" after `use_graphics_card` is set to false and a model is
      loaded on the CPU (`state` is "off"). The page shows no wrong text.
- [ ] At 1280 px the chat model choice is cut: "Qwen2.5 0.5B Instruct (in",
      "Qwen3.5 0.8B (in memory".
- [ ] The narrow footer (status line) cuts the model name. Found by a code
      review; not measured on the VM.
- [ ] The memory warning does not change with the chat precision: the need
      ("Needs about 2.3 GB of memory") comes from the catalogue's `ram_bytes`
      whatever int4, int8 or fp32 is chosen under Speed and memory, although
      fp32 Qwen2.5 0.5B peaked at 9.5 GB against 1.7 GB with int4.
- [ ] Not a defect, figures for `ram_bytes`: peak RSS with the page defaults,
      one fresh server per model: Qwen2.5 0.5B 1.68 GB, Qwen3 0.6B 7.13 GB
      (the default context 32768: model and prefill twin caches hold 1.98
      GB), Qwen3.5 0.8B 2.23 GB, TinyLlama 1.1B 1.32 GB, Qwen2.5 1.5B 3.38 GB,
      SmolLM2 1.7B 4.32 GB, Qwen2.5 3B 5.09 GB, Qwen3.5 4B 6.55 GB, Kokoro
      0.81 GB, Qwen-Image 2.1 at 1024 x 1024 10.3 GB, Stable Diffusion 1.5 at
      256 x 256 17.0 GB with int8 (23.9 GB with fp32). Two catalogue values
      are far off: Stable Diffusion 1.5 says 4.27 GB ("at least") against
      more than 53 GB at 512 x 512; MusicGen small has none against 19.7 GB.
      Every chat `ram_bytes` is above the measured peak. The owner said no
      memory estimates for new entries.
- [ ] GPT-2 runs past its 1024 positions and crashes. `ParseArgs`' context
      default (`neural/neuralchatengine.pas` about 2577-2585) reads only
      `max_position_embeddings`; GPT-2's `config.json` names it `n_positions`
      (1024), so the context becomes 32768 ("context not set - defaulting to
      32768 tokens"). Steps (`openai-community/gpt2` added with the inspect
      check widened on the VM, page defaults): ask "What is the capital of
      France?". The reply ran on for 7,206 tokens (no chat template, so the
      model never ends the ChatML turn), the server log filled with 6,008
      lines "Parallel inference worker failed: Access violation", then
      "[error mid-stream] EInvalidOp: Invalid floating point operation", and
      the page showed the message as failed with "Invalid floating point
      operation". Up to that point the text was English (repetitive). Read
      `n_positions` (and the other names configs use) as well; also cap
      generation at the context.
- [ ] Falcon: `tiiuae/falcon-rw-1b` (`model_type` `falcon`, `alibi: true`)
      does not load: "falcon rw 1b could not be loaded: this program cannot run
      this kind of model (Falcon import: config has alibi=true - this importer
      only wires the RoPE form (every released Falcon uses RoPE).). Choose
      another model on the Models screen." The sentence in brackets is wrong:
      Falcon-RW 1B and 7B are released Falcon models with ALiBi
      (`neural/neuralpretrained.pas` 64048-64052). Either wire ALiBi for Falcon
      or say that Falcon-RW is not supported. No small RoPE Falcon (`model_type`
      `falcon`, at most 4B) was found to test the RoPE path.
- [ ] Mamba gives garbage with the page defaults (int4, graphics card on,
      prefill window 16, tail 0). `state-spaces/mamba-130m-hf` (`model_type`
      `mamba`, added with the inspect check widened on the VM) loads in 16.9 s
      ("Model: mamba, 220797696 params, vocab 50280, context 32768") and
      answers every chat turn with text like "braskabraskabraska8859885988598859
      liament..." until 8,192 tokens; a plain continuation through
      `POST /v1/completions` (temperature 0) of "The capital of France is"
      gives " Naples in commemoration oforgetérationérationamaisamaisamais...".
      GPT-2, Pythia and Phi-1.5 give English on the same server and settings.
      Per the owner's rule the model was run with these settings only, so it
      is not known whether int4, OpenCL or the prefill twin ("the prefill
      twins run in their own OpenCL context") causes it. Peak RSS 1.17 GB.
- [ ] The add dialog's architecture check (`webui/server/uwebuiaddedmodels.pas`
      about 841: `PretrainedModelTypeCanBuildWeightTwin`) refuses `gpt2`,
      `gpt_neox`, `phi`, `falcon` and `mamba`, which `BuildFromPretrained`
      builds ("microsoft/phi-1_5 is a "phi" model, a kind this program cannot
      run as chat. Choose a model of a kind it runs, such as Llama, Qwen,
      Mistral, Gemma or Phi-3."). With the check widened on the VM (page
      defaults): `openai-community/gpt2` crashes past 1024 tokens and
      `state-spaces/mamba-130m-hf` gives garbage (items above),
      `tiiuae/falcon-rw-1b` is refused by the loader (ALiBi, item above);
      `EleutherAI/pythia-160m` (`gpt_neox`) and `microsoft/phi-1_5` (`phi`)
      work as text continuers (Phi-1.5: "The capital of France is" ->
      " Paris."; a correct short story), but they are not chat models: none of
      the five has a chat template, so the engine falls back to ChatML, which
      these models do not know. In the page they echo the question, show
      "<|im_end|" and "<|im_start|>" as text and run on (Pythia used up its
      2048-token context in one reply; the next turn said "This conversation
      is longer than the model can read. ..."). So widening the check by type
      alone would let in models the page cannot chat with; a check for a chat
      template (`chat_template` in `tokenizer_config.json` or
      `chat_template.jinja`) belongs with it. No catalogue entry was added.
- [ ] Qwen-Image 2.1 reads its three parts again for every image, as designed
      (README: one-shot, each part freed after its stage). Measured on the L4,
      1024 x 1024, 8 steps, one server: the first image 206.6 s, of which
      134.5 s before the first step; the second, other prompt and seed, 220.7 s
      with 132.9 s of reading ("Reading the text encoder", "Reading the image
      network", "Reading the image decoder"). Peak RSS 22.8 GB with MusicGen's
      kept memory in the process.
      Task (owner, 2026-12-14; nothing changed yet): keep the Qwen-Image
      model loaded in the web UI, as the REPL and `--repeat N` modes of
      `examples/QwenImage/QwenImage.lpr` do (commit d5798d7d): set the
      formats and OpenCL, call `Pipeline.LoadComponents()` once in
      `TWebUIQwenImagePipeline.Load` (`webui/server/uwebuiimage.pas`), and
      every image then borrows the kept parts (a new size or a longer prompt
      reads no file; only the VAE decoder's OpenCL weights are uploaded per
      image). Open before coding: the memory with the parts kept is not
      documented anywhere (the example's README gives 12.7 GB peak RSS for
      one-shot only), and on a 24 GB L4 the kept int4 transformer shares the
      GPU with the VAE decode (about 10.7 GB of layer buffers at tile 256,
      about 3.4 GB at tile 128, `examples/QwenImage/README.md` about 1015);
      that README also says an OpenCL allocation failure "is printed but not
      detected", so a model that does not fit may give a wrong picture and no
      error. Measure RSS and GPU memory first. With it: the selftest checks
      that pin the per-image reads (`uwebuiselftest.pas`, the Pico Qwen
      checks), an unload of the slot after `EOutOfMemory` as the example ends
      its session there, and the `ram_bytes` of the entry.
- [ ] Stable Diffusion sampler "Euler a" (`euler-a`, `smEulerAncestral`)
      gives a broken picture with the real Stable Diffusion 1.5: repeated
      horizontal bands and coloured streaks across the image, with only a
      small part of the scene recognisable. Measured 2026-12-14 on a Colab
      L4 through the web UI's `POST /api/image`: `stable-diffusion-v1-5/
      stable-diffusion-v1-5`, 256 x 256, 25 steps, guidance 7.5, seed 42,
      prompt "a photo of an astronaut riding a horse on mars", int8 UNet and
      text encoder, OpenCL, 0.264 s per step. With the same request Euler,
      DDIM, PNDM (50 steps) and DPM++ 2M Karras gave coherent pictures. Cause
      not found: it may be the 256 x 256 size (512 x 512 cannot run, see the
      VAE decoder memory item), the way the web UI drives the sampler
      (`TWebUIStableDiffusionPipeline.Generate`, `webui/server/
      uwebuiimage.pas`: `RandSeed`, `SelectSampler`, `KarrasSigmas`), or the
      library (`neural/neuraldiffusion.pas`, the Euler-ancestral step about
      1668 and 2113, and the denoise loop of `TStableDiffusionPipeline`).
      Euler a adds fresh noise at every step, as DPM++ 2M SDE does (next
      item); the samplers that add none are fine. To settle it: run
      `examples/StableDiffusion --sampler euler-a` with the same settings,
      and compare with diffusers' `EulerAncestralDiscreteScheduler` at the
      same seed. The web UI does not offer this sampler until it is fixed
      (owner's decision, 2026-12-14).
      Checked 2026-12-14: the web UI drives it as the example does (same
      `RandSeed := Seed xor $9E3779B9` before Generate, `SelectSampler` does
      not touch the RNG, same Karras rule, neither sets `OnAncestralNoise`),
      and by reading the library's noise draw and scaling look right
      (`EulerAncestralUpdate`, `neural/neuraldiffusion.pas` about 2175).
      The unmodified example (`--sampler euler-a`, same model, size, steps,
      seed, guidance and prompt, OpenCL on the L4) also gives a broken
      picture, int8 (37.6 s) and FP32 (52.2 s) alike: a dark sky over a
      flat red ground with a toy-like red figure, no astronaut or horse, and
      odd shapes. DPM++ 2M Karras from the same build
      is coherent and matches the web UI's to 4/255. So the fault is in the
      library or the 256 x 256 size, not the web UI nor int8. The example's
      Euler a noise is not the web UI's for the same seed (different
      picture, both broken): the example encodes the prompt before setting
      `RandSeed` and calls `GenerateFromEmbeds`, the web UI calls
      `Generate(Prompt, ...)` after it; whether the encode draws from the RNG
      was not checked.
- [ ] Stable Diffusion sampler DPM++ 2M SDE (`dpm++2m-sde`,
      `smDPMSolverPP2M` with `dpaSDEDPMSolverPP`), with Karras sigmas, gives
      no picture with the real Stable Diffusion 1.5: abstract coloured
      shapes and a grid-like texture, nothing of the prompt. Same run,
      model, size, steps, seed and settings as the item above, 0.264 s per
      step. DPM++ 2M with Karras sigmas (no SDE) at the same settings is
      coherent, so the fault is in the part the SDE variant adds: the noise
      drawn at each step, its scale, or its shape. Cause not found; the same
      three places to look, and the same two runs to settle it (the example
      with `--sampler dpm++2m-sde --karras-sigmas`, and diffusers'
      `DPMSolverMultistepScheduler` with `algorithm_type="sde-dpmsolver++"`).
      The web UI does not offer this sampler until it is fixed (owner's
      decision, 2026-12-14).
      Checked 2026-12-14: the web UI drives it as the example does (as in
      the item above), and by reading the SDE noise draw and its
      sigma_next*sqrt(1-exp(-2h)) scale look right (`DPMSolverPP2MUpdate`,
      `neural/neuraldiffusion.pas` about 2229). The unmodified example
      (`--sampler dpm++2m-sde --karras-sigmas`, same settings, OpenCL on the
      L4) also gives no picture, int8 (37.2 s) and FP32 (52.4 s) alike: a
      black top half over a repeated pink and purple texture. So the fault is in the
      library or the 256 x 256 size, not the web UI nor int8.
- [ ] Stable Diffusion has no "high res fix" for plain text to image:
      generate at the model's size, enlarge, then a partial image-to-image
      pass at the larger size, as one call. The parts exist
      (`TStableDiffusionPipeline`, `examples/StableDiffusion`): image-to-image
      with a strength (`--init-image`, `--strength`); `--tile-upscale N`
      (bicubic enlargement, then image-to-image over overlapping windows at
      strength 0.35, optionally with a tile ControlNet); `--upscale-image`
      for the separate `stabilityai/stable-diffusion-x4-upscaler` model. The
      only ready highres pass is inside the IC-Light relighting pipeline
      (`HighResScale` 1.5, `HighResStrength` 0.5, `HighResSide`,
      `neural/neuralpretrained.pas` about 14214), reachable only with
      `--relight`. Missing:
      - [x] Library and example (2026-12-15): `TStableDiffusionPipeline`
            properties `HighResScale` (1..4, default 1 = off) and
            `HighResStrength` ((0, 1], default 0.5), read by `Generate` and
            `GenerateFromEmbeds`: pass 1 at the asked size;
            `StartHighResPass` (shared with the IC-Light highres pass)
            decodes it to truncated bytes and enlarges it with PIL Lanczos
            rounded to bytes to `HighResSizeFor` (`HighResSide`, sides
            rounded to the VAE factor); the pipeline encodes it (latent
            mean) and frees the kept encoder net before pass 2 builds its
            UNet; a `TStableDiffusionImg2Img` given those latents
            (`SetImageLatents`) runs the last Trunc(steps * strength) steps
            from noise of seed + 1, same prompt, guidance and sampler, its
            step noise seeded from pass 1's stream. Whole-image second
            pass; `--tile-upscale` stays a separate feature. Refused: a
            `Conditioner`, per-step unconditional embeds, and a size whose
            largest VAE activation passes 2147483647 values. The VAE encoder
            shares host outputs under `ShareHostOutputs` (quant_conv and the
            mean split pinned). Example: `--highres-scale S` and
            `--highres-strength D` without `--relight`. Tests
            `TestStableDiffusionHighResFix` and
            `TestStableDiffusionHighResFixCancel` (tiny_sd15).
      - [x] Web UI (2026-12-15): high res fix on the Image screen. Before:
            none of image-to-image, tile upscale, the x4 upscaler or a high
            res fix was offered; the Image screen did text to image only.
            For a high res fix: set `Pipeline.HighResScale` (and
            `HighResStrength`) before `Generate`; the image comes back at
            `HighResSizeFor(Width, Height)`. In `OnStep`,
            `GeneratePassIndex` (0, 1), `GeneratePassCount` (2) and the
            step out of both passes (`GenerateStepOffset + StepIndex + 1` of
            `GenerateStepCount`; PNDM 20 steps: 21 + 11 = 32) say where it
            is; an exception raised from `OnStep` stops it in either pass.
            `OnPhase` fires `sdphLoadVae` / `sdphDecode` after pass 1 too
            (the page must not show "Finishing" then); the VAE encode
            between the passes fires no phase. `ImageStats` adds both
            passes. Kept components: the first highres image reads the VAE
            file once for the encoder's weights, then nothing; each size
            change rebuilds UNet and VAE nets from the kept weights
            (`AcquireUNet` frees the old net first). Measured once each with
            the example (not the kept path: every stage read its file), SD
            1.5, int8 UNet, OpenCL on the L4, 20 steps, seed 42: 256 -> 512
            74.6 s, peak RSS 11.84 GB (before the memory changes); 512 ->
            768 126.6 s, peak RSS 26.81 GB (32.06 GB before them; which
            stage sets the peak was not traced). Done as an option of the
            Image screen for Stable Diffusion (family flag `HasHighResFix`,
            `limits.highres_fix` {"scales": [1.5], "scale_max": 4,
            "pixels_max": 589824},
            `defaults.highres_scale` 1.5 / `highres_strength` 0.5, the
            catalogue may set both): `POST /api/image` takes
            `"highres_fix": {"scale", "strength"?}`, refused for Qwen-Image,
            outside (1, 4] / (0, 1] after rounding to 4 decimals, an
            enlarged size equal to the asked one, an enlarged side above
            `side_max` or more pixels than `limits.highres_fix.pixels_max`
            (`ImageHighResSize` = the library's `HighResSide`; the enlarged
            size is NOT held to `pixels_max`, which would refuse every SD 1.5
            preset at 1.5x), and Steps x strength below one step. Progress
            "Pass 1 of 2 · step 12 of 37", "Pass 2 of 2: enlarging to
            768 × 768" (pass 1 decode, VAE encoder build, encode), "Pass 2 of
            2: preparing for 768 × 768" (UNet build), "Pass 2 of 2: refining
            at 768 × 768 · step 26 of 37", "Finishing the image" (decoder
            build and decode); pass 2's steps from `HighResPassStepCount`.
            Stop takes effect at each step and when a part starts; a running
            decode, VAE encoder build plus encode, or network build finishes
            first. `ENeuralOpenCLFailure` fails the job with "The graphics
            card could not finish this image; it probably ran out of
            memory." plus advice, and unloads the model (the next job loads
            it). Record: `settings.highres_fix` {scale, strength} and the
            size asked, `info` the final size. Page: switch "High res fix"
            and "Enlarges 1.5× to 768 × 768 pixels" (radios only with
            several scales), a reason when the size does not fit; Reuse
            settings restores them (a recorded 2x runs at 1.5x, with a
            note). Selftest 599 PASS + 4 SKIP (8 new checks, pico SD 16 -> 32).
            Measured on the L4 (OpenCL, int8 UNet, kept components, seed 42,
            25 DPM++ 2M Karras steps + 12): 256 -> 512 38.5 s after a load,
            server VmHWM 14.4 million kB (load included); 512 -> 768 97.5 s,
            VmHWM 33.9 million kB, but that picture was grey (next item).
      - [x] 512 -> 768 through the web UI made a flat grey PNG (every value
            128; "Error:-4" six times, GPU 22.3 of 23 GB) while the job ended
            done. Fixed in the library ("Stable Diffusion on OpenCL: failures
            and device memory" below: failed calls raise
            `ENeuralOpenCLFailure`, the size-bound nets are freed between and
            after the passes). Run through the web UI after it (2026-12-15,
            server built from HEAD 4eaed50a plus the web UI changes, L4,
            OpenCL, Square 512, 1.5x, seeds 42 and 43, 25 + 12 steps, one
            after the other): both 768 x 768 by PNG header and pictures (pixel
            std dev 72.6 and 60.6, 297807 and 197955 colours), 92.0 s and
            104.1 s, no "Error" line in the server log, server VmHWM 31.2
            million kB (load included).
      - [x] 1024 x 1024 with the high res fix (512 x 512 at 2x) finished
            through the web UI on 2026-12-15, after the second memory task
            (commits 1802c47e, 5d618141, efce0e6d, 7d89bac0): same request as
            below, job done in 132.4 s (156.3 s wall with the load), server
            VmHWM 23.2 million kB, graphics card peak 11072 MiB and 538 MiB
            afterwards, one machine (L4); the picture was looked at (a
            lighthouse on a cliff, clean). Before that task it had not
            been run to a finished picture on any machine. The web UI offers
            1.5x and 2x (`csWebUIImageHighResScales`); the enlarged size obeys
            `side_max` only, with no limit taken from one machine's memory.
            Run of 2026-12-15 (L4 High-RAM, 52 GB RAM, 23 GB graphics card,
            OpenCL, POST /api/image, Square 512, 2x, seed 42, default steps):
            the run script's watchdog killed the server about 95 s in, at
            RSS 44.5 million kB (host RAM, limit 45 GB); the server log had
            no OpenCL error line and the job had not ended. The phase at
            the kill was not recorded. A machine that runs out of host RAM
            gets no plain sentence (the server process is killed), unlike
            `ENeuralOpenCLFailure`.
      - [ ] A machine that runs out of host RAM during a job gets no plain
            sentence: the operating system ends the server process.
      - [ ] IC-Light highres pass: `MakeInitialLatents` restores `RandSeed`
            after its draw, so the pass-2 step noise of DPM++ 2M SDE (the
            relight default) restarts the global stream where pass 1's
            started. Left as it is (pictures unchanged); the plain highres
            fix seeds its pass 2 from pass 1's stream instead.
      Read from the code and the example's help on 2026-12-14.
- [ ] Add dialog, small: for a model already in the catalogue it says "Memory
      use not known" while the model's pane says "Needs about 2.3 GB of
      memory"; adding a model whose files are already on disk still says
      "Download size 692 MB" (the pane then shows it as downloaded at once).

- [ ] Qwen-Image 2.1 image edit, first run on the real model (web UI
      `POST /api/image-edit`, the path of `examples/QwenImage --image`): a
      640 x 480 picture (red ball, brown box, green ground, blue sky) with the
      instruction "Make the red ball blue", seed 42, 18 steps, guidance 1,
      int4 transformer, gave a valid 1184 x 896 picture with a blue ball, but
      the box is gone, the ground turned teal and the scene is blurred. The
      web UI calls the library as the example does (code review), and the
      scheduler is Euler in both. Not separated yet: 18 steps against the
      provider's 40 (the web UI's edit default is 40 since then, never run);
      int4 against the example's int8 default; a fault in the library's edit
      path, which had only been compared with diffusers on the pico
      checkpoint.
- [ ] The same edit took 21.3 minutes (`elapsed_seconds` 1279): about 3 min
      vision tower on the CPU, 2 min VAE encode, 3 min text encoder, 9 min
      transformer read plus prefix pass on the CPU, 2.6 min for the 18 steps
      (about 9 s each), under 1 min decode; RAM peaked at 48 GB of 52 GB in
      the text encoder phase (about 4,100 image tokens). Every part is read
      again on each request (see the task to keep the Qwen-Image model
      loaded).

- [ ] `LoadWav16ToVolume` (the library's WAV reader, used by
      `examples/WhisperTranscribe` and the web UI's Transcribe) is unsafe on a
      hostile file: a chunk size near 2^31 makes its seek negative and it
      loops, and it accepts any sample rate. The web UI checks every upload
      first (`CheckUploadedWav`, `webui/server/uwebuiuploads.pas`), so only
      the example is exposed. Fix: one strict header check in `neural/` used
      by the reader and by the web UI (found by reading, 2026-12-14).
- [ ] Whisper decodes without a KV cache (the decoder's position table has
      only DecSeqLen rows, so the cached path cannot be used): every step
      runs the whole decoder again. Whisper Base on the CPU took 30 s for an
      8.55 s clip (Colab L4 VM, 2026-12-14). Whisper has no language
      detection in the library either; the web UI's own is in
      `webui/server/uwebuitranscribe.pas`.
- [ ] Stable Diffusion 1.5 at 256 x 256 with the default sampler drew
      horizontal stripes (a dim figure in one corner) for "a portrait photo
      of a person standing in front of a wall" (Colab L4, 2026-12-15). Not
      looked into.
- [ ] Cut Out (RVM MobileNetV3, `POST /api/cutout`) has had no real run on a
      picture of a person: its one run had the striped picture above as
      source.
- [ ] `neural/neuraltorchbin.pas` trusts sizes read from the file before it
      allocates: the entry count in `ParseZipDirectory` (about 544), the
      size in `ReadZipEntry` (about 672), the memo index in `MemoPut` (about
      782), the tensor shape products and `QWord(StorageNumel) * ElemSize`
      (about 1323 to 1369) are not checked for negative values or overflow,
      and `RVMDim` (`neural/neuralpretrained.pas`, about 124663) truncates an
      Int64. A crafted checkpoint can force allocations of many GB. The web
      UI's pinned revisions fix the bytes it downloads (found by reading,
      2026-12-15).
- [ ] A Cut Out result used as the source of Image Enlarge or Image edit
      carries RVM's colour estimate under its transparent pixels.

### Open items from the code reviews of the web UI (2026-12-14)

- [ ] JSON is parsed without a depth limit in `neural/`: fpjson parses
      recursively, so a deeply nested file overflows the stack. Places:
      `neural/neuralhfhub.pas` 375 (shard index), `neural/neuralsafetensors.pas`
      621 (index) and 714 (safetensors header), the config readers in
      `neural/neuralpretrained.pas`, `neural/neuralchatengine.pas` 1730, 1763
      and 1798, `neural/neuralhftokenizer.pas` 1516 (`HFParseJSONRaw`),
      `neural/neuralchat.pas` 559. The web UI checks its own request bodies and
      the Hub replies first with `IsJSONNestingWithin` (`uwebuihttp`), but the
      files of a downloaded model reach these parsers unchecked.
- [ ] The whole-number flag reader exists twice: `TakeEngineSettingNumber`
      (`webui/server/uwebuioptions.pas` about 269) and `NextInt` in
      `ParseArgs` (`neural/neuralchatengine.pas` 1239).
- [ ] `uwebuisettings.pas` and `uwebuiaddedmodels.pas` are not listed in
      `webui/server/WebUIServer.lpi` (the other eleven `uwebui*.pas` units
      are); the build finds them through the search path only.
- [ ] Windows, never run on real Windows: the HTTPS downloads need the
      OpenSSL 1.1 DLLs next to the program; the RAM figures
      (`total_ram_bytes`, the process RSS) are empty; two servers can bind the
      same port (no exclusive bind); deleting a model while it downloads (the
      open `.part` file); the data folder location; OneDrive folders (reparse
      points) in the checkpoint or data folder.
- [ ] Design items not built yet: "Found on this computer" (models already in
      the download cache but not in the list); adding image, music and speech
      repositories (the add dialog takes chat models only); an "Added by you"
      filter on the Models screen.

### Test plan with real checkpoints (no test covers these paths)

- [ ] Downloads from huggingface.co by `WebUIServer`: `RemoteFileSize`,
      redirects, the truncation check, sharded entries, speed and ETA.
- [ ] Chat with each of the five chat entries: load, streaming, Stop, context
      full, the queued and reload states behind another task.
- [ ] Speak with `hexgrad/Kokoro-82M`: voices, American and British
      dictionaries (the dictionary reload on an accent switch shows no
      progress), non-English text, `truncated` and `skipped_symbols` (never
      produced by the fixture).
- [ ] Music with `facebook/musicgen-small`: time and memory per request, the
      rebuild on a new prompt, 30 s clips.
- [ ] Stable Diffusion 1.5: 512x512 and the 512x768 / 768x512 rebuild, the
      real PNDM `scheduler_config.json`, CLIP BPE on the real vocabulary,
      prompts over 75 CLIP tokens (multi-chunk embeds rebuild the UNet), 1
      step, untiled VAE memory at 768.
- [ ] Qwen-Image 2.1: the real BPE `processor/tokenizer.json` (the selftest
      uses a WordPiece stand-in), sharded `text_encoder` and `transformer`,
      int4 and int8 quantization at real size, 1024x1024 with VAE tiling (the
      64x64 fixture is below the tile size), whether the alpha channel is
      ever below 1.
- [ ] OpenCL for chat, music and both image families, including the
      Qwen-Image fallback when arming fails.
- [ ] A real out-of-memory failure and the kernel's behaviour (the
      `EOutOfMemory` sentence was tested through a dummy job only); a PNG or
      WAV write on a full disk.
- [ ] Firefox and Safari (only headless Chromium was run; Firefox's handling
      of unreadable number input was not run), and a screen reader on the
      progress live regions.

## Hardware Support
  - [ ] CUDA/HIP Support
    - [ ] Software Spec 
  - [ ] ARM SIMD: NEON → SVE → SME kernels behind the TNNetVolume dispatch (requires ARM processor) 
    - [ ] Software Spec

## Infrastructure / dev experience

- [ ] OpenCL test suite under 2 minutes (user goal and authorization
      2026-10-05; ~600 s on PoCL before S1-S5). Diagnosis (single-test runs): idle
      scheduler workers spin hot against PoCL (one VAE test: OpenCL + parallel
      pass 95 s vs 3.3 s serial, 415k clock syscalls); neural.cl is built again
      for every EnableOpenCL; a few heavy test shapes. Serial tasks, each with a
      fresh read-only Opus reviewer, the three suites and a commit:
      S1-S5 (hot worker 0 only, neural.cl built once per process, smaller test
      shapes, fewer work-group sizes, opt-in slow set) are done; the goal is
      not yet met.

- [ ] ChatServer: multiple chat sessions in cache, so parallel chats do not
      re-prefill (design agreed with the user 2026-10-02). Conversation slots
      (`--kv-slots`, `TConversationSlot`, T1-T6) are coded; open items below.
      Compute stays serialized (one request at a time). Process: one Opus coder per task, then
      an independent Opus review, commit after review + green suites
      (lazbuild -B; default AND -dAVX2 suites; the PoCL suite when OpenCL code is
      touched; 3 GB ulimit). Each task ships its own tests.
  - [ ] T7. User acceptance on the GPU box: TTFT of two alternating real
        conversations on a real hybrid (qwen3_5) before and after.
  - [ ] Follow-up (not in this task): shared paged KV blocks, so conversations
        share the blocks of their common prefix instead of one full KV copy per
        slot (vLLM-style); a large KV-cache rewrite.
- [ ] Gradient checkpointing for training deeper nets in less memory
- Moved to "High priority tasks" at the top of this file: GGUF Feature A (GA1-GA9).
- Moved to "High priority tasks" at the top of this file: GGUF Feature B (GB1-GB7).
- [ ] ONNX import
- [ ] Gemma 4 import (TEXT decoder `BuildGemma4FromSafeTensors[Ex]` LANDED,
      model_type `gemma4`/`gemma4_text` - google/gemma-4-E2B/E4B-it,
      google/medgemma-2-E4B-it; causal sliding/full GQA with per-layer head_dim,
      proportional partial RoPE, KV-shared tail layers, full PLE (token table +
      context projection), layer_scalar, softcap; `cfGemma4` chat format;
      pico parity TestGemma4{ConfigFromJSONFile,LogitParity,StreamingTwinDecode}
      < 1e-4 vs float64 HF):
  - [ ] MoE checkpoints (26B-A4B: enable_moe_block, attention_k_eq_v).
  - [x] Vision / audio towers (`neural/neuralgemma4mm.pas`):
        `TGemma4VisionTower` (clipped linears, 2-D RoPE, k x k pooling,
        embed_vision), `TGemma4AudioTower` (2 x conv subsampling, chunked
        relative-position attention with logit cap, light conv, embed_audio),
        `Gemma4PreprocessImage` (PIL bicubic, aspect-preserving) and
        `Gemma4AudioLogMel`; soft tokens written over the placeholder
        embeddings (`Gemma4MultimodalRunLogits`, streamed
        `Gemma4StreamStep`); pico parity
        TestGemma4Multimodal{Preprocess,LogitParity,Streamed} < 1e-4 vs
        float64 HF; example `examples/Gemma4MultimodalChat`.
  - [x] Multimodal chat path in `neuralchatengine`: attachments per
        message (`ChatReply(Msgs, Attachments, GenOpt)`, markers in the
        text), placeholder rows keyed by content hash in the prompt cache
        (reuse, KV slots, windowed / ladder prefill), towers loaded at
        first use; ChatTerminal `--image/--audio`, `/image`, `/audio`;
        ChatServer `image_url` (data: URI) and `input_audio` (wav) parts
        (`TestGemma4ChatAttachments`). The towers share one clamp scratch
        (peak RSS of an 1102-token image turn 19.5 -> 14.9 GB).
  - [ ] Video (frames as images + timestamps).
  - [x] Multimodal prefill in windows wider than 1: `Gemma4StreamPrefill`
        over width-N twins sharing the decoder's weights, the KV state moved
        to the SeqLen-1 session by snapshot (`TestGemma4MultimodalWindowedPrefill`;
        example `--prefill-window N`, default 64 then, csDefaultPrefillWindow =
        16 since). Ryzen AI MAX+ 395, E4B int8, 1161-token image prompt: 159 s
        one token at a time (parallel scheduler) -> 33 s at 64, 26 s at 128,
        both with a width-8 tail twin; answers token for token identical. Several images / clips: `Gemma4ConcatSoftTokens`.
  - [x] Injection hook: `TNNetEmbedding.OverrideNextRows` (one-shot row
        overrides applied by the host gather, OpenCL-safe, no partial
        forward), replacing a split streaming step that could not resume
        when outputs are shared by liveness.
  - [x] Thinking mode (enable_thinking) as a cfGemma4 reasoning control:
        any reasoning effort but off puts '<|think|>' atop the system turn;
        the new reDefault effort (the default) keeps each template's HF
        default, off for Gemma 4 and xhigh for Qwen. The tokenizer keeps the
        '<|channel>' / '<channel|>' delimiters in the reply
        (`TNeuralHFTokenizer.KeepOnDecode`), so the next turn's history drops
        the thought as the template does. MedGemma 2 E4B: thinks, answers,
        and the second-turn prompt is HF's to the token (41 / 91 ids).
  - [x] KV-shared layers reuse the source layer cache instead of caching
        their own copy in streaming mode (memory only; output is exact):
        TNNetStreamingDecoder binds a TNNetFusedSDPA whose K/V sources are an
        earlier one's (`CanShareKVCacheOf`) as a KV alias
        (`BeginIncrementalDecodeSharing`): no K/V storage of its own, its
        queries scored over the owner's rows (FP32 or int8). Snapshots hold
        the rows once and restore across shared and unshared sessions;
        truncation follows the owner; eviction, OpenCL and external appends
        keep one cache per layer. `NeuralShareKVCaches := false` opts out.
        `TestGemma4KVSharedCache`: logits bit-identical to one cache per layer.
- [ ] MiniCPM importer follow-ups (`BuildMiniCPMFromSafeTensors[Ex]` LANDED,
      model_type `minicpm`; OpenBMB μP-style scale_emb / per-sublayer
      scale_depth / dim_model_base logits folds on the core Llama path +
      SentencePiece `.model` tokenizer; pico parity TestMiniCPM{Config,Logit}Parity
      < 1e-4 vs float64 HF):
  - [ ] MiniCPM real-checkpoint slicer follow-up (slice_llama.py reuse) to
        parity-check a sliced openbmb/MiniCPM-1.2B/2B against the random pico
        fixture (network/RAM-gated; the landed parity is the hand-built pico
        oracle only).
  - [ ] MiniCPM4 / MiniCPM-MoE importers (separate model families; MiniCPM4
        adds its own long-context/sparse-attention pieces, MiniCPM-MoE adds the
        Mixtral-style MoE FFN — neither is the dense-1.2B/2B path landed here).
- [ ] InternLM2 / InternLM2.5 importer follow-ups (`BuildInternLM2FromSafeTensors[Ex]`,
      model_type "internlm2", `TNNetInternLM2Reader` wqkv unpack + rename onto the
      core Llama builder; pico parity `TestInternLM2ConfigParity` /
      `TestInternLM2LogitParity` < 1e-4 vs a numpy float64 forward from
      tools/internlm2_tiny_fixture.py):
  - [ ] real-checkpoint slicer not exercised: the translating reader's wqkv
        unpack rematerializes each q/k/v slice in RAM per tensor (fine at pico
        and 1.8B/7B widths); a streaming/int8 path for the 20B checkpoint and a
        live trust_remote_code parity run against a downloaded internlm2_5-* are
        left open.
- [ ] IBM Granite 3.x importer follow-ups (`BuildGraniteFromSafeTensors[Ex]`,
      model_type `granite`/`granitemoe`; pico parity
      TestGranite{Config,Logit,MoeLogit}Parity < 1e-4 vs float64 HF transformers):
  - [ ] real-checkpoint slicer (make_pico_*_fixture.py reuse) to parity-check
        a sliced ibm-granite/granite-3.1-* against the random pico fixture.
- [ ] OLMoE real-checkpoint slicer follow-up (BuildOlmoeFromSafeTensors[Ex],
      model_type `olmoe`, LANDED: OLMo backbone with QK-norm full-width +
      original-OLMo pre-norm placement × Qwen3-MoE/Mixtral top-k MoE wiring,
      uniformly all-MoE; pico parity TestOlmoeLogitParity < 1e-4 vs float64 HF
      OlmoeForCausalLM): the pico fixture is random-init only — add a real
      allenai/OLMoE-1B-0924 slicer (slice_llama.py reuse) to parity-check a
      sliced real checkpoint against the random pico fixture.
- [ ] BitNet b1.58 importer follow-ups (`BuildBitNetFromSafeTensors[Ex]`,
      model_type "bitnet"; loads the FP "shadow" checkpoint; pico parity
      TestBitNet{Config,Logit}Parity < 1e-4 vs float64 HF BitNetForCausalLM):
  - [ ] native I2_S packed-ternary de-quant-at-load (2-bit unpack: 4 ternary
        values per byte + a separate weight_scale tensor). The shadow-weight
        (FP effective-weights) path is covered; the GGUF/bitnet.cpp-style I2_S
        packed format is NOT yet read (the HF transformers checkpoint ships
        the shadow form, so the parity fixture exercises only that path).
  - [ ] real-checkpoint slicer (slice_llama.py reuse) to parity-check a sliced
        microsoft/bitnet-b1.58-2B-4T against the random pico fixture — SKIPPED
        (network/RAM-gated: requires downloading the 2B checkpoint).
- [ ] M2M100/NLLB translate demo + real-vocab check (follow-up to the landed
      BuildM2M100FromSafeTensors, commit cb21550): an examples/NLLBTranslate
      seq2seq demo that loads a real (small) NLLB/M2M100 checkpoint and
      round-trips a translation on CPU via DecodeSeq2SeqGreedy/BeamSearch, plus
      verifying the importer against a downloaded sentencepiece.bpe.model vocab
      (the parity fixture today uses raw token ids only).
- [ ] GPT-OSS importer follow-ups (BuildGptOssFromSafeTensors[Ex] LANDED,
      model_type "gpt_oss", with TNNetGptOssSinkAttention per-head scalar sink +
      alternating sliding/full window + YaRN truncate flag + top-k MoE +
      TNNetGptOssGatedSwiGLU clamped experts + MXFP4 dequant-at-load; pico parity
      TestGptOssLogitParity / TestGptOssMXFP4LogitParity <1e-4): (a) MXFP4 -> int8
      weight-only STORAGE path — pQuantizeInt8 currently re-quantizes the
      dequantized FP32 rather than a direct 4->8 transcode; (b) no real-weight
      20B/120B smoke run yet (RAM-gated; pico parity only).
- [ ] Jamba importer follow-ups (BuildJambaFromSafeTensors[Ex] LANDED, model_type
      "jamba", first hybrid Mamba+attention+MoE import; TNNetSelectiveSSM
      CreateJambaInner inner-norm mode; pico parity TestJambaLogitParity <1e-4):
      (a) mamba_proj_bias=true (in/out_proj biases) is REJECTED — wire the bias
      path if a checkpoint needs it; (b) training through the Jamba inner-norm SSM
      is forward-only — add backward through the dt/B/C RMSNorms for fine-tuning;
      (c) no Jamba-specific tokenizer demo (raw ids work); (d) no real-checkpoint
      slicer fixture (parity uses a random pico model).
- Moved to "High priority tasks" at the top of this file: DeepSeek-V3-family import (DV1-DV8).
- [ ] Nemotron-H-MoE importer follow-ups ('E' MoE block LANDED on the landed
      BuildNemotronHFromSafeTensors: DeepSeek-V3-style sparse non-gated relu2
      experts + always-on shared expert via the landed
      TNNetBiasBalancedTopKGate/TNNetTopKGate + TNNetSigmoid + TNNetMulByConstant
      (NO new layer); TestNemotronHMoELogitParity, schedule "M*E-", < 1e-4 vs a
      float64 HF oracle):
  - [ ] Nemotron-H-MoE grouped-routing follow-up: the importer REJECTS
        n_group>1 and moe_latent_size with a clear message
        (neuralpretrained.pas:62769-62775). Updated 2026-11-30: n_group>1 is
        subtask DV7 of the entry "DeepSeek-V3-family import" above (the
        group parameters of DV2 on `TNNetTopKGate`, shared with the DeepSeek
        builder). Still open here and not planned: `moe_latent_size`
        (`fc1_latent_proj` / `fc2_latent_proj` around the experts,
        transformers models/nemotron_h/modeling_nemotron_h.py:692-694);
        wire it if a real Nemotron-H-MoE checkpoint sets it.
- [ ] Zamba2 importer (model_type "zamba2") — the sibling Mamba-2 hybrid that
      additionally shares a small set of transformer blocks across depth with a
      per-invocation LoRA adapter; needs a shared-block + LoRA wiring helper
      (larger than Nemotron-H, distinct from the per-layer-independent schedule).
- [ ] SigLIP follow-up: NaFlex / variable-resolution siglip2 (the landed
      BuildSigLIPFromSafeTensors scopes to the FIXED-resolution siglip/siglip2
      base configs: square image_size, learned position table over a fixed
      num_patches grid). NaFlex siglip2 supports per-image patch counts
      (aspect-ratio-preserving resize to a variable token grid) with attention
      pooling over the variable grid and a padding/attention mask — needs a
      variable-SeqLen vision input, an interpolated/resampled position table,
      and key-padding-masked MAP pooling. Not yet wired.
- [ ] examples/TCNClassifier follow-up (needs user OK): a faster
      `TNNetCausalConv1D` forward/backward for narrow InputDepth (one AVX call
      per tap is overhead-bound at e.g. 5 features). The example's wall clock
      varies widely (8:08 and 33:34 measured), cause not yet diagnosed.

### Computer vision & generative models

- [ ] FastSAM follow-ups (ultralytics FastSAM-s / FastSAM-x on the YOLOv8-seg
      importer: segment head, `ComputeYoloMasks` / `DecodeYoloSegmentation`
      with retina masks and `MaxDetections`, box/point prompts, native
      retina masks at the original image size (`ComputeYoloMasksNative`), the
      CLIP text prompt (`FastSAMSelectByText`) and examples/FastSAM are done;
      pico parity `TestYoloSegParity`, `TestFastSAMPromptSelection`,
      `TestYoloSegNativeMasks`, `TestFastSAMTextSelection`,
      `TestYoloSegOpenCLParity`):
      - [ ] Real-checkpoint run: FastSAM-s.pt / FastSAM-x.pt converted to
            safetensors on the user's box (config rows in
            examples/FastSAM/README.md); check masks against ultralytics.
      - [ ] Real run of `--text` with openai/clip-vit-base-patch32 (real
            tokenizer.json + towers) against ultralytics' selection.

- [ ] Marigold diffusion depth / surface normals follow-ups (`TMarigoldPipeline`
      in neuralpretrained.pas + `examples/MarigoldDepth`, dc2979d4; checkpoints
      `prs-eth/marigold-depth-v1-1` / `prs-eth/marigold-normals-v1-1`, Ke et al.
      2024, arXiv:2312.02145). The SD2 `CLIPTextModel` 1024-wide config was
      checked against the real SD 2.1 `text_encoder/` (719fb4d2). Open:
      - [ ] Pico-fixture parity vs diffusers in the ~/x venv (tiny UNet + VAE,
            like the existing tools/sd_unet_*_fixture.py; a new Python tool
            needs no approval), < 1e-4 on the final depth map with fixed
            noise.
      - [ ] Real-checkpoint runs of examples/MarigoldDepth (FP32, `--int8`,
            `--gpu`) on the user's GPU box: the UNet is ~865M params (3.4 GB
            FP32), above the 2 GB cap on the dev box. SD UNet / VAE under
            OpenCL are covered only by pico tests on PoCL.

- [ ] LLaVA-NeXT (llava-v1.6, model_type `llava_next`) dynamic-resolution VLM
      importer follow-up to the landed `BuildLlavaFromSafeTensors`. The v1.6
      difference is the "anyres" image processing: the input is split into a grid
      of native-aspect tiles plus a global thumbnail, each tile is CLIP-encoded
      separately, and the per-tile patch grids are spatially unpadded and
      concatenated into one visual-token stream (a large accuracy gain on dense
      OCR/chart images over the v1.5 single-square crop). v1 scope: the anyres
      tile-split + per-tile encode + token-merge connector reusing the landed
      CLIP vision tower and Llama/Vicuna decoder; `examples/LlavaNextDescribe`
      caption. Pico-fixture parity < 1e-4 on the merged visual-token features.

- [ ] OpenCLIP / timm vision-tower real-checkpoint round-trip follow-up
      (`BuildOpenClipVisionTower` LANDED, commit 794a10ce, neuralpretrained.pas —
      `TNNetOpenClipReader` maps flat `visual.*` open_clip keys onto the HF
      `vision_model.*` graph `BuildClipVisionTower` reads; pico parity
      TestOpenClipVisionTowerParity < 1e-4 on the already-parity-verified CLIP
      vision graph): verify against the actual `open_clip` reference (laion
      ViT-L/14, ViT-g/14) — open_clip lib + LAION weights unavailable offline.

- [ ] Janus-Pro unified multimodal importer (`BuildJanusProFromSafeTensors[Ex]`,
      deepseek-ai/Janus-Pro-1B and Janus-Pro-7B). Architecturally distinct from
      every landed VLM (LLaVA / BLIP-2 / Qwen2-VL / PaliGemma / Florence-2) and
      from the diffusion image-generation stacks: Janus-Pro is a SINGLE
      autoregressive Llama-backbone transformer with TWO decoupled vision paths
      sharing one token stream — a SigLIP "understanding" encoder (reuse
      `BuildClipVisionTower` / SigLIP path) projected in for image→text, and a
      VQ "generation" path (`gen_vision_model` VQ tokenizer + `gen_embed` +
      `gen_head`) that emits DISCRETE image tokens decoded back to pixels.
      v1 scope: the understanding path (image-conditioned text, an
      `examples/JanusDescribe` caption) reusing the landed Llama decoder + VQ
      codebook layers. Image-GENERATION head (sample image tokens, VQ-decode to
      an RGB grid) as the noted follow-up. Pico-fixture parity < 1e-4 vs a
      float64 transformers oracle on the understanding logits.

- [ ] VMamba / Vision Mamba (Vim) state-space vision-backbone importer
      (`BuildVMambaFromSafeTensors[Ex]`, state-spaces / MzeroMiko VMamba and
      hustvl/Vim-* checkpoints). Ports the 2-D selective-scan vision backbone on
      top of the already-landed `TNNetSelectiveSSM` / `AddMambaBlock`: patch-embed
      stem → stacked SS2D blocks that run the selective scan over FOUR directional
      flattenings of the (H,W) grid (the cross-scan) and merge them, with the
      hierarchical down-sampling stages of a classification backbone. The reusable
      new piece is the 2-D cross-scan wrapper (four directional traversals of a
      depth-contiguous feature map feeding the existing 1-D SSM, then summed);
      everything downstream reuses the landed Mamba layer + classifier head.
      Pico-fixture top-1 parity vs a float64 oracle, plus reuse of the tracked
      ImageNet-val eval harness on a sliced real checkpoint.

- [ ] HunyuanVideo / Mochi-1 text-to-VIDEO DiT importer
      (`BuildHunyuanVideoFromSafeTensors[Ex]`, tencent/HunyuanVideo and the
      genmo/mochi-1 sibling). Distinct from the landed CogVideoX and the planned
      Wan / SVD / AnimateDiff video stacks: a dual-stream → single-stream MMDiT (separate
      image- and text-stream blocks that later fuse into joint blocks, like
      FLUX's MMDiT but over a spatio-temporal latent) with 3-D RoPE over the
      (T,H,W) token grid and a 3-D causal-VAE latent space. v1 scope: the
      transformer denoiser fed pre-computed text embeddings + a random latent,
      reusing the landed diffusion schedulers (`TNNetDiffusionScheduler` flow /
      DPM paths) for the sampling loop; the 3-D causal VAE decoder as a noted
      follow-up (a few latent frames → pixel frames). Pico-fixture parity < 1e-4
      vs a float64 transformers/diffusers oracle on one denoise step.

- [ ] BiRefNet / RMBG-2.0 follow-up (`BuildBiRefNetFromSafeTensors[Ex]` +
      examples/BackgroundRemoval landed; pico parity and OpenCL parity only):
      run ZhengPeng7/BiRefNet and briaai/RMBG-2.0 at 1024x1024 on the user's GPU
      box (`--gpu`, also CPU) and compare the mask with the official
      `transformers` remote-code output before README calls it supported.

- [ ] ViTMatte trimap-based image matting follow-ups (Yao et al. 2023,
      arXiv:2305.15272; `BuildViTMatteFromSafeTensors[Ex]`, `ViTMatteEstimateAlpha`,
      `TrimapFromMask` and examples/ImageMatting are done; pico parity
      `TestViTMatteParity` plus OpenCL parity):
  - [ ] Real hustvl/vitmatte-small-composition-1k run on the GPU box (`--gpu`,
        also CPU) compared with the transformers output before README calls
        it supported.

- [ ] Robust Video Matting (Lin et al. WACV 2022, arXiv:2108.11515,
      PeterL1n/RobustVideoMatting; `rvm_mobilenetv3.pth` is GPL-3.0, so load it
      at run time and never ship it). The MobileNetV3 importer
      (`BuildRVM[FromSafeTensors[Ex]]`, `TRVMMatting`) and examples/VideoMatting
      are done; open:
  - [ ] Real-checkpoint run on the GPU box (`--gpu`) before README calls it
        supported.
  - [ ] ResNet-50 real checkpoint: `rvm_resnet50.pth` was not on the dev box;
        run `tools/rvm_tiny_fixture.py --variant resnet50 --real FILE` and
        compare a 128x96 clip, then a GPU run, before README calls it tested.
  - [ ] Memory: the real `rvm_mobilenetv3.pth` at 640x480, ratio 0.75 peaked at
        1.7 GB RSS on CPU (dev box). Find which activations dominate (the
        full-res refiner maps?) before 720p/1080p runs; check the low-memory
        mode and whether the full-res layers can drop their outputs early.
  - [ ] Real-checkpoint check of `--segmentation` and `--refiner
        fast_guided_filter` with `rvm_mobilenetv3.pth` against the official
        model (`tools/rvm_tiny_fixture.py --real` only runs the DGF matte).

- [ ] Hunyuan-DiT bilingual text-to-image importer
      (`BuildHunyuanDiTFromSafeTensors[Ex]`, Tencent `Hunyuan-DiT`). A distinct
      DiT from the landed PixArt/MMDiT stacks: a cross-attention DiT
      conditioned on BOTH a bilingual CLIP and an mT5 text encoder (two separate
      cross-attn streams concatenated), 2-D rotary position embedding on the
      image tokens, and a "skip-connection" (U-Net-style long skips between the
      first and second half of the transformer blocks, fused by a Linear). The
      reusable new pieces are the dual-encoder cross-attention wiring and the
      DiT-level long-skip Linear merge; reuse the landed VAE decoder + scheduler
      and scope a small parity fixture.
- [ ] LTX-Video text-to-video DiT importer (`BuildLTXVideoFromSafeTensors[Ex]`,
      Lightricks `LTX-Video`). Distinct from the landed CogVideoX and the planned
      Wan / SVD video importers: a single-stream MMDiT-style video DiT operating on tokens
      from a high-compression causal video VAE (patchified space-time latents with
      3-D rotary position embedding), conditioned on a T5 text encoder (landed),
      with rectified-flow sampling. High-value because it reuses the landed
      T5 tower + rectified-flow path and only the causal video-VAE patch
      tokenizer + 3-D RoPE wiring are new; scope a pico latent-space parity
      fixture (the full VAE decode can be a follow-up like the other video
      importers).
- [ ] Pixtral vision-language importer (`BuildPixtralFromSafeTensors[Ex]`,
      mistralai `Pixtral-12B`, model_type "pixtral"). Distinct from the landed
      LLaVA / Qwen2-VL / PaliGemma VLMs: a native-resolution ViT vision encoder
      with 2-D RoPE and a block-diagonal attention mask over a variable number of
      image patches, a GELU MLP connector, and a Mistral decoder (importer already
      landed) where each image is spliced in as a flat run of patch tokens framed
      by `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` markers. The reusable new piece is
      the 2-D-RoPE variable-resolution vision tower + the patch-token splicing
      position builder; verify the tower against a transformers reference and the
      decoder against the landed Mistral parity fixture.
- [ ] Sana text-to-image importer (`BuildSanaFromSafeTensors[Ex]`, NVIDIA /
      Efficient-Large-Model `Sana_*`). A genuinely different image-generation
      stack from the landed PixArt/MMDiT path: a LINEAR-attention DiT denoiser
      (Sana's "linear DiT" replaces softmax SDPA with the landed
      `TNNetLinearAttention` plus a Mix-FFN), a Gemma decoder-only text encoder
      (reuse the landed Gemma importer), and a deep-compression autoencoder
      (DC-AE, f32 spatial compression) in place of the SD VAE. High-value because
      it exercises the linear-attention path end-to-end in a real generative model
      and reuses three already-landed subsystems; scope a small `Sana-0.6B` /
      `Sana-Sprint` parity fixture like the other importers.
- [ ] InternVL vision-language importer (`BuildInternVLFromSafeTensors[Ex]`,
      model_type "internvl_chat", e.g. OpenGVLab/InternVL2-1B). Distinct from the
      landed LLaVA / PaliGemma / Qwen2-VL VLMs: an InternViT vision tower + a
      PIXEL-UNSHUFFLE downsampler (`TNNetSpaceToDepth`) feeding an MLP projector
      into a Qwen2 / InternLM2 decoder (both importers already landed). The reusable
      new piece is the pixel-unshuffle token reducer + dynamic-tiling image
      preprocessor; verify on the 1B checkpoint against a transformers reference.
- [ ] DINOv3 ViT backbone importer follow-ups (`BuildDINOv3FromSafeTensors[Ex/WithConfig]`
      LANDED, HF model_type "dinov3_vit", facebook/dinov3-*; pre-LN ViT + LayerScale +
      2-D AXIAL RoPE on patch tokens (TNNetVisionRoPE2D + AddMultiHeadVisionRoPE2DAttention),
      register tokens prepended after CLS, BERT-unfused q/k/v/o_proj with UNbiased key;
      parity < 1e-4 vs a float64 HF DINOv3ViTModel oracle, scalar + AVX2 green):
  - [ ] use_gated_mlp (gate/up/down_proj; silu/gelu gate) coded with pico parity
        TestDINOv3GatedMLPParity; no real vith16plus / 7B checkpoint run.

- [ ] Kandinsky 2.2 unCLIP text-to-image importer
      (`BuildKandinskyPriorFromSafeTensors[Ex]` + `BuildKandinskyDecoderFromSafeTensors[Ex]`,
      kandinsky-community `kandinsky-2-2-prior` + `kandinsky-2-2-decoder`). Distinct
      from every landed diffusion stack (SD UNet / PixArt / DiT / MMDiT block), which
      denoise in a VAE LATENT conditioned on a TEXT SEQUENCE: Kandinsky is a two-stage
      unCLIP pipeline. Stage 1 is a DIFFUSION PRIOR — a small transformer
      (`PriorTransformer`) that denoises a single CLIP IMAGE embedding vector
      conditioned on the CLIP TEXT embedding + pooled text (the genuinely-new piece:
      the model's "tokens" are [text-emb, pooled-text, time-emb, noised-image-emb,
      learnable-final] and the target is the clean image embedding, NOT a spatial
      latent). Stage 2 is a UNet decoder conditioned on that predicted image embedding
      (via an `image_embeds` add-embedding, no cross-attn text stream) denoising in a
      MoVQ (VQ-VAE) latent. Reuse: the landed CLIP text/image towers (image-emb
      conditioning), `BuildSDUNetFromSafeTensors` for the decoder UNet trunk (add the
      image-embeds projection path behind a config flag), `BuildVqModelFromSafeTensors`
      / VQ decode for MoVQ, and an existing DDIM/UniPC scheduler for both diffusion
      loops. The reusable new code is the `PriorTransformer` (a sequence-of-embeddings
      denoiser) + the image-embedding add-conditioning on the decoder UNet. Scope a
      pico parity fixture for each stage against a diffusers float64 oracle and an
      `examples/KandinskyGenerate` end-to-end ("a red fox in snow" -> tiny CPU image).

- [ ] Llama 3.2 Vision (mllama) cross-attention VLM importer
      (BuildMllamaFromSafeTensors[Ex], model_type "mllama", e.g.
      meta-llama/Llama-3.2-11B-Vision-Instruct). DISTINCT from the landed
      Qwen2-VL / Florence-2 / LLaVA paths, which fuse vision by PREPENDING visual
      tokens into the text sequence: mllama interleaves dedicated CROSS-ATTENTION
      decoder layers (cross_attn_layers) that let the text stream attend to a frozen
      ViT vision tower's patch features, gated by a learnable tanh gate
      (cross_attn_attn_gate / cross_attn_mlp_gate, zero-init so the base LM is
      unchanged at start). Genuinely-new code: the vision tower (a ViT with a
      pre/post tile-position embedding + global+local transformer stack over image
      TILES) feeding the cross-attention layers, the tanh-gated cross-attn residual
      injection (reuse TNNetCrossAttention + a learnable scalar gate), and the
      per-layer self-attn-vs-cross-attn schedule; the text self-attention decoder is
      the landed Llama backbone. v1 may take the vision tower's tile features as a
      precomputed TNNetInput (the Qwen2-VL "merged tokens as input v1" stance), then
      drop the shortcut. Pico parity < 1e-4 vs a float64 HF MllamaForConditionalGeneration
      oracle + an examples/LlamaVisionDescribe captioning a tiny CPU image.

- [ ] Grounding DINO open-vocabulary detection importer
      (`BuildGroundingDINOFromSafeTensors[Ex]`, model_type "grounding-dino",
      e.g. IDEA-Research/grounding-dino-tiny). Distinct from the landed OWL-ViT
      path: GDINO is a text-conditioned DETR with a Swin backbone, a BERT text
      encoder, a cross-modality feature enhancer (deformable image self-attn +
      bi-directional text<->image cross-attn) and a cross-modality decoder whose
      queries attend to BOTH towers. Reuse BuildSwinFromSafeTensors (image),
      BuildBertFromSafeTensors (text) and TNNetCrossAttention for the fusion;
      output = boxes + per-query token-similarity logits scored against the
      prompt's token spans. Pico-fixture parity + an examples/GroundingDINODetect
      ("detect: a cat. a remote." -> boxes) demo.

- [ ] YOLO-World v2 importer follow-ups (BuildYoloWorld[FromSafeTensors[Ex]] LANDED: folds CLIP prompt
      embeddings into the C2fAttn attention + BNContrastiveHead convs of the shared
      YOLOv8 builder (TestYoloWorldParity, TestYoloWorldClipTextRoute);
      examples/YoloDetect takes --prompts/--clip/--image):
  - [ ] Run a real yolov8s-worldv2 checkpoint + openai/clip-vit-base-patch32 on a
        photo and compare boxes/scores with ultralytics (only the random pico
        fixture is tested; the module semantics come from memory of the
        ultralytics source, which is not installed here).
  - [ ] Checkpoint route: ultralytics ships yolov8s-worldv2.pt as a pickled
        model object (AGPL-3.0); read it through neuraltorchbin.pas or document a
        Pascal-only conversion to a safetensors state_dict + config.json.
  - [ ] Re-prompt without reloading: keep the gl / cv3.i.2 / cv4.i tensors and
        rewrite the folded convs for a same-count prompt list (a new count still
        changes the conv output sizes).
  - [ ] YOLO-World v1 (yolov8s-world: ImagePoolingAttn + L2 ContrastiveHead,
        head at model.23) is rejected; add it only if a user needs it.
  - [ ] Measure decode cost vs plain YOLOv8 at 640 with 80 prompts (the
        attention logit conv is dense over heads: Channels * prompts * heads).

- [ ] SAM 2 promptable image + VIDEO segmentation importer
      (`BuildSAM2FromSafeTensors[Ex]`, e.g. facebook/sam2-hiera-tiny). The landed
      SAM v1 path covers the single-image ViT encoder + mask decoder; SAM 2 adds
      the pieces that make it a distinct model: a Hiera hierarchical image
      encoder, a memory-attention block that conditions the current frame on a
      memory bank of past-frame embeddings + object pointers, and a memory
      encoder that writes mask predictions back into the bank. v1 scope = single
      image (skip the bank); follow-up = the streaming video loop. Reuse the SAM
      prompt encoder + two-source TNNetCrossAttention. examples/SAM2Segment
      (point/box prompt on one frame, then carry the mask across a short clip).

- [ ] Depth Anything V2 importer follow-ups (BuildDepthAnythingV2FromSafeTensors[Ex]
      LANDED, commit 51036f9, depth_anything model_type, e.g.
      depth-anything/Depth-Anything-V2-Small-hf — DINOv2 ViT backbone -> DPT
      reassemble+fusion neck + 3-conv depth head, TDPTConfig.OutIndices block
      selection, pico parity TestDepthAnythingV2Parity max|diff|<1e-4 vs
      transformers float64 DepthAnythingForDepthEstimation; examples/DepthAnythingV2):
  - [ ] real-checkpoint parity not run (no weights downloaded).
  - [ ] metric-depth Depth-Anything-V2 (indoor/outdoor, depth_estimation_type
        "metric") untested on a real ckpt.
  - [ ] register-token DINOv2 backbones still rejected by BuildDPT:
        transformers' DepthAnything/DPT reassemble stage drops only the CLS row,
        so its own forward fails on a dinov2_with_registers backbone (no oracle).
        Dropping CLS + registers (the facebookresearch get_intermediate_layers
        behaviour) needs a user decision. The SwiGLU backbone is coded with pico
        parity TestDepthAnythingV2SwiGLUParity.
  - [ ] real keep_aspect_ratio run (518, ensure_multiple_of 14) with
        DPTPreprocessImage on a photo; the example has no image input yet.
- [ ] Video Depth Anything importer (temporally consistent depth for long videos;
      BLOCKED on user approval: the pico parity needs a NEW Python oracle script in
      tools/ (reference DPTHeadTemporal forward in the ~/x venv); ask first.
      Pascal-only pieces that can go ahead without it: the AlignDepthScaleShift
      least-squares routine (hand-derived tests) and the frame-folder reader.
      DepthAnything/Video-Depth-Anything, video_depth_anything_vits.pth, Apache-2.0
      Small). It is the landed Depth Anything V2 stack (DINOv2 encoder per frame ->
      DPT neck) whose head gains temporal motion modules: self-attention along the
      FRAME axis per spatial cell with a sinusoidal temporal position embedding,
      inserted on the coarse reassembled levels and the fusion path (check the exact
      placement against the reference DPTHeadTemporal). Reuse: BuildDPT /
      BuildDepthAnythingV2 for the per-frame trunk, neuraltorchbin.pas to read the
      .pth directly, the landed SDPA over a (NumFrames,1,C) per-cell reshape for the
      temporal block (share that block with the AnimateDiff motion-module task below
      instead of coding two). Inference driver: 32-frame windows with overlap and
      keyframes, per-window least-squares scale+shift alignment of the overlapping
      frames, then linear blend (one reusable AlignDepthScaleShift routine; factor
      the closed-form s*a+t solve out of MarigoldEnsembleDepth). Pico parity vs the
      reference float64 forward on a 4-frame clip; examples/VideoDepth reads a folder
      of frames (same input convention as examples/VideoMatting / ObjectTracking) and
      writes per-frame colour depth PPMs + an animated GIF via the landed GIF writer,
      with a README comparing the flicker of per-frame examples/DepthAnythingV2
      output against the temporal model.

- [ ] Stable Diffusion VAE decoder importer follow-ups (BuildVaeDecoderFromSafeTensors[Ex],
      diffusers AutoencoderKL decoder; TestVaeDecoderParity vs a numpy float64 oracle):
  - [ ] real-checkpoint (stabilityai/sd-vae-ft-mse) parity (diffusers is in the
        ~/x venv; not run yet). The SDXL VAE: the earlier note here said it
        "uses different group counts / multi-head attention"; no code or
        config in this repository supports that, and as recalled its
        `vae/config.json` differs from SD 1.5's only in `scaling_factor`
        (0.13025) and `sample_size`. XL10 of the SDXL entry below loads the
        real file and settles it.
  - [ ] SD UNet importer follow-ups (BuildSDUNetFromSafeTensors[Ex] + SDUNetDenoise;
        TestSDUNetParity):
    - [ ] Real Stable Diffusion text-to-image from a diffusers folder. The SD 1.x
          pipeline + CLI exist (TStableDiffusionPipeline, examples/StableDiffusion;
          pico parity on tests/fixtures/tiny_sd15 from
          tools/make_pico_sd_pipeline_fixture.py). Open pieces:
      - [ ] Real-checkpoint run of SD 1.5 (runwayml/stable-diffusion-v1-5 F32
            safetensors) on the user's GPU box with examples/StableDiffusion
            --gpu; FP32 UNet ~3.4 GB does not fit the dev box. Then
            per-component parity against diffusers on the real weights (the ~/x
            venv oracle recipe).
      - [ ] Sampler gaps behind SamplerNotice (DDIM/PNDM/Euler/Euler a/DPM++ 2M
            are mapped with diffusers parity): UniPCMultistepScheduler (smUniPC
            has only a numpy oracle; diffusers takes N of N+1 points like DPM),
            PNDM PRK warm-up, DDPMScheduler (smDDPM ignores the stride).
            Euler sigma_min / sigma_max overrides and final_sigmas_type
            "sigma_min" (noticed, not done). Continuous sigmas for the 4-channel
            inpaint blend: see the Differential Diffusion item below.
      - [ ] Latent Consistency Models follow-ups (LCM-LoRA sampling
            `--sampler lcm` on TNNetLCMScheduler, 1a31f710; LCM-distilled
            UNets via time_cond_proj_dim, 0bfbb06b):
        - [ ] Real LCM-LoRA run on the user's GPU box:
              latent-consistency/lcm-lora-sdv1-5 through --lora + --sampler lcm,
              4 steps, guidance 1.0 and 1.5. Check that every LoRA key of that
              file merges (the pico LoRA test covers attention, proj_in, ff,
              conv1 and time_emb_proj only).
        - [ ] Real LCM-distilled run on the user's GPU box:
              SimianLuo/LCM_Dreamshaper_v7, 4 steps, guidance 8.5, text-to-image
              and --init-image. Its unet is F32 safetensors; check the load and
              the image.
        - [ ] BuildControlNet ignores a ControlNet config's time_cond_proj_dim
              (no cond_proj wiring, no refusal); refuse it or wire it like
              BuildSDUNet if an LCM-distilled ControlNet shows up.
        - [ ] SDXL LCM-distilled UNets (latent-consistency/lcm-sdxl): the
              importer builds guidance + add_embeds together; untested.
              The pipeline runs an SDXL folder after XL5 of the entry
              "SDXL text-to-image in `TStableDiffusionPipeline`" below;
              run this checkpoint on Colab after XL10.
        - [ ] Decide the LCM img2img schedule for LCM-LoRA. Today smLCM img2img
              follows LatentConsistencyModelImg2ImgPipeline (strength shrinks
              the origin grid, all steps run: 0.5 x 4 -> 499, 379, 259, 139).
              diffusers StableDiffusionImg2ImgPipeline + LCMScheduler (the
              documented LCM-LoRA img2img route, AutoPipelineForImage2Image)
              keeps the last int(steps * strength) of the full grid instead
              (-> 499, 259). Optionally offer that one too.
      - [ ] SD 2.x follow-ups (pico parity: tests/fixtures/tiny_sd2,
            TestStableDiffusion2*):
        - [ ] Real SD 2.1 run on the user's GPU box (768x768, v_prediction).
              stabilityai/stable-diffusion-2-1 is gone from the Hub; the
              sd2-community/stable-diffusion-2-1 mirror has the same files.
              Then 2.1-base (512, epsilon).
        - [ ] Inpainting with v_prediction has no fixture (inspection only: it
              noises with the same AddNoise as img2img). Add one if a v
              inpainting checkpoint shows up.
        - [ ] SD 2.x upcast_attention is ignored (all FP32); it matters only
              with the F16 item below.
        - [ ] SD 2.x depth-to-image follow-ups (TStableDiffusionDepth2Img,
              TestStableDiffusion2Depth2ImgParity):
          - [ ] Real stabilityai/stable-diffusion-2-depth run on the user's GPU
                box (512x512) with a depth map from another estimator
                (--depth-image).
          - [ ] DPT-Hybrid / plain-ViT DPT follow-ups (BuildDPT;
                TestDPTHybridDepthEstimationParity, TestDPTViTDepthEstimationParity):
            - [ ] Real Intel/dpt-hybrid-midas and Intel/dpt-large runs on the
                  user's GPU box (384x384; compare against transformers).
            - [ ] Non-native input size (TDPTConfig.InputWidth/InputHeight)
                  follow-ups:
              - [ ] Stock transformers refuses a non-native DPT-Hybrid input
                    and reshapes a non-square ViT DPT neck input to
                    sqrt(tokens); the oracle lifts both (image_size override,
                    patch grid handed to the neck). Our non-square DPT output
                    follows the DINOv2-backbone DPT path, not stock behaviour.
              - [ ] A DPT (not Depth Anything) neck level of odd size (an odd
                    patch grid with a 0.5 reassemble factor) is refused;
                    DPTFeatureFusionLayer bilinearly resizes the residual
                    instead.
              - [ ] DPTPreprocessImage has a size test only
                    (TestDPTResizeOutputSize); no pixel parity vs
                    DPTImageProcessor with keep_aspect_ratio.
            - [ ] readout "add" is built but has no fixture; BiT
                  preactivation layers, dilated stages (output_stride reached)
                  and batch-norm fusion units are refused.
            - [ ] FPC 3.x -O2 miscompiled `B <> (Flag and (I < 2))` in a for
                  loop in BuildDPT (garbage index register; rewritten with a
                  local boolean). Report upstream with a reduced case.
          - [ ] Depth2Img depth-estimator follow-ups (EstimateDepthMap;
                TestStableDiffusion2Depth2ImgEstimatorParity):
            - [ ] Real stabilityai/stable-diffusion-2-depth run with its own
                  depth_estimator on the user's GPU box (512x512); compare the
                  estimated depth with diffusers.
            - [ ] transformers with torchvision uses the torchvision uint8
                  resize for DPTImageProcessor; the oracle here is the PIL
                  backend (torchvision is not installed in ~/x).
        - [ ] SD 2.x x4 upscaler follow-ups (TStableDiffusionUpscaler,
              `--upscale-image` / `--noise-level`,
              TestStableDiffusionUpscalerParity):
          - [ ] Real stabilityai/stable-diffusion-x4-upscaler run on the
                user's GPU box (e.g. 128x128 -> 512x512, `--gpu`): check its
                unet/vae/scheduler configs load (the pico folder mirrors the
                layout from memory of the real configs), time it, and compare
                the image with diffusers.
          - [ ] diffusers' upscale pipeline takes a batch of images and
                num_images_per_prompt; the conditioner takes one image.
      - [ ] SD MultiDiffusion follow-ups (`PanoramaWindowWidth/Height`,
            `PanoramaStride`, `PanoramaCircular`, `VaeTileSize` over
            `TMultiDiffusionWindows`; examples/StableDiffusion `--panorama`,
            `--tile-upscale`, `--controlnet`; covered by
            TestStableDiffusionPanoramaOneWindowParity / TwoWindows /
            HintCrop and TestStableDiffusionVaeTiling):
        - [ ] diffusers StableDiffusionPanoramaPipeline oracle on a two-window
              pico canvas (needs a new fixture script; ask before adding
              Python). Same views when the stride divides side - window;
              diffusers steps the scheduler per view (equal for the linear
              samplers) and draws ancestral noise per view (here: once per
              canvas).
        - [ ] Real SD 1.5 runs on the user's GPU box: a 2048x512 panorama
              (default stride 64 vs 128 / 256, with and without
              `--panorama-wrap`) and a 512 -> 1024 / 2048 `--tile-upscale`
              with lllyasviel/control_v11f1e_sd15_tile (quality, time, peak
              memory); README outputs.
        - [ ] Tiled VAE encode follow-ups (`TiledVaeEncode` on the
              `TiledNetCompute` planner; `EncodeVaeImage` tiles under
              `VaeTileSize`, so img2img, `--tile-upscale` and every SD
              conditioner that encodes an image use it):
          - [ ] Measure tiled-vs-whole encode error on a real SD 1.5 VAE (the
                pico encoder is untrained: about 0.24 x max latent away from
                seams on a periodic image, about 2 x on an aperiodic one).
          - [ ] The same on the real Qwen-Image-2.1 VAE
                (`TQwenImage21VaeEncoder.EncodeTiled`, default 256/192, runs
                for every img2img / inpaint / edit encode) and its encode
                memory at 1024x1024; and on a real Marigold checkpoint with
                `TMarigoldPipeline.VaeTileSize` (encode and decode; e.g.
                `examples/MarigoldDepth --vae-tile 512` at 768 processing
                resolution) against the untiled depth map.
        - [ ] Refused with windows today: DeepCache over several windows (one
              cache set per window), GLIGEN (boxes in image coordinates mapped
              per window), Prompt-to-Prompt, DDIM / null-text inversion.
        - [ ] T2I-Adapter over several windows reruns the adapter per window
              and step; keep per-window features if it shows in a profile.
      - Moved to "High priority tasks" at the top of this file: SDXL text-to-image in `TStableDiffusionPipeline` (XL1-XL13).
      - [ ] F16 weights: the SD UNet / VAE / CLIP loaders are unverified on F16
            and *.fp16.safetensors variant files (pick the variant by name).
      - [ ] CLIP tokenizer.json (fast) path follow-ups:
        - [ ] The post_processor is not read: BosId / EosId come from the
              <|startoftext|> / <|endoftext|> added tokens. A CLIP-family
              tokenizer.json with other bos/eos names gets no BosId.
        - [ ] HF matches normalized added tokens in the NFC + whitespace-
              collapsed text; Encode matches them in the lowercased raw text
              (differs only on decomposed input).
        - [ ] IsWhitespaceCP vs the Rust regex \s (Unicode White_Space) of the
              CLIP Split: only ASCII whitespace, U+00A0 and U+3000 are tested.
      - [ ] int8 quality on a real SD 1.5 checkpoint (UNet + CLIP int8 vs FP32
            image, user's GPU box; `UNetInt8` / `TextEncoderInt8`, `--int8`),
            then int4 UNet weights (QuantizeWeightsInt4, the QwenImage --int4
            path) after the int8 check.
            Note, 2026-12-14 (Colab L4, through `WebUIServer`, which now sets
            `UNetInt8` and `TextEncoderInt8` for Stable Diffusion; OpenCL; a
            VM-only rename of the old VAE attention names, see "Found with real
            models" in the web UI section): 256 x 256, 50 PNDM steps, guidance
            7.5, seed 42, "a photo of an astronaut riding a horse on mars".
            int8: load 23.5 s, the 51 passes and the decode 14.1 s (about 0.28 s
            per step), peak RSS 17.0 GB, GPU 4,302 MiB. FP32, the same request:
            load about 32 s, about 0.45 s per step, 23.9 GB, 7,158 MiB. The two
            pictures have the same layout (a reddish plain, a grey sky, a figure
            on the right), but the int8 figure is harder to read as an astronaut
            than the FP32 one. One seed at a quarter of the native size is not a
            quality measure; 512 x 512 could not be run (the VAE decoder build
            needs more than 48 GB). The int4 half is not started.
      - [ ] Kept-pipeline size-change follow-ups (weight owners,
            BuildWeightOwner):
        - [ ] --gpu: the owners stay on the host, so each size change uploads
              the UNet weights (int8 codes or FP32) into the new net's own
              OpenCL context again. Arming the owners in one shared context
              (CreateOpenCLContextNet + ArmWeightOwnerInOpenCLContext, as the
              Qwen-Image VAE does) would make a size change upload nothing;
              measure on the GPU box first.
        - [ ] A different IP-Adapter file still re-reads the UNet (the owner
              holds the IP-Adapter attention weights).
      - [ ] Per-prompt caching of the cross-attention text K/V (low payoff,
            ~0.4% of a 512x512 SD 1.5 pass: 2*77*768*sum(C)=1.5 GMAC over the
            16 attn2 blocks vs ~400 GMAC). Needs a TNNet mechanism to skip the
            layers that depend only on the text input (AddSDTransformer2D's
            TSDAttnLayers.Blocks[].Cross.K / Cross.V) while it is unchanged, and two
            caches, because CFG alternates the cond and uncond text every step
            (or run CFG as one batch-2 pass).
      - [ ] Follow-ups of the ControlNet / T2I-Adapter / inpainting conditioners
            (`TStableDiffusionControlNet`, `TStableDiffusionT2IAdapter`,
            `TStableDiffusionInpainter` on `TStableDiffusionConditioner`;
            examples/ControlNetCanny, T2IAdapterSketch, DiffusionInpainting):
        - [ ] Real-checkpoint runs on the user's GPU box (--gpu, also --int8):
              lllyasviel/sd-controlnet-canny, TencentARC/t2iadapter_sketch_sd15v2
              and runwayml/stable-diffusion-inpainting (plus the blended mode on
              SD 1.5). The conditioners' OpenCL and int8 paths only ran on the
              pico (CPU) so far. These runs (and the Marigold one) also re-check
              the UNet config head-count fix on real checkpoints.
        - [ ] T2I-Adapter on a plain DownBlock2D that has a downsampler (the
              feature goes after the downsampler, in place on the last skip):
              coded from the diffusers source, no fixture has such a block.
        - [ ] Composed-conditioner follow-ups: (1) parity for ControlNet / T2I on
              img2img and inpainting (diffusers StableDiffusionControlNetImg2Img /
              Inpaint pipelines; the multi-conditioner runs them, untested, and
              diffusers' ControlNet-inpaint prepares its control image with the
              mask); (2) IP-Adapter + img2img / inpainting parity (code path
              shared with the tested InstructPix2Pix case); (3) a T2I MultiAdapter
              test (diffusers MultiAdapter adapter_weights).
        - [ ] Real-checkpoint run of a global_pool_conditions ControlNet
              (lllyasviel/control_v11e_sd15_shuffle).
      - [ ] Textual inversion on a real checkpoint: SD 1.5 with a
            sd-concepts-library learned_embeds.safetensors and an A1111 .pt
            (e.g. EasyNegative); only the pico fixture is tested.
      - [ ] Textual inversion: mixed-case tokens never expand to their N
            vectors (diffusers' maybe_convert_prompt looks the lowercased
            token up by the token as given; ported as is). Decide whether to
            expand them anyway (A1111 does) at the cost of diffusers parity.
      - [ ] CLIP lowercasing (LowercaseCP: the text, AddToken and normalized
            added tokens) covers only ASCII, Latin-1 and Latin Extended-A; HF
            lowercases all of Unicode (Greek, Cyrillic, ... differ). The
            added-token match needs the lowercase to keep the byte length.
      - [ ] Old A1111 .pt embeddings saved before torch 1.6 (legacy non-zip
            pickle) are rejected by TNNetTorchBinReader.
      - [ ] Prompt control in TStableDiffusionPipeline follow-ups (long prompts:
            MaxPromptChunkCount / `--max-prompt-chunks`; A1111 weighting:
            ParseSDPromptWeights / `--no-prompt-weighting`; pico parity vs a
            float64 lpw reimplementation). Open:
        - [ ] Run a long weighted prompt on real SD 1.5 (pico only so far).
        - [ ] A1111 extras not done: moving a chunk split back to a nearby
              comma, per-chunk mean restore (lpw restores the whole prompt's
              mean, which is what is coded).
      - [ ] IP-Adapter image prompts in TStableDiffusionPipeline follow-ups
            (TStableDiffusionIPAdapter, h94/IP-Adapter ip-adapter_sd15,
            StableDiffusion --ip-adapter/--ip-image/--ip-scale):
        - [ ] Run h94/IP-Adapter ip-adapter_sd15 on real SD 1.5 (only the pico
              fixture is tested).
        - [ ] IP-Adapter extras: set_ip_adapter_scale per-block dicts
              (style/layout), several adapters/images, ip_adapter_masks,
              ip-adapter-plus (Resampler), FaceID, SDXL.
        - [ ] Conditioner follow-ups from the 2026-10-22 batch:
              (1) cross-check CannyEdges against a real cv2.Canny run (cv2 is
              not in the ~/x venv; needs user approval to install it);
              (2) rerun tools/make_pico_sd_conditioning_fixtures.py in full and
              confirm the committed ControlNet / T2I / inpaint fixtures come out
              byte-identical after the --nonsquare-only / --inpaint-strength-only
              / --ip-adapter-only refactors;
              (6) img2img / inpaint parity covers only images already at the
              output size: add a fixture whose sides are not a VAE-factor
              multiple (diffusers resizes a PIL image with lanczos after uint8
              rounding, a tensor with torch interpolate) and check the resize.
      - [ ] InstructPix2Pix instruction-based image editing follow-ups
            (TStableDiffusionInstructPix2Pix, checkpoint timbrooks/instruct-pix2pix;
            examples/StableDiffusion --edit-image / --image-guidance):
        - [ ] Run timbrooks/instruct-pix2pix on the user's GPU box (only the pico
              fixture is tested; its F32 safetensors / fp16 variants unchecked).
        - [ ] InstructPix2Pix extras: an --edit-image whose
              sides are not a VAE-factor multiple (resize parity, see (6)
              above). PAG and SAG are refused with InstructPix2Pix (diffusers
              has no such pipeline).
      - [ ] FreeU follow-ups (`TNNetFreeUFourierFilter`,
            examples/StableDiffusion `--freeu`):
        - [ ] FreeU follow-up: a with/without image pair from the GPU box on a
              real SD 1.5 checkpoint (`--freeu sd15`) for the README section,
              and its UNet pass time with and without FreeU.
        - [ ] FreeU follow-up: an `sdxl` preset (0.6, 0.4, 1.1, 1.2 in the diffusers
              FreeU docs); BuildSDUNet already applies FreeU to SDXL configs
              (up blocks 0 and 1). Planned as part of XL9 of the entry "SDXL
              text-to-image in `TStableDiffusionPipeline`" above.
      - [ ] DeepCache follow-ups (`TStableDiffusionPipeline.DeepCacheInterval`,
            examples/StableDiffusion `--deepcache N --deepcache-branch B`):
        - [ ] GPU box: SD 1.5, 50 steps DDIM, `--deepcache 2/3/5` (branch 0 and
              the default) vs off: time per image and image pairs in
              examples/StableDiffusion/README.md.
      - [ ] Self-Attention Guidance for the SD UNet: the with/without image
            pair on SD 1.5 from the GPU box in examples/StableDiffusion/README.md
            (`--sag-scale 0.75`). The pipeline side is done
            (`TStableDiffusionPipeline.SAGScale`, `--sag-scale`,
            TestStableDiffusionSAG*: pico parity vs diffusers with reference
            numbers hardcoded from an ad hoc run; tools/make_pico_sd_pipeline_fixture.py
            has no SAG mode).
      - [ ] Prompt-to-Prompt editing follow-ups in TStableDiffusionPipeline
            (Hertz et al. 2022, arXiv:2208.01626; `--edit-prompt`,
            `--invert-image`, `--null-text`):
        - [ ] Prompt-to-Prompt on a real checkpoint (SD 1.5) on the user's
              GPU box: swap, refine and reweight from a seed and from an
              inverted photo; LocalBlend (the reference's mask that limits
              the edit to the edited words' region) is not ported. Also run
              `--invert-image --null-text` (with and without `--edit-prompt`)
              there: reconstruction quality at guidance 7.5.
        - [ ] Null-text inversion follow-ups (b5f693ec..59dcdab1):
          - [ ] OpenCL: with OpenCL on, `NullTextInversion` still builds a
                trainable FP32 UNet on the CPU; 50 steps x 10 inner steps is
                up to 500 CPU forward+backward passes. Error-only on the
                OpenCL UNet was not tried: check that the device forward
                leaves every backward cache (GroupNorm's normalized input,
                attention probabilities, ...) on the host, or add a device
                backward.
          - [ ] Decide: DDIM / null-text inversion encode through
                `EncodeVaeImage`, so with `VaeTileSize` set on a large image
                they now invert a TILED encode (a948d626). They refuse
                panorama windows but not `VaeTileSize`; either refuse it too
                or pin that the tiled latent inverts acceptably.
- [ ] Differential Diffusion (Levin & Fried 2024, arXiv:2306.00950) follow-ups
      (SD: `TStableDiffusionDifferentialImg2Img`,
      `DifferentialDiffusionRegenerateMask`, examples/StableDiffusion
      `--change-map`; pico parity vs exx8 SD2/diff_pipe.py). The convention is
      white = change most; the reference's own maps are white = keep (its
      `map > i / N` keeps the image). Open:
      - QwenImage (`TQwenImage21Pipeline.EncodeChangeMap`, examples/QwenImage
        `--change-map`; threshold index follows the Flux differential
        reference, blend with 1 - change > i / N after step i, never after the
        last step; invariants in `TestQwenImage21ChangeMap`). Open:
        - [ ] Real Qwen-Image-2.1 run on the user's GPU box (horizontal
              gradient at strength 1 and 0.6).
        - [ ] Optional pico parity: an ad hoc ~/x venv loop of
              QwenImage21Pipeline img2img plus the Flux reference's blend
              (feeding our FPC noise), hardcoded into a test; today only
              invariants pin the QwenImage side.
        - [ ] SD and QwenImage use different step indices (SD: the exx8 SD2
              before-step-i convention, threshold (i+1)/N after step i;
              QwenImage: Flux's i/N) and different latent resizes (SD
              bilinear, QwenImage nearest as Flux): keep or unify only after
              a real side-by-side run.
      - [ ] Real checkpoint run (SD 1.5) on the user's GPU box: a horizontal
            gradient and a depth-derived map.
      - [ ] The 4-channel `TStableDiffusionInpainter` blend still refuses the
            continuous-sigma schedules (`AcceptsSigmaSchedule` = 9-channel
            only); `AfterStep` now gets the next noise level on both paths
            (sqrt(ab), sqrt(1-ab)), so it could accept them, after a pico
            parity vs diffusers' inpaint pipeline with Euler Karras.
- [ ] IC-Light relighting on the SD 1.5 pipeline (lllyasviel/IC-Light,
      Zhang et al. ICLR 2025, `gradio_demo.py` / `gradio_demo_bg.py`):
      `TStableDiffusionICLight` (`Relight`) and examples/StableDiffusion
      `--relight PNG --iclight FILE` landed; open:
      - [ ] (f) Real run on the user's GPU box (fc and fbc, `--int8` too). The
            img2img start / highres pass now follow the truncated Karras
            schedule (fed30990), so check the highres output there.
      - [ ] (g) A whole `Relight` parity test with DPM++ 2M SDE Karras (the
            example's default) against the gradio reference; today the four
            IC-Light tests sample with DDIM.
      - [ ] (h) `gradio_demo_bg.py` was not checked: the fbc low-res pass is
            assumed txt2img, guidance 2.0 is used for fbc (its default may be
            7.0), and its own light presets (gradients, grey) are not ported.
- [ ] Karras / continuous-sigma img2img follow-ups (fed30990, e9fe925f): pico
      parity vs a diffusers oracle for img2img with Euler linspace, Euler a
      Karras (per-step ancestral noise) and 9-channel inpainting below
      strength 1 with Karras (only DPM++ 2M, SDE and Euler Karras are pinned
      against diffusers; `TestImg2ImgSigmaScheduleTruncation` pins the t_start
      cut by hand). Needs a new oracle generator; no Python was added for
      it (ask the user how to produce it). The flow-match `sde-dpmsolver++` step is pinned only
      by hand-computed and invariant tests, with no diffusers trajectory, and the
      Qwen-Image pipeline draws its SDE noise from RandG (no step-noise hook).
- [ ] GLIGEN on a real checkpoint (`masterful/gligen-1-4-generation-text-box`)
      on the user's GPU box: boxes land where asked, timing with the fusers on
      vs after the gates close; and `gligen-1-4-inpainting-text-box` with
      `--gligen-inpaint-image` (only the boxes change).
- [ ] GLIGEN text-image variant (`gligen-1-4-generation-text-image-box`:
      `linears_text` / `linears_image`, CLIP image embeddings as grounding).
- [ ] CogVLM / CogVLM2 vision-language importer (`BuildCogVLMFromSafeTensors[Ex]`,
      model_type "cogvlm"/"cogvlm2"). Architecturally distinct from the
      shared-trunk VLMs already imported (LLaVA / Florence2 / Blip2):
      CogVLM routes IMAGE tokens and TEXT tokens through SEPARATE per-block
      weights — a dedicated "visual expert" with its own QKV and FFN matrices
      running in parallel with the language QKV/FFN, selected per token by
      modality. The importer needs a token-type-routed block builder (text
      experts vs vision experts sharing the attention score space), the EVA-CLIP
      ViT image encoder + MLP adapter, and a pico safetensors parity fixture
      (`make_pico_cogvlm_fixture.py`, reusing the slice-real-checkpoint pattern)
      checked < 1e-4 vs a transformers float64 oracle. Add a CV captioning /
      VQA smoke under examples/ once a small checkpoint is obtainable offline.
- [ ] Mask2Former universal-segmentation importer follow-ups
      (BuildMask2FormerFromSafeTensors[Ex], model_type "mask2former";
      masked-attention decoder + per-query mask/class heads, RunMask2FormerSemantic +
      DecodeMask2FormerSemantic, TestMask2FormerParity ~1.2e-7 < 1e-4,
      examples/UniversalSegmentation). Deferred follow-ups:
      (a) wire the full Swin backbone + FPN pixel decoder (mask_features + 3 multi-scale
          memory levels with level_embed + sine pos) into ONE forward — v1 takes the
          pixel-decoder outputs as PRECOMPUTED TNNetInput feature maps (mirroring Mask
          R-CNN v1's FPN-input stance); the masked-attention decoder + heads are complete;
      (c) multi-head cross-attention beyond the pico 1-head fixture is wired generically
          (Heads loop) but only parity-verified at Heads=1;
      (d) a real-checkpoint smoke once a swin-tiny-semantic checkpoint is obtainable
          offline (the importer is config-driven and ready).
      (f) the pico fixture's `semantic_map` is class 3 everywhere, so
          `TestMask2FormerParity`'s semantic check is weak (the synthetic cases in
          `TestMask2FormerSemanticDecodeReference` carry it); a fixture with varied
          output would make the real-forward check meaningful.
- [ ] EoMT (Encoder-only Mask Transformer, Kerssies et al. CVPR 2025,
      arXiv:2503.19108) universal-segmentation importer follow-ups for
      transformers' EomtForUniversalSegmentation (model_type "eomt",
      tue-mps/coco_panoptic_eomt_*_640, tue-mps/ade20k_semantic_eomt_*_512,
      tue-mps/coco_instance_eomt_*_640):
  - [ ] Real-checkpoint smoke on the user's box (no EoMT checkpoint was run;
        the importer assumes the transformers key names without a prefix, as
        EomtForUniversalSegmentation.save_pretrained writes them), e.g.
        `UniversalSegmentation --model eomt --model-dir
        coco_panoptic_eomt_large_640 --image photo.jpg` and an
        ade20k_semantic_eomt_large_512 split run; then flip the README status
        from "planned (coded)" to supported.
  - [ ] model_type "eomt_dinov3" (transformers models/eomt_dinov3): the same
        head over a DINOv3 trunk (RoPE 2-D, LayerScale); reuse the DINOv3
        builder pieces (AddMultiHeadVisionRoPE2DAttention) and the EoMT head
        code; needs a pico fixture like tiny_eomt.
  - [ ] Fast-processor backend: the port matches EomtImageProcessorPil (PIL
        uint8 bilinear); transformers' default fast processor resizes with
        torchvision antialias. Measure the gap on a real photo first.
- [ ] NAFNet image-restoration importer follow-ups (BuildNAFNetFromSafeTensors[Ex]
      + TNAFNetConfig LANDED — TNNetSimpleGate gate layer + Simplified Channel
      Attention + U-Net of NAFBlocks with LayerNorm2d / depthwise 3x3 / PixelShuffle;
      pico parity TestNAFNetParity < 1e-4 vs a numpy float64 oracle;
      examples/ImageRestoration end-to-end CPU denoise):
  - [ ] Real official NAFNet denoise/deblur checkpoint parity (offline env — the
        weights are large / not redistributable).
  - [ ] NAFBlock dropout + the wider official width/block configs are wired by
        config but only the small pico shape is parity-pinned.
- [ ] SwinIR transformer image-restoration importer follow-ups
      (BuildSwinIRFromSafeTensors[Ex] + TSwinIRConfig LANDED — RSTB of Swin
      window/shifted-window attention + 3x3 conv residual + pixel-shuffle upsample
      tail, reusing the landed Swin attention blocks, NO new leaf layers; pico parity
      TestSwinIRParity / TestSwinIRConfigFromJSONFile < 1e-4 vs a float64 numpy
      oracle; examples/SwinIRRestore 2x SR smoke; the `nearest+conv` x4,
      upscale-1 denoise, two-step `pixelshuffle` x4 and lightweight
      `pixelshuffledirect` x3 tails are pinned by TestSwinIRNearestConvParity,
      TestSwinIRDenoiseParity, TestSwinIRPixelShuffleX4Parity and
      TestSwinIRPixelShuffleDirectParity):
  - [ ] Real-checkpoint parity deferred (official SwinIR .safetensors are large /
        not obtainable offline). Every tail can run now, e.g. the `nearest+conv`
        real-world x4 checkpoint (003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth)
        and the denoise checkpoints. They would also confirm
        d6d3c6d2's LeakyReLU 0.01 (conv_before_upsample) and erf-GELU changes.
- [ ] Restormer image-restoration follow-ups (`TNNetTransposedChannelAttention`,
      7ded244f; `BuildRestormerFromSafeTensors[Ex]` + `TRestormerConfig` +
      examples/Restormer, c7363ab4; pico parity `TestRestormerParity`,
      `TestRestormerDualPixelBiasFreeParity`, `TestRestormerTiledOpenCL` on PoCL):
  - [ ] Real-checkpoint run on the user's box (no official file was run;
        the presets' LayerNorm/bias flags come from the official options
        yml, and the builder rejects a preset that disagrees with the
        checkpoint).
  - [ ] Dual-pixel defocus follow-ups (examples/Restormer `--left/--right` +
        `RestormerPackDualPixel`, cee1d880):
    - [ ] `--input` (single-image tasks) still reads and writes 8 bits; check
          whether the official single-image defocus script reads DPDD at 16.
    - [ ] Not run on a real DPDD pair (needs `dual_pixel_defocus_deblurring.pth`).
  - [ ] GPU timing at 1-4 MP tiles, then coalescing `cai_transposed_attn_dots`,
        which reads q|k with a 3C stride per position (uncoalesced).
- [ ] RIFE video frame-interpolation importer follow-ups (BuildRIFEFromSafeTensors[Ex]
      + TRIFEConfig + TNNetBackwardWarp LANDED — IFNet intermediate-frame synthesis
      with accumulated flow residuals + sigmoid fusion-mask blend; pico parity
      TestRIFEParity < 1e-4 vs a float64 numpy oracle;
      examples/VideoFrameInterpolation --factor N / --t VALUE, inference-only, on CPU):
  - [ ] Real Practical-RIFE checkpoint parity (offline-download deferred): the real
          IFNet is MULTI-SCALE (stride-2 IFBlocks downsample then bilinearly upsample
          the predicted flow) and RE-FEEDS the warped frames + previous flow/mask into
          each successive block; v1 refines from the SAME [frame0|frame1] input at full
          resolution. Wire the scale schedule + warped-frame re-feeding and verify
          against an exported hzwer/Practical-RIFE checkpoint.
  - [ ] Timestep-plane follow-up (arbitrary t and the recursive Nx schedule,
        7322d80d):
    - [ ] Verify the timestep-plane path on a real Practical-RIFE v4 checkpoint
          (needs the multi-scale item above; v4 also feeds t to every refining
          block alongside the warped frames, which v1 does not re-feed).
  - [ ] Privileged-distillation teacher (the training-time IFNet that sees the GT
        middle frame); inference-only path is landed.
- [ ] GFPGAN follow-up (`BuildGFPGANFromSafeTensors[Ex]` + examples/FaceRestoration
      landed; pico parity and OpenCL parity only): run GFPGANv1.3.pth and
      GFPGANv1.4.pth on real aligned 512x512 faces (CPU and `--gpu`) against the
      official `gfpgan` inference output before README calls it supported.
- [ ] Whole-photo face restoration (port of facexlib `FaceRestoreHelper`, what
      `gfpgan`'s inference_gfpgan.py runs by default): the RetinaFace detector,
      5-point alignment, paste-back and the `FaceRestoration --detector`
      whole-photo mode are done; open:
  - [ ] Run the real detection_mobilenet0.25_Final.pth / detection_Resnet50_Final.pth
        on a real photo against facexlib `detect_faces` (oracle in the ~/x venv:
        facexlib 0.3.0 is not installed there; the wheel's retinaface*.py run with
        torchvision from /tmp/tvlib and a cv2 stub).
  - [ ] ParseNet paste mask (`BuildParseNet[FromSafeTensors[Ex]]`,
        `ParseNetFaceMask`, `ParseNetFaceMaskOfFace`, `RestoreFacesInImage(...,
        Parser)`, `FaceRestoration --parse`) is CODED with pico parity vs the
        facexlib 0.3.0 parsenet.py + cv2 mask (tools/parsenet_tiny_fixture.py);
        open: run the real `parsing_parsenet.pth` (v0.2.2 release) on a real
        restored 512x512 face against facexlib's `face_parse` + mask (argmax
        flips at near-tied logits are expected to be rare).
  - [ ] Real-checkpoint parity (needs the downloads; oracle in the ~/x venv with
        the facexlib 0.3.0 + gfpgan 1.3.8 wheels unpacked under /tmp and
        opencv-python-headless 4.10 unpacked to /tmp/cvlib4, all on sys.path
        via `python -I` + sys.path.insert, torchvision from /tmp/tvlib):
        (a) `FaceRestoration --model GFPGANv1.4.pth --detector
        detection_Resnet50_Final.pth --input photo.jpg --output out.png
        --save-faces f --noise const --upscale 2` on a real group photo; in
        Python run `FaceRestoreHelper(2, det_model='retinaface_resnet50',
        use_parse=False)` -> read_image -> get_face_landmarks_5(eye_dist_threshold=5)
        -> align_warp_face and compare `cropped_faces[i]` (BGR uint8) with
        `f_cropped_NN.png` (expect ~0.3 gray levels mean: cv2 rounds to uint8 and
        to 1/32-px positions) and the landmarks; (b) feed OUR restored faces
        (`f_restored_NN.png`, RGB->BGR) through add_restored_face ->
        get_inverse_affine -> paste_faces_to_input_image and compare the
        composite with out.png (isolates the paste from GFPGAN noise; expect
        < 1 gray level mean, facexlib truncates to uint8); (c) the full
        inference_gfpgan.py composite (`--parse parsing_parsenet.pth`, use_parse=True).
- [ ] CodeFormer follow-ups (Zhou et al., NeurIPS 2022, arXiv:2206.11253;
      sczhou/CodeFormer; S-Lab License 1.0, non-commercial, so state it in the
      README row). The importer core LANDED in neuralpretrained.pas:
      `TCodeFormerConfig` (shape fields from InferCodeFormerConfigFromTensors;
      n_head / norm_num_groups / fidelity_weight / adain from an optional
      config.json, default 8 / 32 / 0.5 / true), `BuildCodeFormer[FromSafeTensors[Ex]]`
      (reads `codeformer.pth`, `params_ema` unwrapped), `CodeFormerSetFidelity(NN, w)`
      (no rebuild; the w of each Fuse_sft_block is a TNNetMulByConstant),
      `CodeFormerRestoreFace` and the shared `FaceRestorerPrepareInput`. One TNNet,
      stock layers only: top-1 = softmax -> TNNetTopKGate(1) (exact one-hot) ->
      bias-free 1x1 conv holding the codebook; adain = TNNetAdaIN (on by default,
      as inference_codeformer.py). Pico parity vs the official arch files
      (tools/codeformer_tiny_fixture.py, tests/fixtures/tiny_codeformer*):
      TestCodeFormerParity (w = 0.7 1.5e-5, w = 0 5e-6, codes, round trip),
      TestCodeFormerNoAdaINParity (1.1e-5). Also LANDED: `RestoreFacesInImage`
      takes a restorer face size (`FaceRestorerRestoreFace`; overloads for
      `TGFPGANConfig` / `TCodeFormerConfig`), `IsCodeFormerCheckpoint`,
      examples/FaceRestoration `--model codeformer.pth --fidelity W` (both modes,
      `--gpu`), TestCodeFormerOpenCLParity (size verdict + ForceOpenCL, every
      layer) and TestRestoreFacesInImageCodeFormer. OPEN: real `codeformer.pth`
      (CPU and `--gpu`, aligned and whole-photo) on the user's box before the
      README calls it supported. A Fuse_sft_block at the latent level (the official table puts
      '16' after the 2nd ResBlock) is rejected; codeformer.pth does not use it.
  - [ ] `--int8` on CodeFormer is unchecked: quantization error can flip the
        transformer's top-1 code choices. Compare the code ids and the restored
        face of `--int8` against FP32 on the real `codeformer.pth`.
- [ ] DDColor follow-up (`BuildDDColorFromSafeTensors[Ex]` + examples/ColorizePhoto
      landed; pico parity and OpenCL parity only): run `piddnad/ddcolor_paper_tiny`
      and `ddcolor_modelscope` on real grayscale photos (CPU and `--gpu`) against
      the official `basicsr` inference output before README calls it supported.
- [ ] LPIPS follow-ups — the metric LANDED (ComputeLPIPSDistance /
      LPIPSStageDistance / LPIPSUnitNormalize in neuralpretrained.pas, reusing the
      VGG importer's 5 relu taps; unit-normalize -> squared-diff -> per-stage lin
      head -> spatial-mean -> sum; parity test TestLPIPSDistanceParity vs a numpy
      float64 oracle, LPIPS(x,x)=0). The lin head is a LOADABLE per-stage weight
      vector; nil = the unweighted (1/C channel-mean) lpips lin_layers=False
      baseline (what the oracle pins). OPEN: (a) ship/import the OFFICIAL
      richzhang/PerceptualSimilarity lin{0..4}.model 1x1-conv weights + parity vs
      the reference calibrated LPIPS (needs the `lpips` weights, unobtainable
      offline here). (b) TNNetPerceptualLoss (a TNeuralFit.OutputErrorFn hook)
      is wired into SuperResolutionTrain as --perceptual-vgg FILE
      [--perceptual-weight W]. OPEN from (b): (b1) a real-VGG SR training
      run (CIFAR-10 + timm/vgg16.tv_in1k safetensors) to pick a default
      --perceptual-weight and check the timm key layout loads; (b2) calibrated
      unit-normalized (LPIPS-style) perceptual gradient; (b3) per-thread VGG
      clones instead of the serializing lock if the perceptual step dominates.
- [ ] ControlNet spatial-conditioning importer follow-ups
      (BuildControlNetFromSafeTensors[Ex], lllyasviel/sd-controlnet-canny;
      hint stem + per-resolution zero-conv residual taps + ControlNetResiduals driver,
      TestControlNetParity 2.89e-6 < 1e-4). First conditioning-by-feature-injection model.
      DEFERRED follow-ups: (a) real-checkpoint slicer (slice sd-controlnet-canny like
      slice_llama.py) for parity vs real weights on top of the synthetic fixture;
      (b) T2I-Adapter (BuildT2IAdapterFromSafeTensors[Ex])
      follow-ups: real-checkpoint slicer (TencentARC/t2iadapter_*_sd15v2),
      light_adapter variant.
- [ ] Cohere real-checkpoint slicer follow-up (BuildCohereFromSafeTensors[Ex]
      for cohere + cohere2 LANDED on a dedicated parallel-residual builder,
      parity 3.96e-7/2.15e-7 vs HF float64 against SYNTHETIC config-faithful
      pico fixtures): add a real-weight slicer for Aya-Expanse-8B /
      Command-R7B (like slice_llama.py) so parity is checked against real
      Cohere weights on top of the synthetic fixture. Also: order_of_interleaved_layers
      (legacy cohere2 spelling) maps to sliding_window_pattern but was not seen
      in a published config — wire it if one surfaces.
- [ ] ONNX (or simpler JSON) export path — minimal viable: dump a
      forward-only graph for the currently-supported subset of layers,
      enough to run inference in onnxruntime. Doc which layers are
      out-of-scope for v1.
- [ ] Quantized inference follow-up: GPTQ/AWQ-style calibrated quantization
      (error-compensating rounding / activation-aware scale search) and
      FP16/BF16 weight storage as a zero-drift middle rung. GGUF dovetails (reader
      landed in neural/neuralgguf.pas): load Q8_0 blocks straight into the
      int8 weight-only storage instead of the per-row dequantize-then-requantize
      of the row-streaming loader (Q4_0 already loads straight into int4 rows).
      Not part of "GGUF Feature A" (section Infrastructure): a Q8_0 tensor has
      one scale per 32-element block and the int8 weight rows hold one scale per
      row, so the direct load needs block scales in the int8 storage first.
      Corrected 2026-11-30: `TNNetGGUFReader` does not decode ggml BF16 (type
      id 30); `GGMLTypeName` names it and `LoadTensorFlat` raises (subtask GA5
      adds it if a real file needs it).
- Moved to "High priority tasks" at the top of this file: Reduced-precision activations, shared part (RP1).
- Moved to "High priority tasks" at the top of this file: `--experimental-fp16` finished (FH1-FH9).
- Moved to "High priority tasks" at the top of this file: `--experimental-int8-input` finished (IA1-IA5).
- Moved to "High priority tasks" at the top of this file: qwen3_5 checkpoints under `--int4 --gpu` (QG1-QG14).
- [ ] Tokenizer follow-ups for neuralhftokenizer.pas: GGUF tokenizer
      (`TNeuralHFTokenizer.LoadFromGGUF`, neuralhftokenizer.pas:3022).
      Corrected 2026-11-30: GGUF does name the pre-tokenizer, in the
      `tokenizer.ggml.pre` metadata string; `LoadFromGGUF` does not read it and
      always wires the cl100k Split (`FSplitDigitsMax := 3`). That, and the
      "llama" (SentencePiece) path using Unigram Viterbi for every file, are
      subtasks GA3 and GA4 of "GGUF Feature A" (section Infrastructure).
      Still DEFERRED and outside Feature A: `tokenizer.ggml.model` "bert"
      (WordPiece; llama.cpp uses it for embedding encoders, which ChatTerminal
      does not run) and "no_vocab" (the file has no tokenizer to load); both
      raise EHFTokenizerError.
- [ ] neuralhftokenizer.pas pre_tokenizer leftovers from the Split/Metaspace
      batch (o200k_base and DeepSeek-V2/V2-Lite Split patterns are recognized).
      REMAINING sub-tasks: (i) RESIDUAL GAP: non-ASCII
      Latin AND CJK parity for SplitO200kPieces (would need the exact o200k
      Lu/Ll/Lo class tables ported to Pascal); (ii) DeepSeek-V3
      pre-tokenizer (different shape: \p{N}{1,3} + packed punct+letter Split,
      NO Digits stage) — not matched by MatchesDeepSeekSequence, falls through
      and raises; add a V3 variant when V3 is imported (the entry
      "DeepSeek-V3-family import", section Infrastructure, does not add it:
      its one real target, Moonlight, is RECALLED to ship a tiktoken
      tokenizer and no `tokenizer.json`; subtask DV8 step 2 checks that and
      this item is needed only if a "deepseek_v3" checkpoint with this
      `tokenizer.json` becomes a target); (iii) non-ASCII Latin
      parity for SplitDeepSeekPieces — the HF onig engine isolates some
      precomposed Latin-1 letters that the \p{L} table groups, so exact byte
      parity is only guaranteed over ASCII/digit/punct/whitespace/CJK (the
      same approximation stance as the cl100k splitter; would need the exact
      DeepSeek letter-class range table ported to Pascal). Test: per-pattern
      parity fixtures like tools/hf_pretok_fixture.py.
- [ ] GGUF writer follow-up: the llama-cpp-python parity arm of
      `tools/verify_gguf_writer.py` is wired but UNVERIFIED end-to-end (lib not
      installed here; pico demo GGUF may be too small for llama.cpp). The lib
      runs on Colab: subtask GA8 of "GGUF Feature A" (section Infrastructure)
      installs llama-cpp-python there; run this check in the same session on a
      file `SaveLlamaToGGUFEx` wrote from the SmolLM2-135M safetensors and
      confirm argmax/ranking agree. Note for that run: GA5 decides whether the
      writer's q/k row permutation for `qwen2` matches llama.cpp.
- [ ] Optimizer zoo expansion (SGD/Adam/AdamW + Lion + Adafactor exist now):
      REMAINING:
  - [ ] optional Adafactor follow-up: the omitted first-moment beta1 EMA + update
        RMS clipping + internal relative-step LR rule if a real fine-tune needs them.
- [ ] True single-kernel batched forward (real batch axis + attention padding
      mask for left-pad) — the lockstep DecodeBatchGreedy orchestration landed,
      but NN.Compute has no SIMD batch axis on the char path, so each step still
      pays one forward per running row. The vectorized batch is the actual
      prerequisite for an efficient speculative-decoding verify step.
- [ ] FlashAttention tiled online-softmax SDPA follow-ups (opt-in
      EnableTiledForward/ComputeTiled v1 LANDED — STANDARD-softmax forward only,
      forward-only, parity-gated TestSDPATiledOnlineSoftmaxParity < 1e-5): the
      exotic attention subclasses (differential/sink/ALiBi/cosine-sim/T5/soft-cap/
      segment/prefix-LM/block-causal/KV-cache) and the tiled (recompute-scores)
      BACKWARD are still open.
- [ ] longrope short-factor / dynamic switching follow-up (static long-context
      import landed): the import statically picks the long_factor table + long
      attention scaling. HF switches to short_factor when seq_len <=
      original_max_position_embeddings. Add a decode-time mode that selects the
      short table for short sequences (or document that the static long import
      is intentional for the 128k use case).
- [ ] CFG follow-up: a full-width-net -> width-1 unconditional-twin auto-clone
      so MakeUnconditionalTwin (commit 48e2fd2) works from a single imported
      model with no hand-built width-1 net. A SaveToString->LoadFromString
      round-trip preserves the ORIGINAL input width, so this needs either a
      rebuild-architecture-at-width-1 + CopyWeights walk (per-importer, or a
      generic layer-shape-independent rebuilder) or a width-rewrite on the
      serialized string. Assert the twin's logits match the source on a pinned
      input (the existing TestMakeUnconditionalTwinMatchesSourceLogits is the
      template).
- [ ] Preference-optimization follow-up on TNeuralDPOTrainer
      (neural/neuraldpo.pas, TNeuralPreferenceLossMode plmKTO, paired-batch
      simplification documented in the unit header): a full unpaired-batch KTO
      variant (current KTO uses the paired pair-mean KL point).
- [ ] Sequence-length warmup curriculum in neuralfit.pas: train at short
      context first and grow SeqLen on a schedule (rebuild the same
      architecture at a new width) — large early-epoch throughput win for LM
      pretraining. Needs CopyWeights across width rebuilds + a schedule
      hook; the landed TNeuralFitCallback (AddCallback, neuralfit.pas) is the
      natural home. Test: weights survive a width hop bit-for-bit, loss
      continuous across the hop.
- [ ] NumPy .npz follow-up (neural/neuralnumpy.pas reader/writer landed; WRITER
      is STORED-only): DEFLATE-compressed .npz WRITER (savez_compressed) +
      zip64 / >4GB archive support (reader currently rejects zip64).
- [ ] MMLU few-shot eval follow-ups (EvaluateMMLU + MMLUReport single-token
      A/B/C/D answer-letter scoring, per-subject + macro + micro, 0/5-shot, in
      neuralnlpmetrics.pas; TestNeuralNLPMetrics MMLU tests; examples/MMLUEval
      tiny embedded smoke subset — all LANDED):
  - [ ] examples/MMLUEval --full <path> hook: dump cais/mmlu (hendrycks_test)
        dev+test splits to a small text file via the venv-x datasets package and
        feed the questions through the same FormatQuestion/BuildPrompt builder
        + a real subword tokenizer (the smoke build hard-codes its questions).
  - [ ] EvaluateMMLU large-model path: batch questions through the left-padded
        DecodeBatchGreedy / KV-cache batch scoring instead of one
        ScoreSingleTokenCandidates forward per question (already one forward per
        question, not per letter; still slow at the full 14k-question x
        57-subject scale).
- [ ] TinyStories reference-vs-from-scratch perplexity bake-off (follow-up
      to the landed, parity-verified roneneldan/TinyStories-1M import on
      the GPT-Neo route; the published pytorch_model.bin-only checkpoints
      now load DIRECTLY via the landed TNNetTorchBinReader — no Python
      conversion step needed, see examples/GPT2Import/README.md): the
      repo's NLP examples already train
      on the TinyStories dataset — compare neuralnlpmetrics perplexity of
      a from-scratch CAI training run against the imported
      roneneldan/TinyStories-1M..33M reference at matched vocab/context;
      at 1M-33M params the comparison runs against FULL checkpoints
      instead of sliced fixtures, the only importer family where that is
      true.
- [ ] RWKV/recurrent decode follow-ups (O(1) incremental decode for TNNetWKV +
      TNNetTokenShift + net-wide TNNet.BeginIncrementalDecode driver over
      TokenShift/WKV/SelectiveSSM/DiagonalSSM LANDED, commits 62165c1/cc1bfcb):
  - [ ] TNNetCrossWKV incremental path (two-source + asymmetric modes + receptance
        gate — non-trivial, deferred).
- Moved to "High priority tasks" at the top of this file: WhisperTranscribe cached decode (WT1-WT7).
- [ ] Streaming corpus loader with shuffle buffer: the landed packing
      pipeline materializes the whole token stream in RAM (neuraldatasets
      builds one concatenated Stream array). Read large text/token files
      in chunks through a fixed-size shuffle buffer (the datasets-library
      streaming pattern) feeding the existing packer windows — the only
      way to pretrain on corpora bigger than RAM. Assert: same model
      quality on a small corpus vs the in-memory path at matched
      examples-seen, and bounded RSS on a corpus larger than the buffer.
- [ ] Wav2Vec2 -large / robust LayerNorm variant + pretraining (follow-up to the
      landed Wav2Vec2/HuBERT CTC importer, which supports ONLY the wav2vec2-base
      "group" feat_extract_norm + post-norm encoder; ReadWav2Vec2ConfigFromJSONFile
      rejects feat_extract_norm="layer" and do_stable_layer_norm=true loudly). The
      -large/robust path needs: LayerNorm on EVERY conv feature-extractor layer
      (not just GroupNorm on conv 0), a PRE-norm transformer encoder
      (do_stable_layer_norm), and the final encoder LayerNorm placement that
      pre-norm implies. Then wav2vec2 SELF-SUPERVISED pretraining (the quantizer /
      contrastive masked-prediction heads currently dropped as ignorable tensors).
- [ ] HiFi-GAN neural vocoder importer follow-ups (`BuildHiFiGANFromSafeTensors[Ex]`
      + the `TNNetHiFiGAN` channel-major holder; conv weights fold weight_norm
      g/v at import; parity-gated only on the pico fixture,
      TestHiFiGANSynthesisParity). Open follow-ups:
  - [ ] real-checkpoint smoke: resynthesize a clip with a downloaded `hifigan` /
        SpeechT5HifiGan generator (weight_norm fold path) and write it via
        SaveVolumeToWav16 (offline + RAM-gated here, so deferred).
- [ ] OpenCL acceleration for the channel-major conv1d inner loops in the
      self-contained audio holders. These holders deliberately do the conv1d /
      ConvTranspose1d math DIRECTLY on channel-major arrays (not via TNNet
      layers). REMAINING:
  - [ ] OpenCL offload of the Mimi (`RunMimiConv`) / DAC (`RunDACConv`) holders —
        blocked on a Double-precision shared dot-product kernel (their oracle gate
        is `< 1e-4` against a float64 reference; a Float kernel would not hold it).
        (Forward conv1d + ConvTranspose1d OpenCL offload for EnCodec/HiFiGAN/Vits
        has landed via the `EnableConvOpenCL`/`SetConvOpenCLMinWork` gated path.)

- [ ] Parler-TTS importer end-to-end follow-up (`BuildParlerTTSFromSafeTensors[Ex]`
      + `TParlerConfig` + `TParlerTTSModel` holder + `examples/ParlerTTS` LANDED,
      model_type `parler_tts`; (By)T5 description encoder cross-attention + shared
      `BuildMusicGenDecoderNet` codec-LM decoder over delay-patterned DAC codes +
      SDPA KV-cache width-1-twin AR decode; pico parity TestParlerTTSParity < 1e-4):
      pair the decoder with the real (By)T5 encoder + DAC decoder to a WAVEFORM
      end-to-end (all three importable in-tree); the real parler-tts-mini-v1
      checkpoint key mapping + tokenizers; classifier-free guidance; sampling controls.
- [ ] VITS / MMS-TTS text-to-speech importer follow-ups
      (`BuildVitsFromSafeTensors[Ex]` + the `TNNetVits` channel-major holder +
      examples/TextToSpeech; model_type `vits`: facebook/mms-tts-* and
      kakao-enterprise/vits-ljs; parity-gated only on the pico fixture,
      `TestVitsSynthesisParity`). Open follow-ups:
  - [ ] MULTI-SPEAKER models (`num_speakers>1` / `speaker_embedding_size!=0`, the
        global-conditioning `cond` convs into the WaveNet/duration/decoder) —
        rejected loudly.
  - [ ] real-checkpoint smoke: synthesize a sentence with a downloaded
        `facebook/mms-tts-eng` / `kakao-enterprise/vits-ljs` and write it via
        `SaveVolumeToWav16` (offline + RAM-gated here, so deferred).
- [ ] Kokoro-82M TTS (`hexgrad/Kokoro-82M`) follow-ups. The real checkpoint loads
      and speaks 24 kHz WAV (user-tested 2026-10-14, examples/KokoroTTS); stage A
      runs as `TNNet`s, stages B/C as plain code (`neuralplainops.pas`). Open
      layer follow-ups found during the port:
  Phase 0 — oracle and structure:
  - [ ] 0.4 Layers for the `TNNet` route:
        - [ ] `ShouldUseInterleavedDotProduct` picks `InterleavedDotProduct` for
          every conv with a multiple of 32 neurons; on 1D convs it is slower than
          `DotProductsTiled`: same conv at 250 ch (tiled) 199 ms serial / 89 ms
          threaded vs 256 ch (interleaved) 260 / 161-189 ms. Kokoro stage A's
          128/256/512 channel convs take the interleaved path. Measure on 2D convs
          too before changing the heuristic.
        - [ ] OpenCL weight borrowing (`BuildWeightOwner` + `EnableOpenCLInContextOf`)
          has no direct unit test for `TNNetConv1DLinear` (the CPU borrowing build
          has one); only the stage-A integration test `TestKokoroStageAOpenCLParity`
          covers it, and that test asserts only that some layer ran on OpenCL.
        - [ ] The unused backward variants (`BackpropagateCPU`, `BackpropagateFastCPU`,
          `BackpropagateFastCPUDev`, `BackpropagateOpenCL`) ignore `FPaddingY`
          (they raise when the layer is dilated); only `BackpropagateFastTiledCPU` is called.
        - [ ] `cai_conv_transpose` is untiled (one work-item per output cell and
          channel, like `cai_conv_implicit`); a large dense deconv (Kokoro
          generator ups) may want a tiled or phase-split GEMM. Not timed on a GPU.
        - [ ] Trainable deconvolutions and activations without a fused opcode
          (anything but Identity/ReLU/Sigmoid/Tanh/Swish/HardSwish) run on the
          CPU under OpenCL; the old host-scatter OpenCL path served trainable ones.
        - [ ] The new `cai_group_norm` and the OpenCL residency of the norm /
          activation chain are unmeasured on a GPU (PoCL parity only).
  - [ ] 0.5 Stage-net holder for Kokoro (stage A: `TNNetKokoro.PrepareStageA`;
        stages B/C run as plain code). Open:
        - [ ] `TNNetEmbedding` sizes its table in its constructor (before the net
          is known), so a borrowing build allocates and frees each table: 3
          tables, 114,176 floats on the real checkpoint. Other layers size none.
        - [ ] CPU profile of the real stage A: re-profile on the real checkpoint
          (not run). Before: `TNNetLSTMCell` ~51% of layer time,
          `TNNetPointwiseConvLinear` ~44%. The LSTM/GRU CPU forward now computes
          the input projection of every step as one `DotProductsPacked` GEMM;
          synthetic bi-LSTM SeqLen 100, In 640, Hidden 256: ~19 -> ~8 ms.
        - [ ] `TNNetLSTMCell` / `TNNetGRUCell` backward still does the input
          gradient (W_i^T dGates) and the W_i / W_h weight gradients as per-step
          rank-1 `MulAdd`s. Batching them needs a [SeqLen][4*Depth] dGates
          scratch and a transposing variant of `PackDotProductRows` (packed A^T
          for dX = dGates W_i, X^T / H^T for the weight gradients).
        - `TNNetVolume.AddDotProductRows` follow-ups (c4ef0979: the AVX2 4-row
          recurrent GEMV in `TNNetLSTMCell`, `TNNetGRUCell`, `TNNetSLSTMCell`,
          `TNNetEchoStateReservoir` and `TNNetPlainOps.RunLSTMDirection`):
          - [ ] No plain-AVX / 32-bit asm body: those builds take the per-row
            `DotProduct` path (unchanged speed).
          - [ ] The recurrent GEMV runs on one thread (no row split over the
            pool); not measured (1-core box).
          - [ ] Other per-row GEMV loops that fit `AddDotProductRows`:
            `TNNetPlainOps.ComputeStyleChannelAffine` (gamma/beta rows x
            style), the per-step q/k/v projections of `TNNetMLSTMCell`,
            `TNNetDeltaNet`, `TNNetClosedFormContinuous`.
        - [ ] Borrowing builds (stage A): each borrower cell packs its own
          `FInputRowsPacked` copy of W_i* (~2.6 MB per Kokoro cell, 10 cells) on
          its first forward after every `PrepareStageA`. The owner could hold
          one packed copy, as `ShareOwnerWeightCaches` does for the conv cache.
          Under OpenCL the CPU packed copy is sized but unused.
        - [ ] The input projection (`TNNetInputProjectionCell`, base of the
          LSTM/GRU/sLSTM/minGRU/minLSTM cells) runs on one thread (no position
          split over the pool); not measured (1-core box).
        - [ ] `TNNetMLSTMCell`, `TNNetDeltaNet` and `TNNetClosedFormContinuous`
          still compute their input projections as per-step dot products; they
          do not fit `TNNetInputProjectionCell` as is (q/k/v rows with a scale,
          a beta row, non-contiguous gate neurons). `TNNetConvLSTMCell`'s input
          convolution is recurrence-independent too.
        - [ ] Real-checkpoint stage A on a GPU: not run (PoCL parity on the tiny
          fixture only). The AdaLayerNorms after the bi-LSTMs run on the CPU
          unless forced, because the LSTM output is on RAM.
  Phase 2 — components, in graph order:
  - 2.1 ALBERT follow-up:
        - [ ] `bfAlbert` through `BuildBertFromSafeTensorsWithConfig` (HF
          `albert-*` checkpoints) is untested; no config reader for model_type
          "albert"; pooler / classifier / int8 refused.
  - 2.9 Forward complex STFT follow-ups:
        - [ ] `ComputeWhisperLogMel` runs `RealFramePowerSpectrum`'s two-factor
          path at N = 400; in the `TNNetForwardSTFT` A/B of fbe4661e that path
          (with complex output) was 2.6x slower than an AVX direct DFT over
          windowed tables (400: 118 vs 46 ms). Not measured in log-mel itself.
        - [ ] `TFFTPlan` is scalar Double; a Single AVX radix-2 would move the
          STFT (and inverse STFT) crossovers down.
        - [ ] The harmonic source runs scalar `pcr_sinf` (arguments up to ~4e4
          rad need its exact range reduction; the vector `Sin` was not checked
          at that range) on one thread; 41 ms total is small next to the nets.
  - 2.11 Generator follow-up:
        - [ ] `ISTFTOverlapAdd` (magnitude + phase, +sin sign) still builds its
          Re/Im volumes per call; no hot caller.
  Later (user 2026-10-13): MP3 in pure Pascal — decoder (minimp3 port, CC0)
  and/or encoder (shine port, LGPL); not scheduled.
  Not in scope: `hexgrad/Kokoro-82M-v1.1-zh` (different repo and vocab); int8.
- [ ] Mimi streaming neural-codec importer (`BuildMimiFromSafeTensors[Ex]`,
      model_type "mimi", e.g. `kyutai/mimi`) — LANDED (conv encoder/decoder +
      RoPE transformer bottleneck + semantic/acoustic split-VQ; codes match the
      HF `MimiModel` float64 oracle exactly, round-trip waveform max|diff| ~1e-12,
      `TestMimiParity`; examples/MimiCodec round-trip smoke). Open follow-ups:
  - [ ] Mimi REAL-checkpoint parity vs the downloaded `kyutai/mimi` (encode codes +
        decode waveform) — the pico fixture pins the wiring; a real run pins widths,
        the GELU/erf path at scale, and the F32-storage budget on a trained model.
  - [ ] Mimi STREAMING chunk-at-a-time encode/decode (HF `MimiConv1dPaddingCache`
        per-conv padding cache + KV-cache transformer decode via the landed SDPA
        Begin/EndIncrementalDecode) for O(1) per-frame Moshi-style inference.
- [ ] F5-TTS flow-matching TTS follow-ups (`BuildF5TTSFromSafeTensors[Ex]` + `TF5Config`
      + `ReadF5ConfigFromJSONFile` + `examples/F5TTS` LANDED, model `SWivid/F5-TTS`;
      NON-autoregressive, NON-GAN voice cloner regressing a mel via a conditional-flow-
      matching ODE through an adaLN-zero RoPE-SDPA DiT trunk conditioned in-context on a
      masked reference mel + a ConvNeXt-V2 char embed, reusing the landed DiT/FiLM/RoPE-
      SDPA blocks, no new leaf; pico parity TestF5TTSParity ~1.4e-5 < 1e-4 on the DiT
      velocity field): real `SWivid/F5-TTS` checkpoint key-mapping parity (offline/RAM-
      gated); the mel->waveform Vocos/HiFi-GAN vocoder pairing (v1 emits mel); non-default
      `rope_theta` (the SDPA RoPE base is fixed at 10000, rejected loudly); the E2-TTS
      flat-UNet variant (same flow-matching objective, simpler trunk); classifier-free-
      guidance strength sweep on the cond/uncond DiT pass.
- [ ] CLAP audio-text contrastive importer (`BuildClapFromSafeTensors[Ex]` +
      `BuildClapFromSafeTensorsWithConfig`, `TClapConfig`/`ReadClapConfigFromJSONFile`)
      + examples/ZeroShotAudioTag — LANDED: HTS-AT Swin audio tower over a log-mel
      image (the HF `BatchNorm2d`(mel) + `reshape_mel2img` folded into
      `ClapBatchNormMelImage`, caller supplies the `(time,mel,1)` image) + RoBERTa
      text tower; pico parity `TestClapParity` (`tools/clap_tiny_fixture.py`).
      Follow-ups:
  - [ ] "fused" CLAP (`enable_fusion = true`, clap-htsat-FUSED): the local/global
        mel-fusion patch-embed (`mel_conv2d` + the attention-feature-fusion block) is
        rejected. Distinct windowing — own importer branch + fixture.
  - [ ] Real laion checkpoint parity + the log-mel frontend wiring: `ClapFeatureExtractor`
        produces the 1024x64 mel (freq_ratio=4 is supported, 7bd3e0cd); wire `neuralaudio.pas`
        log-mel -> `ClapBatchNormMelImage` end-to-end and verify against a downloaded
        `clap-htsat-unfused`. (The RoBERTa BPE tokenizer is already importable.)
- [ ] AudioLDM 2 / Stable Audio latent text-to-audio (music & sound) capstone —
      text-prompt -> audio via LATENT diffusion, the audio analogue of the landed
      LatentTextToImage (PixArt/DiT + VAE) pipeline and the natural home for the
      music priority. Reuses the landed `TNNetDiffusionScheduler` samplers
      (DDIM / DPM-Solver++(2M) / Euler) and a VAE/EnCodec latent codec; the new piece
      is the importer for the audio U-Net/DiT denoiser conditioned on a text encoder
      (CLAP or T5/FLAN-T5, both already importable) plus the mel-VAE decode ->
      HiFi-GAN vocode -> WAV tail. Scope v1 as: denoiser + scheduler loop producing a
      latent, decoded to a short (~5 s) clip written via the WAV writer; defer
      classifier-free-guidance tuning and long-form generation to a follow-up.
      The WAV writer + HiFi-GAN vocoder it builds on have landed; the open
      piece is the audio U-Net/DiT denoiser importer.
- [ ] MusicGen MELODY decoder follow-ups (BuildMusicGenMelodyFromSafeTensors[Ex],
      facebook/musicgen-melody, model_type "musicgen_melody" LANDED — decoder-only
      chroma+text prepended conditioning, ComputeMusicgenMelodyChroma chromagram,
      pico parity TestMusicGenMelodyParity, examples/MusicGenMelody smoke):
  - [ ] a --download real-checkpoint mode for facebook/musicgen-melody (the example
        is pico-only) + a real-melody-conditioned smoke clip; stereo; classifier-free
        guidance / KV-cache for the melody decoder (text-MusicGen has them).
- [ ] SeamlessM4T-v2 follow-ups deferred from the landed S2TT v1:
      (1) the text-to-speech (T2ST) unit vocoder path (TextToUnit decoder +
      HiFi-GAN-style unit vocoder). (2) the UnitY2 two-pass decoding. (3) a real
      downloaded facebook/seamless-m4t-v2-large checkpoint + real SentencePiece
      tokenizer + a runnable examples/SeamlessTranslate S2TT end-to-end demo.
- [ ] examples/SpeechCommands keyword-spotting trainer follow-up (LANDED:
      examples/SpeechCommands + scripts/download_speech_commands.sh; the default
      no-network smoke trains a 10-class confusable synthetic set through the real
      ComputeWhisperLogMel to ~99% held-out accuracy; `--full <dir>` loads real
      Speech Commands WAVs via LoadWavResampledToVolume, documented but NOT
      exercised by the smoke). Open follow-ups:
  - [ ] run the `--full` path on real downloaded Speech Commands v2 and record a
        real-data accuracy number (the synthetic smoke proves the path, not a
        hard benchmark).
- [ ] Whisper word-timestamp follow-ups (v1 landed, scoped to one 30 s
      greedy window). REMAINING:
  - [ ] (b) multi-window stitching for clips > 30 s (carry the running time offset
        and merge the per-window word lists). Do it after the entry
        "WhisperTranscribe cached decode" above: from its WT3 on, one window
        is one `DecodeWhisperGreedy` call, and from WT4 on the word
        timestamps of a window come from that call with no second decoder
        pass.
  - [ ] (c rest) read `generation_config.alignment_heads` from arbitrary model
        configs when present (v1 still hardcodes the curated tiny/base/small/medium/
        large head lists and falls back to all-heads otherwise; no config-plumbing
        + fixture yet). Planned as subtask WT5 of the entry "WhisperTranscribe
        cached decode" above; tick this item when WT5 closes.
- [ ] Speaker diarization importer (`BuildPyannoteSegmentationFromSafeTensors[Ex]` +
      `TPyannoteConfig`/`ReadPyannoteConfigFromJSONFile`, model_type `pyannote`) — LANDED
      (SincConv front-end + bidirectional `TNNetLSTMCell` trunk + per-frame powerset
      head + `PyannotePowersetDecode`; pico parity `TestPyannoteParity` vs a numpy
      float64 oracle, since the `pyannote.audio` python package is NOT installed
      here; examples/SpeakerDiarization). Open follow-ups:
  - [ ] Real `pyannote/segmentation-3.0` checkpoint key-mapping (the on-disk tensor
        names + the actual conv-stack depths/strides) instead of the pico fixture's
        re-keyed names, verified against a real `pyannote.audio` float64 oracle once the
        package is available.
  - [ ] Sliding-window inference + overlap stitching for clips longer than the model's
        receptive field, and turning the per-frame activity matrix into final diarized
        speaker turns (clustering across windows).
- [ ] ECAPA-TDNN speaker-verification real-checkpoint follow-up
      (`BuildEcapaTdnnFromSafeTensors[Ex]` + `TEcapaTdnnConfig` + `EcapaCosineScore`,
      new leaves `TNNetTDNNConv1D`/`TNNetAttentiveStatsPooling`, builder
      `TNNet.AddSERes2Block`, examples/SpeakerVerification, pico parity TestEcapaParity
      <1e-4 LANDED): real speechbrain/spkrec-ecapa-voxceleb checkpoint key-mapping
      (BatchNorm1d eval-mode stats, SpeechBrain TDNN naming) + a VoxCeleb EER smoke
      (network/RAM-gated).
- [ ] SAM mask decoder as a real TNNet layer graph (TNNetCrossAttention two-source
      wiring) instead of the plain-array RunSAMMaskDecoder forward, so the decoder is
      trainable / fine-tunable end-to-end (v1 is inference-only). Needs a builder that
      threads the per-step query/key positional-embedding additions through the
      asymmetric token<->image cross-attentions.
- [ ] SAM end-to-end processor follow-ups (TSAMPredictor LANDED: SAMPreprocessImage /
      SAMScaleCoordinates / SAMPostprocessMasks match SamImageProcessorPil + SamModel
      (TestSAMProcessorEndToEndParity); examples/SegmentAnything takes --image/--point/--box):
  - [ ] Run TSAMPredictor on a real facebook/sam-vit-base checkpoint + photo
        (only the random pico fixture is tested).
  - [ ] transformers 5.x defaults SamImageProcessor to the torchvision backend
        (tensor resize); the port matches the PIL backend (uint8 PIL bilinear).
        Measure the pixel_values gap on a real photo; add a torchvision-mode
        resize only if it changes masks.
  - [ ] `--mask-input` follow-ups: compare L = 10 against other scales (and a
        plain 0/1 map) on a real sam-vit-base checkpoint and photo, since the
        pico fixture's random weights say nothing about mask quality; maybe a
        `--mask-input-logit L` option once that comparison exists.
- [ ] Medusa / EAGLE tree-attention speculative decoding — a follow-up that is
      genuinely distinct from the landed SEQUENTIAL self-speculative paths
      (MTP-draft SelfSpeculativeDecoding + LayerSkip/CALM EarlyExitSelfSpeculative,
      which verify ONE linear draft sequence per step). Tree drafting proposes a
      TREE of candidate continuations (multiple top-k branches per draft head) and
      verifies them all in ONE forward pass using a block-diagonal TREE-ATTENTION
      mask so every root-to-node path is scored simultaneously, committing the
      longest accepted path. New pieces: the draft-tree builder (Medusa multi-head
      or EAGLE feature-autoregressive draft), the tree-attention mask construction,
      and the path-acceptance/commit walk. Assert greedy output is bit-identical to
      plain greedy on the target while issuing fewer target forwards; an
      examples/TreeSpeculativeDecoding demo reporting the accepted-tokens/forward
      speedup vs the linear self-speculative baseline.

- [ ] ImageNet top-1 / top-5 parity eval harness LANDED (EvaluateImageNet +
      ImageNetReport + TopKIndices + TNNetImageNetSample/Stats in
      neuralimagemetrics.pas, examples/ImageNetEval; synthetic smoke + --full <dir>
      real-val hook, TestNeuralImageMetrics green). Open follow-up:
  - [ ] Run against REAL ImageNet-val: wire one landed classifier importer
        (BuildResNetFromSafeTensors resnet18/50 etc.) over a real checkpoint + the
        50k-image ImageNet-val set and compare top-1/top-5 to the published
        torchvision numbers (the smoke is synthetic-only by design; torchvision
        not installed here). Mind the multi-GB RAM budget.

- [ ] End-to-end latent text-to-image generation example (examples/LatentTextToImage)
      that finally CHAINS the imported generative pieces into one pipeline on CPU.
      Chain via the PixArt path (no SD-UNet needed): T5 text encoder
      (BuildT5FromSafeTensors) -> PixArt latent denoiser (BuildPixArtFromSafeTensors,
      LANDED, parity < 1e-4) -> VAE decoder (BuildVaeDecoderFromSafeTensors, LANDED)
      -> RGB, driven by the existing TNNetDiffusionScheduler DDIM/DPM-Solver++ loop
      with classifier-free guidance (PixArt uses a null/empty-caption uncond branch).
      Steps 1 & 2 LANDED: examples/LatentTextToImage runs a CFG DDIM / DPM-Solver++(2M)
      loop over the pico PixArt (regression TestLatentTextToImageSmoke) and decodes the
      (6,6,4) latent through a matched pico VAE decoder to a (12,12,3) RGB P6 PPM.
      Remaining steps:
  - [ ] Step 3 — add the real T5 tower (BuildT5FromSafeTensors) over a tokenized
        prompt, so the existing `--cfg` loop gets a real empty-caption uncond
        branch (today uncond is zero T5 states); ulimit-bounded demo that
        generates one small image. The CV-generative-stack-composes capstone.
        (Real PixArt/VAE checkpoints already load from the command line; the T5
        states are still DETERMINISTIC SYNTHETIC.)
  - [ ] Follow-up — the pico PixArt + matched pico VAE are RANDOM (smoke only);
        once a real checkpoint is wired (Step 3) re-verify the chain produces a
        sensible image, and expose the existing `smEulerAncestral` sampler /
        `tsKarras` spacing (neuraldiffusion.pas) as example flags.
      Edit examples/README.md. Mind the 5-min/ulimit budget — default to a smoke run.

- [ ] Mask R-CNN instance-segmentation importer follow-ups (`BuildMaskRCNNFromSafeTensors[Ex]`
      + `BuildMaskRCNN` + `RunMaskRCNN` + `TMaskRCNNConfig` + `examples/InstanceSegmentation`
      LANDED, the FIRST instance-segmentation vertical — per-OBJECT binary masks; FPN
      top-down pyramid + `TNNetRoIAlign` of an externally supplied proposal + box head
      (fc6/fc7 -> cls_score + bbox_pred) + mask head (4x conv -> ConvTranspose2d -> 1x1
      per-class mask logits); pico parity TestMaskRCNNParity 1.8e-6 < 1e-4 vs a numpy
      float64 oracle). Deferred follow-ups (v1 scope was bounded to the tested core):
  - [ ] RPN / anchor generation + proposal NMS (v1 takes EXTERNALLY supplied proposal
        boxes; the RPN head + anchor grid + objectness/box-delta decode + top-k/NMS
        proposal selection are the missing front end for an end-to-end detector).
  - [ ] wire the real ResNet-50 + FPN BACKBONE into one forward (v1 feeds the FPN-input
        feature maps directly as TNNetInput levels; a full run should tap C2..C5 from
        BuildResNetFromSafeTensors and feed all FPN levels, then route each proposal to
        its FPN level by box area like torchvision's MultiScaleRoIAlign).
  - [ ] real torchvision maskrcnn_resnet50_fpn checkpoint parity (the landed parity is
        the hand-built pico numpy oracle only); + box-delta decode/clip + mask paste-to-
        image + per-class NMS for a meaningful instance overlay on a real photo.

- [ ] TrOCR optical-character-recognition importer follow-up (BuildTrOCRFromSafeTensors
      LANDED, commit 2000f69; DeiT encoder + Bart decoder on the T5EncoderStates two-net
      convention, TestTrOCRParity decoder logits < 1e-4 + examples/OCRTranscribe):
  - [ ] tensor-name mapping targets the transformers 5.11 layout
        (encoder.layers.N.attention.q_proj, decoder.model.decoder.*); add the published
        checkpoints' older DeiT naming if it differs (the fixture is the parity contract).
- [ ] DBNet text detection (Liao et al., AAAI 2020, arXiv:1911.08947; the docTR /
      PaddleOCR / mmocr detector) + examples/DocumentOCR follow-ups. LANDED: docTR
      db_mobilenet_v3_large / db_resnet50 importer + DB post-processing (c71d2c74,
      pico parity 6e-8) and examples/DocumentOCR (a1697f45, DBNet boxes -> reading
      order -> TrOCR per box); CODED, not supported. Open:
  - [ ] Real docTR checkpoint: convert db_mobilenet_v3_large (and db_resnet50) to
        .safetensors in the ~/x venv and confirm the tensor names, which were
        recalled from docTR's source and never checked against a released checkpoint
        (feat_extractor.* IntermediateLayerGetter keys, fpn.in_branches /
        out_branches, prob_head.0/.1/.3/.4/.6); fix the importer if docTR's names
        differ. Then run `tools/dbnet_tiny_fixture.py --real CKPT` for a
        probability-map parity < 1e-4 at 1024x1024, then a scanned page and a street
        photo before README.md lists it as supported. Also check docTR's PreProcessor
        resize against `DBNetPrepareInput` on a large downscale (the pico case only
        downscales 120x90 -> 85x64), and docTR's padding removal against
        `DecodeDBNetTextBoxes`'s pixel mapping.
  - [ ] Real run: docTR db_mobilenet_v3_large + microsoft/trocr-small-printed on a
        scanned page and a street photo, after the docTR checkpoint item above,
        before README.md lists DocumentOCR as supported.
  - [ ] Tokenizer: check that the trocr-small `sentencepiece.bpe.model` (fairseq id
        layout, possibly offset by one) decodes correctly through `--tokenizer`, or
        that a tokenizer.json is available; fix the offset in the loader if not.
  - Word boxes -> line crops (`MergeDBNetTextBoxesIntoLines`, DocumentOCR
    `--merge-lines`) follow-up:
    - [ ] Compare the character accuracy of word-by-word vs `--merge-lines` crops
          on a real page (needs the real-run item above).
  - Rotated boxes (docTR assume_straight_pages=False): `DecodeDBNetRotatedTextBoxes`
    / `DetectDBNetRotatedTextBoxes` (convex hull `ConvexHullOfPoints`, rotating-
    calipers `MinAreaRectOfConvexHull`, the rectangle offset by D = hull area x
    unclip_ratio / hull perimeter via `OffsetRotatedRect`), upright crops by
    `CropRotatedRect`; DocumentOCR `--rotated`. Differences from docTR, none
    checked against a docTR oracle yet:
    - [ ] docTR offsets the CONTOUR polygon with pyclipper (round joins, area and
          perimeter of the possibly concave contour), then cv2.minAreaRect; here the
          hull's min-area rectangle is offset directly. Same for convex regions up
          to the orientation choice and the arc approximation; a concave region
          (curved text) gets a different D. Port a polygon offset if a real page shows it.
    - [ ] CropRotatedRect rounds the crop size and maps corner 1 to W - 1; docTR
          truncates (int(d1), int(d2)) and maps it to d1 - 1 (sub-pixel difference).
    - [ ] Not ported: cv2.findContours RETR_EXTERNAL drops a region that sits inside
          another region's hole; the labelling keeps it (both decoders).
    - [ ] Real rotated page (street photo) through `--rotated`, after the real-run item.
- [ ] EfficientNet (timm / torchvision efficientnet_b0..b7) importer follow-up
      (BuildEfficientNetFromSafeTensors LANDED, commit d35970c; AddEfficientNetMBConv
      reusing MobileNetV3 MBConv + conv-BN fold, b0..b7 share one JSON-driven builder,
      TestEfficientNetImageClassificationParity max|diff| < 1e-4 vs a numpy float64 oracle):
  - [ ] real torchvision/timm efficientnet_b0 checkpoint parity + top-1 via the landed
        ImageNet eval harness (the landed parity is the hand-built pico oracle only).

- [ ] StyleGAN2 generator importer follow-ups (BuildStyleGAN2Generator + NEW leaf layer
      TNNetModulatedConv2D LANDED, commit 8d72b95; mapping MLP z->w + synthesis tower of
      modulated conv + ReZero noise + LeakyReLU + summed toRGB skips, inference-only,
      TestStyleGAN2GeneratorParity < 1e-4 vs a numpy float64 oracle + examples/StyleGAN2Generate):
  - [ ] real stylegan2 checkpoint (NVIDIA .pkl / a rosinality safetensors) parity once
        obtainable; the training path (discriminator + path-length reg) and StyleGAN3.
- [ ] MMDiT (Stable Diffusion 3 / FLUX.1) full text-to-image importer + sampler
      (dual-stream joint-attention BLOCK v1 LANDED — AddMMDiTJointBlock +
      BuildMMDiTBlockFromSafeTensors + ReadMMDiTConfigFromJSONFile): full
      BuildMMDiTFromSafeTensors stack (patch embed + combined CLIP+T5 prompt tower +
      pooled-projection conditioning + N joint blocks + final adaLN/unpatchify); the
      CONTEXT-FREE final block (context_pre_only=True, text stream dropped); the
      end-to-end rectified-flow Euler sampler (reuse examples/FlowMatching) into the
      LatentTextToImage capstone with NO SD UNet; real stable-diffusion-3-medium
      (or Flux-schnell) checkpoint parity; SD3.5 RMSNorm QK-norm support.
- [ ] AnimateDiff text-to-VIDEO motion-module importer (BuildAnimateDiffFromSafeTensors,
      e.g. guoyww/animatediff-motion-adapter-v1-5-2) — the FIRST video-GENERATIVE
      importer (a sequence of frames from a text prompt), a brand-new generative
      modality vs every landed image generator (DiT/PixArt diffusion, VisualGAN/
      StyleGAN2, MaskGIT). AnimateDiff inserts a TEMPORAL motion module after each
      spatial block of a frozen SD UNet: the per-frame token grids are transposed so
      attention runs along the TIME axis (each spatial location attends across frames)
      with a sinusoidal temporal position embedding, learning motion while the spatial
      weights stay fixed. The genuinely new code is that temporal-axis attention block
      (reuse the landed SDPA over a (NumFrames,1,C) reshape per spatial cell, exactly
      the VideoMAE space<->time transpose trick) + the zero-initialised residual
      injection into the frozen UNet (same wiring as the landed ControlNet zero-conv).
      Builds on the landed SD UNet importer (BuildSDUNetFromSafeTensors); the natural
      successor to the landed ControlNet. Pico parity vs a diffusers
      float64 oracle on one motion-module output for a fixed multi-frame latent; an
      examples/TextToVideo `--animatediff` mode (the example already writes PPM
      frames and `--gif`). Note:
      a cheaper no-UNet route to video is bolting the same temporal block onto the
      landed PixArt DiT.
- [ ] CogVideoX text-to-VIDEO DiT real-checkpoint follow-up
      (BuildCogVideoXFromSafeTensors[Ex] + TCogVideoXConfig + TCogVideoXVaeDecoder +
      examples/TextToVideo LANDED, reusing TNNetMRotaryEmbedding 3D RoPE +
      TNNetConvolution3D causal VAE, no new leaf; pico parity TestCogVideoXParity
      < 1e-4): real-checkpoint parity (THUDM/CogVideoX-2b) vs a sliced real checkpoint
      (the make_pico_*_fixture slicer pattern) once weights are available, incl. the
      real diffusers 3D RoPE frequency layout / temporal VAE up/down blocks and a real
      T5 encoder over a tokenized prompt feeding BuildT5FromSafeTensors instead of the
      synthetic text states. Further gaps (audit 2026-10-02), which together mean
      the repo has NO usable video generator today:
  - [ ] VAE follow-up: re-measure the whole-tile peak RSS per latent cell with
        the growable host slots (the 6.7 MB figure predates them; scaling by the net
        bytes gives ~3.8 MB, i.e. ~5.5 GB for a 30x45 tile) - part of the real
        THUDM run below.
  - [ ] Host output sharing follow-up: in-place layers (an elementwise layer
        writing into its only reader's dead source) and finding which layers
        hold the remaining unshared host bytes of RT-DETR / EfficientLoFTR
        (best-fit slots saved only 2-6% there).
  - [ ] VAE follow-up: real THUDM/CogVideoX-2b vae run (TCogVideoXVaeDecoder.Create
        on the downloaded vae folder, a 2-3 latent-frame low-res slice against
        diffusers decode); check the encoder tensors are ignored and no decoder
        tensor is left over. RAM estimate: 0.47 GB FP32 weights + ~3.8 MB per
        latent cell (scaled from the net bytes, RSS not re-measured), so
        ~5.5 GB for one 30x45 tile with EnableTiling and ~21 GB
        for the untiled 60x90 latent; a low-res slice (e.g. 8x8 latent) fits
        in ~1 GB.
  - [ ] VAE follow-up: OpenCL / speed. TNNetConvolution3D's CPU forward is one
        C-wide dot product per output tap; time the decoder under OpenCL
        (cai_conv_implicit) and check the TNNetGatherChannels frame pads and the
        per-norm zq branches (two 1x1x1 convs + gather + DeMaxPool each) stay
        resident; fold the per-norm zq branches if they dominate.
  - [ ] A `TCogVideoXPipeline` over a diffusers model_index.json folder (the
        TQwenImage21Pipeline shape: tokenizer + T5 -> transformer -> VAE, one
        component in memory at a time, OnPhase/OnStep) and a CLI that loads it;
        examples/TextToVideo takes only a single .safetensors today.
  - [ ] CFG in the TextToVideo loop with a real empty-prompt uncond branch.
        Blocked on the TCogVideoXPipeline item above (the landed T5 tower +
        tokenizer are not wired into the example yet): the example's text
        states are synthetic, so an "empty-prompt" branch would be invented
        too and `--cfg` would mean nothing. With the pipeline in place:
        eps = uncond + scale * (cond - uncond), two
        `TCogVideoXSampler.PredictNoise` calls per step, each branch with its
        own `TDiTFirstBlockCache` (PredictNoise takes the cache as a
        parameter).
  - [ ] Output: PPM/PNG frames and an animated GIF (`--gif`, neuralgif.pas)
        exist; a video-container (MP4/WebM) writer is still missing.
- [ ] Wan 2.1 text-to-VIDEO DiT importer (`BuildWanFromSafeTensors[Ex]` +
      `TWanConfig`, model_type "wan", e.g. Wan-AI/Wan2.1-T2V-1.3B) — the current
      most-downloaded open text-to-video model, a flow-matching MMDiT distinct from
      the landed CogVideoX (Wan uses a 3D causal-VAE latent + a different DiT block:
      self-attn + cross-attn to a T5/umT5 text encoder + a per-block time-modulated
      AdaLN, no QK-norm). Reuse the landed MMDiT/DiT cross-attention + AdaLN
      modulation blocks and the 3D-RoPE / TNNetCausalConv1D temporal-VAE primitives
      from the CogVideoX path; add only the Wan-specific patch-embed (1 x 2 x 2
      patchify), the flow-matching sampler, and the Wan VAE decoder key mapping.
      Pico parity TestWanParity < 1e-4 vs a float64 HF WanTransformer3DModel; defer
      real Wan-AI/Wan2.1 weights (network/RAM-gated) to a slicer follow-up, plus an
      examples/TextToVideo --wan mode. Note: distinct enough from CogVideoX that the
      MMDiT-video path is reused, not duplicated.
- [ ] Stable Video Diffusion IMAGE-to-video importer (`BuildSVDFromSafeTensors[Ex]`
      + `TSVDConfig`, e.g. stabilityai/stable-video-diffusion-img2vid) — the
      image-CONDITIONED video generator that complements the landed CogVideoX
      TEXT-to-video DiT (different modality: an input frame, not a prompt, drives a
      short clip). A spatio-temporal U-Net denoiser: reuse the landed SD/diffusion
      2D conv-resnet + cross-attention blocks for the SPATIAL layers and add the
      TEMPORAL mixing (per-pixel attention/conv across the frame axis + the
      learnable per-block temporal mix factor) interleaved between them; CLIP-image
      embedding conditioning (reuse `BuildClipVisionTower`) plus the
      fps/motion-bucket/noise-aug micro-conditioning embeddings; EDM-preconditioned
      denoiser + the temporal VAE decode (reuse the landed VAE decoder path). Pico
      parity `< 1e-4` on one denoiser step + one VAE decode vs a first-principles
      float64 oracle on a committed random pico config (the CogVideoX fixture
      pattern), `tools/make_pico_svd_fixture.py` / `TestSVDParity`,
      `examples/ImageToVideo` driving the pico denoiser through EDM sampling and
      writing a per-frame PPM sequence. Real-checkpoint parity is the network/RAM-
      gated follow-up.
- [ ] VAR (Visual AutoRegressive, next-scale prediction) image-generation follow-ups
      (class-conditional v1 LANDED — BuildVARFromSafeTensors[Ex] + ReadVARConfigFromJSONFile
      + the TNNetScaledDotProductAttention.BlockCausalSegments scale-mask flag):
  - [ ] VAR real-checkpoint parity (FoundationVision/var) — v1 parity is vs a
        first-principles float64 oracle on a random pico config; verify against a sliced
        real checkpoint once weights are available (the make_pico_*_fixture slicer
        pattern).
- [ ] Structured-vision accuracy eval harness for the imported DETECTION and DENSE-
      prediction backbones (EvaluateDetectionMAP / EvaluateSegmentationMIoU + reports in
      neuralimagemetrics.pas, plus examples/VisionEval) — the verification backstop that
      the landed ImageNet top-1 harness is for CLASSIFIERS, but for the importers whose
      output is NOT a class vector: boxes (DETR / YOLO / OWL-ViT) and dense maps
      (SegFormer / DPT-Depth). Each detection importer's parity test only compares raw
      head logits on one image, which catches a transposed weight but NOT a wrong box
      decode (cxcywh<->xyxy, sigmoid placement), NMS, or label permutation. Add: (a) a
      COCO-style mean-Average-Precision scorer (per-class precision/recall over IoU
      thresholds 0.50:0.95, the standard 101-point interpolation) over a small folder of
      labelled boxes; (b) a semantic-segmentation mean-IoU / pixel-accuracy scorer over a
      small folder of label-map PNGs. Pure CPU post-process on the landed importers'
      outputs; reports a per-class table + a few visual overlays. Distinct from the
      logit-parity tests (those pin the math; this pins the end-to-end pipeline incl.
      preprocessing/decode). The missing import-VERIFICATION mirror of MMLUEval for vision.
- [ ] Florence-2 unified vision importer follow-ups (BuildFlorence2FromSafeTensors
      [WithConfig] + TFlorence2Config + RunFlorence2Logits/RunFlorence2Projector +
      Florence2Quantize/DequantizeCoord location tokens + examples/Florence2 LANDED —
      visual-prefix BART encoder + BART seq2seq decoder, pure builder reuse, no new leaf;
      pico parity TestFlorence2Parity < 1e-4 + TestFlorence2LocationTokens vs the real HF
      Florence2ForConditionalGeneration float64 oracle):
  - [ ] The DaViT vision tower itself is the DEFERRED gap: v1 takes the tower's
        last_hidden_state feature map as a PRECOMPUTED input (like the tracked Qwen2-VL
        "merged visual tokens as input v1"). Build the real DaViT: a 4-stage conv-embed
        (kernel/stride/pad per stage, pre/post LayerNorm), per-block depthwise 3x3 convs
        (TNNetDepthwiseConv), WINDOW attention (partition H*W into windows; reuse
        TNNetWindowAttention), and the GROUPED CHANNEL attention (attention ACROSS
        channels within groups, scale = num_tokens^-0.5). The closest layer is
        `TNNetTransposedChannelAttention` (Restormer MDTA), which L2-normalizes q/k and
        uses a learned per-head temperature instead; extend it with an option. Then drop the precomputed-feature
        shortcut and add the patch_embed/window-partition reshape plumbing.
  - [ ] Real-checkpoint parity (microsoft/Florence-2-base) + the real DaViT image
        preprocessing + the Florence-2 tokenizer (post-processing the <loc_>/box token
        stream into pixel boxes per task) + autoregressive DecodeFlorence2Greedy with a
        proper caption/OD parse; v1 runs a single greedy step + the location-token math.
  - [ ] <OCR>, <REFERRING_EXPRESSION_SEGMENTATION> (polygon <loc_> streams) and the other
        task tokens beyond <CAPTION>/<OD>; the polygon (de)quantization reuses the same
        per-coordinate <loc_> helpers but needs the polygon-point grouping parse.
- [ ] Qwen2-VL / Qwen2.5-VL vision-language importer follow-ups (M-RoPE v1 LANDED —
      BuildQwen2VLFromSafeTensors[Ex] + TNNetMRotaryEmbedding + Qwen2VLRunLogits):
  - [ ] The native-dynamic-resolution VISION TOWER (Conv3d patch embed + window
        attention over a variable patch grid + the 2x2 spatial patch-merger MLP) — v1
        takes the MERGED visual tokens as input (precomputed). Reuse the landed
        `TQwen3VLVisionTower` / `TQwen3VLVisionMergerLayers` (2x2 patch merger,
        two-frame patch embed); build the variable-grid window-attention mask. Then drop the precomputed-embeds shortcut.
        The processor resize this needs is VI2 of the image-input entry below
        (`Qwen3VLResizeImageForProcessor`).
  - [ ] Qwen2.5-VL specifics (the temporal M-RoPE section for VIDEO, the per-frame
        time_interval, the windowed full-attention layer pattern, MRoPE rope_deltas for
        incremental decode) — the M-RoPE index builder already has the temporal slot.
  - [ ] Multi-modality prompts (images + video in one prompt; the N-still-image
        M-RoPE position overload already exists) and a multi-image Qwen2VLRunLogits
        (it takes ONE VisualTokens block + one ImageGridH/W today). VI5 of the
        image-input entry below adds the `TNNet` row-replacement routine and the
        streamed step a multi-image and an incremental-decode route can call.
  - [ ] Real-checkpoint parity (Qwen/Qwen2-VL-2B-Instruct) + an examples/Qwen2VLDescribe
        that captions a tiny CPU image (ulimit-bounded).
- Moved to "High priority tasks" at the top of this file: Image input for ChatTerminal / ChatServer on the multimodal Qwen3.5 checkpoints (VI1-VI14).
- [ ] CLIPSeg text-prompted zero-shot segmentation importer follow-ups
      (BuildCLIPSegFromSafeTensors[WithConfig] + TCLIPSegConfig + RunCLIPSeg LANDED —
      frozen CLIP dual encoder + a FiLM-conditioned transposed-conv decoder emitting a
      single-channel mask for a free-text prompt; pico parity TestCLIPSegParity < 1e-4
      vs the REAL HF CLIPSegForImageSegmentation float64 oracle; examples/CLIPSegPrompt
      writes a binary-mask PPM; v1 = single text prompt -> one mask, inference-only):
  - [ ] Real-checkpoint parity (CIDAS/clipseg-rd64-refined) — verify against the REAL
        HF checkpoint logits (the offline env could not download it; the pico parity
        already pins the math vs the real HF classes). Needs the ~600 MB checkpoint +
        CLIP tokenizer ids; also exercises the default extract_layers [3,6,9] and
        reduce_dim 64 (the pico uses [0,1]/6).
  - [ ] Image-prompt (visual) conditioning — CLIPSeg can also condition on a PROMPT
        IMAGE (conditional_pixel_values -> clip.get_image_features pooled embedding)
        instead of text; v1 does text only. Add a RunCLIPSegImagePrompt path reusing
        the vision tower's pooled class-token embedding as the conditional vector.
- [ ] BEiT / data2vec-vision ViT importer follow-ups (BuildBeitFromSafeTensors[Ex]
      /WithConfig + TBeitConfig + ReadBeitConfigFromJSONFile/BeitConfigToString
      LANDED, e.g. microsoft/beit-base-patch16-224, facebook/data2vec-vision-base —
      full global attention with a per-LAYER learned cls-aware relative_position_bias
      reusing TNNetWindowAttention (no new leaf layer) + LayerScale (TNNetChannelMul)
      on both branches, learnable cls token, query/value biased + KEY bias-free, no
      absolute positions; BeitBuildRelPosIndex matches HF generate_relative_position_index
      exactly; pico parity TestBeitParity/TestBeitConfigFromJSONFile < 1e-4 vs HF
      float64 oracle via tools/beit_tiny_fixture.py + tests/fixtures/tiny_beit.*):
  - [ ] use_shared_relative_position_bias=true (one model-level table shared by
        all layers) is rejected; only the per-layer table is wired.
  - [ ] use_absolute_position_embeddings=true and use_relative_position_bias=
        false variants rejected (the published checkpoints don't use them).
  - [ ] BEiTv2 (vector-quantized) not validated.

- [ ] OPT decoder importer (BuildOPTFromSafeTensors[Ex], model_type "opt", e.g.
      facebook/opt-125m..2.7b) — LANDED (learned-absolute +2-offset positions,
      LayerNorm + ReLU FFN, pre-/post-LN per do_layer_norm_before, optional
      final_layer_norm, BuildFromPretrained dispatch; TestOPTNextTokenLogitsParity
      < 1e-4 vs float64 HF OPTForCausalLM). Open follow-ups:
  - [ ] Wire OPT as the blip2-opt decode tail (the original motivation): feed
        the Q-Former query/text states into BuildOPTFromSafeTensors and verify
        a BLIP-2-OPT generation path.

- [ ] DepthPro (Apple ml-depth-pro) sharp metric monocular-depth importer
      (BuildDepthProFromSafeTensors[Ex], apple/DepthPro). DISTINCT from the landed
      DPT and Depth-Anything importers, which produce RELATIVE/affine-invariant
      depth at a single patch scale: DepthPro is a MULTI-SCALE patch-ViT that runs a
      shared ViT (reuse the landed DINOv2/ViT tower) over the image at several
      resolutions, splits each into overlapping 384px patches, then fuses the
      per-scale patch features through a DPT-style convolutional decoder to emit a
      high-resolution METRIC depth map (plus a focal-length head for true scale).
      The genuinely new code is the image->patch tiling + per-scale feature
      stitching/merge and the metric (not normalized) depth head; the ViT encoder
      and the DPT fusion-block decoder are already landed and reusable. Real value:
      first sharp, boundary-accurate, metric-depth model in the tree. Pico-fixture
      smoke + a real-checkpoint parity follow-up.

- [ ] VGGT multi-view 3D reconstruction importer + examples/MultiViewReconstruct
      (BuildVGGTFromSafeTensors[Ex], facebook/VGGT-1B, model.safetensors via
      PyTorchModelHubMixin; CC BY-NC 4.0, VGGT-1B-Commercial is gated). Input: N
      photos of one scene (518px, patch 14). Output per frame: camera extrinsics +
      intrinsics, a depth map with confidence, and a world-space point map, in one
      forward pass (no SfM / bundle adjustment). Nothing in the tree estimates
      camera poses or writes a 3D point cloud today. Reuse: the DINOv2 patch
      embed (BuildDINOv2), TNNetQKNormAttention, TNNetVisionRoPE2D (VGGT's 2-D
      RoPE uses base 100 and shifts patch positions by +1 so the camera token and
      the 4 register tokens sit at position 0, i.e. unrotated — check that the
      NumPrefix path matches), and the DPT head from BuildDPTFromSafeTensors for
      the depth and point heads (expp1 confidence activation). New code: (1) the
      aggregator, 24 ALTERNATING blocks of frame attention (tokens of one frame)
      and global attention (tokens of all N frames), with frame 0 using its own
      camera/register token embeddings; (2) the camera head (4-block trunk with
      adaLN modulation, 4 refinement iterations, pose encoding = translation 3 +
      quaternion 4 + FoV 2) and a PoseEncodingToExtriIntri helper; (3) coloured
      point clouds filtered by confidence percentile, written through the
      existing `TNNetPLYWriter` (neural/neuralply.pas). The
      track head is out of scope. The example takes a folder of images and writes
      scene.ply + per-frame depth PNGs + cameras.txt. Parity: pico fixture against
      the reference `vggt` package — needs a NEW Python oracle script in tools/,
      so ask the user before writing it; the PLY writer and pose-encoding
      conversion can be tested by hand-derived cases without it.
- [ ] TripoSR single-image-to-3D importer + examples/ImageTo3D
      (BuildTripoSRFromCheckpoint[Ex], stabilityai/TripoSR, MIT; weights ship as
      model.ckpt (torch pickle), so load them through `TNNetTorchBinReader`
      (neural/neuraltorchbin.pas) and read config.yaml for the sizes). Input: one
      photo of an object. Output: a vertex-coloured triangle mesh in about one
      forward pass plus a marching-cubes sweep. Nothing in the tree turns an image
      into a mesh today. Pipeline and reuse: (1) foreground cut + centred resize to
      512px through the existing BiRefNet/RMBG path of examples/BackgroundRemoval,
      composited on grey as TripoSR expects; (2) image tokenizer =
      facebook/dino-vitb16 (DINO v1 ViT-B/16; try BuildViTFromSafeTensors first and
      check whether the checkpoint's config enables the adaLN camera
      modulation); (3) backbone "Transformer1D": learned triplane tokens
      (3 x 32 x 32, 1024 wide), GroupNorm + proj_in, 16 blocks of self-attention
      + cross-attention to the image tokens + GEGLU FFN (the same
      BasicTransformerBlock shape as AddSDTransformer2D, so factor out a shared
      helper rather than copy it), proj_out; (4) post-processor ConvTranspose2d
      2x2 stride 2 (1024 -> 40 channels, 64 x 64 planes); (5) NeRF decoder MLP
      (concatenated 3 x 40 features, SiLU, density + RGB heads with TripoSR's
      density bias/activation). New code: a triplane query layer that projects
      N 3-D points onto the XY/XZ/YZ planes and bilinearly samples them (build on
      TNNetGridSample, OpenCL forward from day one, since the 256^3 marching
      grid is 16.7M queries); a reusable marching-cubes routine
      (density volume + iso level -> vertices/faces, standard 256-entry edge and
      triangle tables); mesh export, by adding list-property (face) support to
      `TNNetPLYWriter` and/or a small OBJ writer, with vertex colours from a
      second decoder query at the vertices. Optional: render N orbit views with
      the triplane NeRF renderer to a GIF through the existing GIF writer.
      Tests: marching cubes on an analytic sphere (vertex count, every vertex
      on the iso surface within tolerance, closed mesh); triplane sampling
      against hand-derived bilinear cases; pico-fixture parity of
      tokenizer -> backbone -> decoder against the reference `tsr` package needs
      a NEW Python oracle script in tools/, so ask the user before writing it.
      examples/ImageTo3D/README.md documents the download, flags
      (--mc-resolution, --threshold, --no-remove-bg, --gpu) and RAM needs.
      Landed (mesh building blocks): neural/neuralmesh.pas with
      `TNNetTriangleMesh` (indexed vertices, optional per-vertex colours,
      SaveToPLY / LoadFromPLY / SaveToOBJ) and `MarchingCubes` (TNNetVolume or
      strided pointer overload, Bourke tables, per-slice edge caches so
      vertices are shared); `TNNetPLYWriter.AddListProperty` +
      `TNNetPLYReader.ReadFlatRow` for face lists; tests/TestNeuralMesh.pas
      (sphere, single cube, empty, random closed field, PLY/OBJ).
      Landed (triplane query layer): `TNNetTriplaneSample(PointsSource,
      Radius = 0.87, Pad, AlignCorners)`; triplane input (Wp, 3*Hp, Cp) with
      plane k (XY, XZ, YZ) on rows [k*Hp, (k+1)*Hp), so the 3 x 32 x 32 tokens
      reshape to (32, 96, 1024) and a 2x2 stride-2 transposed conv (kernel =
      stride, planes do not mix) yields (64, 192, 40), checked on
      TNNetDeconvolution in T4; points (SizeX, SizeY, 3) -> (SizeX, SizeY,
      3*Cp), plane-major concat. CPU forward + backward (triplane and points),
      OpenCL inference forward `cai_triplane_sample` (binds resident sources,
      output stays resident). Tests: hand-derived bilinear cases, save/load,
      gradient check, OpenCL parity (max |diff| 8.3e-7, not bit-identical).
      Still open: the importer and the example.
  - [ ] T3. Checkpoint reader: load model.ckpt through `TNNetTorchBinReader`,
        list the tensor names (image_tokenizer.*, tokenizer.*, backbone.*,
        post_processor.*, decoder.*) and read config.yaml sizes into a
        `TTripoSRConfig`. Check whether DINO v1 ViT-B/16 loads through
        BuildViTFromSafeTensors' name mapping and whether the checkpoint's
        tokenizer enables the adaLN camera modulation (TripoSR feeds a fixed
        camera). Ask the user before downloading (~1.7 GB) or writing a
        Python oracle. Notes from T4: `TTripoSRConfig` exists (tokenizer,
        backbone and post_processor sizes; add the image tokenizer and decoder
        fields here); `LoadTripoSRBackbone` takes a `TNNetSafeTensorsReader`,
        so a `TNNetTorchBinReader` plugs in unchanged. Check against the
        checkpoint: no attn*.to_q/k/v.bias (attention_bias false),
        ff.net.0.proj.weight is [8192, 1024] (GEGLU), and the DINO token count
        is 1025 at 512 px (CLS kept); the image tokens are DINO's
        last_hidden_state, (1025, 1, 768), fed as backbone input 0.
  - [ ] T6a. Backbone attention RAM (blocker for T6, see the RAM note in T6):
        move attn1 onto one TNNetFusedSDPA (check that its full forward drops
        the score matrix) and give attn2 a fused cross path or liveness-shared
        score buffers; test that the pico backbone output is unchanged (1e-5)
        and that the per-layer output RAM of the full-size build falls under
        2 GB (count volume sizes after a pTrainable=false build; no forward).
        The SD UNet uses the same shared block, so its tests must stay green.
  - [ ] T6b. Density sweep speed: 61 us/point on one CPU core, so a 256^3
        sweep takes ~17 min. Run the decoder net under OpenCL
        (TNNetTriplaneSample already has `cai_triplane_sample`; the pointwise
        convs ride the shared GEMM) with an OpenCL-vs-CPU density parity test
        at R = 16, and split chunks over the thread pool on the CPU path.
  - [ ] T6. examples/ImageTo3D (+ README, examples/README.md row): background
        removal via the BiRefNet path, grey composite, centred 512 px resize,
        --mc-resolution / --threshold / --no-remove-bg / --gpu, mesh out as
        PLY and OBJ. Wiring: BuildTripoSRBackbone -> its triplane output is
        the Triplane argument of TripoSRExtractMesh on a separate
        BuildTripoSRDecoder net (no single BuildTripoSR wrapper yet; the
        sweep must not rerun the backbone per chunk). RAM blocker from T4:
        the shared SD block's attn1 (TNNet.AddMultiHeadSelfAttention) and
        attn2 (per-head TNNetCrossAttention) keep one score matrix per head
        (3072 x 3072 self ~9.6 GB + 3072 x 1025 cross ~3.2 GB over 16
        blocks). Self-attention can move to ONE TNNetFusedSDPA through
        TNNet.AddGQAAttentionFromSources (non-causal, NeuralAllowFusedAttention;
        check its full forward does not keep the score matrix); that helper
        needs Q/K/V on the same sequence grid, so cross-attention (K/V length
        1025) needs either a fused cross path or host-output liveness sharing
        (TNNet.ShareHostOutputsByLiveness) to reuse the per-block score
        buffers. Without one of these the full-size forward exceeds the cap.
        Also compare the mesh face winding against torchmcubes (ours is CCW
        seen from the low-density side).
- [ ] LivePortrait portrait animation importer + examples/PortraitAnimation
      (BuildLivePortraitFromCheckpoint[Ex], KwaiVGI/LivePortrait, MIT; the five
      `liveportrait/base_models/*.pth` + `retargeting_models/
      stitching_retargeting_module.pth` are torch pickles, so load them through
      `TNNetTorchBinReader`). Input: one face photo + a driving video (or a folder
      of frames). Output: the photo's face animated with the driving expressions
      and head pose, written as a GIF / PNG frames through the existing writers.
      Pipeline and reuse:
      (1) face crop: RetinaFace 5 landmarks + the similarity crop helpers of
      examples/FaceRestoration, scaled to LivePortrait's 256x256 crop (its own
      203-point landmark model and InsightFace detector are NOT needed for a
      first version; note the crop-scale difference in the README), paste-back
      with PasteFaceIntoImage; (2) motion extractor =
      ConvNeXt-V2-tiny trunk (reuse the HF convnextv2 importer blocks) + heads
      for 21 canonical 3-D keypoints, pitch/yaw/roll as 66-bin softmax
      expectations, translation, expression deltas and scale; (3) appearance
      feature extractor: 2-D conv down blocks, then a reshape into a 3-D feature
      volume (32 channels x 16 deep x 64 x 64, packed along Depth exactly like
      TNNetConvolution3D) and 3-D ResBlocks (BatchNorm3d folded into channel
      affine at load); (4) warping module: Gaussian keypoint heatmaps of
      source vs driving keypoints, a 3-D hourglass (TNNetConvolution3D plus
      per-frame AvgPool / nearest upsample) predicting a sparse-motion mask and
      an occlusion map, then trilinear sampling of the feature volume; (5) SPADE
      generator (SPADE ResBlocks + TNNetPixelShuffle up to 512x512);
      (6) stitching + eye/lip retargeting MLPs (small TNNetFullConnect chains).
      New code, kept general rather than LivePortrait-only (TNNetConvolution3D
      `pPaddingT` and TNNetGridSample3D are in): an OpenCL padded-time path
      for TNNetConvolution3D (PaddingT > 0 runs on the host because
      cai_conv_implicit has no depth bounds check); a SPADE layer or builder
      (param-free InstanceNorm/BatchNorm + conv-predicted gamma/beta from a
      resized segmap) if TNNetInstanceNorm + TNNetCellMulByCell + TNNetSum cannot express it
      without copies. Tests: 66-bin head-pose expectation and the
      Euler-to-rotation matrix by hand; pico-fixture parity of
      motion extractor -> warp -> generator against the reference
      `LivePortrait` repo needs a NEW Python oracle script in tools/, so ask the
      user before writing it. examples/PortraitAnimation/README.md documents the
      download, flags (--source, --driving, --relative-motion, --stitching,
      --no-paste-back, --gpu) and RAM needs.
- [ ] 3D Gaussian Splatting viewer follow-ups (arXiv:2308.04079). Landed:
      neural/neuralply.pas (`TNNetPLYReader` / `TNNetPLYWriter`),
      neural/neuralgaussiansplat.pas (`TGaussianSplatScene`,
      `TGaussianSplatRasterizer` Preprocess / BinTiles / BlendTile / Render,
      OpenCL `TGaussianSplatRasterizerCL` with BinTiles still on the host),
      examples/GaussianSplatView, tests/TestNeuralGaussianSplat.pas. A real
      scene has 1-6 M Gaussians x 62 floats (~1.5 GB at 6 M), so dev-box runs
      must use a small scene under the 2 GB cap. Out of scope: training (the
      differentiable backward). Open:
        - [ ] Real INRIA scene check (small scene on the dev box, big ones on
              the user's GPU box), including a `--cameras cameras.json` run.
        - [ ] Device-side sort + binning (radix sort on (tile, depth) keys,
              then per-tile ranges) so a frame needs no host round-trip; time
              it against the host BinTiles on a real 1-6 M Gaussian scene first.

- [ ] RT-DETR importer follow-ups (BuildRtDetrFromSafeTensors[Ex],
      ReadRtDetrConfigFromJSONFile, DecodeRtDetrDetections,
      TNNetMultiScaleDeformableAttention, TNNetTopKGatherTokens,
      TNNetInverseSigmoid, ObjectDetection --rtdetr; OpenCL forward included;
      agent run of PekingU/rtdetr_r18vd matched transformers; the same entry
      points load RT-DETRv2, model_type rt_detr_v2, TestRtDetrV2Parity /
      TestRtDetrV2OpenCL on pico fixtures):
        - [ ] User run of a real checkpoint (r18vd and r50vd/r101vd; only r18vd
              was run, by the agent).
        - [ ] RAM: r18vd at 640 x 640 peaks at 1.86 GB RSS with
              ShareHostOutputsByLiveness on (80 MB of weights); profile which
              layers hold it (stem convs at 320 x 320, the valid-mask
              TNNetCellMul table of 8400 x 256) and trim.
        - [ ] GPU-box timing of the RT-DETR OpenCL forward (r18vd/r50vd at
              640 x 640) against the CPU; PoCL on the 1-core VM is not
              representative.
        - [ ] Training: contrastive denoising queries, the varifocal class loss
              and the auxiliary per-layer losses (inference-only now; the
              decoder computes only the last layer's class head).
        - [ ] Unsupported config options raise: normalize_before = true,
              learn_initial_query = true, use_timm_backbone.
        - [ ] Agent or user check on a real PekingU/rtdetr_v2_r18vd checkpoint
              (640 x 640 under the 2 GB cap): same detections as transformers.
              Not run on the dev box.

- [ ] D-FINE importer follow-ups (BuildDFineFromSafeTensors[Ex], model_type
      "d_fine": BuildHGNetV2Backbone, BuildDFineEncoder on the shared
      TRtDetrNetBuilder, TDFineNetBuilder.AddDecoder, TNNetTopKValues;
      TestDFineParity / TestDFineOpenCL; ObjectDetection --dfine):
        - [ ] Agent or user check on a real ustc-community/dfine-* checkpoint
              (dfine-nano-coco at 640 x 640 under the 2 GB cap): same
              detections as transformers. Not run on the dev box.
        - [ ] DEIM (v1) detector: the architecture is D-FINE's, but
              transformers 5.17 has no "deim" model_type and the official
              weights are original-repo .pth files. Check (with internet)
              whether any Hub checkpoint ships as model_type "d_fine"
              safetensors; if so, run it through BuildDFineFromSafeTensors and
              list it in examples/ObjectDetection/README.md as planned (coded).
              Otherwise a .pth -> d_fine key converter is the gap.
        - [ ] DEIMv2 importer (model_type "deimv2", Intellindust/DEIMv2_*;
              Deimv2Config extends DFineConfig): decoder layers use RMSNorm
              instead of LayerNorm, a SwiGLU FFN (gate/up/down, decoder_ffn_dim
              / 2) and an RMSNorm in the gateway (use_gateway = false adds an
              encoder_attn RMSNorm instead); the hybrid encoder fuses by sum
              (encoder_fuse_op) with RepNCSPELAN5 blocks
              (encoder_has_trailing_conv); encoder_type "lite" (Atto/Femto/
              Pico) is a separate LiteEncoder; the DINOv3 variants add a
              DINOv3 backbone (Deimv2DINOv3ConvEncoder) with a
              SpatialTuningAdapter;
              share_bbox_head. Start with the HGNetV2 N variant.
        - Inference only; training (FDR/GO-LSD distillation losses) is out of
          scope.

- [ ] Fuyu decoder-only multimodal importer (BuildFuyuFromSafeTensors[Ex],
      model_type "fuyu", e.g. adept/fuyu-8b). Architecturally DISTINCT from every
      landed vision-language importer (CLIP/SigLIP-ViT tower + projector feeding a
      decoder — LLaVA, Qwen2-VL, PaliGemma, BLIP-2, Florence-2): Fuyu has NO
      separate vision encoder at all. Raw image patches are unfolded
      (patch_size x patch_size x channels), linearly projected by a single
      `vision_embed_tokens` dense layer straight into the decoder's token stream,
      interleaved with text tokens via `|SPEAKER|`/`|NEWLINE|` image-newline
      markers. The decoder is a Persimmon stack (standard RoPE attention with a
      QK-LayerNorm, square-ReLU MLP, separate qkv proj). New code is: the
      patchify+linear-projection input adapter (reuse TNNetReshape/SpaceToDepth for
      the unfold + a FullConnect for the projection) and the Persimmon block wiring
      (QK-LayerNorm before RoPE, ReLU^2 FFN — TNNetReGLUSquared already exists). Real
      value: covers the "patches-as-tokens" multimodal family (Fuyu, and the recipe
      generalizes to UI/document screenshots) that the encoder-tower importers
      cannot express. Pico-fixture parity < 1e-4 vs a float64 HF
      FuyuForCausalLM.forward, then a real adept/fuyu-8b caption smoke.

- [ ] Donut / Nougat OCR-free document-understanding importer
      (BuildDonutFromSafeTensors[Ex], model_type "vision-encoder-decoder" with a
      Donut-Swin encoder, e.g. naver-clova-ix/donut-base / facebook/nougat-base).
      A DISTINCT task family from the landed TrOCR (ViT encoder + text decoder for
      single-line OCR) and the caption VLMs: Donut/Nougat read a FULL document image
      and autoregressively emit STRUCTURED output (Donut: a `<s_...>` key-value
      sequence for receipts/forms; Nougat: Markdown+LaTeX for scientific PDFs) with
      NO external OCR step. New code is mostly wiring: the encoder is a Swin
      transformer (reuse the landed Swin/SwinIR window-attention blocks) and the
      decoder is an MBart cross-attention stack (reuse the landed mBART importer);
      the importer maps the `encoder.`/`decoder.` HF key namespaces and the
      shifted-token-id generation prompt. The genuinely new pieces are the
      Donut-Swin patch-embed/relative-position-index loading and the
      task-prompt-conditioned `RunSeq2Seq`-style greedy/beam decode over the
      document. Real value: first document-AI (forms, receipts, scientific-PDF
      transcription) importer; reuses Swin + mBART that already ship. Pico-fixture
      cross-entropy parity < 1e-4 vs a float64 HF VisionEncoderDecoderModel.

- [ ] Kosmos-2 grounded vision-language importer (BuildKosmos2FromSafeTensors[Ex],
      model_type "kosmos-2", e.g. microsoft/kosmos-2-patch14-224). DISTINCT from the
      landed caption VLMs (LLaVA/Blip2/Florence-2 fuse image features as prepended
      tokens for free-form text): Kosmos-2 emits GROUNDED text where phrases are
      tied to image regions via special `<grounding>`/`<phrase>`/`<object>` tokens
      whose `<patch_index_NNN>` ids decode to bounding boxes over the patch grid.
      It pairs a CLIP ViT image encoder (landed BuildClipVisionTower) with a Magneto
      transformer decoder (a Llama-ish stack with a sub-LayerNorm / scaled residual
      variant) and an image-to-text projection. New code: the Magneto decoder block
      (the extra normalization placement vs the landed Llama backbone) and the
      grounding token-id <-> patch-index <-> bbox decode helper + an
      examples/Kosmos2Ground demo that prints phrase->box pairs. Real value: first
      grounded-captioning / phrase-localization importer, a different capability
      from the landed open-vocabulary DETECTION and free-form caption paths.
      Pico-fixture parity < 1e-4 vs a float64 HF Kosmos2ForConditionalGeneration.
- [ ] SmolVLM2 image-AND-video VLM importer (`BuildSmolVLM2FromSafeTensors[Ex]`,
      model_type "smolvlm"/Idefics3-family, e.g. HuggingFaceTB/SmolVLM2-2.2B-Instruct
      and the 256M/500M tiers). Pairs a SigLIP vision tower (landed
      `BuildClipVisionTower`/SigLIP path) with a **pixel-shuffle space-to-depth
      connector** (reuse the landed `TNNetSpaceToDepth`/`TNNetPixelShuffle` to fold a
      `scale_factor²` spatial block into the channel axis, shrinking the per-tile
      token count) feeding a SmolLM2 (Llama-path) text decoder. New code is the
      image-splitting / tiling preprocessor and the **multi-frame VIDEO token
      packing** (sample N frames, encode each through the shared vision tower, and
      interleave the per-frame token grids with frame/`<row>_<col>` separators) —
      the rest is wiring landed layers. Pico fixture + `TestSmolVLM2LogitParity`
      < 1e-4 vs a float64 HF `SmolVLMForConditionalGeneration`, plus an
      examples/SmolVLM2Describe demo (one image, then a short clip). Real value:
      the landed caption VLMs (LLaVA/Blip2/Florence-2/PaliGemma) are image-only;
      this is the efficient pixel-shuffle-connector + native short-VIDEO path.
- [ ] RegNet importer follow-ups (`BuildRegNetFromSafeTensors[Ex]` LANDED,
      transformers model_type `regnet`, e.g. facebook/regnet-y-040 / regnet-x-040;
      conv+BN fold at load, grouped 3x3 via per-group SplitChannels/DeepConcat,
      regnet_y SE gate, NO new leaf layers; pico parity
      `TestRegNetConfigFromJSONFile`, `TestRegNet{X,Y}ImageClassificationParity` < 1e-4
      vs a REAL float64 HF RegNetForImageClassification):
  - [ ] real-checkpoint top-1 sweep (facebook/regnet-y-040 / regnet-x-040)
        through `ReadImagePreprocessConfig` + `PreprocessImageForVisionModel`.
  - [ ] timm naming variant.
  - [ ] downsample-in-first-stage=true real configs (code handles it, untested
        on a real ckpt).
- [ ] Qwen-Image-2.1 text-to-image and image editing (Qwen/Qwen-Image-2.1, diffusers
      `QwenImage21Pipeline`, Qwen Research License). 1024x1024 on the OpenCL GPU box,
      branch a19. One Opus agent per task, run serially, test + commit after each.
      Reference: diffusers `transformer_qwenimage21.py`, `autoencoder_kl_qwenimage21.py`,
      `pipelines/qwenimage21/pipeline_qwenimage21.py` (merged 2026-09-18).
      Checkpoint facts (from the configs and safetensors headers):
      - text encoder `text_encoder/`: Qwen3-VL-8B (`qwen3_vl`). Text part = Qwen3 dense
        decoder, 36 layers, hidden 4096, 32 q / 8 kv heads, head_dim 128, per-head QK
        RMSNorm, rope_theta 5e6, interleaved M-RoPE [24,20,20]. For a text-only prompt
        the three M-RoPE positions are equal, so it reduces to plain 1D RoPE. The
        transformer reads the LAST decoder layer's output BEFORE the final RMSNorm
        (diffusers hooks the norm away), minus the system-prompt tokens (drop_idx =
        tokenized length of the system message). Prompt template:
        `<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n
        <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`.
      - transformer `transformer/`: 7B, BF16, 2 shards, NO biases anywhere. 32
        SINGLE-stream blocks, dim 4096, 32 heads x 128, SwiGLU 12288 (`gate_layer`,
        `proj`, `out`). Block: non-affine LayerNorm -> x(1+scale) -> attention (QK
        RMSNorm, 3-axis RoPE) -> residual with tanh(gate); same again for the MLP.
        ONE shared `modulation` Linear 4096->16384 (scale1, gate1, scale2, gate2) feeds
        every block. `txt_in` = zero-centred RMSNorm (stored weight-1) -> Linear ->
        GELU-tanh -> Linear. `img_in` Linear 64->4096. `norm_out` = non-affine LayerNorm
        x (1+scale), no shift. `proj_out` 4096->64. Timestep embedding: t in [0,1] x
        1000, cos half FIRST then sin, dim 256 -> Linear -> SiLU -> Linear.
      - attention mask: block-causal, `(q >= kv) or same_image_block`. With
        `causal_condition`, text and condition-image tokens take modulation from t=0,
        so their K/V are step-independent: the pipeline computes them once (extract)
        and later steps run only the target-image tokens against the cached prefix
        (cached). RoPE: axes (frame, h, w) = (16, 56, 56) dims, theta 10000,
        consecutive-pair (complex) layout; text tokens get position p on all 3 axes;
        an image block gets frame = position after the preceding text and an (h, w)
        grid centred on zero (negative indices allowed).
      - VAE `vae/` (`AutoencoderKLQwenImage21`, F32): 2D for images (all conv weights
        [out,in,3,3]) despite the Wan-style names. RGBA in/out, z_dim 64, 16x spatial.
        Encoder base 96, decoder base 144 (up to 1152 channels). Channel RMSNorm
        (F.normalize x sqrt(C) x gamma), SiLU, residual AvgDown/DupUp shortcuts,
        nearest-exact upsample + conv, single-head mid-block attention. Latents are
        de-normalised with 64 `latents_mean` / `latents_std` values before decode.
      - scheduler: `FlowMatchEulerDiscreteScheduler`, sigmas = linspace(1, 1/N, N),
        exponential dynamic shift, mu linear in image token count (256 -> 0.5,
        8192 -> 0.9), `shift_terminal` 0.02; x += (sigma_next - sigma) * v. Guidance
        `true_cfg_scale` defaults to 1.0 (off): one transformer pass per step. Default
        40 steps.
      - cost: 1024x1024 = 4096 image tokens, ~66 TFLOP per step, ~2.6 PFLOP for 40
        steps (2048x2048 ~6x more). Compute-bound GEMM, not decode GEMV. int8:
        transformer ~7 GB, text encoder ~8 GB, loaded one after the other.
  Phase A — text-to-image, correctness first:
  - [ ] A9 follow-up: OpenCL errors only print (`FErrorProc`); nothing lets the pipeline
        detect a failed allocation, so a REPL image can be wrong yet
        reported as written. Needs a counting error hook on the armed nets.
  - [ ] A9 follow-up: `--steps 1` raises EInvalidOp in
        `TNNetFlowMatchEulerScheduler.SetSigmas` (shift_terminal stretch
        divides 0/0; diffusers yields NaN). One-shot too.
  Phase B — speed:
  - [ ] B1 follow-ups (B1 = OpenCL transformer step pass, int4 and int8 on the
        shared tiled OpenCL kernels, 88aad8ca..52e1d2c7, `examples/QwenImage --gpu`).
        Latest L4 measurements are in examples/QwenImage/README.md (1024x1024
        --int4, 10 steps: 13.05 s/step, VAE decode 35.2 s, load transformer
        55.3 s, peak RSS 12.7 GB).
    - [ ] B1d1 follow-up: Non-blocking row write + a queue Finish at the end of
          TNNet.Compute when the last layer ends on the host (these writes
          are the only mid-block waits).
    - [ ] B1d1 follow-up: the DiT/PixArt/MMDiT/F5/VAR/CogVideoX blocks and the
          EfficientNet/RegNet SE (and CBAM) importers take this OpenCL path with no
          OpenCL parity test (the RVM MobileNetV3 SE trunk and the Qwen-Image
          blocks are covered by TestRVMOpenCLParity / TestQwenImage21*OpenCL*).
    - [ ] B1d2 follow-up: Forced-OpenCL TRAINING through TokenLayerNorm/TokenRMSNorm
          never fills FNormalized/FInvStd (FInvRMS): backprop reads
          stale values (pre-existing).
    - [ ] B1d3 follow-up: Qwen2-VL/Qwen3-VL decode: M-RoPE is per head there and the
          positions change every token, so the blocking table write
          waits ~900 times per token (no worse than before; a
          non-blocking write would be safe in current graphs). VI12 of the
          entry "Image input for ChatTerminal / ChatServer" removes this write
          for text rows (no 3-D positions set); rows with 3-D positions keep it.
      Risks from B1a (not measured): the tiled int4/int8 OpenCL kernel streams
      the whole weight matrix once per 16-token tile (~35 GB of int4 codes per
      block at 4096 tokens unless L2 absorbs it; a wider token tile is the likely
      fix); if a device rejects the tiled kernel, int4 falls back to split-K
      (correct, very slow); kernel int32 indices overflow past ~87k tokens; the
      GateUp result buffer (403 MB at 4096 tokens) can hit
      CL_DEVICE_MAX_MEM_ALLOC_SIZE at larger images.
  - [ ] B0. CPU many-token int8/int4 projections. Evidence: at 256x256 a step is
        34.3 s int8 and 16.4 s int4 (~2.1x); at 1024x1024 (16x the tokens) today's
        rate is ~9 min per step. Step 1 (4de35106) found that the CPU kernels
        (`DotProductsTiledInt8`, `DotProductsTiledInt8Int8`, `DotProductsTiledInt4Int8`)
        already tile 16 tokens x 16 rows (`GetMaxDivisor`); they are bound by the
        inner one-row x one-token dot product (one weight load and one input load
        per MAC; int8 x FP32 re-converts each weight code 16 times), not by DRAM.
        int4 is faster than default int8 because it is int4 x int8 (`vpmaddubsw`),
        not int8 x FP32. Low-memory mode and `--prefill-window` change nothing on
        the CPU. Probe on this box (1 core VM, single TNNetPointwiseConvLinear, min
        of 3; indicative only), ms at 64 / 256 / 257 tokens: 4096->4096 int8 x FP32
        43 / 263 / 421, int8 x int8 21 / 163 / 305, int4 22 / 94 / 170; 12288->4096:
        194 / 1016 / 1464, 111 / 478 / 1260, 101 / 462 / 941. 257 tokens (prime,
        tile 1, no reuse) costs 1.4-2.6x more per token than 256.
    - [ ] B0 step 2, awaiting user approval. Proposed fix:
          - Option A, no code: run Qwen-Image with `--int8-input`. The probe shows
            1.6-2.1x on the int8 projections (263 -> 163 ms, 1016 -> 478 ms). Risk: one
            per-tensor activation scale per projection; image quality is unchecked.
            Subtask IA2 of the entry "`--experimental-int8-input` finished"
            replaces it with one scale per token on pointwise layers.
          - Option B: one A row x 4 B rows (tokens) register-blocked micro-kernel per
            format, as pointer-form `TNNetVolume` class methods with an AVX2 body and
            a Pascal fallback (OPTIMIZATION-GUIDE "Authoring a new TNNetVolume
            method"). The three ranged `DotProductsTiled*` loops call them on groups of
            4 tokens inside each tile and keep the single dot for the remainder. The
            callers in neuralnetwork.pas do not change. Decode (1 token) keeps today's
            kernel. Each weight vector is loaded and converted/unpacked once per 4
            tokens: ~1.25 loads per MAC instead of 2. Try 2 rows x 4 tokens on the
            int8 x FP32 kernel (11 ymm registers).
          - Side fix: tile size fixed at 16 tokens (the ranged kernels already accept a
            partial trailing tile) instead of `GetMaxDivisor`, so awkward token counts
            keep the reuse (e.g. 63x63 = 3969 tokens gets 9 today).
          - Expected gain (estimate, unmeasured): 1.5-2.5x on int8 x FP32, 1.3-2x on
            int8 x int8 and int4. Gate: A/B the probe above at 256 tokens on this box
            before wiring; then the user times one 256x256 CPU step.
          - Tests: length sweeps of each new method against 4 single-dot calls (vector
            sizes 1..100 and 4096, int4 at multiples of 32); tiled parity for token
            counts 1..9, ranged BStart/BFinish and AStart/AFinish, partial tiles;
            int8 x int8 exact, float paths at 1e-5 relative; existing int8/int4 conv
            and `TestQwenImage21*` parity tests; the 3 suites plus one non-AVX build.
          - Risks: rule #17 (registers and fixed locals only, no buffer); asm must be
            PIC-safe (constants built in registers, as `AVXDotProductInt8Int8` does);
            float summation order changes (no bit parity required); int4 needs ~11
            ymm registers.
  - [ ] B2. VAE decode speed: 3x3 convolutions at 1152 channels. Measured at
        1024x1024: 528.2 s on the CPU, 35.2 s on OpenCL (L4, tiles 256/192).
    - [ ] B2b follow-up: Drop the armed nets' host FConcatedWeights/FConcatedWInter
          copies (~2 GB) after the upload.
    - [ ] B2b follow-up: Measure --serial vs the default parallel scheduler with
          OpenCL on the L4. The PoCL oversubscription (idle workers spinning hot)
          is fixed: only worker 0 stays hot while OpenCL is armed. Cap the workers
          for CPU OpenCL devices only if a --serial gap remains.
    - [ ] B2f. Big tiles / untiled decode (dims 1152/1152/1152/576/288/144,
          1.06 TFLOP per 256-px tile; 1024x1024 = 29.2 TFLOP at 256/192, 26.5
          at 512/384, 17.0 untiled). The planned OpenCL bytes per sized
          net are ~1.3 / ~1.9 / ~4.7 GB at a 256 tile / 512 /
          untiled 1024. a78b169f shares one weight copy across the tile-shape
          nets, so re-measure the time outside the nets. Untiled 1024 still
          overflows on the host (`TVolume.ReSize` integer size). In the REPL
          the transformer stays resident, so the VAE has ~10-14 GB on a 24 GB L4.
          - [ ] B2f5 follow-ups (the nearest-2x + 3x3 OpenCL fold, c42915c0):
                - [ ] GPU timing of the fold on the L4.
                - [ ] B2f5 follow-up: the "single reader" test is
                      `GetDepartingBranchesCnt() = 1`; a layer that reads the
                      TNNetDeMaxPool output without registering as a branch would
                      see an empty output. Audit readers that bypass AddLayer.
                - [ ] B2f5 follow-up: Swish/HardSwish/Rectangular conv subclasses
                      and the int8/int4 convs do not fold (the Qwen-Image VAE
                      needs none; SD VAE / UNet upsamplers might).
          - [ ] B2f6. Untiled path: memory estimator vs the device limits,
                `--vae-tile 0`; L4 runs 256/192 -> 512/384 -> untiled in the REPL;
                then the default decision with the user.
          Side note: `FInputBufferBs` (READ_ONLY) is written by cai_im2col
          (int8, FP16 and training paths) and
          `FResultBuffer` (WRITE_ONLY) is read by consumer kernels; works on
          NVIDIA/PoCL, undefined per spec; pool buffers must be READ_WRITE.
  - [ ] B3 follow-up (negative-prompt guidance, 90e08744: examples/QwenImage
        `--negative-prompt`, `--guidance-scale`, `--apg`, `--apg-velocity`):
    - [ ] Real-checkpoint quality check on the GPU box: same seed, scale 1
          vs 4 with a negative prompt, CFG vs `--apg 0,-0.5,15` (x0 and
          `--apg-velocity`); record the step time (two passes) and the images
          in examples/QwenImage/README.md.
  Phase C — editing and reference images (plan from source reading of
  diffusers 0.41.0.dev0 `pipeline_qwenimage21.py` / `transformer_qwenimage21.py`
  / `autoencoder_kl_qwenimage21.py` and transformers 5.17.0 `modeling_qwen3_vl.py`).
  diffusers has
  one pipeline for text-to-image and editing (`image=`): no strength, no mask, no
  second-image input; masks and circles are extra input images. Condition images
  are resized with our own resize, not PIL Lanczos (accepted divergence).
  - [ ] C4. Prefix pass on OpenCL, int8 prefix K/V and a windowed text-encoder
        prefill. Estimates at 1024^2: prefix ~4.1k tokens / ~4.3 GB FP32 K/V for one
        reference image, ~41k tokens / ~43 GB for ten; text-encoder scores ~13.6 GB
        unwindowed at ten. Decide scope with an L4 measurement.
- [ ] Qwen-Image inpainting (`--init-image FILE --mask FILE`, `/mask`; coded +
      pico parity `TestQwenImage21InpaintParity`): real 1024x1024 inpaint on the
      GPU box (user run), then the README example output.
- [ ] MultiDiffusion panoramas follow-up (examples/QwenImage `--panorama WxH`,
      `--panorama-stride N`, `--panorama-wrap`, `/panorama WxH|off` over
      `TMultiDiffusionWindows` in neuraldiffusion.pas; coded and covered by
      `TestQwenImage21PanoramaOneWindowParity`, `TestMultiDiffusionConstantSeams`
      and `TestMultiDiffusionCircularWrap`):
      - [ ] Real 2048x512 / 4096x1024 runs on the user's GPU box (quality,
            time per step, with and without `--panorama-wrap`); record them
            in examples/QwenImage/README.md.
- [ ] First-Block Cache follow-ups. `TDiTFirstBlockCache`
      (neural/neuralpretrained.pas, the decision of diffusers
      `hooks/first_block_cache.py`: residual of block 0's image hidden states,
      mean|r - r_prev| / mean|r_prev| > threshold runs the rest, r_prev and the
      tail residual refreshed only on full steps) is wired into
      `TQwenImage21Transformer.PredictVelocity` and
      `TQwenImage21Pipeline.FirstBlockCacheThreshold` (0 = off,
      `ImageStats.SkippedStepCount`), examples/QwenImage `--fbc-threshold X` /
      `/fbc X|off`. Covered by `TestDiTFirstBlockCacheDecision`,
      `TestQwenImage21FirstBlockCacheReference` (threshold 0 bit-identical, a
      skipping threshold against a plain-loop reference) and
      `TestQwenImage21FirstBlockCacheOpenCL`.
      - [ ] Speed and quality on the user's GPU box: 1024x1024, 18 steps,
            thresholds 0.05 / 0.1 / 0.2 vs off, same seed; record the skipped
            steps, the denoise time and the images in examples/QwenImage/README.md.
      - [ ] Device-side residual math on OpenCL. Today `PredictVelocity`
            downloads img_in's and block 0's outputs every step, the last
            block's output on a full step, and uploads block 0's output plus
            the tail residual on a skipped step (three (tokens x hidden)
            transfers per step). One reduction kernel for sum|r - r_prev| and
            sum|r_prev| plus one axpy, on the resident buffers, would leave
            only two floats crossing per step; worth it if the GPU-box
            measurement shows the transfers.
      - [ ] diffusers apply_first_block_cache pico oracle (needs user approval
            for a tools/ generator). Traps: diffusers 0.41 does not register
            `QwenImage21TransformerBlock` in `TransformerBlockRegistry`
            (register it with return_hidden_states_index=0,
            return_encoder_hidden_states_index=None), and its step 0 runs the
            "extract" pass over the whole joint sequence, so block 0's residual
            there has prefix rows and does not match the cached steps' shape;
            the oracle must slice the target rows (our step pass carries only
            them).
      - [ ] Reuse in later DiT pipelines (SD3/FLUX MMDiT, Wan): the same
            split of their block loop (run block 0, ask, run or skip the
            rest); a single-TNNet denoiser can follow TCogVideoXSampler's
            layer-range split.
- [ ] LaMa large-mask inpainting follow-ups. `BuildLaMaFromSafeTensors`
      (neuralpretrained.pas, `TestLaMaParity` on the pico fixture from
      `tools/make_pico_lama_fixture.py`) and examples/LaMaInpaint are coded; the
      real `anyisalin/big-lama` checkpoint is untested.
      - [ ] Real 512x512 run on the user's box, then promote the README status
            from "coded, real checkpoint untested". Memory estimate from the pico
            net scaled to big-lama: about 8.6 GB at 512x512, of which 3.3 GB is the
            im2col column matrix of the 7x7 64->3 output conv and 3.4 GB the
            column matrices of the 36 FFC-unit 3x3 convs; releasing
            `FInputPrepared` is the user-decision item under "Layer follow-ups".
- [ ] RAFT real-checkpoint support (`BuildRaftFromSafeTensors` /
      `RaftPredictFlow`, examples/OpticalFlow). Today only the pico
      `raft_small` fixture loads: ONE correlation-pyramid level, flow at the /4
      encoder grid, no upsampling to full resolution, so neither torchvision
      `raft_small` / `raft_large` nor the original `raft-things.pth` (which the
      ProPainter task needs) loads. Missing pieces, all on existing layers:
      (1) the 4-level correlation pyramid (avg-pool the target axes of the
      `TNNetCorrelationVolume` output by 2 per level, one
      `TNNetCorrelationLookup` per level with the flow scaled by 1/2^level,
      concatenated in torch's level order); (2) the stride-8 `BasicEncoder`
      (raft_large, raft-things) next to the landed small encoder, reusing
      `RaftBuildEncoder` / `RaftLoadEncoder`; (3) full-resolution output:
      bilinear x8 for raft_small, and for raft_large the convex upsampling
      mask head (softmax over 9 neighbours per 8x8 sub-pixel, weighted sum of
      the 3x3-unfolded 8*flow), built from conv + `TNNetPixelShuffle`-style
      reshapes rather than a new hand-made loop if the existing layers allow;
      (4) a torchvision key-rename table (`feature_encoder.*`,
      `update_block.*`, `mask_predictor.*`) and the original princeton-vl key
      names for `raft-things.pth` (read with neuraltorchbin.pas). Parity: a
      pico fixture with 4 levels + mask head vs
      `torchvision.models.optical_flow.raft_large` in the ~/x venv, < 1e-4 on
      the final upsampled flow; then a real run of examples/OpticalFlow on two
      real frames with `raft_small` (C_T_V2 weights) and the README updated
      (input frames, flow colour image, warp check). OpenCL: both correlation
      layers already have device paths; check the pyramid stays resident.
- [ ] ProPainter video inpainting / object removal importer + examples/VideoInpaint
      (sczhou/ProPainter, ICCV 2023; release files `ProPainter.pth`,
      `recurrent_flow_completion.pth`, `raft-things.pth`, read with
      neuraltorchbin.pas; the weights are under the NTU S-Lab License 1.0,
      non-commercial, so say so in the example README and do not ship them).
      Input: a frame folder plus one mask per frame (or one mask for all); output:
      the completed frames and a GIF (the GIF writer exists). Its three stages
      map onto code that exists today: (1) bidirectional flow with
      `BuildRaftFromSafeTensors` / `RaftPredictFlow` (check that `raft-things`
      loads through `TRaftConfig`); (2) the recurrent flow-completion net
      (`TNNetConvolution3D` P3D blocks, an edge branch) and the image propagation
      step: warp the known pixels along the completed flow with
      `TNNetBackwardWarp`, keep only pixels that pass the forward-backward flow
      consistency check; (3) `InpaintGenerator`: encoder, the deformable
      feature propagation, the temporal sparse window transformer
      (`TNNetWindowAttention`-style windows of 5x9 tokens plus pooled global
      tokens, mask-guided token selection) and the decoder.
      SoftSplit (nn.Unfold 7x7 / stride 3 / padding 3, then Linear) IS a
      7x7 stride-3 convolution, and SoftComp (Linear, then nn.Fold) IS a 7x7
      stride-3 transposed convolution, so build both from the existing conv and
      deconvolution layers; do not add Unfold/Fold layers for them.
      Prerequisite DONE: `TNNetDeformableConv` external-offset mode
      (`Create(..., OffsetSource, MaskSource, OffsetGroups)`, torchvision
      deform_conv2d channel order, gradient-checked); see the follow-ups item.
      Parity plan: a pico fixture from a tools/ script (fixture generation only, as
      the other importers do) checked against the reference forward, stage by
      stage; then a real 432x240 clip on the user's box, frames processed in
      chunks under the 2 GB agent cap.
- [ ] `TNNetDeformableConv` external-offset mode follow-ups:
      - [ ] The trainable OpenCL forward still gathers on the CPU (the CPU
            backward reads FOffMap) and downloads its sources. Evaluated, not
            coded: the CPU backward needs the input, offset and mask sources
            on RAM anyway, and it costs about OutDepth/WeightGroups times the
            forward gather (its per-output-channel reductions over each
            sampled column), so a device im2col in training only removes the host
            gather and the patch upload, adds a blocking FOffMap download in
            the self-offset mode, and makes a trainable output resident (the
            parity tests pin it to RAM today). Worth doing together with the
            OpenCL backward, not alone. Cheap partial if wanted: the
            self-offset head in `ComputeHostGatherOpenCL` is a scalar `Get`
            loop that `FOffsetDotCL` could run, downloading only FOffMap.
      - [ ] Not supported yet: OpenCL backward. Dilation > 1 and weight
            groups (deform_conv2d `groups` > 1) work in both modes, CPU forward
            and backward. The OpenCL forward runs weight groups as one grouped
            GEMM on `cai_conv_transpose` (untiled); one weight group keeps the
            tiled dense GEMM.
      - [ ] GPU-box timing of the grouped deformable GEMM (91ffe673) at 2 and
            4 weight groups against the parent commit's block-diagonal tiled
            GEMM: fewer multiply-adds on an untiled kernel may still lose at
            2 groups. If it loses, add a tiled grouped GEMM (a group axis on
            the tiled dense kernel) rather than reverting.
- [ ] Image-generator LoRA follow-ups (`--lora FILE[:SCALE]` in examples/QwenImage,
      `TNNetLoRAMergeReader.CreateFromFile` / `CreateLoRAMergeChain`, 6eb26a48):
      - [ ] Run a real community SD 1.5 LoRA (kohya and diffusers files) on
            runwayml/stable-diffusion-v1-5 (user run).
      - [ ] Qwen-Image has no diffusers `fuse_lora` latent oracle; its reader
            now also takes `lora_adapter_metadata` (`transformer.r` /
            `transformer.lora_alpha`), checked on SD files only.
      - [ ] LyCORIS LoHa / LoKr / Tucker (`lora_mid`) and DoRA files are
            refused. SDXL LoRAs: XL8 of the entry "SDXL text-to-image in
            `TStableDiffusionPipeline`" (kohya files with the original
            block names are an open item there).
- [ ] TAESD real-checkpoint check: run examples/LatentTextToImage with a
      downloaded `madebyollin/taesd` (`--tiny-vae DIR --fast-vae`) and compare
      the image against the full SD VAE decode. The original madebyollin
      `taesd_decoder.safetensors` key layout loads too, but only through
      `BuildTinyVaeDecoderFromSafeTensorsEx` with a hand-built config (that
      repo ships no config.json); checked on a re-keyed pico fixture, not on
      the real file.
- [ ] TAESD previews for examples/QwenImage: examples/QwenImage
      has NO matching tiny decoder: Qwen-Image-2.1's VAE is z_dim 64 at 16x
      spatial with RGBA out, while taesd* / taef1 are 4/16-ch at 8x and taehv's
      `taew2_1` is Wan-2.1 (16-ch, 8x); a QwenImage preview needs a tiny decoder
      trained for that latent space (or a cheap latent->RGB linear projection).
- [ ] Real-ESRGAN (`TRRDBNetUpscaler`, examples/RealESRGANUpscale, QwenImage
      `--upscale`) open checks:
      (1) memory: on the CPU path a tile holds ~2.7 MB per net-input pixel
      (x4plus layout, measured), almost all of it each convolution's own
      FInputCopy + FInputPrepared (im2col), which liveness output sharing does
      not cover; releasing or sharing `FInputPrepared` (the user-decision
      item under "Layer follow-ups") would allow 256-pixel tiles;
      (2) OPEN (a new Python tool needs no approval): a pico
      basicsr x2plus fixture (`tools/` generator from the ~/x venv using basicsr's
      RRDBNet definition), parity < 1e-4 on the whole net. The x4 and scale-2
      nearest layouts have whole-net numpy oracles (`TestRRDBNetParity`,
      `TestRRDBNetParityScale2`); the x2plus unshuffle layout has only the
      Pascal-side stem check `TestRRDBNetPixelUnshuffleX2`;
      (3) a real `RealESRGAN_x4plus.pth` (and x2plus) run on the user's box,
      through both examples (QwenImage: `--width 512 --height 512 --upscale`);
      (4) not supported: the old ESRGAN `model.N.*` key layout.
- [ ] Jev-style typed decision models ("System One": a state plus typed questions in,
      calibrated option probabilities out, no text generated). Stages 0-2 are
      coded (`/v1/systemone` on ChatServer, AnyJev L0 in neuralanyjev.pas, Kev and
      Open-Jev via `--decision-adapter`; design in c54d68df). Open: the
      real-checkpoint checks below and the follow-ups.
  Stage 1 — AnyJev L0 readout (no trained weights):
  - [ ] D1.3 user check of the coded AnyJev L0 default scorer on a real checkpoint (this VM cannot hold one):
        ```
        git clone https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct q25
        lazbuild -B neural-api/examples/ChatTerminal/ChatServer.lpi
        neural-api/bin/x86_64-linux/bin/ChatServer q25/ --fp32 --ctx 4096 --port 8080 &
        pip install anyjev==0.3.0
        pip install --no-deps git+https://github.com/jaredpalmer/kev@1f04cfa28e6a708485b28a9585010b9e436b776e  # kev pins torch<2.9
        python3 neural-api/tools/anyjev_real_check.py q25/ --server http://127.0.0.1:8080
        kill %1
        ```
        PASS = max abs difference <= 5e-3 (exit 0). `--fp32` is required: int8
        weights move the probabilities far more than FP32 rounding. A first run on a
        0.5B chat checkpoint gave a questionable yes/no answer; stays planned (coded).
  Stage 2 — Kev and Open-Jev:
  - [ ] D2.7 User-box real checks: Kev-0.8B (Kev's own test record) and
        Open-Jev-2B against their Python servers; commands written by the agents.
        Commands below (ChatServer.md *Trained decision checkpoints* has only the
        DecisionClient sanity run); PASS = max abs
        difference <= 5e-3 (exit 0); `--fp32` is required:
        ```
        git clone https://huggingface.co/Qwen/Qwen3.5-0.8B-Base q08b
        git -C q08b checkout dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68
        git clone https://huggingface.co/jaredpalmer/kev-0.8b
        lazbuild -B neural-api/examples/ChatTerminal/ChatServer.lpi
        neural-api/bin/x86_64-linux/bin/ChatServer q08b/ --decision-adapter kev-0.8b/ --fp32 --ctx 4096 --port 8080 &
        pip install --no-deps git+https://github.com/jaredpalmer/kev@1f04cfa28e6a708485b28a9585010b9e436b776e
        python3 neural-api/tools/decision_real_check.py q08b/ kev-0.8b/ --server http://127.0.0.1:8080
        kill %1
        ```
        ```
        git clone https://huggingface.co/Qwen/Qwen3.5-2B q2b
        git -C q2b checkout 15852e8c16360a2fea060d615a32b45270f8a8fc
        git clone https://huggingface.co/ZefanCai/Open-Jev-2B
        neural-api/bin/x86_64-linux/bin/ChatServer q2b/ --decision-adapter Open-Jev-2B/ --fp32 --ctx 4096 --port 8080 &
        pip install --no-deps git+https://github.com/Zefan-Cai/Open-Jev@bd4118882f733574a3250a4b65fe4d884130c08b
        python3 neural-api/tools/decision_real_check.py q2b/ Open-Jev-2B/ --server http://127.0.0.1:8080
        kill %1
        ```
        Kev-27B (int8 on the GPU against kev in bfloat16, ~55 GB host RAM; a
        sanity bound, not FP32 parity: read the table, same argmax expected;
        add `--int4` to the server when the int8 weights do not fit):
        ```
        git clone https://huggingface.co/jaredpalmer/kev-27b
        neural-api/bin/x86_64-linux/bin/ChatServer kev-27b/ --decision-adapter kev-27b/ --gpu --ctx 4096 --port 8080 &
        python3 neural-api/tools/decision_real_check.py kev-27b/ kev-27b/ --dtype bfloat16 --threshold 5e-2 --server http://127.0.0.1:8080
        kill %1
        ```
        - Open-Jev-2B: sanity check done on the user box 2026-10-19 (`--gpu --int4`, now SUPPORTED); its `--fp32` parity run above is still open.
  Follow-ups: Laya (ModernBERT encoder + decision head); AnyJev batch prior, L1, L2; Kev
  `KEV_DATE_FACTS`; `/v1/systemone/permute` and `/separate`; per-question
  `TruncateTo` downloads the resident KV cache on OpenCL (measure first); tokenizer
  "specials as plain text" flag for chat requests; live (unmerged) LoRA.
- [ ] Flow-matching sampler clean-ups surfaced by `TNNetFlowMatchEulerScheduler`
      (fd99162f):
  - [ ] `examples/FlowMatching/FlowMatching.lpr` (`SampleOne`): optionally drive the
        loop with `TNNetFlowMatchEulerScheduler`. The example integrates t from 0
        (noise) to 1 (data) with dt = 1/N and no shift, so it needs time = 1 - sigma
        and a reversed velocity sign; the gain is small (the loop is already one
        `MulAdd` per step).
- [ ] Flow-matching sampler follow-ups (`fsDPMSolverPP2M` / `fsUniPC` +
      examples/QwenImage `--sampler euler|dpm2m|unipc`):
      - [ ] User GPU-box quality check of dpm2m and unipc at 10-12 steps
            against euler at the current default count (18).
- [ ] Adaptive Projected Guidance follow-ups (`TNNetAdaptiveProjectedGuidance` in
      neural/neuraldiffusion.pas, 15c5aca5; `--apg` in examples/LatentTextToImage,
      examples/ConditionalDiffusion and examples/QwenImage). Later consumers: the
      open CFG items of the CogVideoX TextToVideo loop and the Stable Diffusion
      pipeline.
      - [ ] A diffusers `normalized_guidance` oracle test, with a new Python
            tool under `tools/` (no approval needed).
- [ ] Perturbed-Attention Guidance (PAG, Ahn et al. 2024, arXiv:2403.17377) and
      Skip Layer Guidance (SLG) follow-ups. The Qwen-Image pipeline runs both
      (`TQwenImage21Pipeline.PerturbedGuidance`, `--pag-scale` / `--slg` in
      examples/QwenImage); the SD pipeline runs PAG
      (`TStableDiffusionPipeline.PerturbedGuidance`, `--pag-scale` in
      examples/StableDiffusion, diffusers parity `TestStableDiffusionPAGParity`).
      Open:
      - [ ] A with/without image pair and the measured denoise cost at the
            defaults (2 of 18 steps run the extra pass) from the user's GPU
            box, for examples/QwenImage/README.md; the default blocks (PAG 16,
            SLG 6,7,8) are untuned on the real checkpoint.
      - [ ] A with/without PAG image pair on a real SD 1.5 checkpoint
            (examples/StableDiffusion/README.md).
      - [ ] Later consumers: examples/LatentTextToImage (PixArt) and CogVideoX.
      A Qwen-Image diffusers oracle needs a patched block / processor registry
      and a Prefix + i identity rule in Python (diffusers 0.41.0.dev0 cannot run
      either guider on QwenImage21); a Python tool for it needs no approval.

- [ ] SuperPoint + LightGlue follow-ups (`BuildSuperPointFromSafeTensors[Ex]`,
      `BuildLightGlueFromSafeTensors[Ex]`, `TSuperPointKeypoints`,
      `TLightGlueMatcher` with early exit and point pruning, and
      examples/KeypointMatching are done):
      - [ ] LightGlue follow-ups: a real-checkpoint run of
            ETH-CVG/lightglue_superpoint on a real image pair, with a
            transformers comparison (with and without early exit/pruning) and
            the measured time; threading the attention (one head per pool
            thread) and an OpenCL path; a TNNet coordinate-rotary layer if a
            TNNet path is ever wanted.
      - [ ] SuperPoint follow-ups: a real-checkpoint run of
            magic-leap-community/superpoint (check its preprocessor_config
            do_grayscale and the tensor names); the torchvision-backend
            processor (uint8 grayscale before an antialiased resize) is not
            matched, only the PIL backend.

- [ ] EfficientLoFTR follow-ups (`BuildEfficientLoFTRFromSafeTensors[Ex]` +
      `TEfficientLoFTRMatcher`, `--matcher loftr` in examples/KeypointMatching
      and `TestEfficientLoFTR*` are done, 238641b4; real checkpoint checked
      against transformers at 256 x 192):
      - [ ] Memory: about 22 KB of RAM per input pixel (1.35 GB at 256 x 192,
            about 6.9 GB at 640 x 480). Every CPU 3x3 convolution keeps its
            im2col (`FInputPrepared`), its padded input copy (`FInputCopy`),
            `FOutputRaw` and `FBiasOutput` for the life of the net, and
            `ShareHostOutputsByLiveness` shares only `FOutput`. Candidate:
            one conv scratch shared by every layer of an inference-only net
            (it must stay safe with the parallel layer scheduler).
            `TNNetBilinearUpsample`, `TNNetLeakyReLU` and `TNNetTokenLayerNorm`
            already override `CanShareHostOutput`. A 640 x 480 run fits
            the dev box only after the conv part. The im2col part is the same
            library-wide question as "Decision for the user: inference-time
            release of the convolution im2col matrix" below; it now blocks
            big-lama 512x512, EfficientLoFTR 640x480 and RT-DETR 640x640.
      - [ ] Real-checkpoint run at 640 x 480 on a real image pair, user-tested,
            with the transformers comparison (the 256 x 192 check used
            docs/park.jpg and a crop of it).
      - [ ] Speed: the coarse similarity (`DotProductsPacked`, 4800 x 4800 x
            256 at 640 x 480) and the per-match refinement run on one thread;
            no OpenCL path has been tested.
      - [ ] Image pairs of different sizes (the original code supports them,
            transformers does not).

- [ ] CoTracker3 point tracking importer + examples/PointTracking (Karaev et al.
      2024, *CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling
      Real Videos*, arXiv:2410.11831; checkpoint facebook/cotracker3,
      `scaled_offline.pth`). Video in plus query points `(t, x, y)`, out a 2-D
      track and a visibility/confidence score per point per frame. The library
      has dense two-frame flow (RAFT, RIFE) and sparse two-image matching
      (SuperPoint + LightGlue), but nothing follows a point across a whole clip.
      Reuse: `RaftBuildEncoder` / `RaftLoadEncoder` for the per-frame CNN
      encoder (CoTracker3 uses the same BasicEncoder at stride 4); the bilinear
      sampler of `TNNetGridSample` for the multi-scale local correlation around
      each track (4 pyramid levels, a 7x7 window, track-feature x frame-feature
      dot products, the same idea as `TNNetCorrelationLookup` but sampled at
      sparse points); the existing attention blocks for the update transformer,
      which alternates time attention per track with cross attention between
      the real tracks and 64 learned virtual tracks. The update runs K
      iterations (default 6) and refines track deltas plus visibility and
      confidence logits.
      - [ ] `BuildCoTrackerFromSafeTensors[Ex]` + `CoTrackerPredictTracks` in
            neural/neuralpretrained.pas (offline mode: the whole clip in one
            window). The checkpoint is a torch `.pth` with no safetensors copy
            (the torch.save zip reader neural/neuraltorchbin.pas can read it);
            a pico fixture plus oracle are needed, made by a new Python tool
            (no approval needed). Parity test against the reference
            `CoTrackerThreeOffline` forward on the pico fixture (tracks and
            visibility).
      - [ ] examples/PointTracking (.lpr + .lpi + README.md): read a frame
            sequence (a folder of images), track a regular grid of points or
            points given on the command line, and write the frames with the
            tracks drawn as colored trails plus an animated GIF with the
            existing GIF writer.
      - [ ] Later: online (sliding-window) mode for long videos, reusing the
            offline weights with the `window_len` / `step` overlap of the
            reference `CoTrackerOnlinePredictor`; a real-checkpoint run on a
            real clip from the user's GPU box.
- [ ] Real-checkpoint run of the photo -> OpenPose -> ControlNet path (code
      DONE: `EstimateViTPoseInBox`, `EstimateMultiPersonPose`,
      `DrawOpenPoseBodies`, examples/ControlNetCanny `--pose-photo --yolo
      --vitpose [--pose-out]`, examples/PoseEstimation `--openpose-out`; only
      the pico fixtures have run). On the user's GPU box: yolov8n +
      usyd-community/vitpose-base-simple + lllyasviel/sd-controlnet-openpose
      on SD 1.5 with a real multi-person photo; check the `--pose-out` image
      by eye against controlnet_aux DWpose / OpenposeDetector output, then
      mark both READMEs supported.
      `DrawOpenPoseBodies` and `tools/make_openpose_draw_oracle.py` were
      checked line by line against the controlnet_aux 0.0.10 sdist (equal to
      GitHub master) on 2026-10-23: dwpose/wholebody.py (neck and
      reorder), dwpose/__init__.py (/W, /H, score > 0.3) and
      dwpose/util.py (draw_bodypose) all match; nothing changed.
      OpenposeDetector (open_pose/__init__.py, open_pose/util.py)
      draws differently: limbs then dots PER PERSON, with color * 0.6 at fill
      time, so a later person's limbs cover an earlier person's dots. Compare
      the `--pose-out` image against DWpose output, not OpenposeDetector output.
      - [ ] Optional: no cv2 oracle covers `DrawOpenPoseBodiesViaDetectResolution`
            (cv2 `INTER_LINEAR` rounds uint8 with fixed-point weights; the
            route resizes in float), only size and thickness tests.

- [ ] Multi-object tracking follow-ups (ByteTrack, 013f18a8..31fccc90):
      - [ ] Real yolov8n run of examples/ObjectTracking on a real clip (user
            box, also `--gpu` and `--int8`), then mark its README supported.
      - [ ] The pico YOLO fixture config has no `names`, so the example smoke
            runs only show ids; the named path is covered by the unit test only.
      - [ ] Optional: BoT-SORT / OC-SORT style camera-motion compensation is
            not ported; ByteTrack only.

## OpenCL forward coverage — layers still on the host

Forward pass only; device backward is limited to `TNNetFullConnect`,
`TNNetPixelShuffle` and `TNNetBicubicUpsample` (convolution: see "Convolution
training on OpenCL"). About 69 of the 528 `TNNet*` classes in `neuralnetwork.pas` (2026-10-22)
declare a `ComputeOpenCL`, and `cai_activation` covers 73 elementwise opcodes on top of
that. `csActivationOpenCLMinSize` is 64 MB, so a small layer reaches the device
only when its source is ALREADY resident — which is why the ranking below is by
"does this layer evict a resident chain to RAM", not by FLOPs.

Every item: guard behind the existing `WillOpenCL()`/`FShouldOpenCL` verdict,
bind the resident source instead of downloading it (`ShouldBindPrevOutputOnOpenCL`)
and leave the result in OpenCL memory, keep the host path as the fallback, and
pin an exact-vs-CPU parity test that skips cleanly with no device. PoCL on the
dev box proves parity; throughput numbers have to come from the GPU box.

### Residency breakers on the decode path (small kernels, largest payoff)

- [ ] GPU-box check after 0ea67b17 (gather-copy layers now share OpenCL outputs by
      liveness; pipelines that enable output sharing, such as Restormer and other
      neuralpretrained.pas pipelines, now also share TNNetPad / Crop / Transpose /
      SpaceToDepth / upsample outputs; the host-tap contract is pinned by
      TestGatherCopyHostTapsShareOutputsByLiveness): a real Restormer / Qwen-Image
      VAE run on the GPU box against the parent commit (output and time).
- [ ] Follow-ups of the `TNNetTopKGate` / `TNNetBiasBalancedTopKGate` device
      forward (2ebe172b; `cai_topk_gate`) plus the device slot-map build
      (`cai_moe_build_slot_map`): router -> gate|up -> down has no host hop per
      token when the router output is resident. Open follow-ups:
  - [ ] Throughput of `cai_topk_gate` (one work-item per token, so a decode
        step is one serial work-item over the experts) and of the two bank
        kernels (one work-item per output element, no tiling) is unmeasured;
        time them on the GPU box.
  - [ ] `TNNetExpertChoiceGate` (top-k along the TOKEN axis, per expert) has no
        device forward; it is not on any fused-bank path today.
  - [ ] A top-k gate with 32 < k < experts stays on the host
        (`CAI_TOPK_GATE_MAX_K`, the kernel's private selection buffers).
- [ ] GPU-box check of `TNNet.ShareOpenCLHalfSourceCopies` (on by default): in
      `--experimental-fp16` the int8 FP16 consumers of one resident source now
      bind the half copy the first consumer cast in the same forward pass
      (`TNNetLayer.OpenCLHalfOutputCopy`), so a Qwen3.5/3.8 block casts 2
      sources instead of once per each of the 5 consumers. PoCL proves parity and the cast count
      (`TestFP16HalfSourceCopyShared`); measure the 27B decode tok/s in
      `--experimental-fp16` against the parent commit (subtask FH8 of the
      entry "`--experimental-fp16` finished" runs this comparison on a
      Colab L4 with a 7B checkpoint). Open follow-ups:
  - [ ] Per-layer queues (`--no-gpu-shared-kernel`) share nothing: sharing
        there needs an event between the cast and each reader on another queue.

### Real device-side work still running on the host

- [ ] Follow-ups of the `TNNetSelectiveSSM` device forward (0e9ed104), all
      three modes (DState = 1, the
      folded Mamba-1 scan, and the Jamba / falcon_mamba inner-norm scan), for the
      full-sequence forward, prefill windows and the one-token decode path.
      `TNNetSelectiveSSMCL` runs `cai_selective_ssm_project` (delta / B / C),
      `cai_selective_ssm_inner_norm` (Jamba only) and `cai_selective_ssm_scan`
      (one work-item per channel for the whole sequence) on one queue; the
      source is bound, the result and the (Depth, N) decode state stay in
      OpenCL memory, and the state slots of `TNNetStreamingDecoder` checkpoints
      are OpenCL buffers. Open follow-ups:
  - [ ] Throughput is unmeasured; time a Mamba / falcon_mamba / Jamba decode
        on the GPU box. `cai_selective_ssm_project` is one 64-lane work-group
        per (row, token), so a long prefill re-reads each weight row once per
        token; if a profile shows it, move the projections onto the tiled
        GEMM. The folded Mamba-1 `W_d` is a full Depth x Depth matrix; the
        unfolded low-rank dt path (x_proj_dt then dt_proj, as the Jamba mode
        already runs) would cut that traffic by Depth / dt_rank.
- [ ] Follow-ups of the `TNNetMamba2` device forward (fc5c2c40) and its
      streamed-decode state (329b0a91), the Mamba-2 and Nemotron-H mixer.
      `TNNetMamba2CL` runs `cai_mamba2_scan` (one work-item per d_inner
      channel for the whole sequence, the (d_inner, N) state advanced in
      place) and `cai_mamba2_gated_norm` (one work-group per token) on one
      queue; the source is bound, the result stays in OpenCL memory. The
      decode state now stays in OpenCL memory and checkpoint slots are OpenCL
      buffers. `TNNetRecurrentScanCL` is the new shared parent of the
      GatedDeltaNet, SelectiveSSM and Mamba-2 helpers (state bank plumbing).
      Open follow-ups:
  - [ ] Throughput is unmeasured; time a Mamba-2 and a Nemotron-H decode and
        prefill on the GPU box. One work-item per channel runs the whole
        sequence serially, so a long prefill is latency-bound; if a profile
        shows it, the chunked SSD scan is the next step (it is also the CPU
        stretch goal).
  - [ ] The gated RMSNorm normalizes over the full d_inner (CPU and OpenCL
        alike). That matches HF `modeling_mamba2.py` (`MambaRMSNormGated` over
        intermediate_size), but HF `modeling_nemotron_h.py` builds
        `Zamba2RMSNormGated(group_size = intermediate_size // n_groups)`. The
        tiny_nemotronh fixture uses n_groups = 1, so no test sees the
        difference; a real Nemotron-H checkpoint with n_groups > 1 would
        normalize wrong. Needs a decision: a norm-group count on `TNNetMamba2`
        (CPU forward, backward, `cai_mamba2_gated_norm` with one work-group per
        (token, group)), set by the Nemotron-H importer, plus an n_groups > 1
        Nemotron-H fixture. Also fix the main README's `TNNetMamba2` row,
        which claims a "grouped gated RMSNorm" the code does not do.
  - [ ] The chat engine's checkpoint and prefill-window routes have not been
        run end to end on a real Mamba-2 or Nemotron-H checkpoint since the
        layer became recurrent; only the pico fixtures cover it.
- [ ] Follow-ups of the `TNNetTokenShift` / `TNNetDiagonalSSM` / `TNNetWKV` device
      forward (`cai_token_shift_scan`, `cai_diagonal_ssm_scan`, `cai_wkv_scan` on
      the shared `TNNetChannelScanCL`; decode state and checkpoint slots stay in
      OpenCL memory; the tiny_rwkv full forward, streamed decode and checkpoint
      resume are covered on PoCL). Open follow-ups:
  - [ ] Throughput is unmeasured: each kernel is one work-item per channel,
        serial over the window, so a long prefill is latency-bound. Time an
        RWKV decode and prefill on the GPU box.
  - [ ] No real RWKV checkpoint has been decoded on a GPU; only the pico fixture.
- [ ] Follow-ups of the attention subclasses' device paths:
  - [ ] Follow-ups of the GPT-OSS attention sinks. `TNNetGptOssSinkAttention`
        (bc08ac04) runs its full forward on `cai_sdpa_flash`; the flash
        epilogue and `cai_sdpa_decode_merge` take a per-query-head sink buffer,
        and a split launch adds the sink in the merge only. Since 36da5698
        `TNNetFusedSDPA` has the same sinks (`pHasSinks`, one neuron of QHeads
        logits, option bit 2 of FStruct[7]) on the CPU paths, the backward and
        the resident cached step (`TNNetFusedSDPACL.ComputeStep`, split-row
        decode and flash, FP32 and int8 KV). The gpt-oss importer now builds
        one fused layer per decoder layer through
        `AddGQAAttentionFromSources(..., HasSinks=true)` (head-tiled YaRN RoPE
        on the whole q/k projections); `TNNetGptOssSinkAttention` is only the
        `NeuralAllowFusedAttention=false` fallback. Open follow-ups:
    - [ ] GPU-box: gpt-oss decode tok/s with the resident KV cache against
          the parent of the importer commit (per-head sink heads, host cached
          decode), FP32 and int8 KV.
    - [ ] GPU-box: gpt-oss prefill tok/s (uncached full forward on OpenCL,
          e.g. the perplexity run) against the parent of 1336ef5a.
    - [ ] No model-level int8-KV parity test for gpt-oss: on the pico a top-2
          routing flip turns int8 rounding into logit jumps, so int8 with sinks
          is covered per layer only (`TestFusedSDPASinkCachedDecodeParity`,
          `FusedSDPASink*OpenCLParity`).
  - [ ] Follow-ups of the `TNNetSinkAttention` full forward on `cai_sdpa_flash` (732bbaa5): the
        K sink slots are cache rows 0..K-1 (a prefix `ComputeFlashPacked`
        uploads only when the weights change or the cache buffer regrows), the
        real K/V sit at slot K, and CacheSlot = K gives mask mode 1 the keys
        [0, K + t + 1). Source bound, result resident, host fallback
        (`SinkAttentionFlashOpenCLParity`, max|diff| < 8e-7 on PoCL). Open:
    - [ ] GPU-box: prefill tok/s of an `avSink` stack against the parent commit,
          and decode tok/s of an `avSink` stack with the resident cache.
    - [ ] GPU-box: decode tok/s of an `avSDPA` stack with the resident cache.
  - [ ] Follow-ups of the `TNNetDifferentialAttention` full forward on `cai_sdpa_flash`
        (732bbaa5): one launch with two query heads per KV head
        (`cai_sdpa_diff_pack_q` writes [Q1,0 | 0,Q2], score scale
        1/sqrt(d_k/2)), then `cai_sdpa_diff_combine` writes Y1 - lambda*Y2
        into a second result buffer. Source bound, result resident, host
        fallback (`DifferentialAttentionFlashOpenCLParity`, max|diff| < 1.5e-6
        on PoCL). Open:
    - [ ] GPU-box: prefill tok/s of an `avDifferential` stack against the
          parent commit, and decode tok/s with the resident cache.
- [ ] `TNNetDeltaNet`, `TNNetGatedLinearAttention`, `TNNetRetention` and
      `TNNetCausalLinearAttention` (the non-causal `TNNetLinearAttention` already
      has a two-GEMM `ComputeOpenCL`). COUPLED, not independent: each is a
      strict per-token scan today (the causal linear attention is a prefix-sum
      `S_t = S_{t-1} + phi(K_t) x V_t`), so there is no GEMM-shaped kernel to
      offload until the chunked/parallel forward tasks in "Layer follow-ups that
      fix real limitations" are done (intra-chunk dense GEMM + inter-chunk
      running state). Sequence them after those, or fold the device path into
      each chunked rewrite, with an exact-vs-CPU parity test each.


### Vision and audio layers with no device forward

Companion to the two groups above, same contract (forward only, bind the
resident source, leave the result resident, host fallback, exact-vs-CPU parity
test). The ranking differs though: a vision or audio forward runs over large
tensors, so here the FLOPs matter alongside the transfers, and a kernel can pay
for itself even when it sits between two host layers.

Derived by walking the class graph: a layer counts as covered if it declares
`ComputeOpenCL`, sets an `FActivationOpcode`, dispatches to OpenCL inside its
own `Compute`, or inherits one of those without overriding `Compute`. Note the third case: a class that
overrides `Compute` with no device branch silently loses its parent's kernel
(`TNNetMaxPoolPortable` lost `TNNetMaxPool`'s that way; fixed in commit abd639f0).

Training-only layers (`TNNetDropout`, `TNNetDropPath`) are out of scope.

- [ ] GPU-box check for an a20 device path, unmeasured on the dev box:
      `TNNetRealFFT2D` / `TNNetInverseRealFFT2D` (d7c177dd, direct O(N^2)
      DFT per line) inside examples/LaMaInpaint at 512x512: FFT share of the
      generator forward, and whether the whole generator stays resident.
- [ ] GPU-box check: `cai_sdpa_flash` gained a uniform score-bias branch
      (13282df0) that the decode path also runs. Measure decode tok/s on a
      Qwen checkpoint before/after; if it costs anything, split the biased
      variant into its own entry point.
- [ ] GPU-box timing of the resident `TNNetModulatedConv2D` forward (be2196e5,
      `TDotProductSharedKernel.ComputeModulatedConv`) at 1024x1024: StyleGAN2
      generator forward with OpenCL, per-layer forward time of the 1024x1024
      `TNNetModulatedConv2D` layers against the parent commit (host w'' slab +
      upload every forward). Run `examples/StyleGAN2Generate --gpu
      --time-layers --time-passes 3 <1024 checkpoint>` (rows
      `#<idx> ModConv 1024x1024x<D>`); CPU vs `--gpu` matched byte-for-byte on
      the pico fixture under PoCL.
- [ ] Follow-ups of the vision attention device paths:
      - [ ] SwinV2 follow-up: `cai_sdpa_qk_l2norm_packed` is one work-item
        per (token, Q/K/V part) with a serial d_k loop; fine for Swin windows
        (49 tokens, d_k 32), use work-groups if a large-d_k user appears.
      - [ ] `TNNetSAMVisionAttention` follow-ups (OpenCL forward is
        `TNNetSAMVisionAttentionCL`). Time a SAM encoder on the GPU box first:
        - Not timed yet: run a SAM encoder on the GPU box and compare the
          decomposed-bias flash launch with the old full-table one.
        - The qkv and out projections run on `cai_row_dot_products` (see the
          `TNNetDotProducts` follow-up below).
      - [ ] `TNNetDotProducts` follow-up: `cai_row_dot_products` is one
        work-item per output with a serial depth loop and uncoalesced A-row
        reads. Time a CAI self-attention model on the GPU box; if the
        contraction shows up at long sequences, tile A and B rows through
        local memory.

The channel-major audio holders (`TEnCodecModel`, `TNNetHiFiGAN`, `TNNetVits`,
`TNNetMimi`, `TNNetDAC`, `TNNetDemucs`, `TNNetKokoro`) are NOT TNNet layers and
are deliberately absent from this list: they run conv1d directly on
channel-major arrays through `RunEnCodecConv` / `RunHiFiGANConv` /
`RunMimiConv` / `RunDACConv`. EnCodec and HiFiGAN already have the
`EnableConvOpenCL` GEMM route and Demucs and Kokoro inherit it by calling them;
Mimi and DAC are the remaining gap and are already tracked in the audio section
above (blocked on a Double-precision shared dot-product kernel).


### Activation coverage — the fused GEMM tail and the standalone kernel

Two separate mechanisms, easy to confuse. (1) The FUSED tail inside the matmul
kernels: `cai_dot_product` and its int8/split-K siblings apply `ActFN`
in-register after the bias add through `cai_fused_act`, which implements the
eight parameterless opcodes 1-8. `TNNetLayer.IsActivationFunctionInOpenCL` maps
five host activation functions onto them (ReLU, Sigmoid, Tanh, Swish,
HardSwish) and returns false for everything else. (2) The STANDALONE
`cai_activation` kernel, which has 73 opcodes, each wired to its layer classes
through `ComputeActivationOnOpenCL()`. Every elementwise `TNNetReLUBase`
activation now has one (`TNNetRReLU` reuses 15 = LeakyReLU, device path only
while `Enabled = false`, i.e. at its fixed inference slope).

Both are forward-only by construction: neither produces `FOutputRaw` or the
derivative mask, so `IsActivationFunctionInOpenCL` requires `not FIsTrainable`
and the standalone path requires it too. `csActivationOpenCLMinSize` (64 MB)
keeps the standalone kernel off the device unless the source is already
resident or `ForceOpenCL` is set — deliberate, since a 1-flop-per-word kernel
cannot pay for its own transfer.

- [ ] GPU-box decode timing for the trap-free math of d8e5ec90: the -80 floor in
      the split-row decode (one `fmax` per score) and `cai_tanh` on the soft-cap;
      not measured here.

## Layer follow-ups that fix real limitations

- [ ] Dilated `TNNetConvolution` follow-ups (c331577c; the 6-argument
      `Create(..., SuppressBias, Dilation)`, FStruct[6]):
  - [ ] Winograd and the 2x-upsample fold decline dilation > 1 (plain path);
        fine unless a dilated 3x3 shows up hot in a GPU-box profile.

- [ ] Convolution training on OpenCL that pays for itself. Today a CNN trains
      on the CPU even under OpenCL (examples/SimpleImageClassifierGPU,
      VisualGAN, UNetSegmentation, VQGAN): `TNNetConvolution.BackpropagateOpenCL`
      exists (two device GEMMs: weight grad and input grad) but its call in
      `TNNetConvolution.Backpropagate` was commented out as "too slow" in
      37022401, and `BackpropagatePointwiseOpenCL` has no caller. The cost is
      the transfers, not the GEMMs: every backward computes OED on the host,
      re-lays out OED, the im2col patches and W^T on the host, uploads all
      three, downloads both results, and scatters the input gradient (col2im)
      on the host. Also, `ShouldBindPrevOutputOnOpenCL` refuses a trainable
      layer, so the training forward downloads every activation too.
      Plan, each step with a PoCL exact-vs-CPU gradient test (tolerance from
      docs/layer-authoring.md §3): (1) measure first, on the GPU box: per-layer
      backward time of SimpleImageClassifierGPU with the commented block
      re-enabled vs `BackpropagateFastTiledCPU`, split into upload/GEMM/download;
      (2) keep the forward im2col and `FOutputRaw` resident for the backward,
      compute OED on the device (activation-derivative opcode times the error)
      and bind it as the GEMM A operand; (3) a `cai_col2im` scatter kernel so
      the input gradient stays resident and the previous layer's backward binds
      it; (4) accumulate the weight delta on the device and download it once per
      `UpdateWeights`, not once per sample. Same route for `TNNetFullConnect`
      (whose `BackpropagateOpenCL` is live but uploads per call). Out of scope
      until (1)-(4) pay: `TNNetDepthwiseConv` / `TNNetDeconvolution` backward
      (both CPU-only today); when this lands, add `TNNetConvolution` to the
      device-backward list at the top of "OpenCL forward coverage".

- [ ] Decision for the user: inference-time release of the convolution im2col
      matrix (`FInputPrepared`). Every CPU, int8, Winograd or explicit-OpenCL
      convolution keeps it after the forward in both memory modes (the FP32
      inference implicit-GEMM OpenCL path, `ShouldOpenCLImplicitConv`, has none); for big-lama at 512x512 that is ~6.7 GB of the ~8.6 GB
      estimate (EfficientLoFTR at 640x480 needs ~6.9 GB for the same reason,
      and RT-DETR r18vd peaks at 1.86 GB at 640x640).
      Options: free/share it when the net is not trainable, or tile the
      im2col along Y. Library-wide; propose and wait for approval before coding.

- [ ] Faithful stacked-bidirectional torch import (`LoadTorchGRUInto`), GRU half
      and the multi-layer fixture: the LSTM half exists (`CellsReadInputWidth`
      builds projection-free `TNNetLSTMCell.Create(Hidden)` cells that
      `LoadTorchLSTMInto` loads), but `AddBidirectionalRecurrentStack` still
      inserts a learned `TNNetPointwiseConvLinear` projection on every
      incoming Depth≠Hidden feed for GRU cells, which torch nn.GRU does not
      have, so `LoadTorchGRUInto` rejects those stacks. Give `TNNetGRUCell`
      the same any-input-width form, then add a 2-layer bidirectional
      pico-oracle parity fixture for LSTM and GRU (the generator already
      supports the shape — `tools/torch_rnn_tiny_fixture.py`).

(The sub-quadratic / chunked-forward family below is one coherent systems effort:
every recurrence currently trains as a strict per-token left-to-right scan.)

- [ ] TNNetDeltaNet chunked/parallel forward (the paper's WY-matrix
      reformulation of Yang et al. 2024, arXiv:2406.06484) so training is
      sub-quadratic instead of the current strict per-token left-to-right scan in
      TNNetDeltaNet; gate it behind an exact-vs-chunked equivalence assert.
- [ ] TNNetWKV chunked/parallel forward (RWKV-5/6 style) so training is not a
      strict per-token left-to-right scan; gate behind an exact-vs-chunked
      equivalence assert (mirrors the open TNNetDeltaNet chunked-forward task).
- [ ] TNNetGatedLinearAttention chunked/parallel hardware-efficient forward (the
      paper's main systems contribution; v1 ships the exact per-token scan only) —
      gate behind an exact-vs-chunked equivalence assert (mirrors open
      DeltaNet/WKV chunked tasks).
- [ ] TNNetMinGRU / TNNetMinLSTM follow-up:
      Parallel-prefix-scan forward (the paper's main systems win) so training is
      not a strict per-token left-to-right loop; gate behind an exact-vs-parallel
      equivalence assert (mirrors the open DeltaNet/WKV chunked-forward tasks).
- [ ] TNNetLRU parallel/associative-scan forward (LTI recurrence → parallelizable)
      gated behind an exact-vs-scan equivalence assert.
- [ ] TNNetRetention chunkwise-recurrent hybrid form (a throughput optimisation
      skipped in v1 — the parallel and naive-recurrent forms both landed).
- [ ] Mini-batch / chunked Test-Time Training — follow-up to
      TNNetTestTimeTraining (TTT-Linear and TTT-MLP arms, exact second-order
      BPTT through the inner update). Apply ONE inner
      gradient-descent step per CHUNK of b tokens (mini-batch the inner SGD)
      instead of per token, for the same sub-quadratic-training motive as the
      open DeltaNet/WKV chunked-forward tasks. Optional second follow-up: a
      learnable PER-CHANNEL inner LR eta (currently a single learnable per-layer
      scalar via softplus(eta_raw)).
- [ ] `TNNetTitansMemory` follow-up — a **gated-DeltaNet-style chunked parallel
      scan** forward for `TNNetTitansMemory`, replacing the sequential O(SeqLen)
      inner-gradient scan with a chunked associative/parallel recurrence (the
      hardware-efficient training path Titans/Gated-DeltaNet use); must keep the
      exact second-order BPTT semantics and pass the existing gradient checks.
- [ ] TNNetImplicitLongConv / AddHyenaOperator FFT-based O(L log L)
      forward/backward path as an opt-in fast mode for long sequences — the
      current forward is the direct O(L^2) causal time-domain sum, fine for small
      sizes but quadratic in SeqLen. Gate it so the exact time-domain path stays
      the default and assert FFT-vs-direct equivalence to <1e-5.
- [ ] TNNetHyperLinear CHUNKED weight generation so the main layer can be larger
      than the generator's output width (generate W in tiles) — the landed layer
      generates the whole Din*Dout matrix in one shot, which caps main-layer
      size; document the memory/param trade-off.
- [ ] TNNet.AddDeepEquilibriumBlock follow-up: (a) the EXACT
      implicit-function-theorem gradient (inverse-Jacobian solve via a second
      fixed-point iteration) vs the phantom approximation; (b) spectral /
      contraction constraints so convergence is guaranteed at arbitrary init
      (v1 uses damped Picard + output bounding, not guaranteed).
- [ ] TNNetReversibleBlock follow-up: the MEMORY-SAVING recompute path (the
      actual point of RevNet — discard activations in forward, RECONSTRUCT them in
      backward via the analytic inverse instead of storing them). The landed
      builder demonstrates the inverse FORMULA and trains via ordinary stored-
      activation backprop; the O(1)-activation-memory training mode is still open
      and needs a custom backward that recomputes x1,x2 from y1,y2. Pairs with the
      open "Gradient checkpointing" infrastructure task.
- [ ] TNNetReversibleBlock follow-up: stack N reversible blocks into a deep net
      and show constant activation memory vs a plain residual stack of equal depth
      (the headline RevNet scaling claim) — depends on the recompute path above.
- [ ] TNNetSpectralNormConv follow-up: the landed wrapper normalizes by sigma_1
      of the FLATTENED kernel matrix (out_channels x in*kx*ky), a single scalar
      that BOUNDS but does not equal the true conv-OPERATOR spectral norm. Add a
      true-operator variant (Sedghi et al. 2019 FFT-based conv spectral norm, or
      a per-output-channel sigma) plus a small conv-SN bake-off / example vs the
      flattened-matrix version.
- [ ] `TNNet.AddTitansMemory` builder — a **MAC residual builder** wrapping
      `TNNetTitansMemory` (token-shift + per-token k/v/q projections + the neural
      memory leaf + residual/out-projection), the drop-in Memory-as-Context block,
      mirroring `AddGatedLinearAttention` / `AddRWKVTimeMix`.
- [ ] FNO checkpoint loader: the torch convention of `TNNetSpectralConv1D` /
      `TNNetSpectralConv2D` and `ImportTorchFNOWeights` exist; no loader reads a
      safetensors FNO checkpoint yet.
- [ ] Segment-mask MHA-builder test: `AddMultiHeadSDPAConcat` /
      `AddMultiHeadSelfAttention` already take `SegmentSource` (avSDPA only), but
      no test passes one. Assert a packed two-doc MHA stack matches the
      concatenation of independent per-document MHA runs (the builder-level
      analogue of TestSegmentMaskMatchesUnpackedBaseline).

- [ ] Residual scalar backward loops left by the AVX/OpenCL vectorization batch
      (the forward + cleanly-mappable backward paths are done; these are the
      strided-on-one-operand remainders that a single DotProduct/MulAdd cannot cover
      without an extra gather):
  - [ ] TNNetTestTimeTraining / TNNetTitansMemory backward "undo" loops (interleaved
        scalar etaGrad/dEta/dTheta accumulation) — the per-token forward rank-1 writes
        are vectorized; this is the lower-value remainder.

## Tests / numerical-gradient audit

- [ ] Property-based gradient harness v0: randomize input shape (keeping
      layer type fixed) for the 6 most recently landed layers. Catches
      shape-edge bugs hand-written tests miss.
- [ ] Continue upsampling/deconvolution audit: TNNetDeconvolution input-
      gradient and full weight-gradient FINITE-DIFFERENCE checks
      (TestDeconvolutionGradient central-differences a single weight only;
      TestDeconvolutionDepthVectorEquality checks both against an analytic
      reference; Upsample / DeMaxPool / DeAvgPool already covered). Use
      `LayerInputAndWeightGradientCheck(..., AUseDoubleAccumulator)`
      (tests/TestNeuralNumerical.pas), which checks every weight too.
- [ ] Recurrent-style layer audit: TNNetEmbedding's weight-gradient path
      (sparse-update pattern — easy place for a silent broadcast/reduction
      bug), TNNetTokenAndPositionalEmbedding, etc.
- [ ] Multi-branch layer-registry round-trip audit: extend the landed
      single-source registry round-trip (tests/TestNeuralRegistry.pas) with a
      multi-branch builder to cover the skipped two-source layers
      (Concat/Sum/CrossAttention/FiLM/HyperLinear/etc.).
- [ ] Shape-inference smoke test — instantiate every concrete layer at a
      small canonical input shape, assert declared output shape matches
      actual.
- [ ] TestExtensions check: every layer that declares `FStruct[k]`
      constructor parameters should be tested for LoadFromString round-trip
      with NON-default values.
- [ ] Find-or-falsify pass: scan neuralnetwork.pas for any Backpropagate
      override whose body is just `inherited;` plus a tiny tweak — flag
      candidates for gradient-check coverage. The exact-softmax-Jacobian
      story teaches us how silent the diagonal-only bug class can be.
- [ ] Audit any remaining TNNet* layers that compute a softmax-like
      normalization (search for "Exp(" near a normalization loop) to
      confirm none still ship the diagonal-only approximation.
- [ ] Numerical-gradient stress test for TNNetSoftMax / TNNetPointwiseSoftMax
      across SeqLen / Depth / SizeX combinations.
- [ ] Backward audit for TNNetPointwiseNorm — its backward is the diagonal-
      only per-position `PointwiseMul(1/n)` approximation; TNNetL2Normalize now implements the
      exact Jacobian. Either replace or add a deprecation comment.
- [ ] Random-architecture forward/backward fuzz — generate ~50 random
      stacks, seed-controlled, assert no NaN/Inf in forward, backward,
      or parameter gradients.
- [ ] Cross-layer composition gradient test: build a 3-layer stack
      (LayerNorm → SwiGLU → Dense) and run a single end-to-end central-
      difference check on the input.
- [ ] Activation derivative-cache invariants sweep: for each cache-using
      activation, run `Compute(A); Compute(B);` and assert FOutputErrorDeriv
      matches a fresh recomputation against B. Catches the Sigmoid-class
      stale-cache bug pattern.
- [ ] Activation golden-values regression test — for every registered
      activation, evaluate forward/backward on a pinned input at fixed
      seed and assert against pinned outputs within 1e-5.
- [ ] Per-activation derivative-sign sanity test — for each strictly
      monotone activation, assert FOutputErrorDeriv has the expected sign
      on a grid of inputs.
- [ ] Saturation-safety tests for TNNetTanhExp / TNNetSmish at ±extreme
      inputs, mirroring the HardTanh/SoftCapping pattern.
- [ ] TNNetDigital forward-equality test — pin threshold and output for
      three inputs straddling it (non-differentiable, so forward-only).
- [ ] TNNetMaxPoolWithPosition round-trip check — the auxiliary "position
      channels" should round-trip through TNNetDeMaxPool to exactly
      reconstruct the upsample pattern (`TestMaxPoolWithPositionNonTrainable`
      already checks the logged positions themselves).
- [ ] Gradient-flow regression test — train a 12-layer ReLU MLP one epoch
      with and without a single TNNetLayerNorm/RMSNorm at the midpoint;
      assert per-layer gradient norms with the norm layer are uniformly
      bounded above the no-norm case.
- [ ] TNNetDotProducts numerical-gradient test — standalone class still
      ships; its input-gradient path (both branches A and B) is only
      forward-tested (`TestDotProductNumerical`, `TestDotProductsOpenCLParity`).
- [ ] TNNetLocalConnect / TNNetDeLocalConnect input + weight gradient tests.
- [ ] Kink-region test parametric helper: with Clamp / HardShrink /
      SoftShrink / Threshold / ShiftedReLU / HardTanh all in tree, the
      "no-central-difference, hand-picked kink convention" pattern
      repeats. Capture as `AssertKinkDerivative(layer, x_kink, expected_dydx)`
      and use it first for the missing TNNetHardShrink / TNNetSoftShrink
      kink-region tests at hand-picked inputs (no central differences).
- [ ] FP-exception robustness for TNNetESwish at truly extreme inputs
      (surfaced 2026-05-31 while writing the saturation tests above): its
      `Exp(-beta*x)` overflows the RTL `Exp` around beta*x~-570 (EOverflow)
      instead of returning a finite value. The landed test stays inside the
      safe-but-saturating band (beta*x up to ±625) and documents the limit.
      Decide a policy: either clamp the offending intermediate (saturate the
      sigmoid to its asymptote) so the layer stays finite at any input like
      HardTanh/SoftCapping do, or document the input-range contract. Then
      extend the test to the far-extreme range under the chosen policy.
      TNNetSoftSign no longer squares 1+|x| (1641985d computes the derivative
      as InvDenom * InvDenom), so it should now be finite at |x|~1e30, but
      `TestSoftSignExtremeInputSaturation` still stops at ±1e6 and its comment
      still describes the old overflow: extend it to the far-extreme range.
      The device forward (opcodes 22, 70) is already finite at any finite input
      (`TestActivationOpenCLExtremeInputs`); this item is the host path only.
- [ ] LiSHT / BentIdentity gradient-magnitude sanity at large |x| — both
      grow unboundedly, finite-difference eps must scale with input
      magnitude.
- [ ] Shape-edge test for TNNetTokenShift: assert SetPrevLayer reports the
      documented error through `FErrorProc` when SizeY > 1 (it does not raise).
- [ ] Two-layer TokenShift composition test (catches subtle double-pass
      bugs in the t-1 / t+1 input-gradient scatter).
- [ ] TNNetStraightThroughEstimator `step ≤ 0` guard test (the guard reports
      through `FErrorProc`, it does not raise).
- [ ] Audit TNNetSigmoid and TNNetHardSigmoid for negative-x / positive-x
      symmetric-stability (same question as SoftPlus).
- [ ] TNNetPointwiseSoftMax: now that the exact Jacobian lives in
      Backpropagate, opt cross-entropy training paths into the cheap
      (y - target) shortcut explicitly, and add a regression test that
      checks the shortcut and the full-Jacobian path agree to 1e-5.
- [ ] Cross-entropy regression-style check: confirm classification
      examples (SimpleImage CIFAR) converge to the same loss curve they
      did before the TNNetSoftMax.Backpropagate exact-Jacobian change.
- [ ] Re-validate examples that use TNNetDeMaxPool / TNNetDeAvgPool after
      the gradient fix: DenseNet helper, VisualGAN, SuperResolution. The
      fix increases backward magnitude by `PoolSize` (=2 in practice), so
      existing learning rates may be off by 2x.

## Vision / generative & accelerator batch 2026-06-27b

- Moved to "High priority tasks" at the top of this file: bitsandbytes 4-bit checkpoints (BN1-BN6).

## Tiled VAE decode follow-ups (from 2e28a44b)

- [ ] Size-agnostic VAE-decoder Compute path. `TiledVaeDecode`
      (neuralpretrained.pas) already reuses one decoder net across tiles, but
      that net is built at a fixed tile latent size (its `TNNetInput` defines the
      tile and edge tiles are clamped to it), because `TNNet.Compute` errors on a
      latent whose size differs from the fixed `TNNetInput`. A size-agnostic
      forward (re-derive layer shapes from the actual input volume on each
      Compute, or a Resize-input hook) would let a single resident net decode
      arbitrary tile sizes — also unblocks variable-resolution inference
      generally. Scope first: audit which layers in the VAE decoder graph
      hard-bind to TNNetInput size.
- [ ] Tiled VAE decode is an APPROXIMATION because the decoder MID block has
      GLOBAL self-attention (same caveat as diffusers): per-tile attention can't
      see across seams. Follow-up: a windowed/overlapped-attention tiled mode, or
      document+measure the approximation error vs whole-image decode on a real
      (trained) checkpoint so users know the quality trade-off. Pure host /
      analysis; no new layer.

## Stable Diffusion on OpenCL: failures and device memory (high res fix on the kept path)

- [x] A failed OpenCL call no longer yields a "done" picture: `TEasyOpenCL`
      counts every failed kernel launch, buffer creation, map, transfer, copy
      and clFinish (`OpenCLFailureCount`, neuralopencl.pas; still printed through
      ErrorProc, callers carry on). `TStableDiffusionPipeline` checks the count
      after each denoising step, VAE decode, VAE encode and phase change and
      raises `ENeuralOpenCLFailure`; `GenerateFromEmbeds` then frees its kept
      UNet and VAE nets (the 1x1 weight owners stay).
- [x] High res fix on kept components (`LoadComponents`): the kept nets of the
      first size are freed after the first decode, and the highres UNet before
      the highres VAE decoder builds (also in IC-Light `Relight`). 512 -> 768
      int8 on the L4: device peak 20.3 GB (the 768x768 VAE decoder alone), was
      over 23 GB and a grey picture.
- [x] Stable Diffusion nets do not set `TNNet.ShareOpenCLOutputsByLiveness`:
      every layer keeps its own OpenCL output buffer. The 768x768 VAE decoder
      alone takes about 19.7 GB of the L4's 23 GB; the 512x512 one about 11.7 GB.
      Done 2026-12-15 ("Stable Diffusion memory, second task" step 3): on for
      the UNet (not with DeepCache) and the VAE decoder and encoder
      (`TStableDiffusionPipeline.ShareOpenCLOutputs`); pictures unchanged; one
      process on the L4: 512 card peak 5494 -> 3768 MiB, 512 -> 768 14736 ->
      6958 MiB. Not measured: the kept path of the web UI.
      - [ ] Still private on the card: every layer whose
            `CanShareOpenCLOutput` is false after arming (which SD layers
            these are was not counted), Winograd convolutions, and every UNet
            output under DeepCache.
- [ ] `OpenCLFailureCount` is process-wide: a failure of another model's
      OpenCL work in the same process (web UI server) fails the next Stable
      Diffusion phase check once. A per-context count would be exact.
- [x] Review of the above (round 4): the highres VAE decoder is freed after
      the final decode too (`GenerateFromEmbeds`, `Relight`); the failure mark
      is taken by the outermost computing call (`BeginOpenCLWatch`: prompt
      encode, denoise, VAE decode and encode, `LoadComponents`, `Relight`);
      allocations with a fallback use `TEasyOpenCL.TryCreateBuffer` (not
      counted); `AcquireVaeEncoder` fires `sdphLoadVae` when it builds; new
      `TStableDiffusionPipeline.HighResPassStepCount`.
- [ ] Rebuild cost of the highres fix on kept components: each highres image
      builds from the kept owners the base UNet, the base VAE decoder, the
      highres VAE encoder, the highres UNet and the highres VAE decoder (no
      weight file read; the UNet build re-uploads its about 845 MB of int8
      weights); the first plain run after it rebuilds the UNet and the VAE
      decoder. Before this change the UNet load was 19.7 s and the VAE load
      6.3 s per highres image (512 -> 768, L4); no time measured after it.
      Keeping the base nets would need the OpenCL output sharing item above.

## Library fix queued by the owner on 2026-12-15: ClassifyImage

- [x] L1. `TNeuralFitWithImageBase.ClassifyImage` (`neural/neuralfit.pas`,
      about lines 4100-4150) starts its average from a copy of the
      network's previous output (`TNNetVolume.Create(Original)` copies
      the values), so every answer carries part of the previous
      picture's result. Fix: the sum starts at zero. A test in `tests/`
      that fails before the fix and passes after it (two different
      pictures classified one after the other; the second answer equals
      the answer of a fresh network). Then remove the web UI's
      precaution in `webui/server/uwebuiclassify.pas` (the zeroing of
      the last output before each call) and its comment. One coding
      agent, then the read-only review; runs after C4 is committed.
      Done 2026-12-15 (commit to come): `sumOutput.Fill(0)` after its
      creation (`neural/neuralfit.pas` 4112); the precaution and its comment
      left `uwebuiclassify.pas`. Test
      `TTestNeuralFit.TestClassifyImageIgnoresThePreviousAnswer` (B after A
      equals B on a clone made before any compute; sum 1): failed before the
      fix (0.1738 for 0.1488), passes after.
- [x] L2. Three faults of the loading fit, queued by the owner on
      2026-12-15, in one task with L1's agent or the next one (same
      file, `neural/neuralfit.pas`), then the read-only review:
      1. The training loader leaves its thread's range
         (`TNeuralImageLoadingFit.GetTrainingProc`, lines 1086 and
         1107). When a thread draws the last picture of its range it
         loads picture 0 instead (`MaxLen` is 0 and
         `GetSmallestIdxInRange` answers 0 for an empty range).
         Picture 0 is trained on too often and the last picture of each
         thread's range is never trained on. On Linux two threads can
         then open picture 0 at the same moment and the second open
         fails. Fix: one changed argument at each of the two lines
         (`Min(MaxLen + 1, 100)`).
      2. A worker thread that fails hangs the whole fit: the other
         workers wait for it for ever and `FitLoading` never returns.
         Fault 1 triggers it today; any other failure in a worker, such
         as running out of memory, would too. Fix: a failing worker
         sets the fit's quit flag before re-raising its error.
      3. The held-out pass skips pictures (`TestNNThread`, lines 2109
         to 2117): the last picture of each thread's block, and the
         remainder. With few held-out pictures a whole category can go
         unmeasured. Fix: two lines (exact lines in the C3 entry
         below).
      A test in `tests/` for each (every picture of a small list is
      drawn by its own thread only; a worker that raises ends the fit
      with its error; every held-out picture is counted). Then the web
      UI: training goes back to several threads
      (`webui/server/uwebuiclassifiers.pas`), the "on N of M pictures"
      wording stays but N equals M, and the 4 x 60 run on 8 threads is
      repeated several times without a hang.
      Not authorised: the smaller faults of the C3 entry below (clean-up
      skipped when `FitLoading` raises, messages printed with `Verbose`
      off, an unreadable picture loaded as a 1 x 1 volume).
      Done 2026-12-15 (commit to come), all in `neural/neuralfit.pas`:
      1. `Min(MaxLen + 1, 100)` at 1091 and 1112. The draw lies in
         [StartPos, FinishPos] of `CalculateWorkingRange` and MaxLen =
         FinishPos - draw, so `GetSmallestIdxInRange` searches draw ..
         FinishPos (length at least 1) and stays in the range, also for the
         last thread and a range of one picture. Only a thread with an empty
         range (fewer training pictures than threads) still gets picture 0;
         the web UI never runs more threads than training pictures. The other
         caller, `TNeuralImageFit.RunNNThread`, draws over the whole list
         with length 100 and has no range: not the same fault. Seen meanwhile:
         the loading fit never increments `FTrainingSampleProcessedCnt`, so
         the call answers the drawn picture itself.
      2. `TNeuralFitBase.RunWorkers` / `RunWorkerOrQuit` (2680-2707; declared
         461-464): every worker start (`RunAccumulatedTrainingBatch`, both
         `TestNNThread` starts of `TNeuralDataLoadingFit` and the two of
         `TNeuralImageFit.Fit`, whose `RunNNThread` waits the same way) goes
         through a wrapper that sets `FShouldQuit` and re-raises, so workers
         waiting for its count leave `ReduceThreadDeltas` (a worker that
         raised while holding `FCritSec` would still block; locking not
         changed). Once all workers ended, `RunWorkers` puts `FShouldQuit`
         back to its value before the start, and a failed training batch
         clears `FNN`'s deltas (`TNNet.ClearDeltas`, 2668-2675) so no partial
         batch reaches a later `Optimize()`. What a caller sees:
         `FitLoading` / `Fit` / `RunTrainingBatch` / `RunValidationBatch` /
         `RunTestBatch` raise the failing worker's own exception object (same
         class and message; the lowest failing thread when several fail),
         `ShouldQuit` as before the call, the network's deltas zero after a
         training failure, and, as before, `Running` true until the caller
         calls `FreeMemory`. Without `HASTHREADS` one worker runs in the
         caller's thread and nothing waits.
      3. `TestNNThread` 2116-2117: `FinishPos := BlockSize * (index + 1)`,
         the last thread to `FTestSize`; every picture once, for any N and
         T (N < T: only the last thread measures). Accuracy is hits / (hits
         + misses), so it is now over all N. With `MakeQuick` the last
         thread still takes everything after the shortened blocks, as
         `CalculateWorkingRange` does (not changed).
      4. L2.4, authorised by the owner on 2026-12-15 ("Yes please for the one
         line fix"): `TNeuralImageFit.TestNNThread` gave its last thread the
         remainder but looped to `FinishPos - 1`, skipping the last picture of
         each block. It now loops to `FinishPos` (4011; `FinishPosM1` gone),
         so every validation/test picture counts once; the rates divide by
         hits + misses, now all the pictures.
      Tests (`tests/TestNeuralFit.pas`, 0.7 s together on Colab T4):
      `TestLoadingFitDrawsOnlyItsOwnRange` (12/3, 7/3, 4/4, 5/4 pictures /
      threads, 200 draws a thread of 2 x 2 PNGs), `TestFailingWorkerEndsTheFit`
      (4 threads, thread 1 raises in training, then in the held-out pass;
      10 s bound, then `ShouldQuit`; after the error `ShouldQuit` is false
      and, for training, the last layer's deltas are 0),
      `TestHeldOutPassCountsEveryPicture` and
      `TestImageFitHeldOutPassCountsEveryPicture` (8/4, 10/4, 5/4, 3/4, 7/3,
      1/2, 9/1). Against the code before the fixes: the range test failed
      (thread 0 never drew picture 3); the training case of the worker test
      failed (FitLoading still ran after 10 s), its held-out case passed
      (nobody waits there; `WaitForProc` already re-raised); without the
      `ShouldQuit` restore it failed on `ShouldQuit`, without the delta
      clearing on deltas 0.00053; both held-out count tests failed (picture
      1 of 8 never asked for; block of thread 0 counted 1 of 2). All pass
      after. Web UI:
      threads = min(CPU threads, batch, training pictures);
      `held_out_counted` = `held_out_pictures`. Shapes 4 x 60 over HTTP,
      5 epochs, batch 64, 8 threads, 5 runs: all ended, 13.6 to 16.7 s,
      epochs 1.9 to 3.2 s, 24 of 24 counted, final held-out accuracy 1.0
      each; 8 new pictures classified right. VmHWM 295 MB (111 MB with 1
      thread). After the review points and L2.4: 2 more runs, 13.9 and
      14.6 s, 24 of 24, final 1.0; selftest OK 663 PASS, 4 SKIP.

## Web UI: Home in 4 columns, MP3, Video Enlarge, Video Frame Interpolation (approved by the owner on 2026-12-15)

The owner's four ideas, in the order the owner approved. Each task is
sized to one Opus coding agent, followed by the read-only review. They
run after C6 of the classifier section below and before the third Stable
Diffusion memory task. Rules for all four: `ffmpeg` is a program called
by command line (no linking to its libraries); the server builds every
command itself from fixed parts and its own file paths, and no text from
a request ever reaches a command line; every limit comes from the
software, none from one machine; where `ffmpeg` is missing the controls
that need it are shown disabled with a reason sentence.

- [x] V1. Home screen in 4 columns on wide screens (client only). Today
      `.home-tiles` in `webui/client/css/webui.css` is 1 column on
      phones and 2 from tablet width. Keep 1 on phones and 2 on tablets;
      4 where the tile text still fits (measure the widths, do not
      guess). Check the tiles' status lines and the Home notice at each
      width. `#home-notice` itself is not changed.
      Done (2026-12-15): 1 column below 576 px, 2 from 576 px, 4 from
      1200 px; no 3-column step (the eight tiles would end in a row of
      2; 4 columns give two full rows). From 1200 px the Home container
      is 76rem (was 52rem; the rule `.screen-home .screen-narrow` touches
      Home only, the only screen using `.screen-narrow`) and each tile
      has its icon above the text. Measured in Chromium on the Colab VM
      at 360, 768, 992, 1200, 1400 and 1920 px with each status state
      forced (loading, Ready, Needs a download, Downloading · 100%,
      Model file missing): no text cut or overflowing, no sideways
      scroll, titles on one line, descriptions at most 3 lines; text
      room per tile 226 px at 360, 242 at 768, 266 at 992, 226 at 1200,
      230 at 1400 and 1920. At 992 px 4 columns in the 52rem container
      would leave 136 px of text room, about the width of "Image
      Enlarge". `#home-notice` unchanged, 24 px above the grid and
      centred on it at all six widths. Markup and JS unchanged.
- [x] V2. `ffmpeg` found at start, and MP3 from Music and Speak. Server:
      one unit that looks for `ffmpeg` once at start (the `PATH`, plus a
      `--ffmpeg PATH` option), reads its version, and runs it with an
      argument list (never through a shell), a time limit and Stop; the
      result of the search is in the server's status answer for the
      page. A route that gives a stored WAV output of Music or Speak as
      MP3 (decide by reading the outputs store: made on request and
      kept beside the WAV, or made each time). Client: "Save as MP3"
      beside the existing way to save the WAV, in the result panel and
      in the recent rows ("Download" stays reserved for models). The
      unit of this task is reused by V3 and V4.
      Done (2026-12-15): `webui/server/uwebuiffmpeg.pas`. `TWebUIFfmpeg`
      (once at start: `--ffmpeg PATH`, else the absolute folders of the
      `PATH`, a file this user may run; `-version`, `-encoders` (whole
      list) for libmp3lame; one start-up line;
      a missing program or file never stops the start), `TWebUIFfmpegRun`
      (TProcess argument list, no shell; fixed `-hide_banner -nostdin
      -nostats -loglevel error -xerror`; stdin closed; one pipe for stdout
      and stderr, last 8 KiB kept; environment `LC_ALL=C` plus
      `LD_LIBRARY_PATH`/`SystemRoot` only; on Unix every descriptor
      above 2 closed in the child (`OnForkEvent`; Windows not verified);
      time limit; `Cancel` and `StopCheck`; SIGTERM, SIGKILL 2 s later;
      success only for an exit by itself with code 0, read from the raw
      wait status, and a `.tmp` that is not empty; exit code, signal and
      last line as the sentence), `FfmpegInputArguments` (`-protocol_whitelist file
      -f <demuxer> -i file:<path>`), `FfmpegOutputArguments`, and
      `TWebUIFfmpegFeature`: `ffmpeg` in `GET /api/system` and
      `POST /api/outputs/<kind>/<id>/mp3`. The MP3 is made on the first
      request and kept beside the WAV as `<id>.mp3` (an `<id>.*` file, so
      delete, cap and start-up clean-up take it with no change; there is
      no space accounting beyond the per-kind count), written as `.tmp`
      and renamed by the new `TWebUIOutputStore.PublishItemFile` only
      while the output exists; one encode at a time on the request's HTTP
      thread (no lane, so never behind a model job). Encoder libmp3lame
      VBR `-q:a 2`. Measured on the Colab T4 VM (8 CPUs, ffmpeg
      6.1.1): a real Speak output of 111 s, 917 ms (1,029,909 bytes); a
      30 s 32 kHz WAV, 272 ms; a 5 min 24 kHz WAV, 1229 ms (command line,
      same arguments). Client: "Save as MP3" beside "Save" in the Speak and
      Music result panels and an "MP3" button in each recent row
      (`taskscreen.js`, `config.hasMp3`), disabled with the server's
      sentence where ffmpeg or libmp3lame is missing. Selftest: 19 new
      PASS lines (670 PASS, 4 SKIP), with a stand-in script for a killed
      run, a run without output and a run past its time limit that
      ignores SIGTERM. Browser check on a real Kokoro 82M clip. Also: the
      three lists of the Train Image Classifiers screen stack their rows
      on phones (below 576 px). Open: the WAV stays the only file the item JSON names (no
      `mp3_url`); a request while ffmpeg is missing is refused even when
      the MP3 was made before. Notes for V3/V4/V5: run ffmpeg from a
      compute job with `SetCancelTarget(@Run.Cancel)` and a time limit
      from the clip's length; give each input with
      `FfmpegInputArguments` and a fixed demuxer (`mov` for MP4; never
      `-enable_drefs`); check the video encoder at start as
      `HasMp3Encoder` does; the page's upload is the only file not made
      by this program, so the whitelist and the fixed demuxer matter
      there (checked on the VM: an HLS playlist naming `http://` is
      refused with "Protocol 'http' not on whitelist 'file'").
- [x] V3. Video Enlarge. An MP4 comes in through the upload store (its
      own size limit and a type check by content); `ffmpeg` exports the
      frames, the Image Enlarge model of the slot enlarges each one
      (the per-picture routine of `uwebuiupscale.pas`, called, not
      copied), `ffmpeg` packs the frames into a new MP4 with the
      original frame rate and the original sound. One job with
      "Frame N of M", an ETA and Stop; the frame folder is removed on
      every path; the result is a video output the page plays and
      saves. Limits on length and size are software rules. Build the
      frame loop (video in, a routine per frame or per pair of frames,
      video out) as the shared part that V4 calls. First check to
      report: one short clip, and whether fine detail flickers between
      frames (each frame is enlarged by itself).
      Done (2026-12-15): new `webui/server/uwebuivideo.pas`
      (`TWebUIVideoProber`, `TWebUIVideoFrameLoop`, `TWebUIVideoUpscaleJob`,
      `TWebUIVideoUpscaleFeature`), `POST /api/uploads/video` (512 MiB,
      refused by `Content-Length` before reading; QuickTime box check;
      ffprobe; 10 min, 36,000 frames, 1 to 120 fps fixed rate, Image
      Enlarge's picture limits; 2 waiting videos) and
      `POST /api/upscale/video` (output kind `video_upscale`: H.264 libx264
      CRF 18 preset medium, yuv420p BT.709, `+faststart`, the exact N/D
      frame rate, twice the upright size, sound copied when AAC or MP3,
      else AAC 192k, metadata dropped, a poster PNG). Frames go through
      pipes (raw RGB), never to disk; the only temporary files are the
      output's and its poster's `.tmp`. ffmpeg needs `libx264`, `aac` and
      the `ffprobe` beside it, else the Video mode is off with a sentence.
      Client: Picture / Video switch on the Enlarge screen (`#enlarge`,
      `#enlarge/video`), `client/js/enlarge-video.js`; the file is sent
      when chosen and the server's facts are shown; no new nav link or
      Home tile. Measured on the Colab T4 VM (8 CPU threads; the model runs
      on the CPU): a 256 × 144, 24-frame, 24 fps clip with AAC sound
      (testsrc2) took 4.1 s per frame, 97 s in the job; result 512 × 288,
      24 frames at 24/1, AAC copied, 90,038 bytes, plays in Chromium; peak
      temporary files 124 KB; server VmHWM 1.33 GB. Three consecutive
      result frames side by side show no visible change of the still
      edges (this clip has little fine texture). The model loads once per
      job, not per frame (phases: one load, then "Reading the video",
      "Enlarging the frames", "Finishing the video"). Selftest: 11 new
      PASS lines (681 PASS, 4 SKIP), 4.5 s. After review (same day): a
      new choice aborts the video being sent, "Cancel sending", replaced
      or left uploads deleted, the upload counted as taken only once the
      start is accepted; Stop ends the job as cancelled in every phase
      (ffprobe included); the frame reader scales to the probed W:H; the
      probe reads stdout only and range-checks every number (own
      `video_not_read` sentence); the sound is cut with `-t` on its input
      (`-shortest` dropped the last frame: 5 frames became 4); at most 2
      video jobs queued or running (429 `video_jobs_busy`); the video
      upload route is refused before the body when ffmpeg is missing; the
      stream with the most frames is the picture, its pixel shape kept;
      progress read out at the first frame, then once a minute. A Big
      Buck Bunny clip (test-videos.co.uk, 360p, CC BY Blender Foundation;
      24 frames of grass and foliage at 256 × 144, 30 fps) took 4.0 s per
      frame; three consecutive result frames at 200 % show the grass
      blades and leaves moving with the camera, with no blade or edge
      seen to change shape or brightness between frames (stills only; the
      source is soft). Open: `/files/` sends a result above 2 GiB only by
      byte ranges (playback), so Save is hidden for it and the file named
      in the data folder; 200 videos are kept per kind, with no space
      accounting; no free-disk check (the store has none).
      Notes for V4/V5: use `TWebUIVideoFrameLoop` (docs/ARCHITECTURE.md
      "Video Enlarge and the frame loop"): set `OutFrameRate` before
      `Start` for RIFE's higher rate and write several frames per frame
      read; for RVM keep the recurrent state in the job across
      `ReadFrame` calls (one job is one video). The sound and
      `-map_metadata -1` come with the loop.
- [ ] V4. LEFT BEHIND by the owner's decision of 2026-12-15 ("Leave V4
      behind"): not built, not queued, and the library task it would
      need is not authorised. What was found: step A
      (run the example with real weights before coding) showed that the
      library's RIFE importer cannot load a real RIFE checkpoint: with
      `hzwer/RIFE` `RIFEv4.26_0921` and with the older `RIFE_train_log`
      (both downloaded without a login, converted to safetensors on
      Colab) `BuildRIFEFromSafeTensors` ends with "checkpoint has no
      block0.conv0.weight". The importer builds a simplified block (three
      3 x 3 convolutions at full resolution, square input); the real
      network has stride-2 blocks, residual blocks, a transposed
      convolution at each block's end, an `encode` head and five blocks
      (the open item "Real Practical-RIFE checkpoint parity" further up
      says the same). The weights exist only as a `.pkl` inside a zip, so
      the catalogue also needs a converted safetensors that downloads
      without a login. Nothing of the feature was built. It would need
      first a library task in `neural/` (the real Practical-RIFE v4
      network, checked against PyTorch).
      Original text of the task:
      Video Frame Interpolation with RIFE. The library has the
      importer `BuildRIFEFromSafeTensors` (`neural/neuralpretrained.pas`)
      and the example `examples/VideoFrameInterpolation` (2x, 4x, 8x
      between two frames). Before coding: run the example on Colab with
      real weights and report whether the weights download without a
      login, the time per frame and the memory. Then: a catalogue entry
      for the model, a new task, and the frame loop of V3 with RIFE
      between each pair of frames (2x first; 4x and 8x only if they are
      measured to work), the new frame rate written into the MP4.
      AnimateDiff is not part of this: the library has no working
      AnimateDiff example (its importer is an open item further up), and
      it makes video from text, it does not interpolate.
- [x] V5. Video Cut Out (approved by the owner on 2026-12-15). The Cut
      Out model, RVM, is a video matting model by design: it carries a
      recurrent state from one frame to the next. The frame loop of V3
      with the Cut Out routine of `uwebuicutout.pas` (called, not
      copied), the recurrent state kept across the frames of one video
      and reset between videos. Decide by reading what `ffmpeg` and the
      browsers handle what the result is (MP4 has no transparency): a
      video over a plain background colour the user picks, and, if it
      plays in the page, a format with transparency. The original sound
      is kept. First check to report: one short clip with a person.
      Done 2026-12-15 (webui/ only; neural/ unchanged). Step A: the
      state can be carried with the library as it is: `TRVMMatting.Step`
      copies the GRU outputs into the four state inputs and `ResetState`
      zeroes them; the picture route called `ResetState` per picture
      (fresh state) and still does. Two frames of the clip below went
      through `POST /api/cutout` on Colab after the download route got
      `rvm-mobilenetv3` (15,217,721 bytes): 0.87 s (with the build) and
      0.48 s. Built: `POST /api/cutout/video`, output kind `video_cutout`;
      a common base `TWebUIVideoSourceJob` / `TWebUIVideoSourceFeature`
      for both video jobs (Video Enlarge moved onto it, its behaviour
      unchanged); `TWebUIRVMMatter.CutOut` (state carried), `ResetState`
      once per video, `ReleaseOutputs`; the frame loop takes more than
      one encoder (`AddOutput`), the RGBA one by `TWebUIVideoEncoding`.
      Result: an H.264 MP4 over a colour from the fixed list green, blue,
      white, black, grey (composited in Pascal, `ComposeOverBackground`),
      rate and sound of the upload kept, its size made even (an odd last
      column or row is cropped, in both files); plus a WebM (VP9 with
      alpha, `yuva420p`, Opus) when ffmpeg has `libvpx-vp9` and `libopus`
      (checked at start). Page: a Picture / Video switch on Cut Out
      (`#cutout/video`), `enlarge-video.js` became the shared
      `video-mode.js` (`webui.createVideoMode`) used by both screens; the
      page plays the MP4 and offers the WebM to save ("Save see-through
      video" beside "Save video"). Measured on Colab (T4 High-RAM VM, 8 CPU
      threads, on the CPU), through the page: Tears of Steel (Blender
      Foundation, CC BY 3.0) from 0:28, 24 frames, 320 × 134, 24 fps, AAC,
      two people on a bridge, over blue: 0.52 s per frame, 12.9 s in the
      job, 13.2 s from Start to result in the page; server VmHWM 344 MB;
      MP4 42,696 bytes, h264 24 frames 24/1 320 × 134 with AAC 44.1 kHz
      stereo copied; WebM 85,647 bytes, vp9 `alpha_mode` 1, 24 frames,
      Opus 48 kHz. In Chromium the WebM played (before the review; the
      page no longer plays it); a frame drawn on a canvas had alpha 0 at
      the corner and 255 on a person, 77 % of pixels below 8. Frames 10-12: both people kept with their outlines steady; the
      bridge railing in front of them stays part of the subject; edges
      ragged at the woman's right sleeve and the man's left hand. Stop at
      frame 3 left no file and no upload. After the review (same day): an
      odd size works (above; a 321 × 135 cut of the same clip gave both
      files at 320 × 134, 24 frames, 13 s); the page plays the MP4 only,
      since no browser interface says whether VP9's alpha is shown; an
      upload the page sends again for a later Start is the choice's and
      is deleted when that start is refused; the bound of 2 video jobs is
      checked and reserved under one lock until the submit; Save of a WebM
      above 2 GB is hidden as for the MP4; the build-for-size block and
      the "too narrow" sentence are one routine each
      (`BuildModelForSize`, `CutoutShapeText`); the files a crash leaves
      without a record are already removed at start
      (`RemoveOrphanFiles`, every kind). Selftest 690 PASS, 4 SKIP; the
      video cut-out checks take 5.8 s: in process `TWebUIRVMMatter`
      frame after frame equals `TRVMMatting` with the state carried, and
      differs from an empty state per frame (also with the pico model),
      the 49 × 33 clip, the bound shared by the two kinds. Open: Safari
      does not show VP9's alpha (from documentation, not tested); no
      other browser than Chromium was tried; RVM keeps objects in front
      of a person (the railing) as part of them.

## Task list clean-up (owner's request of 2026-12-15: "The task list is becoming a history book")

- [ ] T1. Remove every completed task from this file, in the whole file
      and not only in the web UI sections. Runs after V5 is committed
      and before G1. Kept: every open task with its full text; every
      task left behind, blocked or set aside, with its reason (so that
      nobody repeats the check); the owner's decisions and rules that
      open tasks still depend on; from a removed task, only the facts an
      open task names or needs (moved into that open task as one or two
      lines). A section whose tasks are all removed goes with them. The
      removed text stays in git history; the commit that removes it is
      named at the top of the file. No task is reworded, re-ordered or
      re-numbered, and no code or other document is touched.

## Web UI: the graphics card and inference mode for every task that does not train (owner's request of 2026-12-15)

The owner: "Are we using inference mode (we should on all non training
tasks)?" and "opencl support for inference is very high". Found by
reading `webui/server` on 2026-12-15: Chat, Music and Image ask the
library for OpenCL through the `--gpu` setting; Enlarge, Cut Out (both
for pictures and for videos), Speak, Text and Classify never ask, so
they run on the CPU on a machine with a graphics card. Enlarge, Cut Out
and Text set `SetTrainable(false)`; Classify only turns dropouts off;
Chat, Speak, Music and Image call library loaders that were not read.
Runs before the Synth tasks. Scope: `webui/` only; the limits of the
other web UI tasks hold (few frames in video tests, model and GPU tests
on Colab, no Windows build).

- [ ] G1. OpenCL for Enlarge, Cut Out, Speak, Text and Classify. Each of
      these tasks follows the existing `--gpu` / `--cpu` setting and the
      chosen platform and device exactly as Chat, Music and Image do
      (one shared routine, called, not copied), falls back to the CPU
      when the program was built without OpenCL or no device works, and
      reports the outcome where the other tasks report theirs. The video
      modes of Enlarge and Cut Out get it through their picture
      routines. Measure on Colab, CPU against graphics card: one
      picture and a clip of about 24 frames for Enlarge and for Cut Out,
      one short sentence for Speak, one short recording for Text, one
      picture for Classify; the results are compared with the CPU
      results (same picture within rounding). A layer that turns out to
      have no OpenCL version is reported with its class name and left
      alone.
- [ ] G2. Inference mode in every task that does not train. Classify
      sets `SetTrainable(false)` after loading. For Chat, Speak, Music
      and Image: read what their loaders do and set it in the web UI
      where it is missing. Report the peak memory of each changed task
      before and after. Training a classifier is the only task left
      trainable.

## Synth: the music and sound effect synthesizer of schu-video-generator in Pascal (queued by the owner on 2026-12-15)

Goal (the owner): give AI agents a way to produce music and sound
effects. Source: `../schu-video-generator` (Python, MIT, same authors),
the score-file renderer `src/vidgen/studio`, its building blocks in
`src/vidgen/music.py` and `src/vidgen/sfx.py`, and `loudness.py`. Port
from commit `d809763` (2026-11-30) of the source; a task that needs a
later commit says so.

Owner's decisions of 2026-12-15:
- The port does not need to be compatible with the original. So: no
  YAML reader and no copy of numpy's random generator. A score is JSON
  with the same structure as the original's YAML (same keys, sections,
  tracks); random numbers come from a small seeded generator of our own;
  the same score and seed give the same samples in this program.
- `Double` is allowed in the synthesizer units (the original computes in
  float64, and a `Single` cannot hold the running phase of a long note).
- The name is "Synth" (screen, output kind, units): "Music" already
  means the neural MusicGen model in the web UI.
- First version: tasks S1 to S7, then the check report S8. Orchestral
  instruments, ambience and the full studio screen are not queued.

How it is checked, since sample equality with Python is not the aim:
parts without randomness (filters, tones, fades, loudness, chords and
note events of a score) are compared with the Python original within a
tolerance, through fixtures made by a Python tool; everything else by
properties, as the original's own tests mostly do (loudness on target,
pitch in cents, share of energy per band, same output for the same
seed). At the end of S7 the same few scores are rendered by both
programs for the owner to listen to side by side.

Where the code lives: units in `neural/` with no network dependency
(`neuralsynth*.pas`), a command-line program in `examples/`, one unit
in `webui/server`. Each ported unit carries the repository's usual
header plus one line saying it is ported from the MIT-licensed
schu-video-generator by the same authors. Each task is one Opus coding
agent, then the read-only review. They run after V1-V5 above.

- [ ] S1. Fixture tool and score conversion (Python, `tools/`): from the
      source at the pinned commit, write small fixtures (`.npz` or JSON
      in `tests/fixtures`) for the parts without randomness: the filter
      responses, tone, fades, loudness of given arrays, and for each
      score file the parsed structure and its note events. Convert the
      17 templates (`studio/beds/*.yaml`) and the example scores to
      JSON, anchors and aliases resolved. The tool records the source
      commit. Float64 fixtures: `neuralnumpy` reads every dtype as
      `Single`, so use JSON or add a `Double` read.
- [ ] S2. DSP unit in `Double`: whole-array FFT filters (lowpass,
      highpass, band; power-of-two and circular any-length forms), tone
      from a frequency curve, fades, the band sweep, K-weighting and
      BS.1770 integrated loudness, the finishing step, a stereo 16-bit
      48 kHz WAV writer, and the seeded random generator (uniform,
      normal, integers, permutation, choice) with seeds made from text.
      Reuses the FFT plans of `neural/neuralvolume.pas` (one plan per
      thread: a plan is not thread-safe). Checked against S1's fixtures
      within a tolerance, and by properties for the generator.
- [ ] S3. Score model: the JSON score reader, keys and chords and
      voicing, step patterns, dynamics and curves, and the problem list
      with the place of each problem and "did you mean" (the original's
      `score_file.py`, `patterns.py`, `theory.py`, `events.py`). Checked:
      structure and note events equal to S1's fixtures; the refusal
      sentences for bad scores.
- [ ] S4. Classic instruments: the non-orchestral instruments, the pads
      and the lead (the original's `instruments.py`, `additive.py`,
      `patches.py` and the building blocks of `music.py`), with the list
      of instruments, their settings and ranges as data. An orchestral
      instrument named in a score is refused with a clear sentence, it
      does not play silence. Checked by properties per instrument
      (pitch, length, level, band shares, same seed same samples).
- [ ] S5. Render pipeline and the 10 effects (`render.py`,
      `effects.py`): canvas, hits, held chords, loop wrap, tails, a range
      of bars, master filter and level; volume, pan, spread, width,
      lowpass, highpass, duck, gate, echo, reverb. Checked: the JSON
      templates render; loudness on target; the loop seam; determinism;
      the limits (512 bars, 600 s) as software rules. Report time and
      peak memory for a 60 s piece as an observation on one machine.
- [ ] S6. Sound effects: the 41 named sounds with duration, pitch and
      intensity, and their descriptions (`sfx.py`). Checked by the
      original's properties (pitch follows the setting, intensity
      changes the level, same seed same samples).
- [ ] S7. What an AI agent calls, and the screen. A command-line program
      in `examples/` (render a score, render a sound effect, list
      instruments and effects, list and write templates; `--json`
      answers; problems as sentences with their place). In the web UI: a
      generate job that needs no model (split the base class so a job
      can run without a catalogue entry), a route that takes the score
      text or a sound effect name, an output kind `synth`, a selftest
      case, and a simple "Synth" screen (score text box, template
      picker, Render, player, recent list, problem list) built from the
      existing task screen parts. The docs for agents: the score format
      and a short cookbook in `examples/` beside the program. Then the
      side-by-side renders for the owner.
- [ ] S8. The check report in words, for agents that cannot listen
      (`studio/check.py`, `measure.py`): loudness, voice-band share,
      per-track shares, build and lift, seam, advice; in the
      command-line program and the route. Two agents if S7 shows it is
      too large for one.

## Stable Diffusion memory, third task (queued by the owner on 2026-12-15, after C6 and V1-V5)

The owner: "If is there a further optimization of Stable Diffusion that
you see value in doing it, please queue this task." One coding agent,
then the read-only review; same rules as the second task (same picture
for a seed, no limit from one machine, measurements labelled as one
machine's).
- [ ] M1 The host peak of a large picture is now the loading of the sized
      UNet, with the graphics card almost empty: 10.78 GB at 768 x 768
      and 18.10 GB at 1024 x 1024 in the example program (L4, per-phase
      sampling of step 4 of the second task); 23.2 GB through the web UI
      server at 1024 x 1024. Not traced. Find what is allocated while the
      sized net is built and armed (layer outputs before the sharing plan
      applies, per-layer scratch, weights held on host and card) and
      remove what the run does not need.
- [ ] M2 `BuildVaeEncoderNet` does not share host outputs while it
      builds, unlike the decoder's builder: the 768 x 768 encode phase of
      the high res fix reached 9.61 GB.

## Web UI: train an image classifier (owner's proposal of 2026-12-15; first version C1-C6 done)

The first version (C1-C6) is complete: pictures, training and classifying work
end to end in the web UI (checked on Colab on 2026-12-15).

Visual proposal: https://claude.ai/artifact/NH6s4ZAfzxYPC61pLewN4i (screens
"1 Pictures", "2 Network", "3 Train", "Lists"). Owner's decisions: picture
sources are a folder of the user's, a Hugging Face image dataset, and the
well-known sets this library's examples train on; every source is stored
as one folder per class, so there is one training procedure; the Train
screen shows optimizer and learning rate; a trained model can be trained
further. Each item below is sized for one coding agent, with its own docs
(`webui/docs/API.md`, `CLIENT.md`, `ARCHITECTURE.md`, `SECURITY.md`,
`webui/DESIGN.md`) and its own selftest checks; the order is the build
order. "Category names" means the class folder names, to keep them apart
from Pascal layer class names.

Owner's decisions of 2026-12-15 on the open points: pictures are a fixed
64 x 64 in the first version; every dataset is kept until the user
deletes it, an uploaded folder too; the three lists (datasets, training
jobs, trained models) are one "Classifiers" screen; layer cards show the
weight count beside the output size; the optimizers offered are SGD with
momentum, Adam, AdamW and Lion, default Adam (Adafactor and Muon left
out); while a training job runs every other task waits (one compute
slot); C13 is not built unless he says so.

- [ ] C0 (read-only, before C8): find out how a Hugging Face image dataset
      can be read without a Parquet reader: the dataset viewer service
      (rows as JSON with picture links, class names, page size, limits,
      which datasets it serves) against the Parquet files themselves.
      Result: which datasets the first version can offer, and how.
- [x] C1 Server, dataset store. A dataset is `<data>/datasets/<id>/` with
      `training/<nnn>/` and `held-out/<nnn>/` picture folders (server-made
      folder names, never user text) and one record file (name, source,
      category names, picture counts, added time, state). Routes: create,
      add one picture to a category (reusing the upload body rule and
      `DecodeUploadedImage`), finish (the server shuffles and splits, at
      least 1 held-out picture per category; refuses fewer than 2
      categories or a category with fewer than 2 pictures, each with its
      sentence), list, get, delete (refused while a job uses it).
      Done 2026-12-15: `webui/server/uwebuidatasets.pas`
      (`TWebUIDatasetStore`, `TWebUIDatasetsFeature`); routes `GET`/`POST
      /api/datasets`, `GET`/`DELETE /api/datasets/<id>`, `POST
      /api/datasets/<id>/finish`, `POST
      /api/datasets/pictures/<id>/<category>[?max_side=N]` (webui/docs/API.md,
      "Datasets"). Decision: a category with fewer than 2 pictures, or (job
      parts only) with no training picture, is left out at finish and named
      in `left_out` with its reason; finish is refused only when fewer than
      2 categories remain. Finish counts first (a refusal changes nothing),
      then moves, renumbers and checks every folder against the kept
      categories before it writes the ready record; any failure after the
      first change leaves the dataset `broken` (only Delete; deleted at the
      next start), so a half-renumbered dataset never gets labels. Stored
      pictures are server-written RGB PNGs, at most 1024 on the longest
      side. Limits (software rules): 20 datasets, 1,000 categories, 120,000
      pictures and 4 GiB per dataset (writes in progress counted). Every
      ready dataset is kept until the user deletes it; the exceptions are
      unfinished (`receiving`) datasets, deleted after 1 hour without a
      request addressed to them and at every start, and `broken` ones,
      deleted at every start. A linked `<data>/datasets` folder disables the
      store (start-up line, 500 `datasets_folder_linked`). Shared code
      instead of copies: `UploadBodyRule`, `UploadRequestBody`,
      `GroupedNumber`, `StoredFileBytes` (uwebuiuploads) and
      `RemoveFolderTree` (uwebuicheckpoints, now refusing empty, relative and
      root paths; the selftest's copy is gone). Selftest on Colab T4:
      SELFTEST OK, 636 PASS (37 dataset checks), 4 SKIP. Open: no job
      calls `Reserve` yet (C3); the 64 x 64
      decision is not applied in the store (C2 can send `max_side=64`, which
      keeps the aspect ratio; `TNeuralImageLoadingFit.FitLoading` stretches
      every picture to its pSizeX x pSizeY with `CopyResizing`); no client
      (C2).
- [x] C2 Client, step "1 Pictures" for a folder, and the Datasets list.
      Choose or drop a folder (`webkitdirectory`, folder drop), read the
      sub-folders as categories, shrink each picture in the browser
      (reuse `webui.imageChoice` picture routines), send with "Sending
      picture N of M" and Stop, show the table of categories and what was
      left out with the reason. New nav entry and screen "Classifiers"
      holding the Datasets list (Train with it, Delete with its disabled
      reason).
      Done 2026-12-15: `webui/client/js/classifiers.js`, screen
      `#screen-classifiers` (routes `#classifiers`, `#classifiers/new`), nav
      link "Train" (the tenth; the desktop links now wrap at every width
      when a running task's Activity title leaves no room), Home tile
      `#home-tile-classifiers` (webui/DESIGN.md "Classifiers",
      webui/docs/CLIENT.md "Classifiers"). Pictures are shrunk to fit 64 x
      64 (aspect kept, `max_side=64` sent too) by the new
      `webui.imageChoice.shrunkPng`, which shares `scaledCanvas` and the PNG
      writing with the existing routines. Pictures deeper than a class
      folder are left out with a sentence (a train/test folder chosen one
      level too high is refused, not read as classes "train" and "test").
      No server change. Checked on Colab T4: one Playwright flow (folder of
      3 classes, a 1-picture class, a stray file and a fake .jpg: table,
      left-out sentences, save, result, list row, Delete, console clean;
      stored pictures 64 on the long side) and the navigation at 360, 390,
      992, 1200 and 1400 px, idle and with a long Activity title. After the
      review of 2026-12-15: no state kept for the next load (a reload leaves
      at most the "Not finished" row; the page asks for a `keepalive`
      DELETE); the clean-up DELETE is asked again on `dataset_busy`; a Stop
      during the create deletes the dataset once its id arrives; leaving
      during the finish lets it end and says so; no picture request after
      Stop (`webui.api` refuses an aborted signal at once and removes its
      abort listener); a list asked for after a change comes from a later
      request; file drags never leave the page (`webui.fileChoice.
      wireFileDrop`, shared with the file choice); empty class folders get a
      sentence; the Models pane leaves room for a two-row header. A second
      flow run passed 37 of 37 checks (Stop, leaving, reload, a receiving
      dataset's row and Delete, a refused drop, navigation at 1280 and 1366
      px). Not run: a real folder drop (Playwright cannot drop a real
      folder), a lost server, `dataset_busy` on a real delete, Firefox and
      Safari.
      Open: "Train with it" on a dataset row is left out until step 3
      exists (C5 adds it, with the Training jobs list where the HTML
      comment in `#classifiers-lists` says); steps 2 and 3 show as plain
      text. For C3: a C2 dataset's pictures keep their shape (300 x 200 is
      stored as 64 x 43); `FitLoading` stretches them to 64 x 64.
- [x] C3 Server, training job with a ready-made network. Job kind
      `training` on the compute thread: `TNeuralImageLoadingFit` over the
      dataset's folders (`CreateFileNameListsFromImagesFromFolder`), the
      network of `examples/SimplePlantLeafDisease` sized to the category
      count. Settings with server-side limits and defaults from that
      example: optimizer (SGD with momentum, Adam, AdamW, Lion), learning
      rate, epochs, batch size, learning rate decay, L2 decay, momentum,
      random flip. Progress per batch and a per-epoch list (training and
      held-out accuracy) in the job result; Stop through `ShouldQuit`
      keeps the best model so far, or nothing before the first epoch
      ends. Several training jobs wait in order. Result:
      `<data>/classifiers/<id>/` with the model file, the category names
      and a training record (dataset, settings, epochs done, best
      held-out accuracy). Trained models are listed, renamed and deleted
      through the models routes, marked `trained_by_user`.
      Note for C3 (from the C1 review): `FindAllDirectories` and
      `FindAllFiles` of `neural/neuraldatasets.pas` (lines 979-1013) keep
      paths in ShortString (cut at 255 characters) and `FindAllFiles`
      ignores its mask, but that copy is inside `{$IFNDEF FPC}` (Delphi
      only); the FPC build uses LazUtils' `fileutil` versions, which take
      the mask and long paths. Check this again if C3 is built with Delphi,
      or keep dataset paths short.
      Done 2026-12-15: `webui/server/uwebuiclassifiers.pas`. `GET` /
      `POST /api/classifier-training` (defaults and limits; refusals
      `unknown_field`, `dataset_missing`, `dataset_not_found`,
      `dataset_not_ready`, `name_invalid`, `optimizer_invalid`,
      `<field>_out_of_range` through `CheckAdvancedNumber`, which now takes
      its advice sentence, `flip_invalid`, `batch_size_too_large`). Defaults
      of the example but Adam (sgd, adam, adamw 0.001; lion 0.0001; momentum
      only for SGD); epochs 1..500, batch 1..1024. Lists by
      `LoadFoldersAsClasses` + `AddFileNamesTo` (no test list); 1 thread
      (see the hang below). Network from
      `THistoricalNets.AddSimpleImageClassifier(InputSide, CategoryCount)`
      in `neural/neuralnetwork.pas`, which
      `examples/SimplePlantLeafDisease/SimplePlantLeafDisease.pas` and
      `examples/MalariaImageClassification/MalariaImageClassification.pas`
      (the same 14 layers) now call too. The best network (first epoch, then each
      higher held-out accuracy; `AvgWeightEpochCount` 1, `TargetAccuracy` 2)
      goes to `<data>/classifiers/<folder>.partial/`, renamed when kept, listed
      as an `added-models.json` item of task `classify`, family
      `cai-image-classifier`, source `{"trained_classifier": "<folder>"}`
      (`AddTrainedEntry`, sharing `ListUserEntry` with `AddUserEntry`;
      `BundledPath` renamed `LocalFilePath`). Download and checkpoint DELETE
      answer 409 `trained_by_user`; removing from the list deletes the folder
      (keep_files refused). Stop: the cancel target sets `ShouldQuit` (the
      workers poll it), but not from an epoch's last batch to its held-out
      result, so a pass is never cut; the epoch whose batches were cut is
      dropped, the best ended epoch kept. After the last epoch the job calls
      `EndCancel` (new in `uwebuijobs`): a later Stop leaves it done. A
      clean stop of the program acts as Stop (kept and listed). At start
      `RemoveUnusedClassifierFolders` deletes `.partial` folders and trained
      folders `added-models.json` does not list (only when it listed every
      item: `IsEveryAddedModelListed`). Rates and decays are recorded to 7
      significant digits (the library's single precision); refusal limits
      print as plain decimals. Accuracies say "on N of M pictures". Docs: API.md "Classifier training",
      CATALOGUE.md, ARCHITECTURE.md, SECURITY.md, RUNNING.md.
      Measured on Colab T4 High-RAM (8 CPU threads), one run each, not quality
      claims: selftest OK (654 PASS, 4 SKIP). Shapes set of 4 classes x 60
      pictures 64 x 64 (216 training, 24 held out), defaults but 5 epochs,
      batch 64, 1 thread: 55.7 s in all, epochs 11.6, 11.4, 10.8, 9.8, 9.2 s;
      held-out accuracy 0.35, 0.78, 0.74, 0.96, 1.0 (23 of 24 counted);
      VmHWM 111 MB. With 8 threads epochs took about 2.4 s, and 4 of 5 runs
      hung (below). Stop kept epoch 1 in a run with 8 threads.
      Proven cause of the hang (debug lines on the VM only, removed): in
      `TNeuralImageLoadingFit.GetTrainingProc` (`neural/neuralfit.pas`
      1085-1086 and 1106-1107) `MaxLen` is `FinishPos - ImageId`, so a draw of
      the last picture of a thread's range asks
      `GetSmallestIdxInRange(ImageId, 0)`, which answers 0 (`neuralvolume.pas`
      11919). Every failure was "id 0" in a thread other than 0 while another
      thread loaded the same `training/000/000001.png`; FPC's `FileOpen` takes
      `LOCK_EX or LOCK_NB` for `fmOpenRead`, so the second open fails with
      EAGAIN ("Try again"); the worker's exception is kept by `TNeuralThread`
      and the other workers spin in `ReduceThreadDeltas` waiting for its
      count, so `FitLoading` never returns. Ruled out: a leaked handle of the
      dataset store (none open after sending and finishing), the training
      cache (`TrainingVolumeCacheEnabled` is false by default), an earlier hung
      job (each run had a new dataset; the server was restarted).
      Workaround applied: the job trains with 1 thread (several again since L2). Smallest `neural/`
      fix (not applied): `Min(MaxLen + 1, 100)` at both calls in
      `GetTrainingProc`, which also ends a bias for every user of the loading
      fit (picture 0 drawn too often, each range's last picture never);
      and, so a dead worker never hangs a fit, `RunNNThread` setting
      `FShouldQuit` when it raises. Until then a worker that fails hangs the
      job until Stop (the cancel target sets `ShouldQuit`); at shutdown
      `CancelAll` does the same, so the program still ends.
      Library faults found: (1), (2) and (6) are fixed by L1 and L2 above
      (commit to come); (3), (4) and (5) are left as they are by the owner's
      decision. (1) the two
      items above. (2) `TNeuralDataLoadingFit.TestNNThread`
      (`neural/neuralfit.pas` 2109-2117):
      `BlockSize := (FTestSize div FThreadNum)`,
      `FinishPos := BlockSize * (index + 1) - 1`, then
      `for I := StartPos to FinishPosM1` with `FinishPosM1 := FinishPos - 1`:
      each thread measures BlockSize - 1 pictures, and the remainder of the
      division is never measured. With one thread the last held-out picture
      (the last category's last) is left out; with 1 held-out picture per
      category of 2, only category 0 is measured. Smallest fix: line 2111
      `FinishPos := BlockSize * (index + 1);` and after it
      `if index = FThreadNum - 1 then FinishPos := FTestSize;` (as
      `TNeuralImageFit.TestNNThread` does for its last thread). (3) An exception out of `FitLoading` skips `FreeMemory`
      (the job calls it) and leaves the CSV file open. (4) Messages through
      `FMessageProc` ignore `Verbose` (the job hides them). (5) An unreadable
      picture loads as a 1 x 1 volume without an error.
      (6) `TNeuralFitWithImageBase.ClassifyImage` (`neural/neuralfit.pas`
      4110): `sumOutput := TNNetVolume.Create(pNN.GetLastLayer().Output)`
      copies the values of the network's previous output, then adds the
      picture's, the flip's and the crop's outputs and divides by 3: the
      answer carries the previous picture's output. Smallest fix:
      `sumOutput.Fill(0);` after that line.
      For C4 (checked against the code, not run): `training.json` holds what
      the held-out pass did (`input`, `held_out_pass`: averaged picture, flip
      when on, centre crop of `crop_size` 8). `LoadTrainedClassifier(Folder,
      out CategoryNames)` reads the network and names. The input is the same:
      the loader (`TFileNameList.GetImageVolumePairFromId`, then
      `CopyResizing`) does load, v / 64 - 2, nearest-pixel stretch;
      `LoadImageFromFileIntoVolume(file, V, 64, 64, csEncodeRGB)` does load
      (the same overload), nearest-pixel stretch, (v - 128) / 64; nearest
      pixel copies values, and both formulas are exact in single precision
      for 0..255, so the volumes are equal. `ClassifyImageFromFile` uses that
      call and `ClassifyImage` averages picture, flip (`HasFlipX`) and centre
      crop (`MaxCropSize` 8, `MultipleSamplesAtValidation`) like the pass,
      but for fault (6). So C4 calls the library and copies nothing: a
      `TNeuralImageLoadingFit` (its `EnableDefaultImageTreatment` gives crop
      8 and the averaging) with `HasFlipX` from the record's `flip`;
      `NN.EnableDropouts(false)` once after loading (the pass does it; a
      loaded `TNNetDropout` is enabled); and, until fault (6) is fixed,
      `NN.GetLastLayer().Output.Fill(0)` before each `ClassifyImageFromFile`
      (fault (6) fixed by L1; the job no longer zeroes the output).
      For C5: result
      fields in API.md; `summary` is the sentence to show; a stopped job ends
      `cancelled` with `stopped` true and maybe a `classifier`. For C6: task
      `classify` is unknown to `checkpoints.js` (`TASKS`), entries carry
      `trained_by_user`, show no Download or Delete files. For C10: replace
      the `AddSimpleImageClassifier` call. For C12: `training.json` has the
      settings and the epoch list; the job starts a fresh `TNNet`.
- [x] C4 Server, classify a picture with a trained model. `POST
      /api/classify` (upload or earlier output as the source, through
      `TWebUIImageSourceFeature` / `TWebUIImageSourceJob`), job kind
      `classify`, output kind `classification`: the top 5 categories with
      their probabilities beside the input picture.
      Done 2026-12-15: `webui/server/uwebuiclassify.pas`
      (`TWebUIClassifyFeature`, `TWebUIClassifyJob`, `TWebUIImageClassifier`;
      webui/docs/API.md "Classify"). Body as the other picture routes:
      `model` (required: no classifier is recommended), `upload` or `output`,
      `name`, and `top` (1 to the category count; default 5 capped at the
      count). Job kind and output kind are both `classify` (the generate job
      ties them). Refusals `unknown_field`, `model_missing`, the shared model
      ones (`wrong_model` for an entry of another task,
      `model_not_downloaded` for one the catalogue shows `unusable`: its
      `classifier.nn`, or its `categories.json` / `training.json` refused by
      the new `ReadTrainedClassifierFacts`), `top_out_of_range`, then the
      source ones.
      Output: decided to keep one, because the page's result area
      (`taskscreen.js` `finishJob` reads `result.output`) and its Recent list
      (`GET /api/outputs/<kind>`) work only from outputs; the picture itself is
      the output file (`TWebUIImageSourceJob` with `IsInputCompanion` false,
      `ReadSplitImageSource` into the output's name), no `input_url`, and the
      answer is `info.categories` [{name, probability}] ordered, plus
      `category_count`. The picture reaches the library as decoded pixels
      (`ReadImageSource`, as Enlarge and Cut Out), not as a path: alpha
      dropped, `ShrinkDatasetPicture` to 64 (the store's shrink, now shared
      with `ReadDatasetPicture`; no change for a picture of at most 64),
      `CopyResizing` to 64 x 64, `RgbImgToNeuronalInput(csEncodeRGB)`, then
      `TNeuralFitWithImageBase.ClassifyImage` of a `TNeuralImageLoadingFit`
      set from the record's `held_out_pass`, dropouts off. Library fault (6)
      confirmed by reading `neural/neuralfit.pas` 4100-4150:
      `TNNetVolume.Create(pNN.GetLastLayer().Output)` copies the values
      (`TVolume.Create(Original)` calls `Copy`), the sum then adds the
      picture, flip and crop outputs and divides by 3, while
      `TNeuralDataLoadingFit.TestNNThread` starts from the picture's output.
      The job zeroed the last layer's output before each call until L1 fixed
      the library (commit to come); the selftest's sum-to-1 check on a
      second picture would catch it. Otherwise `ClassifyImage` equals the pass (both crop the flipped
      picture), but only for datasets stored at 64 or less: training
      stretches whatever the store kept by nearest pixel, classify shrinks a
      larger picture bilinearly first (API.md "How it computes"). Details of
      a trained entry (`GET /api/checkpoints/<id>`): `limits` {side_max,
      pixels_max, upload_bytes_max} (`UploadedImageEntryLimitsJSON`, shared
      with Cut Out) and `classifier` {category_count, categories,
      input_side, dataset_name, held_out_accuracy, held_out_counted,
      held_out_pictures, epochs_done, top_default, trained_ms}, through
      `RegisterWebUIEntryDetail` (the limits registry generalized to any
      field; `RegisterWebUIEntryLimits` calls it; the fields are now read
      before the checkpoints feature's lock). A new virtual
      `TWebUIImageSourceFeature.CheckOwnFields` runs between the model and
      the source. After review: the three picture-source features (Enlarge,
      Cut Out, Classify) share job creation (job class reference, virtual
      constructor `CreateForSource`) and the load
      (`TWebUIImageSourceJob.LoadCheckpoint`: phases, `CreateSession`,
      checkpoint class reference, `AdoptSession`, free on failure); ties in
      the answer come in category order; probabilities and elapsed seconds
      go out as plain decimals (`RoundedNumberJSON`, `TWebUIPlainNumber` of
      `uwebuihttp`); a NaN or infinite output fails the job with a sentence;
      `ReadTrainedClassifierFacts` range-checks its whole numbers and
      categories.json is read once per load. Docs: API.md, ARCHITECTURE.md,
      SECURITY.md, CATALOGUE.md, RUNNING.md.
      Checked on Colab T4 High-RAM, build sha256 ec565f65d8cb621d... (the
      final build, after the review): selftest OK, 663 PASS, 4 SKIP, 65 s
      (log /content/t/selftest11.log; the 8 classify checks reuse the C3
      checks' two trained networks: the details, 11 refusals, red and blue
      pictures, order, sum 1, default top, no second load, another
      classifier taking the slot, the reload). The server runs that build;
      one classify through HTTP sent `"probability" : 0.995921` and
      `0.003822` and `"elapsed_seconds" : 0.08` as plain text. Earlier, on
      the build before the review: selftest OK, 663 PASS, 4 SKIP, 63 s. The
      count: earlier reports counted lines that begin with "PASS"; 13 PASS
      lines follow engine output on the same line, so C3's 642 was 655 checks
      (and its 654 was a run with 654, counted with `grep -c PASS`); nothing
      was removed. One run through HTTP on the server (one run, not a quality
      claim): shapes 4 x 60, 5 epochs, batch 64: 51.4 s, held-out 0.57, 0.96,
      1.0, 1.0, 1.0 (23 of 24 counted); 8 new pictures, 2 per category, each
      top answer right: circle 0.9991, 0.9654; square 0.9999, 1.0000; triangle
      0.8799, 0.8466; cross 0.9356, 0.9469. First classify 0.255 s from POST
      to done (with the load), later ones 0.086 to 0.087 s (job 0.07 to 0.08
      s); VmHWM 111 MB after training and classifying.
      Open: `GET /api/outputs/classify` reads the item back from its file
      and writes the numbers in fpjson's `Str` form (equal values); the
      other features' floats still go out that way. The sentence of an
      `unusable` trained entry reads its two JSON files again, under the
      checkpoints feature's lock, for that entry only. A
      `classify` output is not a source for Enlarge or Cut Out
      (`csImageSourceKinds`). Not run: Windows build, tests/RunTests, a
      picture larger than 64 through HTTP (the selftest's are 8 x 8).
      For C5: classify jobs wait behind a running or waiting training job
      (one compute lane); a training job unloads the classifier.
      For C6: add `classify` to `checkpoints.js` `TASKS` and to the output
      kinds; the request must send `model`; the result is
      `result.output.info.categories` and the picture is `output.url` (no
      `input_url`), so the render hook shows the list beside `url`; read
      `limits` and `classifier` from `GET /api/checkpoints/<id>` (top's range
      is 1 to `category_count`; "100% on 23 of 24 pictures" from
      `held_out_accuracy`, `held_out_counted`, `held_out_pictures`). Send the
      picture shrunk to 64 by `webui.imageChoice.shrunkPng`, as step 1 sends
      dataset pictures: then the network sees what training saw (the
      server's own shrink is bilinear like the store's, not the browser's).
      `top_default` is now in `classifier`, not in `limits`.
      For C8 and C9: a dataset the server makes (Hugging Face, any import)
      must store its pictures at the training side (64, as step 1 sends
      them), not up to 1024: training stretches the stored picture by
      nearest pixel, while classify shrinks bilinearly, so the two agree only
      for pictures stored at 64 or less.
- [x] C5 Client, step "3 Train" and the Training jobs list. Summary line,
      "Training settings" card (four always visible, the rest under "More
      settings", "Back to the defaults", a refused value marked with the
      server's sentence), progress panel with Stop, per-epoch table, the
      three endings (ready, stopped, failed). Training jobs list on
      "Classifiers": running job with progress, waiting jobs with "starts
      after" and "Remove from the queue".
      Done 2026-12-15: `webui/client/js/classifiers-train.js` (new; step 3
      and the list), routes `#classifiers/train/<dataset id>` (form) and
      `#classifiers/train/<dataset id>/<job id>` (that training; Start
      replaces the address, so reload, Back and Forward work and a reload
      re-attaches). The step row is shared by steps 1 and 3; step 2 is a
      plain step (dashed number, "(not available yet)" for screen readers)
      with "Step 2, a network of your own, comes in a later version of this
      program. Until then the program trains its ready-made network, so step
      1 leads straight to step 3." Reached by "Train with these pictures"
      (step 1's result) and "Train with it" (a ready dataset's row). The
      list's visible name is "Trainings" (the page never says "job").
      Reused: `webui.watchJob`, `jobs.follow` / `cancel`, `jobProgressText`,
      `jobElapsedText`, `jobEtaText`, `setProgress`, `readNumberBox`,
      `numberBoxReason`, `formatSettingValue` (now 3 significant digits
      below 0.001: 0.00001 showed as "0"), `checkpointParts.addedNameProblem`
      / `trimAddedName`, the `advanced` / `advanced-grid` markup, the
      `data-state` / `data-show-when` rules, C2's `count`, `quoted`,
      `failureText`, `datasetPath`, `refreshList` (now `webui.classifiers`).
      `taskscreen.js` is not used: it needs a model to load and an output.
      `webui.js` knows the kind `training` (Activity link to the training's
      address; "Epoch 2 of 5, batch 3 of 6"). Chart: inline SVG by DOM calls,
      held-out solid blue, training dashed orange (dataviz reference palette
      slots 1 and 2 per theme; validator: both themes pass, light orange
      2.88:1 on white, so the table and the dash carry it). Server change
      (smallest): `result.name` of a training job (the title cuts names at
      48 bytes), selftest check "2 epochs train to done with the model
      name", API.md line. Docs: DESIGN.md and CLIENT.md "Classifiers".
      Review (16 points, same day): the watch of a shown training goes on
      while another screen shows, so its end is announced there, and
      `webui.jobs.unfollow` (new) gives it back to Activity when the page
      opens another address; a job id is shown and followed only when it
      is a training of the route's dataset; a refused box keeps its mark
      until edited; "Train again" writes back the form as it was at Start
      (kept in memory by job id), after a reload derived from
      `result.settings` (defaults stay empty, momentum 0 stays 0, the batch
      is the one used); the epoch table appends rows and the chart is drawn
      again only when the epoch count or width changed; one table-row
      routine (`webui.classifiers.appendTableRow`) and one row placement
      (`webui.placeRows`, moved from `checkpoints-screen.js`);
      `formatSettingValue` never gives "0" for a non-zero value; the Stop
      note is true whenever Stop takes effect; Stop stays disabled until the
      job ends and a failed Stop keeps its sentence; Start leaves a user who
      left the form where they are; a malformed `%` in the route is the
      lists view; a failed start is said once (`role="alert"`); the
      restart sentence says nothing was kept when no epoch had ended; the
      end is announced only when the page saw the training wait or run; the
      Trainings list's Stop has a reason while its request runs and its
      row's Open takes the focus after. Training accuracy: the library's
      `TrainingAccuracy` is a running average over batches (0.99 old + 0.01
      batch, seeded by the first batch), which showed 21-34% beside 100%
      held-out; the job now sums each batch's hits (`TWebUIClassifierFit`
      exposes the fit's protected `FGlobalHit` / `FGlobalMiss`, read in
      `AfterStep`) into the epoch's own share; selftest checks it is from 0
      to 1; API.md says what it is. Selftest: the three classify checks
      that asserted which class a 1-epoch network puts first now compare
      the route's answer with the same network run in the selftest's
      process (`TWebUIImageClassifier.Classify` on the same pixels: same
      order, probabilities within 0.00001); the other training and classify
      checks depend on no training outcome.
      Checked on Colab (session webui-l4b, T4 High-RAM): `lazbuild -B` OK;
      selftest run twice after the last server change: SELFTEST OK both
      (logs /content/t/selftest18.log, selftest19.log; 4 SKIP as root);
      `node --check` on the four changed scripts. Playwright (first round,
      before the review): 18 of 18 checks. Review flow: 14 of 14 checks,
      console clean, 46 s: a refusal (a made-up 400 `l2_decay_out_of_range`
      reply) keeps L2 decay marked after another box is edited and clears
      when it is; an SGD run with momentum 0, left for Chat during epoch 2,
      announced "Training ended. Trained 12 epochs. ..." in `#job-announcer`
      while Chat showed; opening it afterwards announced nothing; "Train
      again" gave SGD, momentum 0, batch 30, 12 epochs and focused the name
      box, after a reload SGD, momentum 0, batch 24 (the batch used); a
      malformed `%` showed the lists view. A second small flow: a load job
      (a made-up `GET /api/jobs/777` answer: the VM has no chat model) and a
      training of another dataset in the address were refused and not
      followed. The new chart screenshot (SGD run: training 41% to 93%,
      held-out 55% to 100%) was looked at. Not run: Firefox and Safari, a
      real chat job's id, a real server refusal of a value, a failed
      training, a waiting training, the Trainings list's Stop, a failed Stop
      request, keyboard-only and screen-reader use, a server restart during
      a training, the Models screen after the `placeRows` move.
      For C6: replace the second sentence of `#classifiers-train-where`
      ("Classifying pictures with it comes in a later version of this
      program.") with a Classify link (`result.classifier.id`), add the
      Trained models list where the HTML comment in `#classifiers-lists`
      says, and check that the Models screen offers Rename and Delete for a
      `classify` entry (the end note claims neither). For C10: the step row's
      step 2 (`.classifiers-step-later`, the note under the row) becomes a
      reachable step; the form sends no network today. For C12: "Train
      again" refills the form from this page's memory or from
      `result.settings`; a "Starting point" card fits above the optimizer
      row, and the memory by job id should hold the starting point too.
- [x] C6 Client, Classify screen and the Trained models list. Classify as
      one more configuration of `webui.createPictureScreen` (the result
      is a list, not a picture: add the render hook there, do not copy
      the module). Trained models list on "Classifiers" (Classify with
      it, Rename, Delete) and the mark "Trained by you" on the Models
      screen.
      Done (2026-12-15): the Classify view `#classifiers/classify/<model
      id>` (`#screen-classify` in the Classifiers screen,
      `classifiers-classify.js`) on `createPictureScreen` with new optional
      keys (`sendSideMax`, `renderAnswer`, `cardText`, `progressText`,
      `focusAfterDoneId`, and words); the picture is shrunk to 64 in the
      page; every class with its percentage and a bar, "N classes in all",
      an unsure sentence; "Most likely: cat, 87%." announced once. The
      Trained models list (Classify pictures, inline Rename, Delete with
      `removeBlockedReason` / `confirmRemoveAdded`, now shared in
      `webui.checkpointParts`); the Models screen's task "Classifiers",
      badge "Trained by you", no Download or Delete files on a trained
      model, pane button "Delete". The end of a training links to its
      model's Classify view. Server: a classify job names its model in
      `result.checkpoint` from its submit on (one selftest check), so a
      waiting classify links to its model in Activity and blocks Delete.
      Nav label stays "Train". Review round (same day): the address's
      model is pinned in the page (`store.pin`), so Classify always sends
      it whatever another tab chooses; results and Recent cards name the
      model that answered; only a classification of the view's model is
      followed; damaged rows show the short state; drop and paste refused
      beside the alert; the rename box shared with the Models screen
      (`wireAddedRename`); the close-classes sentence goes by the lead over
      the second class only. Not run: the joining of two announcements in
      one poll in a browser (the rechecks had them in separate polls); the
      nav widths at 992, 1200 and 1280 px (label unchanged); the phone
      width again in the review round; a Windows build; tests/RunTests.
      "Several pictures at once" is not built and has no task number (it is
      not C13, which is "classify with a downloaded model"). The waiting
      sentence ("Starts after ...") is written again on each poll, as on
      every task screen; left as it is. Open: no "show more classes" control (the server's list is shown whole);
      Delete of a loaded but idle model stays enabled (the page unloads it
      first, as on the Models screen). For C10: step "2 Network" has no
      place in the routes yet; the Classify view reads `classifier.input_side`
      nowhere: it sends 64, which C10 must change if a network may take
      another side. For C12: "Train more" belongs in `tpl-trained-row`
      beside Rename; the row is rebuilt from the catalogue, so a new model
      appears by itself. For C13: the Classify view takes any catalogue
      entry of task `classify` by id, but the Trained models list and the
      store's `classify` words assume `trained_by_user` (TASK_WORD
      'trained'); a downloaded ViT needs its own side (not 64) and the
      Download wording of the Models screen.
- [ ] C7 (set aside by the owner on 2026-12-15: "Forget 'datasets from
      colab' for now"; not built until he says so; CIFAR-10 and MNIST can
      still be reached as Hugging Face datasets through C8) Server,
      well-known sets as datasets. A download job fetches a
      set from its public source and writes it as one folder per category
      into the dataset store (its own training and test parts kept as the
      two folder trees): CIFAR-10 and MNIST first (the library reads
      both: `loadCifar10Dataset`, `CreateMNISTVolumes`), then the plant
      leaf and Tiny ImageNet archives if their sources allow it (check
      licences and addresses; pin them like model revisions). Progress
      "saving picture N of M", Stop, partial sets removed.
- [ ] C8 Server, a Hugging Face image dataset as a dataset. Look-up route
      (name or link -> category names, picture counts, parts, or the
      sentence why it cannot train a classifier) and a download-and-
      convert job into the dataset store, by the way C0 found. Same
      address checks as models (`uwebuiaddedmodels.pas` refuses dataset
      addresses today: share the parser, do not copy it).
- [ ] C9 Client, the source "A dataset from Hugging Face" on step "1
      Pictures" (the "well-known set" card waits with C7): the source cards, "Look
      it up", "Download and convert" with progress, and the same table of
      categories for all three sources.
- [ ] C10 Server, a network built by hand. `POST /api/networks/check`
      takes a JSON list of layers (convolution, max pool, average pool,
      normalisation, dropout, fully connected; no Pascal class names from
      the page) and answers each layer's output size and weight count and
      the first error sentence; the server adds the input layer and the
      final category layer itself. Owner's decision (2026-12-15): the
      check really builds the network, layer by layer, with the library's
      own layers and reads sizes and weight counts from them; no size
      rules are copied into the server and nothing changes in `neural/`.
      Before it adds a convolution or a fully connected layer the server
      multiplies out that layer's weight count from its settings and the
      real output size of the layer before it, and refuses above a
      software limit (layer count and total weights; not a machine's
      memory) with a sentence. The training job accepts such a list in
      place of the ready-made network. To find out: how long one build
      takes when the page asks after each change.
- [ ] C11 Client, step "2 Network". "Ready-made" or "My own"; palette,
      stack of layer cards with settings, drag (plain HTML5, no library)
      and up/down/remove buttons, output size and weight count from
      C10's route on every change, starting stacks, the fixed first and
      last cards, "Next: train" disabled with the first error as its
      reason.
- [ ] C12 Continue training a trained model, server and client. Server:
      a training job may start from a trained model on a dataset with the
      same categories (`InitialEpoch` continues the learning rate
      schedule; "epochs" means more epochs), saves a new model and leaves
      the old one, and extends the training record. Client: the "Starting
      point" card on step 3 and "Train more" in the Trained models list.
      The optimizer's state is never saved (owner's decision, 2026-12-15):
      continuing starts the optimizer afresh on the saved weights.
- [ ] C13 (optional, last) Classify with a downloaded model: a ViT from
      the Hub with its own category names (`BuildViTFromSafeTensors`,
      `ReadId2LabelFromJSONFile`), as catalogue entries of task
      `classify`.
Not checked before writing this list: that Stop through `ShouldQuit`
leaves `Fit` clean and the best file loadable; how folder picking behaves
across browsers and how long large folders take to send; the public
sources and licences of the plant leaf and Tiny ImageNet archives.
`neural/` duplicates seen while reading (their removal is allowed):
`LoadFoldersAsClasses` / `LoadFoldersAsClassesProportional`, and the two
copies of the layer list in `TNNet.CreateLayer`.
