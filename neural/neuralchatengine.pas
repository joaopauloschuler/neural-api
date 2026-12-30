unit neuralchatengine;

(*
neuralchatengine
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

Coded by Claude (AI).
*)

// neuralchatengine -- the shared chat-inference engine behind the
// ChatTerminal REPL and the ChatServer HTTP frontend (and any other host
// program that wants "point at a HuggingFace model directory, get replies").
//
// The engine wraps the whole pipeline the frontends share:
//
//   - TChatOptions + ParseArgs: the common command-line surface
//     (model dir, sampling flags, --int8/--fp32, --ctx, --gpu, ...).
//   - Config readers: config.json (model_type, max_position_embeddings)
//     and generation_config.json (the checkpoint author's recommended
//     sampling defaults), plus ApplySamplingDefaults, the per-parameter
//     precedence resolver (explicit flag > generation_config, or the
//     general.sampling.* metadata of a .gguf > built-in fallback; --greedy
//     hard-overrides everything).
//   - TChatEngine.LoadModel: tokenizer + chat-format autodetection +
//     BuildFromPretrained (inference-only, int8 by default) + optional
//     OpenCL offload + the TNNetStreamingDecoder KV-cache session +
//     sampling-defaults resolution. Progress/informational lines are
//     emitted through OnNotice (the frontends decide where they go).
//   - TChatEngine.ChatReply / GenerateFromIds: one assistant reply,
//     decoded token by token over the KV cache. Streamed text reaches the
//     host through the OnToken event (ChatTerminal prints it live; a
//     server accumulates it). The sampler / logits-processor chain is
//     built PER CALL from the TChatOptions passed in, so a server can
//     overlay per-request sampling parameters on the launch defaults at
//     zero engine-level cost.
//   - TChatEngine.PrefillDecisionPrefix / ScoreDecisionBranch: the decision
//     scorers' primitives (one shared prefix fed once, then any number of
//     branches scored from its state: last-id logits and final hidden states).
//
// KV-cache reuse across calls: each call diffs its prompt against the
// token ids still resident in the cache, truncates the divergent tail and
// prefills only the new tokens - so consecutive requests that share a
// prefix (a growing conversation) keep a roughly flat time-to-first-token.
// A recurrent (SSM) state cannot be position-truncated, so a
// hybrid/recurrent net resumes instead from the
// deepest cache checkpoint (the recurrent half of the state, captured at
// the end of the system prompt, of the last user message, of the prompt and
// of the reply) whose token prefix the prompt starts with (on a net with
// attention layers, only within the prefix shared with the cached ids);
// --cache-checkpoints N sizes that store, and a full store frees the
// checkpoint unused for the most turns.
// --kv-slots N keeps up to N other conversations whole (conversation slots:
// KV cache and recurrent state): a prompt that leaves the cached conversation
// saves it to a slot, and a prompt that starts with a saved conversation
// resumes from it. NoCacheReuse turns every route off (full re-prefill).
//
// The engine runs one call at a time: one model, one live KV cache.
// Callers that serve concurrent clients must serialize calls into it.

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  {$IFDEF OpenCL}
  neuralopencl,
  {$ENDIF}
  Classes, SysUtils, Math, fpjson, jsonparser,
  neuralvolume, neuralnetwork, neuralpretrained, neuralhftokenizer,
  neuralchat, neuraldecode, neuralsafetensors, neuralgemma4mm;

const
  // Default --ctx when the user gives none, clamped to the checkpoint's own
  // limit. Decode is streamed at input width 1, so the cost of context is the
  // KV cache: LINEAR in ctx, but preallocated in full when the session opens
  // (see TNNetScaledDotProductAttention.BeginIncrementalDecode). Per token
  // that is 2 * kv_heads * head_dim * 4 bytes per layer (a quarter of that
  // under --kv-int8) plus an fp32 q_heads-wide score scratch, so a 7B at this
  // cap holds a few GB of cache. Checkpoints declaring more (Llama-3 at
  // 131072) need --ctx to go higher.
  DefaultCtxCap = 32768;

  // Built-in fallback sampling defaults, used only for parameters that neither
  // an explicit flag nor the model's generation_config.json supplies. A tight
  // nucleus + a mild penalty: near-greedy stability, but the penalty prevents
  // the repetition loops pure greedy falls into on small models.
  csFallbackTopP = 0.2;
  csFallbackRepetitionPenalty = 1.05;

  // csDefaultPrefillWindow and csDefaultPrefillTailWindow (neuraldecode) are
  // the --prefill-window / --prefill-tail-window defaults. LoadModel turns
  // the default window (not a typed value) off where a twin cannot be built
  // cheaply.
  // --cache-checkpoints N: the store's size when the flag is not given, and
  // its cap.
  csDefaultCacheCheckpointsOpenCL = 16;
  csDefaultCacheCheckpointsCPU = 8;
  csMaxCacheCheckpoints = 2048;
  // --kv-slots N: the cap on saved conversation slots.
  csMaxKVSlots = 64;
  // Conversation slots of a chat server when --kv-slots is not given:
  // alternating clients resume their own conversation instead of re-prefilling it.
  csChatServerDefaultKVSlots = 4;
  // Start value of a token-prefix hash (the hash of the empty prefix).
  csTokenPrefixHashSeed = QWord($CBF29CE484222325);
  // Token ids a TTokenPrefixGuard keeps before its position.
  csTokenPrefixGuardLen = 64;

type
  // The last token ids before a position, compared exactly after a prefix
  // hash matches, so a hash collision cannot pass for a matching prefix.
  TTokenPrefixGuard = record
    Count: integer; // stored ids: min(Position, csTokenPrefixGuardLen)
    Tokens: array[0..csTokenPrefixGuardLen - 1] of integer;
  end;

  // Why a cache checkpoint was captured, in priority order: a checkpoint that
  // serves several boundaries keeps the highest, so the [stats] counts add up.
  TCacheCheckpointKind = (cckSystem, cckFirstHalf, cckAllButLastTwo,
    cckLastUser, cckPromptEnd, cckReplyEnd);
  TCacheCheckpointKindCounts = array[TCacheCheckpointKind] of Int64;

  // Which token sequence a cache checkpoint belongs to, and when a request
  // last captured or resumed it (the eviction order).
  TCacheCheckpointInfo = record
    PrefixHash: UInt64;       // TokenPrefixHash of the ids before Position
    Guard: TTokenPrefixGuard; // their last ids, checked after a hash match
    LastUsedTurn: integer;    // TChatEngine.CurrentTurn of that request
    Kind: TCacheCheckpointKind;
  end;

  // The points a saved conversation can resume from: the end of the system
  // prompt, the end of the last user message, and the end of the reply.
  TConversationSlotPoint = (cspSystem, cspLastUser, cspReplyEnd);

  // A position a saved conversation can resume from: Position tokens fed
  // (0 = not held), and the hash and guard of the ids before it.
  TCacheResumePoint = record
    Position: integer;
    PrefixHash: UInt64;
    Guard: TTokenPrefixGuard;
  end;
  TCacheResumePoints = array[TConversationSlotPoint] of TCacheResumePoint;

  // A saved conversation (--kv-slots): State is the whole session at the reply
  // end; LastUserState the recurrent state at Points[cspLastUser].
  TConversationSlot = record
    State: TNNetDecoderSessionSnapshot;          // owned
    LastUserState: TNNetDecoderStateCheckpoint;  // owned; nil without
                                                 // recurrent layers
    Points: TCacheResumePoints;   // held when Points[cspReplyEnd].Position > 0
    LastUsedTurn: integer;
  end;

  // Where a GenerateFromIds call resumed its prompt from: nothing (full
  // prefill), the live KV cache, a cache checkpoint, or a conversation slot.
  TChatResumeRoute = (crrNone, crrLive, crrCheckpoint, crrSlot);

  // Weight storage the chat engine loads the checkpoint into.
  // cwmInt4 is int4 on the convolution/projection layers, int8 elsewhere.
  TChatWeightMode = (cwmFP32, cwmInt8, cwmInt4);

  // The first rule a --prefill-window / --prefill-tail-window pair breaks:
  // none, window not 0 or >= 2, tail negative, tail above 1 and not below window.
  TPrefillWindowFault = (pwfNone, pwfWindowRange, pwfTailRange,
    pwfTailNotBelowWindow);

  TChatOptions = record
    GrammarFile: string;         // --grammar FILE: GBNF grammar every reply has
                                 // to follow ('' = none)
    ModelDir: string;
    LoRAAdapterDir: string;      // HF PEFT LoRA adapter merged into the
                                 // weights as they load ('' = none)
    OmitLMHead: boolean;         // build ends at the final norm: hidden
                                 // states only, no logits (decision heads)
    WeightMode: TChatWeightMode; // --fp32 / --int8 (default) / --int4
    LowMemory: boolean;          // true (default) = low-memory forward path
                                 // (drops the concatenated weight cache);
                                 // independent of trainability
    CtxLen: integer;             // pSeqLen (0 = the model's full context)
    MaxNewTokens: integer;
    Temperature: TNeuralFloat;   // 1.0 = off
    TopK: integer;               // 0 = off
    WeightedTopK: boolean;       // true = weighted (HF) top-k, false = uniform
    TopP: TNeuralFloat;          // 0 = off
    MinP: TNeuralFloat;          // 0 = off
    RepetitionPenalty: TNeuralFloat; // 1.0 = off
    FrequencyPenalty: TNeuralFloat;  // 0 = off
    PresencePenalty: TNeuralFloat;   // 0 = off
    Greedy: boolean;             // --greedy: deterministic argmax - no sampler,
                                 // no temperature, no penalties. Hard override:
                                 // beats explicit sampling flags AND the model's
                                 // generation_config.json (CPU/GPU parity and
                                 // debugging mode)
    // "Explicitly set on the command line" trackers. ApplySamplingDefaults
    // fills a parameter from generation_config.json (or the built-in fallback)
    // only when its flag was NOT given: CLI > generation_config > fallback.
    TemperatureSet: boolean;
    TopKSet: boolean;
    TopPSet: boolean;
    MinPSet: boolean;
    RepPenaltySet: boolean;
    Seed: integer;               // < 0 = Randomize
    FormatName: string;          // '' = autodetect
    // How much reasoning the chat template asks for. Only the formats with a
    // reasoning control react (FormatHasReasoningControl): Qwen3.8 to every
    // value, Qwen3.5/3.6 and Gemma 4 to thinking on/off (reOff = off).
    // reDefault (the default) is each template's HF default: xhigh for Qwen,
    // off for Gemma 4 (ResolveReasoningEffort).
    ReasoningEffort: TChatReasoningEffort;
    // Control-token text inside messages is encoded as ordinary text
    // (TChatTemplateOptions.PlainTextContent). No flag: a host sets it when
    // messages carry text the user did not write. The marker of an attachment
    // then has to be in LeadingTokens of its message, not in the content.
    PlainTextContent: boolean;
    SystemPrompt: string;
    Prompt: string;              // ChatTerminal only: -p "text" runs this one
                                 // prompt and exits instead of opening the REPL
                                 // (single turn, no interactive input)
    SelfTest: boolean;
    ShowHelp: boolean;
    Stats: boolean;              // per-turn timing to stderr (TTFT, tok/s)
    Profile: boolean;            // per-layer-class forward timing to stderr after
                                 // each turn, prefill and decode reported apart;
                                 // for picking the next layer class to optimize
    ProfileSync: boolean;        // --profile-sync: --profile with LayerProfiling
                                 // on (the queue drained after every layer) and
                                 // the per-group report (linears by shape)
    NoCacheReuse: boolean;      // force full re-prefill every turn (A/B + debug)
    CacheCheckpoints: integer;   // --cache-checkpoints N: hybrid/recurrent nets
                                 // keep up to N recurrent-state checkpoints to
                                 // resume a prompt from. -1 = not given
                                 // (LoadModel picks 16 under OpenCL, 8 on the
                                 // CPU); 0 = off (full re-prefill); 1 and
                                 // above 2048 are errors
    KVSlots: integer;            // --kv-slots N: saved conversation slots
                                 // (0 = off; at most 64). -1 = not given:
                                 // LoadModel uses DefaultKVSlots
    DefaultKVSlots: integer;     // slots when --kv-slots is not given (0 =
                                 // off; ParseChatServerArgs sets 4)
    KVInt8: boolean;             // int8-quantized KV cache (~1/4 the KV RAM at
                                 // long context; logits not bit-exact). Follows
                                 // the weight mode (on with int8 weights, off
                                 // with --fp32) unless --kv-int8/--kv-fp32
                                 // picks explicitly - identical CPU/GPU.
    KVInt8Set: boolean;          // --kv-int8/--kv-fp32 given: skip the
                                 // follow-the-weights default
    Serial: boolean;             // serial layer loop; default is the parallel
                                 // layer-graph scheduler (ComputeParallel).
                                 // The parallel path also enables intra-layer
                                 // threading (big conv/linear layers split
                                 // across the pool); --serial disables both.
    MaxThreads: integer;         // cap on scheduler worker threads
                                 // (TNNet.MaxThreadNum); 0 = all CPU threads.
                                 // The pool is Min(MaxThreads, cpu count), and
                                 // per-layer chunk counts follow it
    NoFusedAttn: boolean;        // --no-fused-attn: build per-head attention
                                 // (SplitChannels/SDPA/DeepConcat) instead of
                                 // the fused TNNetFusedSDPA layer. Bit-identical
                                 // output; a performance A/B knob only.
    Mamba2FullWidthNorm: boolean; // --mamba2-full-width-norm: the
                                 // pMamba2FullWidthNorm of BuildFromPretrained
    Gpu: boolean;                // offload conv/linear matmuls via OpenCL
    GpuPlatform: integer;        // OpenCL platform index (default 0)
    GpuDevice: integer;          // OpenCL device index within the platform (0)
    GpuSharedKernel: boolean;    // one net-wide OpenCL program/kernel cache
                                 // shared by every layer (DEFAULT). False gives
                                 // each layer its own kernel handles and command
                                 // queue - measurably slower here, kept as an
                                 // A/B knob for drivers that dislike sharing
    // --experimental-fp16 (needs --gpu): the OpenCL matmuls read activations as half
    // (TNNet.OpenCLFP16); logits are not bit-exact, the speed effect depends on the device.
    ExperimentalFP16: boolean;
    // --int8-input (TNNet.EnableInt8Input): on the CPU, linears and MoE expert banks with int8
    // weights multiply int8 input codes, one scale per token. Not bit-exact; no effect on OpenCL.
    Int8Input: boolean;
    PrefillWindow: integer;      // --prefill-window N: prefill the prompt N
                                 // tokens per forward on a width-N twin of
                                 // the net that borrows its weights (the
                                 // twin costs its activations; a model type
                                 // PretrainedModelTypeCanBuildWeightTwin
                                 // refuses falls back to a full second
                                 // build); 0 = one token per forward
    PrefillWindowSet: boolean;   // --prefill-window was typed (ParseArgs);
                                 // false = csDefaultPrefillWindow, which
                                 // LoadModel turns off where it cannot apply
    PrefillTailWindow: integer;  // --prefill-tail-window T: a second, width-T
                                 // twin feeds the leftover of the width-N
                                 // windows T tokens per forward. 0 = auto
                                 // (csDefaultPrefillTailWindow), 1 = none;
                                 // LoadModel resolves it (1 when no tail
                                 // twin was built)
    ImageSoftTokens: integer;    // --image-tokens N: soft tokens per attached
                                 // image. Gemma 4: 70, 140, 280, 560 or 1120;
                                 // Qwen3.5: at most N rows per image. 0 = the
                                 // checkpoint's own setting. LoadModel and
                                 // ChatReply refuse a value the family rejects
    NoVision: boolean;           // --no-vision: no image attachments, a
                                 // multimodal checkpoint loads text-only
    Host: string;              // ChatServer only: HTTP listen address
    Port: integer;               // ChatServer only: HTTP listen port
    ErrorMsg: string;
  end;

  // Sampling-relevant fields of a HuggingFace generation_config.json, each
  // with a presence flag (an absent field must not override anything).
  // Filled by ReadGenerationConfig or ReadGGUFChatSettings, consumed by
  // ApplySamplingDefaults.
  TGenConfigDefaults = record
    Found: boolean;              // file existed and parsed
    HasDoSample: boolean;        DoSample: boolean;
    HasTemperature: boolean;     Temperature: TNeuralFloat;
    HasTopP: boolean;            TopP: TNeuralFloat;
    HasTopK: boolean;            TopK: integer;
    HasRepetitionPenalty: boolean; RepetitionPenalty: TNeuralFloat;
  end;

  // What LoadModel reads from a .gguf checkpoint file in place of the JSON
  // files of a model directory. Filled by ReadGGUFChatSettings.
  TGGUFChatSettings = record
    Architecture: string;        // Config.ModelType: llama, qwen2, qwen3, gemma, gemma2, gemma3_text, olmo2, phi3, granite
    ContextLength: integer;      // <arch>.context_length
    ChatTemplate: string;        // tokenizer.chat_template ('' when absent)
    GenCfg: TGenConfigDefaults;  // general.sampling.*; Found = false if none
    MatrixGGMLTypes: array of integer; // distinct ggml dtypes of the 2-D tensors
    MatrixCounts: array of integer;    // 2-D tensors per MatrixGGMLTypes entry
    VectorCount: integer;        // 1-D tensors (norm gains, biases)
  end;

  // Text sinks. OnToken carries streamed reply text (print it live, or
  // accumulate it); OnNotice carries one informational/status LINE at a
  // time, without a trailing newline (load progress, [bracketed] notices).
  TChatTextEvent = procedure(const S: string) of object;
  TChatNotifyEvent = procedure() of object;

  // A picture or a sound clip attached to a prompt of a Gemma 4 / MedGemma 2
  // checkpoint, or a picture on a Qwen3.5 checkpoint. Data is an RGB image (W,H,3) in 0..255
  // (LoadImageFromFileIntoVolume) or mono samples (N,1,1) at 16 kHz
  // (LoadWavResampledToVolume); the caller owns it and keeps it alive for the
  // call. In the messages each attachment is its marker
  // (ChatAttachmentMarker: '<|image|>' / '<|audio|>') where the HF content
  // list has its item, the attachments listed in prompt order. A host that
  // cannot trust the text of its messages puts MMConfig.ImagePlaceholderText
  // into TChatMessage.LeadingTokens instead, one per picture of the message.
  TChatAttachmentKind = (cakImage, cakAudio);

  // A picture whose pixels the engine asks for only when it encodes them, not
  // while it still holds the soft tokens. The caller owns it like Data.
  // Coded by Claude (AI).
  TChatImageSource = class
  public
    Width, Height: integer;
    // Equal for equal pictures only: ChatContentHash of the picture file.
    ContentHash: UInt64;
    // The (Width, Height, 3) pixels as Data has them; the engine frees them.
    function CreatePixels(): TNNetVolume; virtual; abstract;
  end;

  TChatAttachment = record
    Kind: TChatAttachmentKind;
    Data: TNNetVolume;
    ImageSource: TChatImageSource; // an image without Data; nil: Data has it
  end;
  TChatAttachments = array of TChatAttachment;

  // The checkpoint family whose towers serve the attachments.
  TChatAttachmentFamily = (cafNone, cafGemma4, cafQwen3VL);

  // Token ids of the attachment framing, from the loaded config; -1 = none.
  // A placeholder becomes Begin, one row per soft token, End; a prompt window
  // holds OverrideRowId at a row whose embedding a soft token replaces.
  TChatAttachmentTokenIds = record
    ImagePlaceholder, ImageBegin, ImageEnd: integer;
    AudioPlaceholder, AudioBegin, AudioEnd: integer;
    VideoPlaceholder: integer;
    OverrideRowId: integer;
  end;

  // The attachment side of a checkpoint folder (ReadChatAttachmentConfig).
  TChatAttachmentConfig = record
    Family: TChatAttachmentFamily;
    HasVision, HasAudio: boolean;
    TokenIds: TChatAttachmentTokenIds;
    // The text the tokenizer encodes to TokenIds.ImagePlaceholder; a message
    // marker ChatAttachmentMarker(cakImage) is rewritten to it before encoding.
    ImagePlaceholderText: string;
    WeightsFile: string;         // the checkpoint the towers load from
    Gemma4: TGemma4MultimodalConfig;               // cafGemma4
    Qwen3VL: TQwen3VLConfig;                       // cafQwen3VL
    Qwen3VLProcessor: TQwen3VLImageProcessorConfig; // cafQwen3VL
  end;

  // One attachment of the call in progress: its placeholder count, the key
  // of its content, its tower input, and its soft tokens once encoded.
  TChatSoftSource = record
    Kind: TChatAttachmentKind;
    Key: UInt64;                 // hash of the content (and the image size
                                 // settings: budget or pixel limits)
    Count: integer;              // soft tokens = placeholder rows
    Data: TNNetVolume;           // the attachment's data (the caller's)
    ImageSource: TChatImageSource; // of the attachment, instead of Data
    ImageSoftTokenBudget: integer; // images: soft tokens at most (Gemma 4: the
                                 // budget; Qwen3.5: --image-tokens, 0 = none)
    // Qwen3.5: the merged patch grid (image_grid_thw H and W over the merge
    // size); 0 x 0 otherwise.
    MergedGridH, MergedGridW: integer;
    Mel: TNNetVolume;            // owned: audio log-mel (Gemma4AudioLogMel)
    Mask: TNeuralBooleanArray;
    Tokens: TNNetVolume;         // owned: the soft tokens, nil until a prefill
                                 // window needs one of them
  end;

  // The settings that size the soft tokens of an attachment, part of its key.
  TChatSizeSettings = array of Int64;

  // The encoded soft tokens (owned) of the attachment whose key is Key.
  TChatRetainedSoftTokens = record
    Key: UInt64;
    Tokens: TNNetVolume;
  end;

  { TChatEngine }


  { TChatGrammarProcessor }
  // Last link of the logits-processor chain under --grammar: leaves only tokens
  // the GBNF grammar accepts next, over the vocabulary of a HF tokenizer.
  // Checking a token runs its characters through a copy of the grammar machine,
  // and inside free text ([^<>]+) nearly the whole vocabulary is legal, so a
  // full scan costs far more than the model's own forward. ProcessRow checks the
  // csChatGrammarCandidates most probable tokens first and samples among the
  // legal ones; it scans the vocabulary only when none of them is legal, which
  // happens where the grammar imposes its text - there the first byte alone
  // rejects nearly every token.
  // Coded by Claude (AI).
  TChatGrammarProcessor = class(TNNetLogitsProcessor)
    private
      FGrammar: TNNetGrammar;
      FMachine: TNNetGrammarMachine;
      FProbe: TNNetGrammarMachine;
      FText: array of string;      // surface bytes per id; '' = never allowed
      FStopIds: TNeuralIntegerArray;
      FFirstOK: array[0..255] of boolean;
      function IsStop(TokenId: integer): boolean;
      function TextAllowed(TokenId: integer): boolean;
    public
      // Raises EAssertionFailed on a malformed grammar. MaxActiveCount: see
      // TNNetGrammarMachine.
      constructor Create(const GBNFText: string; ATokenizer: TNeuralHFTokenizer;
        const AStopIds: array of integer; MaxActiveCount: integer = 0);
      destructor Destroy(); override;
      procedure Reset(const PromptTokens: array of integer); override;
      procedure ProcessRow(Row: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      property Machine: TNNetGrammarMachine read FMachine;
  end;

  // An OpenCL call failed while the nets computed: the text would be wrong, so
  // the reply ends before it. No ENeuralChatError: the request was fine.
  EChatOpenCLFailure = class(Exception);

  TChatEngine = class(TObject)
  public
    // Resolved launch options: LoadModel's copy of the options it was given,
    // after ctx defaulting, GPU fallbacks and ApplySamplingDefaults. The
    // baseline a server overlays per-request parameters onto.
    Opt: TChatOptions;
    NN: TNNet;
    Session: TNNetStreamingDecoder;
    // --prefill-window N: a width-N twin of NN with its own session. Whole
    // windows of the prompt go through WindowSession, what they leave over
    // goes through the width-T tail twin (TailSession), and FeedPrefillLadder
    // carries the state to Session before the single steps and the decode
    // loop. All nil when the option is 0 (the tail trio also when no tail
    // twin was built). WindowIn / TailIn are the (N,1,1) / (T,1,1) windows of
    // ids.
    WindowNN: TNNet;
    WindowSession: TNNetStreamingDecoder;
    WindowIn: TNNetVolume;
    TailNN: TNNet;
    TailSession: TNNetStreamingDecoder;
    TailIn: TNNetVolume;
    // The one snapshot SwitchTo and FeedPrefillLadder capture into
    // (SnapshotInto reuses its volumes), allocated with the twins; nil
    // without them.
    TransferSnap: TNNetDecoderSessionSnapshot;
    // True when WindowNN borrows NN's weights (BuildFromPretrained with
    // pWeightOwner: the checkpoint is read once and the twin holds no weight
    // storage); false on the fallback, a full second build.
    WindowBorrowsWeights: boolean;
    ActiveSession: TNNetStreamingDecoder; // the session holding the live state
    Tokenizer: TNeuralHFTokenizer;
    Grammar: TChatGrammarProcessor;   // --grammar; nil without it
    ChatFormat: TNeuralChatFormat;
    ChatTemplate: string;        // the checkpoint's own chat template, also
                                 // under --format; '' when it has none
    RawMode: boolean;            // FormatName 'raw': no chat template at all
    GenCfg: TGenConfigDefaults;  // generation_config.json or GGUF metadata
    ReuseOK: boolean;            // KV-cache reuse sound for this architecture?
    // Cache checkpoints, the hybrid/recurrent counterpart of ReuseOK. A
    // recurrent layer's state has no per-position history to truncate, so a
    // hybrid resumes a prompt from a CHECKPOINT: the recurrent half of the
    // session state captured at a known fed position
    // (TNNetDecoderStateCheckpoint; no attention K/V, Session.TruncateTo
    // rewinds that half in place). Resuming at the checkpoint's position is
    // bit-identical to a full re-prefill. The store holds up to
    // Opt.CacheCheckpoints of them, sized once in LoadModel so that a capture
    // allocates nothing; Position 0 marks a free entry. CaptureCheckpoint runs
    // at the end of the system prompt and of the last user message (the last
    // prefill window end at or below each under a windowed prefill), of the
    // prompt and of the reply, so one turn adds at most four. Thinking
    // templates re-render the previous reply, so the next prompt diverges
    // inside the generation prompt and resumes at the last-user end. A
    // checkpoint belongs to the token sequence it was captured on
    // (CheckpointInfo), so checkpoints of other conversations stay held;
    // DeleteTheLongestUnusedCheckpoint frees one only when a capture finds
    // the store full. Under OpenCL every entry lives in OpenCL memory (a
    // capture is a copy between resident buffers), else in host RAM:
    // Checkpoints[0].Bytes() / OpenCLBytes() say how much.
    StateReuseOK: boolean;       // checkpoint resume sound for this architecture?
    Checkpoints: array of TNNetDecoderStateCheckpoint; // owned; empty when off
    CheckpointInfo: array of TCacheCheckpointInfo; // per slot of Checkpoints
    CandidateOrder: array of integer; // MatchPromptAgainstCache's candidates
                                 // by Position (a checkpoint slot, or -1-n for
                                 // resume point n of the conversation slots),
                                 // sized with both stores
    CheckpointOnTwins: boolean;  // the twins' captures are legal (they share
                                 // NN's OpenCL context, or OpenCL is off)
    CurrentTurn: integer;        // GenerateFromIds calls so far (the turn
                                 // the eviction order counts)
    // Conversation slots (--kv-slots N): other conversations kept whole (the
    // session snapshot in host RAM), so a prompt can resume one after other
    // conversations ran. A request whose prompt leaves the cached
    // conversation saves it first (SaveLiveConversation) with its resume
    // points; a prompt that starts with a point's ids resumes there when that
    // is deeper than the live cache or a checkpoint. Same eviction rule as
    // the checkpoints.
    KVSlots: array of TConversationSlot; // empty when off
    KVSlotSaves: integer;        // conversations saved into a slot so far
    // The cached conversation's resume points (Position 0 = not held), kept
    // while KVSlots is not empty, and its recurrent state at the last-user
    // point (nil without recurrent layers). SaveLiveConversation copies them
    // into a slot.
    LivePoints: TCacheResumePoints;
    LiveUserState: TNNetDecoderStateCheckpoint;
    SeqLen, VocabSize: integer;
    MarkerIds: TNeuralIntegerArray;   // end-of-turn stop sequence (token ids)
    CachedTokens: TNeuralIntegerArray; // token ids resident in the KV cache
    ModelType: string;           // config.json model_type, a .gguf's
                                 // general.architecture ('unknown' if none)
    ContextFull: boolean;        // last GenerateFromIds hit the context limit
                                 // (empty reply; the host may want to error)
    // Bookkeeping from the last GenerateFromIds call, for hosts that report
    // usage (the OpenAI response shape): prompt/completion token counts and
    // why decoding stopped ('stop' = EOS or end-of-turn marker, 'length' =
    // the MaxNewTokens cap or the context window).
    LastPromptTokens: integer;
    LastCompletionTokens: integer;
    LastFinishReason: string;
    LastReusedTokens: integer;   // prompt tokens the last call resumed from
                                 // the cache or a checkpoint (the (reused K)
                                 // of --stats)
    LastPrefixTokens: integer;   // token ids the last call's prompt shared
                                 // with CachedTokens before any capping or
                                 // checkpoint choice (the (prefix P of ...))
    LastCachedTokens: integer;   // Length(CachedTokens) when the last call
                                 // started (the (... of C cached))
    LastPrefillTokens: integer;  // prompt tokens the last call fed
    LastResumeRoute: TChatResumeRoute; // where the last call resumed from
    LastPrefillWindows: integer; // whole windows the last call (a reply or
                                 // a decision prefix or branch) fed through
                                 // WindowSession (0 without --prefill-window)
    LastPrefillTailWindows: integer; // whole windows the last call fed
                                 // through TailSession (0 without a tail twin)
    LastProfileReport: string;   // the --profile text the last call printed
    // --profile-sync: the group of each layer of NN / WindowNN / TailNN for
    // LayerGroupTimingReport (LinearShapeGroupNames), set by LoadModel.
    NNGroupNames, WindowGroupNames, TailGroupNames: TStringArray;
    LastPrefillMs: QWord;        // the last call's prefill and TTFT, the
    LastTTFTMs: QWord;           // --stats values (0 when nothing was produced)
    LastDecodeMs: QWord;         // the last call's decode after the first
    LastDecodeTokens: integer;   // token: its time and token count (the
                                 // --stats decode tok/s; 0 below 2 tokens)
    // Tokenizer time of the last call, in MICROSECONDS (ChatClockMicroseconds;
    // these spans are often below a millisecond). Set by ChatReply after its
    // GenerateFromIds returns; a direct GenerateFromIds call leaves them 0.
    LastEncodeUs: Int64;         // EncodeChat of the whole message list (chat
    LastEncodeTokens: integer;   // template + encode) and the ids it made
    LastBoundaryEncodeUs: Int64; // the message-boundary counts (prefixes of
                                 // the list encoded again; 0 when no
                                 // checkpoint or slot route needs them)
    LastDetokenizeUs: Int64;     // GenerateFromIds: the Tokenizer.Decode /
                                 // DecodeCount calls that turn the reply's ids
                                 // into text, the per-step streaming pieces
                                 // plus the final whole-reply decode (not the
                                 // OnToken host time); any call sets it
    // Attachments (Gemma 4 / MedGemma 2, model_type "gemma4" with a
    // vision_config or an audio_config; Qwen3.5, model_type "qwen3_5" or
    // "qwen3_5_moe" with a vision_config: images only). In the prompt cache every
    // placeholder row is a negative key id derived from its attachment's
    // content, so the cache, the checkpoints and the conversation slots match
    // a picture by what it shows, never by its placeholder id alone; the
    // prefill feeds the pad id there and writes the soft tokens over its
    // embedding row. A tower loads, and an attachment is preprocessed and
    // encoded, only when a prefill window reaches one of its rows: an image
    // inside the reused prefix costs its hash only (a clip, its log-mel too).
    // The engine keeps the soft tokens of the attachments CachedTokens holds.
    HasMM: boolean;              // the checkpoint has a vision or audio tower
    MMMarkersOK: boolean;        // the tokenizer encodes each marker to its
                                 // placeholder id (ChatReply with attachments)
    MMConfig: TChatAttachmentConfig;
    LastEncodedAttachments: integer; // attachments the last call encoded
    LastAttachmentMs: double;    // and the time spent (towers loaded included)
    // Lifetime totals over every GenerateFromIds call of this engine, for a
    // host that reports usage for as long as it runs (the [stats] totals
    // lines). Input = prompt tokens and the prefill time; cached = the part
    // of the prompt the KV-cache/checkpoint reuse skipped; output = reply
    // tokens and the time from the end of prefill to the end of decode.
    TotalInputTokens: Int64;
    TotalCachedInputTokens: Int64;
    TotalInputMs: double;
    TotalOutputTokens: Int64;
    TotalOutputMs: double;
    CheckpointResumes: TCacheCheckpointKindCounts; // resumes per capture kind
    Loaded: boolean;
    {$IFDEF OpenCL}
    GpuCL: TEasyOpenCL;          // platform/device handle for OpenCL offload
    {$ENDIF}
    // Why a load with Opt.Gpu runs on the CPU, or why OpenCL stopped a reply
    // (Loaded is false then); '' when neither happened.
    OpenCLProblem: string;
    OnToken: TChatTextEvent;
    OnNotice: TChatTextEvent;
    // Fired once per successful GenerateFromIds, after the last OnToken and
    // BEFORE the --stats/--profile stderr reports: the moment a terminal
    // frontend should terminate the streamed reply line (the pre-engine
    // ChatTerminal printed its newline exactly here). Not fired on the
    // context-full/empty-prompt early exits. A server leaves it nil.
    OnReplyDone: TChatNotifyEvent;
    // Fired once per sampled token (EOS and end-of-turn included), before the
    // token's text reaches OnToken. A host may raise from it to cancel the
    // call; the engine then resets its live state.
    OnDecodeStep: TChatNotifyEvent;
    // Fired before each prefill forward of FeedPrefillLadder (one window of
    // prompt ids, or one id). A host may raise from it to cancel the call;
    // the engine then resets its live state.
    OnPrefillStep: TChatNotifyEvent;
    constructor Create();
    destructor Destroy(); override;
    // Attachments whose encoded soft tokens the engine keeps.
    function RetainedAttachmentCount(): integer;
    // Loads tokenizer + model + KV-cache session from AOpt.ModelDir (a model
    // directory or a .gguf checkpoint file) and resolves the sampling
    // defaults into Opt. Emits progress through OnNotice. False + ErrorMsg on
    // a hard error (no tokenizer, unknown --format name). Call once.
    // When the GPU cannot take the model or run its first step, a notice says
    // so and the model is loaded again as with Opt.Gpu = false.
    function LoadModel(const AOpt: TChatOptions; out ErrorMsg: string): boolean;
    // The single tokens that end a reply; empty when only a token sequence does.
    function GrammarStopIds(): TNeuralIntegerArray;
    // A processor (the caller owns it) for Grammar that holds replies to GBNFText
    // with bounded work per token. Raises on a bad grammar or without stop ids.
    function CreateGrammarProcessor(const GBNFText: string): TChatGrammarProcessor;
    // One assistant reply from an assembled message list: renders the chat
    // template, encodes, generates. Raises ENeuralChatError on a template
    // error or a refused prompt (CheckQwen3VLMessageText), state untouched.
    // Every call that runs the nets raises EChatOpenCLFailure when an OpenCL
    // call fails meanwhile; the model must then be loaded again.
    function ChatReply(const Msgs: TChatMessages;
      const GenOpt: TChatOptions): string; overload;
    // The same with pictures and sound clips: Attachments in the order their
    // markers (ChatAttachmentMarker) appear in the rendered prompt. Needs
    // HasMM and MMMarkersOK; raises ENeuralChatError when the markers and the
    // attachments do not pair up.
    function ChatReply(const Msgs: TChatMessages;
      const Attachments: array of TChatAttachment;
      const GenOpt: TChatOptions): string; overload;
    // GenerateFromIds for a prompt with attachments: PromptIds holds ONE
    // placeholder id (MMConfig.TokenIds.ImagePlaceholder / AudioPlaceholder)
    // per attachment, in order, which becomes begin marker, one row per soft
    // token, end marker (the processor's expansion); the boundary counts are
    // in the ids as given. No attachments = GenerateFromIds.
    function GenerateFromIdsWithAttachments(const PromptIds: TNeuralIntegerArray;
      const Attachments: array of TChatAttachment; const GenOpt: TChatOptions;
      SystemPromptTokenCount: integer = 0; LastUserTokenCount: integer = 0;
      AllButLastTwoTokenCount: integer = 0;
      FirstHalfTokenCount: integer = 0): string;
    // Prompt ids that an image of Width x Height pixels takes, the two marks
    // around its rows included; raises when the checkpoint cannot take it.
    function ImagePromptTokens(Width, Height: integer;
      const GenOpt: TChatOptions): integer;
    // One reply from PromptIds sampled with GenOpt; the counts are where the
    // system, last user, Msgs[0..High-2], Msgs[0..High div 2] end (0 = unknown).
    function GenerateFromIds(const PromptIds: TNeuralIntegerArray;
      const GenOpt: TChatOptions; SystemPromptTokenCount: integer = 0;
      LastUserTokenCount: integer = 0; AllButLastTwoTokenCount: integer = 0;
      FirstHalfTokenCount: integer = 0): string;
    // Ids of Msgs' leading system message rendered alone, when they are a
    // proper prefix of PromptIds; else 0 (no system message, or no clean cut).
    function CountSystemPromptTokens(const Msgs: TChatMessages;
      const PromptIds: TNeuralIntegerArray;
      const GenOpt: TChatOptions): integer;
    // Ids of Msgs (ending with a user message) rendered without the generation
    // prompt, when they are a proper prefix of PromptIds; else 0.
    function CountLastUserTokens(const Msgs: TChatMessages;
      const PromptIds: TNeuralIntegerArray;
      const GenOpt: TChatOptions): integer;
    // Ids PromptIds shares with Msgs[0..LastMessagePos] rendered alone (a
    // thinking template re-renders a trailing assistant message); 0 = none.
    function CountMessagePrefixTokens(const Msgs: TChatMessages;
      LastMessagePos: integer; const PromptIds: TNeuralIntegerArray;
      const GenOpt: TChatOptions): integer;
    // Decision scoring: feeds PrefixIds from an empty session and keeps their
    // state for ScoreDecisionBranch. Afterwards CachedTokens = PrefixIds.
    procedure PrefillDecisionPrefix(const PrefixIds: TNeuralIntegerArray);
    // Feeds BranchIds (not empty) after the prefix: Logits = the last id's logits,
    // Hidden row k = the final hidden state at HiddenPositions[k] (nil = skip).
    procedure ScoreDecisionBranch(const BranchIds,
      HiddenPositions: TNeuralIntegerArray; Logits, Hidden: TNNetVolume);
  private
    // Bytes of an unfinished UTF-8 sequence EmitToken is holding until the
    // token that completes it arrives (a codepoint can straddle two tokens).
    PendingUtf8: string;
    // Msgs[0..LastMessagePos] rendered without the generation prompt; false
    // in raw mode, out of range, or when the template refuses the prefix.
    function RenderMessagePrefix(const Msgs: TChatMessages;
      LastMessagePos: integer; const GenOpt: TChatOptions;
      out PrefixIds: TNeuralIntegerArray): boolean;
    procedure Notice(const S: string);
    // LoadModel without the second load: raises EChatOpenCLLoadError when the
    // nets could not be put on the GPU.
    function LoadModelOnce(const AOpt: TChatOptions;
      out ErrorMsg: string): boolean;
    // Frees all that LoadModelOnce and the calls after it made.
    procedure FreeLoadedModel();
    procedure EmitToken(const S: string);
    // Emits U+FFFD for anything still held in PendingUtf8 at reply end.
    procedure FlushPendingUtf8();
    // Cache checkpoints (see the Checkpoints field).
    // One pass: LivePrefix = common prefix with CachedTokens; the deepest
    // matching checkpoint (attention: <= LivePrefix) and slot point, or -1.
    procedure MatchPromptAgainstCache(const PromptIds: TNeuralIntegerArray;
      out LivePrefix, ResumeSlot, ResumeKVSlot: integer;
      out ResumeKVPoint: TConversationSlotPoint);
    // Frees the checkpoint unused for the most turns (the shallowest on a
    // tie) and returns its slot. The store must be full.
    function DeleteTheLongestUnusedCheckpoint(): integer;
    // Same rule over the conversation slots, never freeing ExcludeSlot;
    // returns the freed slot, or -1 when only ExcludeSlot is held.
    function DeleteTheLongestUnusedKVSlot(ExcludeSlot: integer): integer;
    // Saves Session's state (the cached conversation) and LivePoints into a
    // slot unless one holds it already; never evicts ExcludeSlot.
    procedure SaveLiveConversation(ExcludeSlot: integer);
    procedure FreeKVSlots();
    // Drops the live points past Limit (all with Limit 0); the ones kept still
    // describe the ids the next prompt shares with the cached conversation.
    procedure KeepLivePointsUpTo(Limit: integer);
    procedure ClearLivePoints();
    // Bytes the conversation slots and LiveUserState hold, host and OpenCL.
    procedure KVSlotBytes(out HostBytes, OpenCLBytes: int64);
    // Checkpoints held, their count per kind, and the bytes the whole store
    // holds (every entry is allocated at load), host and OpenCL.
    procedure CheckpointStoreStats(out Stored: integer;
      out KindCounts: TCacheCheckpointKindCounts;
      out HostBytes, OpenCLBytes: int64);
    // Copies Src's recurrent state into Dst through Session's, which it
    // overwrites: call only before the resume route is applied, never on ReuseOK.
    procedure CopyStateCheckpoint(Src, Dst: TNNetDecoderStateCheckpoint);
    // Copies ASession's recurrent state at FedPos, PrefixHash being the hash
    // of Tokens[0..FedPos-1]; an already-held one is marked used, kind raised.
    procedure CaptureCheckpoint(ASession: TNNetStreamingDecoder;
      const Tokens: TNeuralIntegerArray; FedPos: integer; PrefixHash: UInt64;
      Kind: TCacheCheckpointKind);
    procedure FreeCheckpoints();
    // Moves the live state from ActiveSession into Target (snapshot, restore)
    // and makes Target the active session. No-op when Target is active.
    procedure SwitchTo(Target: TNNetStreamingDecoder);
    // The prefill ladder for TokenCount ids: window widths, whole-window
    // counts, and the session that steps first.
    function PlanPrefillLadder(TokenCount: integer; out WindowLen, WindowCount,
      TailLen, TailCount: integer): TNNetStreamingDecoder;
    // Feeds Tokens[FromPos..ToPos-1] (never padded, stopping at the LM-head
    // input) down the ladder from ActiveSession's state; ends in Session.
    procedure FeedPrefillLadder(const Tokens: TNeuralIntegerArray;
      FromPos, ToPos: integer; InV: TNNetVolume; OnFed: TNNetPrefillFedEvent;
      out WindowsFed, TailWindowsFed: integer);
    // Empties CachedTokens and the live points and resets every session, so
    // the next call prefills in full: the cleanup after a failed call.
    procedure ResetLiveState();
    // Starts the public method Caller: raises unless a model is loaded.
    procedure BeginCall(const Caller: string);
    // Raises EChatOpenCLFailure when an OpenCL call failed since BeginCall:
    // what the nets computed since then is wrong.
    procedure CheckOpenCLStep();
  private
    // The ids PrefillDecisionPrefix fed, and their recurrent state (owned;
    // nil without recurrent layers or before the first prefix).
    DecisionPrefixIds: TNeuralIntegerArray;
    DecisionPrefixState: TNNetDecoderStateCheckpoint;
    // Attachments: the checkpoint the towers load from, the towers (loaded
    // at first use, kept), and the call in progress - its sources and, per
    // prompt position, the source (-1 = none) and soft-token row.
    VisionTower: TGemma4VisionTower;
    Qwen3VLVisionTower: TQwen3VLVisionTower;
    AudioTower: TGemma4AudioTower;
    SoftSources: array of TChatSoftSource;
    SoftSourceOf, SoftRowOf: TNeuralIntegerArray;
    // Across calls: the soft tokens of attachments CachedTokens holds.
    RetainedSoftTokens: array of TChatRetainedSoftTokens;
    // Qwen3.5 images: the (T, H, W) rope positions of the prompt rows of the
    // call in progress, row + RopeDelta after them; empty = the row index.
    RopeT, RopeH, RopeW: TNeuralIntegerArray;
    RopeDelta: integer;
    // Fills RopeT/H/W and RopeDelta for PromptIds (expanded, ending in text)
    // from the merged grids of the image SoftSources.
    procedure BuildRopePositions(const PromptIds: TNeuralIntegerArray);
    // Steps ASession over InV, whose rows are rows FirstRow.. of the sequence,
    // at their rope positions; logits only when WithLogits. CheckOpenCLStep
    // follows.
    procedure StepAtRopePositions(ASession: TNNetStreamingDecoder;
      InV: TNNetVolume; FirstRow: integer; WithLogits: boolean);
    function ReplyFromMessages(const Msgs: TChatMessages;
      const Attachments: array of TChatAttachment;
      const GenOpt: TChatOptions): string;
    // Msgs with every image marker rewritten to MMConfig.ImagePlaceholderText;
    // Msgs itself when the two are the same text or no vision tower is on.
    function MessagesWithImagePlaceholders(
      const Msgs: TChatMessages): TChatMessages;
    // Qwen3.5 with vision on: raises ENeuralChatError when the image markers do
    // not match ImageCount or, unless IsPlainText, a content has a vision token.
    procedure CheckQwen3VLMessageText(const Msgs: TChatMessages;
      ImageCount: integer; IsPlainText: boolean);
    // The placeholder texts the tokenizer must encode, for the refusals.
    function PlaceholderTextNames(): string;
    // '' when the loaded family takes --image-tokens ImageTokens, else why not.
    function ImageTokensProblem(ImageTokens: integer): string;
    // The checkpoint's Qwen3.5 processor, MaxPixels capped at ImageRowCap rows.
    function Qwen3VLImageProcessor(
      ImageRowCap: integer): TQwen3VLImageProcessorConfig;
    // Count, budget and grid of an image of Width x Height pixels, and what
    // sizes its soft tokens; raises when the checkpoint cannot take it.
    procedure SizeImageSource(Width, Height: integer;
      const GenOpt: TChatOptions; var Source: TChatSoftSource;
      out SizeSettings: TChatSizeSettings);
    // Count and key of an attachment (a clip: its log-mel too).
    procedure PrepareSoftSource(const Attachment: TChatAttachment;
      const GenOpt: TChatOptions; var Source: TChatSoftSource);
    // Source.Tokens: the retained soft tokens of its key, else the tower's.
    procedure EncodeSoftSource(var Source: TChatSoftSource);
    // Loads Qwen3VLVisionTower from MMConfig.WeightsFile.
    procedure LoadQwen3VLVisionTower();
    // Qwen3VLVisionTower on OpenCL in NN's context when NN is armed; an image
    // whose OpenCL forward fails is encoded again on the CPU, with a notice.
    procedure EncodeQwen3VLPatches(Patches: TNNetVolume; GridH, GridW: integer;
      Merged: TNNetVolume);
    procedure ClearSoftSources();
    // Keeps the soft tokens of the SoftSources and RetainedSoftTokens whose
    // first row CachedTokens holds, and frees the others.
    procedure RetainSoftTokensOfCachedTokens();
    procedure FreeRetainedSoftTokens();
    // Writes Tokens[FirstPos..FirstPos+Count-1] into InV, the pad id at the
    // attachment rows, whose soft tokens it arms on ASession's embedding;
    // returns that embedding (nil when nothing was armed). The caller clears
    // the overrides after the forward, also when it raises.
    function LoadPromptWindow(ASession: TNNetStreamingDecoder;
      InV: TNNetVolume; const Tokens: TNeuralIntegerArray;
      FirstPos, Count: integer): TNNetEmbedding;
    // PromptIds with the attachment keys back to their placeholder ids.
    function PlaceholderPromptIds(
      const PromptIds: TNeuralIntegerArray): TNeuralIntegerArray;
  {$IFDEF OpenCL}
  private
    OpenCLFailureMark: integer; // OpenCLFailureCount at BeginCall
  protected
    // The OpenCL forward of EncodeQwen3VLPatches; virtual so that a test can
    // make it fail.
    procedure EncodeQwen3VLPatchesOnOpenCL(Patches: TNNetVolume;
      GridH, GridW: integer; Merged: TNNetVolume); virtual;
    // Raises EChatOpenCLLoadError when an OpenCL call failed since
    // OpenCLFailureCount() was FailureMark.
    procedure CheckOpenCLLoad(FailureMark: integer);
    // LoadModel puts NN on the GPU part by part while it reads the checkpoint,
    // so that host memory never holds all weights. Only for FP32 weights that
    // leave host memory, and only of the Llama builder, which still loads nets
    // with experts whole. Virtual so that a test can say no.
    function LoadsNNInParts(): boolean; virtual;
    // Assigns what TNNet reads when it is armed.
    procedure SetNNOpenCLOptions(Net: TNNet);
    // NeuralImportArmLayers of such a load; Net is NN before it is assigned.
    // Raises EChatOpenCLLoadError as soon as a part fails.
    procedure ArmLoadedLayers(Net: TNNet;
      FirstLayerIdx, LastLayerIdx: integer); virtual;
    // ArmNNOnOpenCL, then CheckOpenCLLoad.
    procedure ArmNNAndCheck(FailureMark: integer);
    // The OpenCL steps of LoadModel: arm NN (after a load in parts: finish it),
    // arm the prefill twins, run the first forward. Virtual so that a test can
    // make them fail.
    procedure ArmNNOnOpenCL(); virtual;
    procedure ArmTwinsOnOpenCL(); virtual;
    // One window of every prefill rung, one step with logits and one capture
    // into each state checkpoint. The KV caches are made for the whole context
    // at the first step, and drivers may allocate a buffer at its first use:
    // afterwards a reply of any length needs no more OpenCL memory.
    procedure RunFirstOpenCLStep(); virtual;
  {$ENDIF}
  public
    // The Qwen3.5 vision tower; nil before the first image attachment.
    property QwenVisionTower: TQwen3VLVisionTower read Qwen3VLVisionTower;
  end;

// '<|image|>' / '<|audio|>': where an attachment goes in a message's content.
function ChatAttachmentMarker(Kind: TChatAttachmentKind): string;
// An attachment record.
function ChatAttachment(Kind: TChatAttachmentKind;
  Data: TNNetVolume): TChatAttachment;
// An image whose pixels ImageSource gives when they are needed.
function ChatImageAttachment(ImageSource: TChatImageSource): TChatAttachment;
// The hash of ByteCount bytes for TChatImageSource.ContentHash.
function ChatContentHash(Data: pointer; ByteCount: PtrInt): UInt64;
// The key id of soft-token row Row of an attachment whose content hashes to
// Key: negative, so it never equals a token id.
function SoftTokenKeyId(Key: UInt64; Row: integer): integer;

function DefaultChatOptions(): TChatOptions;
// 'none', 'live cache', 'checkpoint' or 'conversation slot'.
function ChatResumeRouteName(Route: TChatResumeRoute): string;
// 'System', 'FirstHalf', 'AllButLastTwo', 'LastUser', 'PromptEnd', 'ReplyEnd'.
function CacheCheckpointKindName(Kind: TCacheCheckpointKind): string;
// 'fp32' | 'int8' | 'int4', the name of the flag that selects the mode.
function ChatWeightModeName(WeightMode: TChatWeightMode): string;
// The prefill window rules that need no context length (LoadModel checks
// the window against --ctx); a tail of 0 is automatic, 1 is none.
function PrefillWindowFault(PrefillWindow,
  PrefillTailWindow: integer): TPrefillWindowFault;
function ParseArgs(Args: TStringList; var Opt: TChatOptions): boolean;
// ParseArgs plus the launch defaults of a chat server (ChatServer, WebUIServer,
// PrefillBench's server runs): conversation slots on (csChatServerDefaultKVSlots).
function ParseChatServerArgs(Args: TStringList; var Opt: TChatOptions): boolean;
// The shared block of the --help text (every option ParseArgs understands
// except the server-only --host/--port, which the server's usage adds).
procedure PrintChatOptionsHelp();
function EndOfTurnMarker(ChatFormat: TNeuralChatFormat): string;
function AssembleMessages(const SystemPrompt: string;
  const History: TChatMessages): TChatMessages;
function ArgMaxRow(Row: TNNetVolume): integer;
// LayerGroupTimingReport group of each layer of NN: 'linear <neurons>x<input
// depth>' for a TNNetPointwiseConvLinear, '' (its class name) for the rest.
function LinearShapeGroupNames(NN: TNNet): TStringArray;
function TailMatches(const Tokens: TNeuralIntegerArray; Len: integer;
  const Marker: TNeuralIntegerArray): boolean;
function CommonPrefixLen(const A, B: TNeuralIntegerArray): integer;
// The decision prefix PromptIds share: their common token prefix, capped so
// at least one token of every prompt is left for its branch. 0 when empty.
function SharedDecisionPrefixLen(const PromptIds: array of TNeuralIntegerArray): integer;
// Length(BoundaryIds) when they are a proper prefix of PromptIds, else 0 (the
// messages tokenized alone merged differently, or nothing follows).
function MessageBoundaryPrefixLen(const BoundaryIds,
  PromptIds: TNeuralIntegerArray): integer;
// Fed position of a message-boundary capture: BoundaryTokens when single steps
// reach it, else the last prefill window end at or below it; -1 when none.
function MessageBoundaryCapturePosition(BoundaryTokens, Reused, PrefillEnd,
  WindowLen, WindowCount, TailLen, TailCount: integer): integer;
// Extends a token-prefix hash by TokenId (start: csTokenPrefixHashSeed). Unkeyed,
// so not collision-resistant against crafted prompts; see TTokenPrefixGuard.
function FoldTokenIntoPrefixHash(Hash: UInt64; TokenId: integer): UInt64;
// Token-prefix hash of Tokens[0..Len-1]. The hash does not encode the length:
// callers compare Position before PrefixHash.
function TokenPrefixHash(const Tokens: TNeuralIntegerArray; Len: integer): UInt64;
// Copies the last min(Position, csTokenPrefixGuardLen) ids before Position.
procedure FillTokenPrefixGuard(const Tokens: TNeuralIntegerArray;
  Position: integer; out Guard: TTokenPrefixGuard);
// True when Tokens holds exactly Guard's ids right before Position.
function TokenPrefixGuardMatches(const Guard: TTokenPrefixGuard;
  const Tokens: TNeuralIntegerArray; Position: integer): boolean;
// Streaming helper: Pending + S with any unfinished trailing UTF-8 sequence
// held back into Pending. What is returned is always whole codepoints, so a
// client decoding every chunk on its own never sees half a character.
function TakeCompleteUtf8(var Pending: string; const S: string): string;
function ReadModelType(const ConfigFile: string): string;
function ReadConfigInt(const ConfigFile, Field: string;
  Default: integer): integer;
function ReadGenerationConfig(const FileName: string): TGenConfigDefaults;
procedure ApplySamplingDefaults(var Opt: TChatOptions;
  const Cfg: TGenConfigDefaults);
// Reads Opt.ModelDir's generation_config.json into Cfg and applies it with
// ApplySamplingDefaults: the sampling defaults LoadModel resolves.
procedure ApplyModelSamplingDefaults(var Opt: TChatOptions;
  out Cfg: TGenConfigDefaults);
// Architecture, context length, chat template, general.sampling.* and tensor
// dtype counts of a .gguf checkpoint file, read through CreateLlamaGGUFReader.
function ReadGGUFChatSettings(const GGUFFile: string): TGGUFChatSettings;
// The LoadModel notice for a .gguf: the 2-D tensor counts of the checkpoint
// file by ggml dtype, and what WeightMode does to each dtype.
function GGUFWeightDTypeNotice(const Settings: TGGUFChatSettings;
  WeightMode: TChatWeightMode): string;
// A microsecond clock for timing spans shorter than GetTickCount64's
// millisecond: CLOCK_MONOTONIC on Linux, QueryPerformanceCounter on Windows,
// gettimeofday (not monotonic) on other Unix. Only differences mean anything.
function ChatClockMicroseconds(): Int64;

// Loads an attachment file: a .wav clip (mono, resampled to 16 kHz) or an
// image in any format LoadImageFromFileIntoVolume reads (RGB 0..255). Kind
// says which; the caller owns the volume. Raises ENeuralChatError when the
// file cannot be read.
function LoadChatAttachmentFile(const FileName: string;
  out Kind: TChatAttachmentKind): TNNetVolume;
// True when the checkpoint in ModelDir has the towers and the weights file for
// attachments: Gemma 4 (pictures, sounds) or Qwen3.5 (pictures; needs
// preprocessor_config.json); false + Problem ('' when it simply has none).
// The one test of what a checkpoint takes, also for a host that asks first.
function ReadChatAttachmentConfig(const ModelDir, ModelType: string;
  out Config: TChatAttachmentConfig; out Problem: string): boolean;
// Why the vision tower of a checkpoint stays off for this load ('' = on).
function ChatVisionOffReason(NoVision: boolean): string;

const
  // U+FFFD, emitted for bytes that never completed a sequence.
  Utf8ReplacementChar = #$EF#$BF#$BD;

implementation

uses
  {$IFDEF OpenCL} neuralhostmemory, {$ENDIF}
  {$IFDEF UNIX}{$IFDEF LINUX}Linux, UnixType,{$ELSE}Unix,{$ENDIF}{$ENDIF}
  neuraldatasets, neuralaudio, neuralgguf;

{$IFDEF WINDOWS}
// Declared here instead of using the Windows unit, whose names would shadow
// SysUtils ones across this unit.
function QueryPerformanceCounter(out Count: Int64): LongBool; stdcall;
  external 'kernel32' name 'QueryPerformanceCounter';
function QueryPerformanceFrequency(out Frequency: Int64): LongBool; stdcall;
  external 'kernel32' name 'QueryPerformanceFrequency';
{$ENDIF}

function ChatClockMicroseconds(): Int64;
{$IFDEF LINUX}
var
  Spec: timespec;
begin
  clock_gettime(CLOCK_MONOTONIC, @Spec);
  Result := Int64(Spec.tv_sec) * 1000000 + Spec.tv_nsec div 1000;
end;
{$ELSE}{$IFDEF WINDOWS}
var
  Count, Frequency: Int64;
begin
  QueryPerformanceCounter(Count);
  QueryPerformanceFrequency(Frequency);
  // Seconds and remainder apart, so Count * 1000000 cannot overflow.
  Result := (Count div Frequency) * 1000000 +
    (Count mod Frequency) * 1000000 div Frequency;
end;
{$ELSE}{$IFDEF UNIX}
var
  Time: TTimeVal;
begin
  fpgettimeofday(@Time, nil);
  Result := Int64(Time.tv_sec) * 1000000 + Time.tv_usec;
end;
{$ELSE}
begin
  Result := Int64(GetTickCount64()) * 1000;
end;
{$ENDIF}{$ENDIF}{$ENDIF}

const
  // Tokens TChatGrammarProcessor checks before it scans the vocabulary.
  csChatGrammarCandidates = 64;

function ReadGrammarFile(const FileName: string): string;
var
  S: TStringList;
begin
  S := TStringList.Create();
  try
    S.LoadFromFile(FileName);
    Result := S.Text;
  finally
    S.Free;
  end;
end;

{ TChatGrammarProcessor }

constructor TChatGrammarProcessor.Create(const GBNFText: string;
  ATokenizer: TNeuralHFTokenizer; const AStopIds: array of integer;
  MaxActiveCount: integer);
var
  I, Hi: integer;
  Added: TNeuralAddedToken;
begin
  inherited Create();
  FGrammar := TNNetGrammar.Create(GBNFText);
  FMachine := TNNetGrammarMachine.Create(FGrammar, MaxActiveCount);
  FProbe := TNNetGrammarMachine.Create(FGrammar, MaxActiveCount);
  SetLength(FStopIds, Length(AStopIds));
  Hi := High(AStopIds);
  for I := 0 to Hi do FStopIds[I] := AStopIds[I];
  // The vocabulary count may leave out the added tokens, whose ids follow it.
  Hi := ATokenizer.GetVocabSize() - 1;
  for I := 0 to ATokenizer.AddedTokenCount() - 1 do
    Hi := Max(Hi, ATokenizer.GetAddedToken(I).Id);
  SetLength(FText, Hi + 1);
  for I := 0 to Hi do FText[I] := ATokenizer.DecodeToken(I);
  // Control tokens do not print as their own text.
  for I := 0 to ATokenizer.AddedTokenCount() - 1 do
  begin
    Added := ATokenizer.GetAddedToken(I);
    if (Added.Id >= 0) and (Added.Id <= Hi) then FText[Added.Id] := '';
  end;
end;

destructor TChatGrammarProcessor.Destroy();
begin
  FProbe.Free;
  FMachine.Free;
  FGrammar.Free;
  inherited Destroy();
end;

procedure TChatGrammarProcessor.Reset(const PromptTokens: array of integer);
begin
  // The grammar constrains the reply only, so the prompt is not fed to it.
  FMachine.Reset();
end;

function TChatGrammarProcessor.IsStop(TokenId: integer): boolean;
var
  I, Hi: integer;
begin
  Result := false;
  Hi := High(FStopIds);
  for I := 0 to Hi do
    if FStopIds[I] = TokenId then exit(true);
end;

// FFirstOK must match the machine's current state.
function TChatGrammarProcessor.TextAllowed(TokenId: integer): boolean;
begin
  if (TokenId > High(FText)) or (FText[TokenId] = '') then exit(false);
  if not FFirstOK[Ord(FText[TokenId][1])] then exit(false);
  if Length(FText[TokenId]) = 1 then exit(true);
  FProbe.CopyFrom(FMachine);
  Result := FProbe.FeedString(FText[TokenId]);
end;

procedure TChatGrammarProcessor.ProcessRow(Row: TNNetVolume);
var
  TopId, KeptId: array of integer;
  TopP, KeptP: array of TNeuralFloat;
  I, J, SizeM1, TopCount, KeptCount, Longest: integer;
  P, Mass: TNeuralFloat;
  AnyChar, Complete: boolean;

  procedure Keep(TokenId: integer; AP: TNeuralFloat);
  begin
    if KeptCount >= Length(KeptId) then
    begin
      SetLength(KeptId, KeptCount * 2 + 64);
      SetLength(KeptP, KeptCount * 2 + 64);
    end;
    KeptId[KeptCount] := TokenId;
    KeptP[KeptCount] := AP;
    Mass := Mass + AP;
    Inc(KeptCount);
  end;

begin
  SizeM1 := Row.Size - 1;
  KeptCount := 0;
  Mass := 0;
  SetLength(KeptId, 64);
  SetLength(KeptP, 64);
  Complete := FMachine.IsComplete();
  AnyChar := false;
  for I := 0 to 255 do
  begin
    FFirstOK[I] := FMachine.CharAllowed(Chr(I));
    AnyChar := AnyChar or FFirstOK[I];
  end;
  if AnyChar then
  begin
    // The most probable tokens, most probable first.
    SetLength(TopId, csChatGrammarCandidates);
    SetLength(TopP, csChatGrammarCandidates);
    TopCount := 0;
    for I := 0 to SizeM1 do
    begin
      P := Row.FData[I];
      if (TopCount = csChatGrammarCandidates) and (P <= TopP[TopCount - 1])
        then continue;
      if TopCount < csChatGrammarCandidates then Inc(TopCount);
      J := TopCount - 1;
      while (J > 0) and (TopP[J - 1] < P) do
      begin
        TopP[J] := TopP[J - 1];
        TopId[J] := TopId[J - 1];
        Dec(J);
      end;
      TopP[J] := P;
      TopId[J] := I;
    end;
    for I := 0 to TopCount - 1 do
    begin
      if TopP[I] <= 0 then break;
      if IsStop(TopId[I]) then
      begin
        if Complete then Keep(TopId[I], TopP[I]);
      end
      else if TextAllowed(TopId[I]) then Keep(TopId[I], TopP[I]);
    end;
    if KeptCount = 0 then
      for I := 0 to SizeM1 do
      begin
        if IsStop(I) then
        begin
          if Complete then Keep(I, Row.FData[I]);
        end
        else if TextAllowed(I) then Keep(I, Row.FData[I]);
      end;
  end;
  Row.Fill(0);
  if KeptCount = 0 then
  begin
    // The grammar is finished (or no token can continue it): end the reply.
    for I := 0 to High(FStopIds) do
      if (FStopIds[I] >= 0) and (FStopIds[I] <= SizeM1) then
      begin
        Row.FData[FStopIds[I]] := 1;
        exit;
      end;
    exit;
  end;
  if Mass > 0 then
  begin
    for I := 0 to KeptCount - 1 do Row.FData[KeptId[I]] := KeptP[I] / Mass;
    exit;
  end;
  // The softmax rounded every legal token down to zero. Imposed text reads most
  // naturally in its longest pieces.
  Longest := 0;
  for I := 1 to KeptCount - 1 do
    if (not IsStop(KeptId[I])) and
      (Length(FText[KeptId[I]]) > Length(FText[KeptId[Longest]])) then Longest := I;
  Row.FData[KeptId[Longest]] := 1;
end;

procedure TChatGrammarProcessor.Commit(TokenId: integer);
begin
  if IsStop(TokenId) or (TokenId < 0) or (TokenId > High(FText)) then exit;
  FMachine.FeedString(FText[TokenId]);
end;

function LoadChatAttachmentFile(const FileName: string;
  out Kind: TChatAttachmentKind): TNNetVolume;
begin
  if not FileExists(FileName) then
    raise ENeuralChatError.Create('attachment not found: ' + FileName);
  Result := TNNetVolume.Create();
  try
    if LowerCase(ExtractFileExt(FileName)) = '.wav' then
    begin
      Kind := cakAudio;
      LoadWavResampledToVolume(FileName, Result, 16000);
    end
    else
    begin
      Kind := cakImage;
      if not LoadImageFromFileIntoVolume(FileName, Result) then
        raise ENeuralChatError.Create('cannot read the image ' + FileName);
    end;
  except
    on E: ENeuralChatError do
    begin
      Result.Free;
      raise;
    end;
    on E: Exception do
    begin
      Result.Free;
      raise ENeuralChatError.Create('cannot read ' + FileName + ': ' +
        E.Message);
    end;
  end;
end;

// model.safetensors(.index.json) of ModelDir, the file the towers load from.
function FindChatTowerWeightsFile(const ModelDir: string;
  out WeightsFile, Problem: string): boolean;
begin
  Result := false;
  WeightsFile := IncludeTrailingPathDelimiter(ModelDir) +
    'model.safetensors.index.json';
  if not FileExists(WeightsFile) then
    WeightsFile := IncludeTrailingPathDelimiter(ModelDir) + 'model.safetensors';
  if not FileExists(WeightsFile) then
  begin
    Problem := 'no model.safetensors(.index.json) for the towers';
    exit;
  end;
  Result := true;
end;

function ReadChatAttachmentConfig(const ModelDir, ModelType: string;
  out Config: TChatAttachmentConfig; out Problem: string): boolean;
var
  Folder, ProcessorFile: string;
begin
  Config := Default(TChatAttachmentConfig);
  Config.Family := cafNone;
  with Config.TokenIds do
  begin
    ImagePlaceholder := -1; ImageBegin := -1; ImageEnd := -1;
    AudioPlaceholder := -1; AudioBegin := -1; AudioEnd := -1;
    VideoPlaceholder := -1;
    OverrideRowId := -1;
  end;
  Problem := '';
  Result := false;
  Folder := IncludeTrailingPathDelimiter(ModelDir);
  if ModelType = 'gemma4' then
  begin
    try
      Config.Gemma4 := ReadGemma4MultimodalConfigFromJSONFile(Folder +
        'config.json');
    except
      on E: Exception do
      begin
        Problem := E.Message;
        exit;
      end;
    end;
    if not (Config.Gemma4.HasVision or Config.Gemma4.HasAudio) then exit;
    Result := FindChatTowerWeightsFile(ModelDir, Config.WeightsFile, Problem);
    if not Result then exit;
    Config.Family := cafGemma4;
    Config.HasVision := Config.Gemma4.HasVision;
    Config.HasAudio := Config.Gemma4.HasAudio;
    Config.ImagePlaceholderText := ChatAttachmentMarker(cakImage);
    with Config.TokenIds do
    begin
      ImagePlaceholder := Config.Gemma4.ImageTokenId;
      ImageBegin := Config.Gemma4.BoiTokenId;
      ImageEnd := Config.Gemma4.EoiTokenId;
      AudioPlaceholder := Config.Gemma4.AudioTokenId;
      AudioBegin := Config.Gemma4.BoaTokenId;
      AudioEnd := Config.Gemma4.EoaTokenId;
      VideoPlaceholder := Config.Gemma4.VideoTokenId;
      OverrideRowId := Config.Gemma4.Text.PadTokenId;
    end;
    exit;
  end;
  if (ModelType <> 'qwen3_5') and (ModelType <> 'qwen3_5_moe') then exit;
  try
    Config.Qwen3VL := ReadQwen3VLConfigFromJSONFile(Folder + 'config.json');
  except
    on E: Exception do
    begin
      Problem := E.Message;
      exit;
    end;
  end;
  // A text-only checkpoint: no tower, nothing to report.
  if Config.Qwen3VL.Vision.Depth < 1 then exit;
  if (Config.Qwen3VL.ImageTokenId < 0) or
    (Config.Qwen3VL.VisionStartTokenId < 0) or
    (Config.Qwen3VL.VisionEndTokenId < 0) then
  begin
    Problem := 'config.json has a vision_config but no image_token_id,' +
      ' vision_start_token_id or vision_end_token_id';
    exit;
  end;
  ProcessorFile := Folder + 'preprocessor_config.json';
  if not FileExists(ProcessorFile) then
    ProcessorFile := Folder + 'processor_config.json';
  if not FileExists(ProcessorFile) then
  begin
    Problem := 'no preprocessor_config.json for the vision tower';
    exit;
  end;
  try
    Config.Qwen3VLProcessor := ReadQwen3VLImageProcessorConfig(ProcessorFile,
      Config.Qwen3VL.Vision);
  except
    on E: Exception do
    begin
      Problem := E.Message;
      exit;
    end;
  end;
  if not FindChatTowerWeightsFile(ModelDir, Config.WeightsFile, Problem) then
    exit;
  Config.Family := cafQwen3VL;
  Config.HasVision := true;
  Config.ImagePlaceholderText := '<|image_pad|>';
  with Config.TokenIds do
  begin
    ImagePlaceholder := Config.Qwen3VL.ImageTokenId;
    ImageBegin := Config.Qwen3VL.VisionStartTokenId;
    ImageEnd := Config.Qwen3VL.VisionEndTokenId;
    VideoPlaceholder := Config.Qwen3VL.VideoTokenId;
    // transformers feeds <|image_pad|> at the rows the image features replace.
    OverrideRowId := Config.Qwen3VL.ImageTokenId;
  end;
  Result := true;
end;

function ChatVisionOffReason(NoVision: boolean): string;
begin
  Result := '';
  if NoVision then Result := '--no-vision';
end;

procedure PrintChatOptionsHelp();
begin
  WriteLn('Options:');
  WriteLn('  <model-dir> may be a .gguf checkpoint file (general.architecture llama,');
  WriteLn('  qwen2, qwen3, gemma, gemma2, gemma3, olmo2, phi3 or granite), or a');
  WriteLn('  directory with one .gguf and no config.json.');
  WriteLn('  Sampling defaults come from the model''s generation_config.json (from');
  WriteLn('  the general.sampling.* metadata of a .gguf) when present; otherwise');
  WriteLn('  top-p 0.2 + repetition-penalty 1.05. Explicit flags override the');
  WriteLn('  config; --greedy overrides everything.');
  WriteLn('  --greedy              deterministic argmax: no sampler, no temperature,');
  WriteLn('                        no penalties (CPU/GPU parity + debugging)');
  WriteLn('  --temperature X       sampling temperature (1.0 = off)');
  WriteLn('  --top-k N             top-k sampling (uniform draw among top K)');
  WriteLn('  --weighted-top-k N    top-k sampling (HF: weighted draw among top K)');
  WriteLn('  --top-p X             nucleus sampling (weighted draw)');
  WriteLn('  --min-p X             min-p sampling (weighted draw)');
  WriteLn('  --repetition-penalty X  CTRL repetition penalty (1.0 = off)');
  WriteLn('  --frequency-penalty X   frequency penalty (default 0)');
  WriteLn('  --presence-penalty X    presence penalty (default 0)');
  WriteLn('  --max-new-tokens N    reply length cap (default 8192)');
  WriteLn('  --seed N              RNG seed (default: randomize)');
  WriteLn('  --ctx N               context window (default min(model max,32768); KV RAM ~O(ctx))');
  WriteLn('  --format NAME         chatml|qwen|qwen3_5|qwen3_8|llama2|llama3|zephyr|gemma|');
  WriteLn('                        phi3|mistral|deepseek|phi4mini|llava|raw');
  WriteLn('                        raw = no chat template: plain text completion for');
  WriteLn('                        BASE models (gpt2, mamba-130m, ...); the model');
  WriteLn('                        continues a running transcript of what you type.');
  WriteLn('                        No end-of-turn marker - stops on EOS or the');
  WriteLn('                        --max-new-tokens cap (use a small cap, e.g. 128)');
  WriteLn('  --reasoning-effort E  off|low|medium|xhigh|default (default: the');
  WriteLn('                        template''s own, xhigh for Qwen, off for Gemma 4).');
  WriteLn('                        Qwen3.8 turns this into its reasoning_effort system');
  WriteLn('                        instruction; Qwen3.5/3.6 and Gemma 4 think unless it');
  WriteLn('                        is off (Gemma 4: on only when asked); every other');
  WriteLn('                        format ignores it');
  WriteLn('  --system "msg"        initial system prompt');
  WriteLn('  --grammar FILE        GBNF grammar (entry rule: root) every reply must follow');
  WriteLn('  --int8                int8 weight-only quantized inference (DEFAULT; less');
  WriteLn('                        RAM and faster on CPU and GPU: resident int8 codes)');
  WriteLn('  --fp32                full-precision weights (more RAM, slower)');
  WriteLn('  --int4                int4 (Q4_0, blocks of 32) weights on the');
  WriteLn('                        convolution/projection layers, int8 elsewhere;');
  WriteLn('                        half the weight RAM of --int8; CPU path;');
  WriteLn('                        output quality below --int8');
  WriteLn('  --low-memory          drop conv/linear weight cache; per-neuron forward (DEFAULT);');
  WriteLn('                        with --gpu, FP32 weights leave host memory once uploaded');
  WriteLn('  --max-fast-memory     keep the concatenated weight cache (faster forward, more RAM)');
  WriteLn('  --kv-int8             int8-quantized KV cache: ~1/4 the KV RAM at long context');
  WriteLn('                        (per-row scales; slightly lossy logits, argmax stable).');
  WriteLn('                        DEFAULT whenever the weights are int8; --fp32 weights');
  WriteLn('                        default to the FP32 cache');
  WriteLn('  --kv-fp32             keep the bit-exact FP32 KV cache with int8 weights');
  WriteLn('  --gpu                 OpenCL offload of conv/linear matmuls (DEFAULT when');
  WriteLn('                        built with -dOpenCL); --cpu forces CPU');
  WriteLn('  --cpu                 force CPU even when built with -dOpenCL');
  WriteLn('  --gpu-platform N      OpenCL platform index (default 0)');
  WriteLn('  --gpu-device N        OpenCL device index within the platform (default 0)');
  WriteLn('  --experimental-fp16   the OpenCL matmuls read their activations as half');
  WriteLn('                        (16-bit floats); weights, sums and results keep');
  WriteLn('                        their type. Logits are not bit-exact. A device that');
  WriteLn('                        rejects a half kernel keeps FP32 activations. The');
  WriteLn('                        speed effect depends on the device: compare --stats');
  WriteLn('                        with and without the flag. Needs --gpu');
  WriteLn('  --int8-input          with --cpu, the linears and MoE expert banks with int8');
  WriteLn('                        weights multiply int8 input codes (one scale per');
  WriteLn('                        token) instead of FP32 inputs. Speeds up prompt');
  WriteLn('                        processing, not decode. Logits are not bit-exact.');
  WriteLn('                        A layer that runs on OpenCL ignores it.');
  WriteLn('                        --int4 on the CPU uses int8 inputs for its linears');
  WriteLn('                        without this option. Ignored with --fp32');
  WriteLn('  --no-gpu-shared-kernel  give each layer private OpenCL kernels and command');
  WriteLn('                        queue instead of the net-wide shared ones (default:');
  WriteLn('                        shared, which is faster). Each layer then waits for');
  WriteLn('                        its sources, so --profile charges GPU time per layer');
  WriteLn('                        instead of the queue drain: a profiling mode.');
  WriteLn('  --stats               per-turn timing to stderr: input (prompt, TTFT,');
  WriteLn('                        prefill tok/s), output (tokens, time, decode tok/s),');
  WriteLn('                        per-step split, lifetime input/output totals, and');
  WriteLn('                        "resumed from:" (live cache, checkpoint or');
  WriteLn('                        conversation slot)');
  WriteLn('  --profile             per-layer-class forward timing to stderr after each');
  WriteLn('                        turn, one report for the prefill and one for the');
  WriteLn('                        decode steps; ranks classes to optimize.');
  WriteLn('                        Also prints [sched]: layer-graph parallelism (graph');
  WriteLn('                        width, parallel vs serial passes, peak in-flight)');
  WriteLn('                        With NEURAL_OPENCL_EVENT_PROFILE=1 it also prints');
  WriteLn('                        the OpenCL kernel table: launches, execution and');
  WriteLn('                        wait time per kernel name, from the queue events');
  WriteLn('  --profile-sync        --profile, but the queue is drained after every');
  WriteLn('                        layer (TNNet.LayerProfiling) and the report groups');
  WriteLn('                        the layers: a linear by its shape ("linear');
  WriteLn('                        <neurons>x<input depth>"), others by class, with');
  WriteLn('                        transfers and OpenCL residency. Slower decode');
  WriteLn('  --no-cache-reuse      re-prefill the whole prompt each turn (default:');
  WriteLn('                        reuse the shared KV-cache prefix from last turn)');
  WriteLn('  --cache-checkpoints N  hybrid/recurrent nets (qwen3_5, mamba, ...): keep');
  WriteLn('                        up to N checkpoints of the recurrent state, taken');
  WriteLn('                        at the end of the system prompt, of the last user');
  WriteLn('                        message, of the prompt and of the reply; a full');
  WriteLn('                        store frees the one unused for the most turns. A');
  WriteLn('                        prompt resumes from the deepest one whose tokens');
  WriteLn('                        it starts with (with attention layers, only within');
  WriteLn('                        the prefix shared with the cached ids) and');
  WriteLn('                        prefills only the tail (default 16 with OpenCL, 8');
  WriteLn('                        on the CPU; 0 = off, full re-prefill; N is 0 or 2');
  WriteLn('                        to 2048, else the program stops with an error');
  WriteLn('                        before loading). Ignored on pure-attention nets,');
  WriteLn('                        whose KV cache is truncated to the prefix instead');
  WriteLn('  --kv-slots N          keep up to N other conversations whole: when a');
  WriteLn('                        prompt leaves the cached conversation, the engine');
  WriteLn('                        saves that one to a slot, and a prompt that starts');
  WriteLn('                        with a saved one resumes from it (at the end of its');
  WriteLn('                        last user message or of its reply; on');
  WriteLn('                        pure-attention nets also at the end of its system');
  WriteLn('                        prompt) and prefills only the tail. A full set');
  WriteLn('                        frees the slot unused for the most turns. A slot');
  WriteLn('                        holds its conversation''s KV cache and recurrent');
  WriteLn('                        state in host RAM; on');
  WriteLn('                        hybrid/recurrent nets each slot, plus the engine');
  WriteLn('                        once, also holds the recurrent state at a last');
  WriteLn('                        user message, in OpenCL memory under --gpu');
  WriteLn('                        (default 0 = off, ChatServer 4; N is 0 to 64)');
  WriteLn('  --prefill-window N    prefill the prompt N tokens per forward on a width-N');
  WriteLn('                        twin of the net (default ' +
    IntToStr(csDefaultPrefillWindow) + '; 0 = one token per forward;');
  WriteLn('                        N is 0 or at least 2 and below the context, else');
  WriteLn('                        the program stops with an error before loading).');
  WriteLn('                        The default turns itself off, without an error,');
  WriteLn('                        when --ctx is not above it or when the model family');
  WriteLn('                        would need the full second build (below).');
  WriteLn('                        The twin shares the loaded weights (in RAM and on');
  WriteLn('                        the device) and the checkpoint is read once; it');
  WriteLn('                        holds its own activations, a second KV cache for');
  WriteLn('                        the whole context and a copy of the state for the');
  WriteLn('                        switch to the width-1 net (the startup notice');
  WriteLn('                        gives the host MB). Model families other than');
  WriteLn('                        the Llama builder''s (llama, mistral, qwen*, gemma*,');
  WriteLn('                        phi3, ...) and gemma4 fall back to a full second');
  WriteLn('                        build, which the startup notice says. What the');
  WriteLn('                        windows leave over goes through the tail twin');
  WriteLn('                        (below), then one token at a time; nothing is');
  WriteLn('                        padded');
  WriteLn('  --prefill-tail-window T  width of a second twin that feeds the leftover');
  WriteLn('                        of the width-N windows T tokens per forward, so at');
  WriteLn('                        most T-1 tokens go one at a time (default 0 = auto,');
  WriteLn('                        ' + IntToStr(csDefaultPrefillTailWindow) +
    ' when that is below N; 1 = no tail twin). T must be');
  WriteLn('                        below N (the typed or the default window) and needs');
  WriteLn('                        a window, else the program stops with an error.');
  WriteLn('                        Shares the weights like the width-N twin and');
  WriteLn('                        holds its own activations and KV cache; not built');
  WriteLn('                        on the full-second-build fallback');
  WriteLn('  --image-tokens N      soft tokens per attached image. Gemma 4 /');
  WriteLn('                        MedGemma 2: exactly 70, 140, 280, 560 or 1120.');
  WriteLn('                        Qwen3.5: at most N per image (the image is scaled');
  WriteLn('                        down to N x (patch x merge)^2 pixels, never above');
  WriteLn('                        the checkpoint''s max_pixels; N below its minimum');
  WriteLn('                        is an error). Default 0 = the checkpoint''s own');
  WriteLn('                        setting');
  WriteLn('  --no-vision           no image attachments: a Gemma 4 or Qwen3.5');
  WriteLn('                        checkpoint with a vision tower loads text-only.');
  WriteLn('                        The Qwen3.5 vision tower runs on OpenCL with');
  WriteLn('                        --gpu (an image whose OpenCL forward fails is');
  WriteLn('                        encoded on the CPU, with a notice), else on the CPU');
  WriteLn('  --serial              serial layer loop (default: layer-graph parallel');
  WriteLn('                        forward across independent layers; the parallel');
  WriteLn('                        path also threads large conv/linear layers');
  WriteLn('                        internally, --serial runs fully single-threaded)');
  WriteLn('  --max-threads N       cap the parallel forward at N worker threads');
  WriteLn('                        (default: every CPU thread). Fewer threads can');
  WriteLn('                        be faster when the GPU/OpenCL device is busy or');
  WriteLn('                        the machine is shared; ignored with --serial');
  WriteLn('  --no-fused-attn       build per-head attention instead of the fused');
  WriteLn('                        multi-head layer (bit-identical; performance A/B)');
  WriteLn('  --mamba2-full-width-norm  mamba2 only: one RMS over the full inner');
  WriteLn('                        width in the gated norm, as Hugging Face''s');
  WriteLn('                        mamba2 class (default: one per n_groups span)');
  WriteLn('  --selftest            run the offline unit checks and exit');
  WriteLn('  --help                this text');
end;

function ChatWeightModeName(WeightMode: TChatWeightMode): string;
begin
  case WeightMode of
    cwmFP32: Result := 'fp32';
    cwmInt4: Result := 'int4';
    else Result := 'int8';
  end;
end;

function PrefillWindowFault(PrefillWindow,
  PrefillTailWindow: integer): TPrefillWindowFault;
begin
  if (PrefillWindow < 0) or (PrefillWindow = 1) then Result := pwfWindowRange
  else if PrefillTailWindow < 0 then Result := pwfTailRange
  else if (PrefillTailWindow > 1) and (PrefillTailWindow >= PrefillWindow) then
    Result := pwfTailNotBelowWindow
  else Result := pwfNone;
end;

function ChatResumeRouteName(Route: TChatResumeRoute): string;
begin
  case Route of
    crrLive: Result := 'live cache';
    crrCheckpoint: Result := 'checkpoint';
    crrSlot: Result := 'conversation slot';
  else Result := 'none';
  end;
end;

function CacheCheckpointKindName(Kind: TCacheCheckpointKind): string;
begin
  case Kind of
    cckSystem: Result := 'System';
    cckFirstHalf: Result := 'FirstHalf';
    cckAllButLastTwo: Result := 'AllButLastTwo';
    cckLastUser: Result := 'LastUser';
    cckPromptEnd: Result := 'PromptEnd';
  else Result := 'ReplyEnd';
  end;
end;

function DefaultChatOptions(): TChatOptions;
begin
  Result.GrammarFile := '';
  Result.ModelDir := '';
  Result.LoRAAdapterDir := '';
  Result.OmitLMHead := false;
  Result.WeightMode := cwmInt8; // less RAM, faster; --fp32 and --int4 opt out
  Result.LowMemory := true; // low-memory forward path by default (drops weight cache)
  Result.CtxLen := 0;
  Result.MaxNewTokens := 8192;
  Result.Temperature := 1.0;
  Result.TopK := 0;
  Result.WeightedTopK := false;
  Result.TopP := 0;
  Result.MinP := 0;
  Result.RepetitionPenalty := 1.0;
  Result.FrequencyPenalty := 0;
  Result.PresencePenalty := 0;
  Result.Greedy := false;
  Result.TemperatureSet := false;
  Result.TopKSet := false;
  Result.TopPSet := false;
  Result.MinPSet := false;
  Result.RepPenaltySet := false;
  Result.Seed := -1;
  Result.FormatName := '';
  Result.ReasoningEffort := reDefault;
  Result.PlainTextContent := false;
  Result.SystemPrompt := '';
  Result.Prompt := ''; // '' = interactive REPL; -p "text" runs one turn
  Result.SelfTest := false;
  Result.ShowHelp := false;
  Result.Stats := false;
  Result.Profile := false;
  Result.ProfileSync := false;
  Result.NoCacheReuse := false;
  Result.CacheCheckpoints := -1; // not given: LoadModel picks 16/8 (OpenCL/CPU)
  Result.KVSlots := -1; // not given: LoadModel uses DefaultKVSlots
  Result.DefaultKVSlots := 0; // no conversation slots unless asked for
  Result.PrefillWindow := csDefaultPrefillWindow; // --prefill-window N
  Result.PrefillWindowSet := false;
  Result.PrefillTailWindow := 0; // auto (--prefill-tail-window T)
  Result.ImageSoftTokens := 0; // the checkpoint's budget (--image-tokens N)
  Result.NoVision := false; // image attachments on a vision checkpoint
  Result.KVInt8 := false;   // resolved after parsing: follows the weight mode
  Result.KVInt8Set := false; // unless --kv-int8/--kv-fp32 picked explicitly
  Result.Serial := false; // parallel layer-graph forward by default (--serial)
  Result.MaxThreads := 0; // 0 = every CPU thread (--max-threads N caps it)
  Result.NoFusedAttn := false; // fused multi-head attention on by default
  Result.Mamba2FullWidthNorm := false; // one RMS per n_groups span
  // OpenCL offload defaults ON when the binary is built with -dOpenCL (the
  // default compilation), OFF otherwise; --cpu forces CPU either way.
  Result.Gpu := {$IFDEF OpenCL}true{$ELSE}false{$ENDIF};
  Result.GpuPlatform := 0;
  Result.GpuDevice := 0;
  Result.GpuSharedKernel := true; // shared kernels/queue (--no-gpu-shared-kernel)
  Result.ExperimentalFP16 := false; // FP32 activations; --experimental-fp16 opts into the halves
  Result.Int8Input := false; // FP32 inputs; --int8-input opts into int8 input codes
  Result.Host := '127.0.0.1'; // loopback-only by default: a local inference
  Result.Port := 8080;        // server, not an internet-facing one
  Result.ErrorMsg := '';
end;

// Parses the command line (already collected into Args). Returns false and
// sets ErrorMsg on a bad flag/value. Kept pure (no ParamStr, no Halt) so
// --selftest can exercise it.
function ParseArgs(Args: TStringList; var Opt: TChatOptions): boolean;
var
  ArgPos: integer;

  function NextValue(const FlagName: string; out Value: string): boolean;
  begin
    if ArgPos + 1 >= Args.Count then
    begin
      Opt.ErrorMsg := FlagName + ' needs a value';
      exit(false);
    end;
    Inc(ArgPos);
    Value := Args[ArgPos];
    Result := true;
  end;

  function NextFloat(const FlagName: string; out Value: TNeuralFloat): boolean;
  var
    S: string;
    Code: integer;
    D: double;
  begin
    Result := NextValue(FlagName, S);
    if not Result then exit;
    Val(S, D, Code); // locale-independent, '.' decimal separator
    if Code <> 0 then
    begin
      Opt.ErrorMsg := FlagName + ': not a number: ' + S;
      exit(false);
    end;
    Value := D;
  end;

  function NextInt(const FlagName: string; out Value: integer): boolean;
  var
    S: string;
  begin
    Result := NextValue(FlagName, S);
    if not Result then exit;
    if not TryStrToInt(S, Value) then
    begin
      Opt.ErrorMsg := FlagName + ': not an integer: ' + S;
      Result := false;
    end;
  end;

var
  Arg, SVal: string;
  FVal: TNeuralFloat;
  IVal: integer;
begin
  Opt := DefaultChatOptions();
  ArgPos := 0;
  while ArgPos < Args.Count do
  begin
    Arg := Args[ArgPos];
    if Arg = '--int8' then Opt.WeightMode := cwmInt8
    else if Arg = '--fp32' then Opt.WeightMode := cwmFP32
    else if Arg = '--int4' then Opt.WeightMode := cwmInt4
    else if Arg = '--low-memory' then Opt.LowMemory := true
    else if Arg = '--max-fast-memory' then Opt.LowMemory := false
    else if Arg = '--stats' then Opt.Stats := true
    else if Arg = '--profile' then Opt.Profile := true
    else if Arg = '--profile-sync' then
    begin
      Opt.Profile := true;
      Opt.ProfileSync := true;
    end
    else if Arg = '--no-cache-reuse' then Opt.NoCacheReuse := true
    else if Arg = '--cache-checkpoints' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      if IVal < 0 then
      begin
        Opt.ErrorMsg := '--cache-checkpoints: must be 0 (off) or a count of' +
          ' checkpoints to keep';
        exit(false);
      end;
      Opt.CacheCheckpoints := IVal;
    end
    else if Arg = '--kv-slots' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      if (IVal < 0) or (IVal > csMaxKVSlots) then
      begin
        Opt.ErrorMsg := Format('--kv-slots: must be 0 (off) to %d',
          [csMaxKVSlots]);
        exit(false);
      end;
      Opt.KVSlots := IVal;
    end
    else if Arg = '--prefill-window' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      if PrefillWindowFault(IVal, 0) <> pwfNone then
      begin
        Opt.ErrorMsg := '--prefill-window: must be 0 (off) or at least 2';
        exit(false);
      end;
      Opt.PrefillWindow := IVal;
      Opt.PrefillWindowSet := true;
    end
    else if Arg = '--prefill-tail-window' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      // Window 0 here: LoadModel checks the tail against the final window.
      if PrefillWindowFault(0, IVal) = pwfTailRange then
      begin
        Opt.ErrorMsg := '--prefill-tail-window: must be 0 (auto), 1 (none)' +
          ' or a width below --prefill-window';
        exit(false);
      end;
      Opt.PrefillTailWindow := IVal;
    end
    else if Arg = '--image-tokens' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      // The family-specific values: LoadModel (ImageTokensProblem).
      if IVal < 0 then
      begin
        Opt.ErrorMsg := '--image-tokens: must be 0 or more';
        exit(false);
      end;
      Opt.ImageSoftTokens := IVal;
    end
    else if Arg = '--kv-int8' then
    begin
      Opt.KVInt8 := true;
      Opt.KVInt8Set := true;
    end
    else if Arg = '--kv-fp32' then
    begin
      Opt.KVInt8 := false;
      Opt.KVInt8Set := true;
    end
    else if Arg = '--serial' then Opt.Serial := true
    else if Arg = '--max-threads' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      if IVal < 1 then
      begin
        Opt.ErrorMsg := '--max-threads: must be at least 1';
        exit(false);
      end;
      Opt.MaxThreads := IVal;
    end
    else if Arg = '--no-fused-attn' then Opt.NoFusedAttn := true
    else if Arg = '--mamba2-full-width-norm' then
      Opt.Mamba2FullWidthNorm := true
    else if Arg = '--no-vision' then Opt.NoVision := true
    else if Arg = '--gpu' then Opt.Gpu := true
    else if Arg = '--cpu' then Opt.Gpu := false
    else if Arg = '--gpu-platform' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      Opt.GpuPlatform := IVal;
    end
    else if Arg = '--gpu-device' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      Opt.GpuDevice := IVal;
    end
    else if Arg = '--no-gpu-shared-kernel' then Opt.GpuSharedKernel := false
    else if Arg = '--experimental-fp16' then Opt.ExperimentalFP16 := true
    else if (Arg = '--int8-input') or (Arg = '--experimental-int8-input') then
      Opt.Int8Input := true
    else if Arg = '--selftest' then Opt.SelfTest := true
    else if (Arg = '--help') or (Arg = '-h') then Opt.ShowHelp := true
    else if Arg = '--greedy' then Opt.Greedy := true
    else if Arg = '--temperature' then
    begin
      if not NextFloat(Arg, FVal) then exit(false);
      Opt.Temperature := FVal;
      Opt.TemperatureSet := true;
    end
    else if Arg = '--top-k' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      Opt.TopK := IVal;
      Opt.TopKSet := true;
    end
    else if Arg = '--weighted-top-k' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      Opt.TopK := IVal;
      Opt.WeightedTopK := true;
      Opt.TopKSet := true;
    end
    else if Arg = '--top-p' then
    begin
      if not NextFloat(Arg, FVal) then exit(false);
      Opt.TopP := FVal;
      Opt.TopPSet := true;
    end
    else if Arg = '--min-p' then
    begin
      if not NextFloat(Arg, FVal) then exit(false);
      Opt.MinP := FVal;
      Opt.MinPSet := true;
    end
    else if Arg = '--repetition-penalty' then
    begin
      if not NextFloat(Arg, FVal) then exit(false);
      Opt.RepetitionPenalty := FVal;
      Opt.RepPenaltySet := true;
    end
    else if Arg = '--frequency-penalty' then
    begin
      if not NextFloat(Arg, FVal) then exit(false);
      Opt.FrequencyPenalty := FVal;
    end
    else if Arg = '--presence-penalty' then
    begin
      if not NextFloat(Arg, FVal) then exit(false);
      Opt.PresencePenalty := FVal;
    end
    else if Arg = '--max-new-tokens' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      Opt.MaxNewTokens := IVal;
    end
    else if Arg = '--seed' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      Opt.Seed := IVal;
    end
    else if Arg = '--ctx' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      Opt.CtxLen := IVal;
    end
    else if Arg = '--format' then
    begin
      if not NextValue(Arg, SVal) then exit(false);
      Opt.FormatName := SVal;
    end
    else if Arg = '--reasoning-effort' then
    begin
      if not NextValue(Arg, SVal) then exit(false);
      if not ReasoningEffortFromName(SVal, Opt.ReasoningEffort) then
      begin
        Opt.ErrorMsg := Arg + ': not off|low|medium|xhigh|default: ' + SVal;
        exit(false);
      end;
    end
    else if Arg = '--grammar' then
    begin
      if not NextValue(Arg, SVal) then exit(false);
      Opt.GrammarFile := SVal;
    end
    else if Arg = '--system' then
    begin
      if not NextValue(Arg, SVal) then exit(false);
      Opt.SystemPrompt := SVal;
    end
    else if Arg = '-p' then
    begin
      if not NextValue(Arg, SVal) then exit(false);
      Opt.Prompt := SVal;
    end
    else if Arg = '--host' then
    begin
      if not NextValue(Arg, SVal) then exit(false);
      Opt.Host := SVal;
    end
    else if Arg = '--port' then
    begin
      if not NextInt(Arg, IVal) then exit(false);
      if (IVal < 1) or (IVal > 65535) then
      begin
        Opt.ErrorMsg := '--port: out of range (1-65535): ' + IntToStr(IVal);
        exit(false);
      end;
      Opt.Port := IVal;
    end
    else if (Length(Arg) >= 2) and (Copy(Arg, 1, 2) = '--') then
    begin
      Opt.ErrorMsg := 'unknown flag: ' + Arg;
      exit(false);
    end
    else if Opt.ModelDir = '' then Opt.ModelDir := Arg
    else
    begin
      Opt.ErrorMsg := 'unexpected argument: ' + Arg;
      exit(false);
    end;
    Inc(ArgPos);
  end;
  // The KV cache follows the weight mode unless picked explicitly: int8 and
  // int4 weights get the int8 KV cache (same accuracy philosophy, ~1/4 the KV
  // RAM), --fp32 weights keep the bit-exact FP32 cache. Identical on CPU
  // and GPU (the cached decode path is the same code).
  if not Opt.KVInt8Set then Opt.KVInt8 := Opt.WeightMode <> cwmFP32;
  Result := true;
end;

function ParseChatServerArgs(Args: TStringList; var Opt: TChatOptions): boolean;
begin
  Result := ParseArgs(Args, Opt);
  Opt.DefaultKVSlots := csChatServerDefaultKVSlots;
end;

// The end-of-turn marker the assistant reply terminates with in each format
// (the token-id stop sequence; trimmed from the reply when matched).
function EndOfTurnMarker(ChatFormat: TNeuralChatFormat): string;
begin
  case ChatFormat of
    cfChatML:  Result := '<|im_end|>';
    cfQwen3_5: Result := '<|im_end|>'; // Qwen3.5/3.6 ChatML variant
    cfQwen3_8: Result := '<|im_end|>'; // Qwen3.8 ChatML variant
    cfLlama2:  Result := '</s>';
    cfLlama3:  Result := '<|eot_id|>';
    cfZephyr:  Result := '</s>';
    cfGemma:   Result := '<end_of_turn>';
    cfGemma4:  Result := '<turn|>';
    cfPhi3:    Result := '<|end|>';
    cfMistral: Result := '</s>';
    cfDeepSeek: Result := DeepSeekEndOfSentence();
    cfPhi4Mini: Result := '<|end|>';
  else
    Result := '';
  end;
end;

// Full conversation = optional system message + alternating user/assistant
// History, rendered with the generation prompt so the model continues as
// the assistant.
function AssembleMessages(const SystemPrompt: string;
  const History: TChatMessages): TChatMessages;
var
  Cnt, Ofs, HighH: integer;
begin
  Ofs := 0;
  if SystemPrompt <> '' then Ofs := 1;
  SetLength(Result, Length(History) + Ofs);
  if SystemPrompt <> '' then Result[0] := ChatMessage('system', SystemPrompt);
  HighH := High(History);
  for Cnt := 0 to HighH do Result[Cnt + Ofs] := History[Cnt];
end;

// Stable in-place softmax of a probability row (the imported nets output raw
// logits; the processor chain and the samplers expect POST-SOFTMAX rows) is
// neuralvolume.RowSoftMax.

function ArgMaxRow(Row: TNNetVolume): integer;
var
  Cnt, SizeM1: integer;
  Best: TNeuralFloat;
begin
  Result := 0;
  SizeM1 := Row.Size - 1;
  Best := Row.FData[0];
  for Cnt := 1 to SizeM1 do
    if Row.FData[Cnt] > Best then
    begin
      Best := Row.FData[Cnt];
      Result := Cnt;
    end;
end;

function LinearShapeGroupNames(NN: TNNet): TStringArray;
var
  Layer: TNNetLayer;
  LayerPos, MaxLayerPos: integer;
begin
  Result := nil;
  if NN = nil then exit;
  MaxLayerPos := NN.GetLastLayerIdx();
  SetLength(Result, MaxLayerPos + 1);
  for LayerPos := 0 to MaxLayerPos do
  begin
    Layer := NN.Layers[LayerPos];
    if (Layer is TNNetPointwiseConvLinear) and Assigned(Layer.PrevLayer) then
      Result[LayerPos] := Format('linear %dx%d', [Layer.Output.Depth,
        Layer.PrevLayer.Output.Depth])
    else
      Result[LayerPos] := '';
  end;
end;

// True when the tail of Tokens[0..Len-1] equals Marker.
function TailMatches(const Tokens: TNeuralIntegerArray; Len: integer;
  const Marker: TNeuralIntegerArray): boolean;
var
  Cnt, MLen, MLenM1, Base: integer;
begin
  MLen := Length(Marker);
  if (MLen = 0) or (Len < MLen) then exit(false);
  MLenM1 := MLen - 1;
  Base := Len - MLen;
  for Cnt := 0 to MLenM1 do
    if Tokens[Base + Cnt] <> Marker[Cnt] then exit(false);
  Result := true;
end;

// Length of the longest common prefix of two token-id sequences. Used by the
// incremental KV-cache reuse: A is the sequence currently resident in the
// cache (positions 0..High), B is this turn's freshly rendered prompt; the
// cache can be kept up to this length and only B's tail re-prefilled.
function CommonPrefixLen(const A, B: TNeuralIntegerArray): integer;
var
  N: integer;
begin
  Result := 0;
  N := Length(A);
  if Length(B) < N then N := Length(B);
  while (Result < N) and (A[Result] = B[Result]) do Inc(Result);
end;

function SharedDecisionPrefixLen(const PromptIds: array of TNeuralIntegerArray): integer;
var
  PromptPos, MaxPromptPos: integer;
begin
  if Length(PromptIds) = 0 then Exit(0);
  MaxPromptPos := High(PromptIds);
  Result := Length(PromptIds[0]) - 1;
  for PromptPos := 1 to MaxPromptPos do
    Result := Min(Result, Min(Length(PromptIds[PromptPos]) - 1,
      CommonPrefixLen(PromptIds[0], PromptIds[PromptPos])));
end;

function MessageBoundaryPrefixLen(const BoundaryIds,
  PromptIds: TNeuralIntegerArray): integer;
begin
  Result := 0;
  if (Length(BoundaryIds) > 0) and (Length(BoundaryIds) < Length(PromptIds)) and
    (CommonPrefixLen(BoundaryIds, PromptIds) = Length(BoundaryIds)) then
    Result := Length(BoundaryIds);
end;

function MessageBoundaryCapturePosition(BoundaryTokens, Reused, PrefillEnd,
  WindowLen, WindowCount, TailLen, TailCount: integer): integer;
var
  WindowsEnd, TailEnd: integer;
begin
  Result := -1;
  if (BoundaryTokens <= Reused) or (BoundaryTokens > PrefillEnd) then exit;
  // The prefill feeds width-N windows, then width-T tail windows, then
  // single steps, each phase starting where the previous one stopped.
  WindowsEnd := Reused + WindowCount * WindowLen;
  TailEnd := WindowsEnd + TailCount * TailLen;
  if BoundaryTokens >= TailEnd then Result := BoundaryTokens
  else if BoundaryTokens >= WindowsEnd then
    Result := WindowsEnd + ((BoundaryTokens - WindowsEnd) div TailLen) * TailLen
  else
    Result := Reused + ((BoundaryTokens - Reused) div WindowLen) * WindowLen;
  if Result <= Reused then Result := -1;
end;

// SplitMix64 is a bijection, so two prefixes that first differ at one token
// stay apart unless a later fold maps them together (a 2^-64 event).
{$PUSH}
{$Q-}{$R-}
function FoldTokenIntoPrefixHash(Hash: UInt64; TokenId: integer): UInt64;
begin
  Result := SplitMix64(Hash xor UInt64(UInt32(TokenId)));
end;
{$POP}

function TokenPrefixHash(const Tokens: TNeuralIntegerArray; Len: integer): UInt64;
var
  TokenPos, MaxTokenPos: integer;
begin
  if (Len < 0) or (Len > Length(Tokens)) then
    raise Exception.Create('TokenPrefixHash: Len ' + IntToStr(Len) +
      ' outside 0..' + IntToStr(Length(Tokens)));
  Result := csTokenPrefixHashSeed;
  MaxTokenPos := Len - 1;
  for TokenPos := 0 to MaxTokenPos do
    Result := FoldTokenIntoPrefixHash(Result, Tokens[TokenPos]);
end;

procedure FillTokenPrefixGuard(const Tokens: TNeuralIntegerArray;
  Position: integer; out Guard: TTokenPrefixGuard);
begin
  FillChar(Guard, SizeOf(Guard), 0);
  if (Position < 0) or (Position > Length(Tokens)) then
    raise Exception.Create('FillTokenPrefixGuard: Position ' +
      IntToStr(Position) + ' outside 0..' + IntToStr(Length(Tokens)));
  Guard.Count := Min(Position, csTokenPrefixGuardLen);
  if Guard.Count > 0 then
    Move(Tokens[Position - Guard.Count], Guard.Tokens[0],
      Guard.Count * csIntegerSize);
end;

function TokenPrefixGuardMatches(const Guard: TTokenPrefixGuard;
  const Tokens: TNeuralIntegerArray; Position: integer): boolean;
begin
  if (Position < 0) or (Position > Length(Tokens)) or
    (Guard.Count <> Min(Position, csTokenPrefixGuardLen)) then exit(false);
  Result := (Guard.Count = 0) or CompareMem(@Tokens[Position - Guard.Count],
    @Guard.Tokens[0], Guard.Count * csIntegerSize);
end;

function TakeCompleteUtf8(var Pending: string; const S: string): string;
var
  HoldLen, WholeLen: integer;
begin
  Result := Pending + S;
  WholeLen := Length(Result);
  HoldLen := Utf8IncompleteTailLen(Result);
  Pending := Copy(Result, WholeLen - HoldLen + 1, HoldLen);
  SetLength(Result, WholeLen - HoldLen);
end;

// FileName parsed; the caller frees it. fpjson gotcha: options [], because
// GetJSON mangles non-ASCII.
function ParseModelJSONFile(const FileName: string): TJSONData;
var
  JsonLines: TStringList;
  JsonText: string;
  Parser: TJSONParser;
begin
  JsonLines := TStringList.Create();
  try
    JsonLines.LoadFromFile(FileName);
    JsonText := QuoteNonFiniteJSONNumbers(JsonLines.Text);
  finally
    JsonLines.Free;
  end;
  RaiseIfJSONNestsTooDeep(JsonText, FileName, EPretrainedImportError);
  Parser := TJSONParser.Create(JsonText, []);
  try
    Result := Parser.Parse();
  finally
    Parser.Free;
  end;
end;

// Reads config.json's model_type for the one-line summary ('' on trouble).
function ReadModelType(const ConfigFile: string): string;
var
  Root: TJSONData;
  Node: TJSONData;
begin
  Result := '';
  if not FileExists(ConfigFile) then exit;
  try
    Root := ParseModelJSONFile(ConfigFile);
    try
      Node := Root.FindPath('model_type');
      if Assigned(Node) then Result := Node.AsString;
    finally
      Root.Free;
    end;
  except
    Result := '';
  end;
end;

// Reads an integer field from config.json (e.g. max_position_embeddings),
// returning Default on any trouble.
function ReadConfigInt(const ConfigFile, Field: string;
  Default: integer): integer;
var
  Root: TJSONData;
  Node: TJSONData;
begin
  Result := Default;
  if not FileExists(ConfigFile) then exit;
  try
    Root := ParseModelJSONFile(ConfigFile);
    try
      Node := Root.FindPath(Field);
      if Assigned(Node) and (Node.JSONType = jtNumber) then
        Result := Node.AsInteger;
    finally
      Root.Free;
    end;
  except
    Result := Default;
  end;
end;

// Reads the sampling-relevant fields of the model's generation_config.json
// (the checkpoint author's recommended decode settings). Absent file/fields
// leave the presence flags false.
function ReadGenerationConfig(const FileName: string): TGenConfigDefaults;
var
  Root: TJSONData;
  Node: TJSONData;
begin
  FillChar(Result, SizeOf(Result), 0);
  if not FileExists(FileName) then exit;
  try
    Root := ParseModelJSONFile(FileName);
    try
      Result.Found := true;
      Node := Root.FindPath('do_sample');
      if Assigned(Node) and (Node.JSONType = jtBoolean) then
      begin
        Result.HasDoSample := true;
        Result.DoSample := Node.AsBoolean;
      end;
      Node := Root.FindPath('temperature');
      if Assigned(Node) and (Node.JSONType = jtNumber) then
      begin
        Result.HasTemperature := true;
        Result.Temperature := Node.AsFloat;
      end;
      Node := Root.FindPath('top_p');
      if Assigned(Node) and (Node.JSONType = jtNumber) then
      begin
        Result.HasTopP := true;
        Result.TopP := Node.AsFloat;
      end;
      Node := Root.FindPath('top_k');
      if Assigned(Node) and (Node.JSONType = jtNumber) then
      begin
        Result.HasTopK := true;
        Result.TopK := Node.AsInteger;
      end;
      Node := Root.FindPath('repetition_penalty');
      if Assigned(Node) and (Node.JSONType = jtNumber) then
      begin
        Result.HasRepetitionPenalty := true;
        Result.RepetitionPenalty := Node.AsFloat;
      end;
    finally
      Root.Free;
    end;
  except
    FillChar(Result, SizeOf(Result), 0); // unreadable/bad JSON = no config
  end;
end;

// Resolves the effective sampling settings in Opt. Per parameter the
// precedence is: explicit CLI flag > generation_config.json (GGUF metadata
// for a .gguf) > built-in fallback (csFallbackTopP /
// csFallbackRepetitionPenalty). --greedy is a hard override of everything,
// including explicit sampling flags - it is the deterministic argmax
// parity/debug mode. A config with do_sample=false means the model author
// recommends greedy: it contributes greedy defaults (explicit flags still
// override individually, matching the per-parameter rule).
// Sampler choice from a config: top_p is preferred over top_k because this
// library's plain top-k draws UNIFORMLY among the K most probable tokens; a
// config top_k maps to the HF-style WEIGHTED top-k when no top_p is given.
// Kept pure (no file access - the caller passes the parsed config) so
// --selftest can exercise the precedence table.
procedure ApplySamplingDefaults(var Opt: TChatOptions;
  const Cfg: TGenConfigDefaults);
var
  CfgGreedy, UserSampler: boolean;
begin
  if Opt.Greedy then
  begin
    Opt.Temperature := 1.0;
    Opt.TopK := 0;
    Opt.WeightedTopK := false;
    Opt.TopP := 0;
    Opt.MinP := 0;
    Opt.RepetitionPenalty := 1.0;
    Opt.FrequencyPenalty := 0;
    Opt.PresencePenalty := 0;
    exit;
  end;
  CfgGreedy := Cfg.Found and Cfg.HasDoSample and (not Cfg.DoSample);
  UserSampler := Opt.TopKSet or Opt.TopPSet or Opt.MinPSet;
  if not Opt.TemperatureSet then
  begin
    // The fallback deliberately leaves temperature at 1.0 (off): with the
    // tight fallback nucleus it would only reshape 1-3 candidates anyway.
    if (not CfgGreedy) and Cfg.HasTemperature then
      Opt.Temperature := Cfg.Temperature;
  end;
  if not Opt.RepPenaltySet then
  begin
    if CfgGreedy then Opt.RepetitionPenalty := 1.0
    else if Cfg.HasRepetitionPenalty then
      Opt.RepetitionPenalty := Cfg.RepetitionPenalty
    else Opt.RepetitionPenalty := csFallbackRepetitionPenalty;
  end;
  if not UserSampler then
  begin
    if CfgGreedy then
    begin
      Opt.TopK := 0;
      Opt.TopP := 0;
      Opt.MinP := 0;
    end
    else if Cfg.HasTopP then Opt.TopP := Cfg.TopP
    else if Cfg.HasTopK then
    begin
      Opt.TopK := Cfg.TopK;
      Opt.WeightedTopK := true;
    end
    else Opt.TopP := csFallbackTopP;
  end;
end;

procedure ApplyModelSamplingDefaults(var Opt: TChatOptions;
  out Cfg: TGenConfigDefaults);
begin
  Cfg := ReadGenerationConfig(
    IncludeTrailingPathDelimiter(Opt.ModelDir) + 'generation_config.json');
  ApplySamplingDefaults(Opt, Cfg);
end;

function ReadGGUFChatSettings(const GGUFFile: string): TGGUFChatSettings;
var
  Reader: TNNetGGUFReader;
  Config: TLlamaConfig;
  TensorPos, MaxTensorPos, TypePos, GGMLType: integer;
  TensorName: string;
  SamplingValue: double;

  // False when Key is absent or not a number: ReadGenerationConfig also
  // skips a field of the wrong type instead of refusing the checkpoint.
  function ReadSamplingNumber(const Key: string; out Value: double): boolean;
  begin
    Value := 0;
    if not Reader.HasMetaKey(Key) then exit(false);
    try
      Value := Reader.GetMetaFloat(Key, 0);
      Result := true;
    except
      on EGGUFError do Result := false;
    end;
  end;

begin
  Result := Default(TGGUFChatSettings);
  Reader := CreateLlamaGGUFReader(GGUFFile, Config);
  try
    Result.Architecture := Config.ModelType;
    Result.ContextLength := Config.MaxPositions;
    Result.ChatTemplate := Reader.GetMetaString('tokenizer.chat_template', '');
    with Result.GenCfg do
    begin
      HasTemperature := ReadSamplingNumber('general.sampling.temp',
        SamplingValue);
      if HasTemperature then Temperature := SamplingValue;
      HasTopK := ReadSamplingNumber('general.sampling.top_k', SamplingValue);
      if HasTopK then TopK := Round(SamplingValue);
      HasTopP := ReadSamplingNumber('general.sampling.top_p', SamplingValue);
      if HasTopP then TopP := SamplingValue;
      HasRepetitionPenalty := ReadSamplingNumber(
        'general.sampling.penalty_repeat', SamplingValue);
      if HasRepetitionPenalty then RepetitionPenalty := SamplingValue;
      Found := HasTemperature or HasTopK or HasTopP or HasRepetitionPenalty;
    end;
    MaxTensorPos := Reader.Count - 1;
    for TensorPos := 0 to MaxTensorPos do
    begin
      TensorName := Reader.TensorName(TensorPos);
      if Reader.DimCount(TensorName) = 1 then
      begin
        Inc(Result.VectorCount);
        continue;
      end;
      GGMLType := Reader.TensorGGMLType(TensorName);
      TypePos := 0;
      while (TypePos <= High(Result.MatrixGGMLTypes)) and
        (Result.MatrixGGMLTypes[TypePos] <> GGMLType) do Inc(TypePos);
      if TypePos > High(Result.MatrixGGMLTypes) then
      begin
        SetLength(Result.MatrixGGMLTypes, TypePos + 1);
        SetLength(Result.MatrixCounts, TypePos + 1);
        Result.MatrixGGMLTypes[TypePos] := GGMLType;
        Result.MatrixCounts[TypePos] := 0;
      end;
      Inc(Result.MatrixCounts[TypePos]);
    end;
  finally
    Reader.Free;
  end;
end;

function GGUFWeightDTypeNotice(const Settings: TGGUFChatSettings;
  WeightMode: TChatWeightMode): string;
var
  TypePos: integer;
  DTypeName, ToFP32, Action: string;
begin
  Result := '[checkpoint file 2-D tensors by ggml dtype:';
  for TypePos := 0 to High(Settings.MatrixGGMLTypes) do
  begin
    DTypeName := GGMLTypeName(Settings.MatrixGGMLTypes[TypePos]);
    if DTypeName = 'F32' then ToFP32 := ''
    else if (DTypeName = 'F16') or (DTypeName = 'BF16') then
      ToFP32 := 'converted to FP32'
    else ToFP32 := 'dequantized to FP32';
    case WeightMode of
      cwmFP32:
        if ToFP32 = '' then Action := 'kept as FP32' else Action := ToFP32;
      cwmInt8: Action := 'quantized to int8 per row';
      cwmInt4: Action := 'quantized to Q4_0 int4 or to int8 per row';
    end;
    if (WeightMode <> cwmFP32) and (ToFP32 <> '') then
      Action := ToFP32 + ', then ' + Action;
    if (WeightMode = cwmInt4) and (DTypeName = 'Q4_0') then
      Action := 'copied as Q4_0 int4 blocks, or ' + Action;
    if not GGMLRowStreamable(Settings.MatrixGGMLTypes[TypePos]) then
      Action := 'not decoded by TNNetGGUFReader, the load fails';
    if TypePos > 0 then Result := Result + ';';
    Result := Result + Format(' %s x %d: %s',
      [DTypeName, Settings.MatrixCounts[TypePos], Action]);
  end;
  Result := Result + Format('; %d 1-D tensors (norm gains, biases) load as FP32',
    [Settings.VectorCount]);
  if WeightMode = cwmInt4 then
    Result := Result + '; the --int4 notice below counts the int4 layers';
  Result := Result + ']';
end;

{ TChatEngine }

constructor TChatEngine.Create();
begin
  inherited Create();
  Opt := DefaultChatOptions();
  NN := nil;
  Session := nil;
  WindowNN := nil;
  WindowSession := nil;
  WindowIn := nil;
  TailNN := nil;
  TailSession := nil;
  TailIn := nil;
  TransferSnap := nil;
  WindowBorrowsWeights := false;
  ActiveSession := nil;
  Tokenizer := nil;
  ChatFormat := cfUnknown;
  RawMode := false;
  ReuseOK := false;
  StateReuseOK := false;
  SetLength(Checkpoints, 0);
  SetLength(CheckpointInfo, 0);
  SetLength(CandidateOrder, 0);
  CheckpointOnTwins := false;
  CurrentTurn := 0;
  SetLength(KVSlots, 0);
  KVSlotSaves := 0;
  LiveUserState := nil;
  ClearLivePoints();
  SetLength(DecisionPrefixIds, 0);
  DecisionPrefixState := nil;
  LastResumeRoute := crrNone;
  SeqLen := 0;
  VocabSize := 0;
  SetLength(MarkerIds, 0);
  SetLength(CachedTokens, 0);
  ModelType := '';
  ContextFull := false;
  LastPromptTokens := 0;
  LastCompletionTokens := 0;
  LastFinishReason := '';
  LastReusedTokens := 0;
  LastPrefixTokens := 0;
  LastCachedTokens := 0;
  LastPrefillTokens := 0;
  LastPrefillWindows := 0;
  LastPrefillTailWindows := 0;
  LastPrefillMs := 0;
  LastTTFTMs := 0;
  LastDecodeMs := 0;
  LastDecodeTokens := 0;
  LastEncodeUs := 0;
  LastEncodeTokens := 0;
  LastBoundaryEncodeUs := 0;
  LastDetokenizeUs := 0;
  TotalInputTokens := 0;
  TotalCachedInputTokens := 0;
  TotalInputMs := 0;
  TotalOutputTokens := 0;
  TotalOutputMs := 0;
  FillChar(CheckpointResumes, SizeOf(CheckpointResumes), 0);
  HasMM := false;
  MMMarkersOK := false;
  LastEncodedAttachments := 0;
  LastAttachmentMs := 0;
  VisionTower := nil;
  Qwen3VLVisionTower := nil;
  AudioTower := nil;
  SetLength(RetainedSoftTokens, 0);
  Loaded := false;
  {$IFDEF OpenCL}
  GpuCL := nil;
  {$ENDIF}
  OpenCLProblem := '';
  OnToken := nil;
  OnNotice := nil;
  OnReplyDone := nil;
end;

destructor TChatEngine.Destroy();
begin
  FreeLoadedModel();
  inherited Destroy();
end;

procedure TChatEngine.FreeLoadedModel();
begin
  Loaded := false;
  ActiveSession := nil;
  FreeCheckpoints(); // OpenCL slots in NN's context: free before the nets
  FreeKVSlots();
  FreeAndNil(DecisionPrefixState);
  FreeAndNil(Session); // before NN.Free: Destroy ends incremental decode on
                       // NN's layers
  FreeAndNil(WindowSession);
  FreeAndNil(TailSession);
  FreeAndNil(WindowNN); // before NN: the twins borrow NN's weights and
  FreeAndNil(TailNN);   // resident device codes
  FreeAndNil(Grammar);
  FreeAndNil(Tokenizer);
  FreeAndNil(NN);
  FreeAndNil(WindowIn);
  FreeAndNil(TailIn);
  FreeAndNil(TransferSnap);
  ClearSoftSources();
  FreeRetainedSoftTokens();
  FreeAndNil(VisionTower);
  FreeAndNil(Qwen3VLVisionTower);
  FreeAndNil(AudioTower);
  {$IFDEF OpenCL}
  FreeAndNil(GpuCL); // after NN.Free; nil when GPU was off or fell back to CPU
  {$ENDIF}
end;

procedure TChatEngine.Notice(const S: string);
begin
  if Assigned(OnNotice) then OnNotice(S);
end;

procedure TChatEngine.EmitToken(const S: string);
var
  Whole: string;
begin
  if not Assigned(OnToken) then exit;
  Whole := TakeCompleteUtf8(PendingUtf8, S);
  if Whole <> '' then OnToken(Whole);
end;

procedure TChatEngine.FlushPendingUtf8();
begin
  if PendingUtf8 = '' then exit;
  PendingUtf8 := '';
  if Assigned(OnToken) then OnToken(Utf8ReplacementChar);
end;

procedure TChatEngine.MatchPromptAgainstCache(
  const PromptIds: TNeuralIntegerArray;
  out LivePrefix, ResumeSlot, ResumeKVSlot: integer;
  out ResumeKVPoint: TConversationSlotPoint);
const
  csPointCount = Ord(High(TConversationSlotPoint)) + 1;
var
  SlotPos, MaxSlotPos, CandidateCount, OrderPos, Candidate: integer;
  TokenPos, MaxFedPos, LivePrefixBound, KVPointCandidatesLeft: integer;
  Hash: UInt64;
  HasAttention, LiveMatching: boolean;
  Point: TConversationSlotPoint;
  // The resume point a negative CandidateOrder entry names.
  function SlotPointOf(Candidate: integer): TCacheResumePoint;
  begin
    Result := KVSlots[(-1 - Candidate) div csPointCount].Points[
      TConversationSlotPoint((-1 - Candidate) mod csPointCount)];
  end;
  function CandidatePositionOf(Candidate: integer): integer;
  begin
    if Candidate >= 0 then Result := Checkpoints[Candidate].Position
    else Result := SlotPointOf(Candidate).Position;
  end;
  // Inserts Candidate into CandidateOrder[0..CandidateCount-1] by position; a
  // position past MaxFedPos would already hold the last prompt id, which the
  // first decode step feeds, so it cannot be resumed and is not visited.
  procedure AddCandidate(Candidate: integer);
  var
    CandidatePosition, InsertPos: integer;
  begin
    CandidatePosition := CandidatePositionOf(Candidate);
    if (CandidatePosition <= 0) or (CandidatePosition > MaxFedPos) then exit;
    InsertPos := CandidateCount;
    while (InsertPos > 0) and
      (CandidatePositionOf(CandidateOrder[InsertPos - 1]) > CandidatePosition) do
    begin
      CandidateOrder[InsertPos] := CandidateOrder[InsertPos - 1];
      Dec(InsertPos);
    end;
    CandidateOrder[InsertPos] := Candidate;
    Inc(CandidateCount);
    if Candidate < 0 then Inc(KVPointCandidatesLeft);
  end;
  function CandidateMatches(Candidate: integer): boolean;
  var
    ResumePoint: TCacheResumePoint;
  begin
    if Candidate >= 0 then
      Result := ((not HasAttention) or (TokenPos <= LivePrefix)) and
        (CheckpointInfo[Candidate].PrefixHash = Hash) and
        TokenPrefixGuardMatches(CheckpointInfo[Candidate].Guard, PromptIds,
          TokenPos)
    else
    begin
      ResumePoint := SlotPointOf(Candidate);
      Result := (ResumePoint.PrefixHash = Hash) and
        TokenPrefixGuardMatches(ResumePoint.Guard, PromptIds, TokenPos);
    end;
  end;
begin
  LivePrefix := 0;
  ResumeSlot := -1;
  ResumeKVSlot := -1;
  ResumeKVPoint := cspReplyEnd;
  MaxFedPos := Length(PromptIds) - 1;
  CandidateCount := 0;
  KVPointCandidatesLeft := 0;
  MaxSlotPos := High(Checkpoints);
  for SlotPos := 0 to MaxSlotPos do AddCandidate(SlotPos);
  MaxSlotPos := High(KVSlots);
  for SlotPos := 0 to MaxSlotPos do
    if KVSlots[SlotPos].Points[cspReplyEnd].Position > 0 then
      for Point := Low(TConversationSlotPoint) to High(TConversationSlotPoint) do
        AddCandidate(-1 - (SlotPos * csPointCount + Ord(Point)));
  // A checkpoint holds no attention K/V: on a net with attention its rows
  // must still be in the live cache, i.e. at or below LivePrefix. A slot
  // carries its own K/V, so its points have no such limit.
  HasAttention := Session.SDPACount > 0;
  LivePrefixBound := Min(Length(CachedTokens), Length(PromptIds));
  LiveMatching := LivePrefixBound > 0;
  Hash := csTokenPrefixHashSeed;
  TokenPos := 0;
  OrderPos := 0;
  while true do
  begin
    // Hash covers PromptIds[0..TokenPos-1]; candidates come in Position order.
    while (OrderPos < CandidateCount) and
      (CandidatePositionOf(CandidateOrder[OrderPos]) = TokenPos) do
    begin
      Candidate := CandidateOrder[OrderPos];
      if Candidate < 0 then Dec(KVPointCandidatesLeft);
      if CandidateMatches(Candidate) then
      begin
        if Candidate >= 0 then ResumeSlot := Candidate
        else
        begin
          ResumeKVSlot := (-1 - Candidate) div csPointCount;
          ResumeKVPoint :=
            TConversationSlotPoint((-1 - Candidate) mod csPointCount);
        end;
      end;
      Inc(OrderPos);
    end;
    if LiveMatching and (TokenPos >= LivePrefixBound) then
      LiveMatching := false;
    // LivePrefix is final once LiveMatching is off; with attention only a
    // slot point past it can still be resumed.
    if (not LiveMatching) and ((OrderPos >= CandidateCount) or
      (HasAttention and (KVPointCandidatesLeft = 0))) then break;
    if LiveMatching then
    begin
      if CachedTokens[TokenPos] = PromptIds[TokenPos] then Inc(LivePrefix)
      else LiveMatching := false;
    end;
    if OrderPos < CandidateCount then
      Hash := FoldTokenIntoPrefixHash(Hash, PromptIds[TokenPos]);
    Inc(TokenPos);
  end;
end;

// The single eviction order of the checkpoints and the conversation slots:
// A goes before B when it was used in an earlier turn, or shallower on a tie.
function IsLongerUnused(TurnA, TurnB, PositionA, PositionB: integer): boolean;
begin
  Result := (TurnA < TurnB) or ((TurnA = TurnB) and (PositionA < PositionB));
end;

function TChatEngine.DeleteTheLongestUnusedCheckpoint(): integer;
var
  SlotPos, MaxSlotPos: integer;
begin
  Result := -1;
  MaxSlotPos := High(Checkpoints);
  for SlotPos := 0 to MaxSlotPos do
  begin
    if Checkpoints[SlotPos].Position <= 0 then continue;
    if (Result < 0) or IsLongerUnused(CheckpointInfo[SlotPos].LastUsedTurn,
      CheckpointInfo[Result].LastUsedTurn, Checkpoints[SlotPos].Position,
      Checkpoints[Result].Position) then Result := SlotPos;
  end;
  if Result < 0 then
    raise Exception.Create('TChatEngine.DeleteTheLongestUnusedCheckpoint:' +
      ' the store holds no checkpoint');
  Checkpoints[Result].Position := 0;
end;

procedure TChatEngine.CaptureCheckpoint(ASession: TNNetStreamingDecoder;
  const Tokens: TNeuralIntegerArray; FedPos: integer; PrefixHash: UInt64;
  Kind: TCacheCheckpointKind);
var
  SlotPos, MaxSlotPos, FreeSlot: integer;
begin
  if (FedPos <= 0) or (Length(Checkpoints) = 0) then exit;
  MaxSlotPos := High(Checkpoints);
  FreeSlot := -1;
  for SlotPos := 0 to MaxSlotPos do
  begin
    if Checkpoints[SlotPos].Position <= 0 then
    begin
      if FreeSlot < 0 then FreeSlot := SlotPos;
    end
    else if (Checkpoints[SlotPos].Position = FedPos) and
      (CheckpointInfo[SlotPos].PrefixHash = PrefixHash) and
      TokenPrefixGuardMatches(CheckpointInfo[SlotPos].Guard, Tokens, FedPos) then
    begin
      CheckpointInfo[SlotPos].LastUsedTurn := CurrentTurn;
      if Kind > CheckpointInfo[SlotPos].Kind then
        CheckpointInfo[SlotPos].Kind := Kind;
      exit;
    end;
  end;
  if FreeSlot < 0 then FreeSlot := DeleteTheLongestUnusedCheckpoint();
  // Position stays 0 until the copy returns, so a capture that raises leaves
  // a free entry rather than a half-written checkpoint.
  ASession.CaptureStateInto(Checkpoints[FreeSlot]);
  CheckpointInfo[FreeSlot].PrefixHash := PrefixHash;
  FillTokenPrefixGuard(Tokens, FedPos, CheckpointInfo[FreeSlot].Guard);
  CheckpointInfo[FreeSlot].LastUsedTurn := CurrentTurn;
  CheckpointInfo[FreeSlot].Kind := Kind;
  Checkpoints[FreeSlot].Position := FedPos;
end;

procedure TChatEngine.FreeCheckpoints();
var
  SlotPos, MaxSlotPos: integer;
begin
  MaxSlotPos := High(Checkpoints);
  for SlotPos := 0 to MaxSlotPos do Checkpoints[SlotPos].Free;
  SetLength(Checkpoints, 0);
  SetLength(CheckpointInfo, 0);
  SetLength(CandidateOrder, 0);
end;

function TChatEngine.DeleteTheLongestUnusedKVSlot(ExcludeSlot: integer): integer;
var
  SlotPos, MaxSlotPos: integer;
begin
  Result := -1;
  MaxSlotPos := High(KVSlots);
  for SlotPos := 0 to MaxSlotPos do
  begin
    if (KVSlots[SlotPos].Points[cspReplyEnd].Position <= 0) or
      (SlotPos = ExcludeSlot) then continue;
    if (Result < 0) or IsLongerUnused(KVSlots[SlotPos].LastUsedTurn,
      KVSlots[Result].LastUsedTurn,
      KVSlots[SlotPos].Points[cspReplyEnd].Position,
      KVSlots[Result].Points[cspReplyEnd].Position) then Result := SlotPos;
  end;
  if Result >= 0 then KVSlots[Result].Points[cspReplyEnd].Position := 0;
end;

procedure TChatEngine.SaveLiveConversation(ExcludeSlot: integer);
var
  SlotPos, MaxSlotPos, TargetSlot, LiveLen: integer;
  Point: TConversationSlotPoint;
  KeepLastUserState: boolean;
begin
  LiveLen := Length(CachedTokens);
  if (Length(KVSlots) = 0) or (LiveLen <= 0) or
    (LivePoints[cspReplyEnd].Position <> LiveLen) then exit;
  {$IFDEF Debug}
  Assert(ActiveSession = Session,
    'TChatEngine: the cached conversation is not in Session');
  {$ENDIF}
  MaxSlotPos := High(KVSlots);
  TargetSlot := -1;
  for SlotPos := 0 to MaxSlotPos do
    if (KVSlots[SlotPos].Points[cspReplyEnd].Position = LiveLen) and
      (KVSlots[SlotPos].Points[cspReplyEnd].PrefixHash =
       LivePoints[cspReplyEnd].PrefixHash) and
      TokenPrefixGuardMatches(KVSlots[SlotPos].Points[cspReplyEnd].Guard,
        CachedTokens, LiveLen) then
    begin
      KVSlots[SlotPos].LastUsedTurn := CurrentTurn;
      exit;
    end;
  for SlotPos := 0 to MaxSlotPos do
    if (TargetSlot < 0) and
      (KVSlots[SlotPos].Points[cspReplyEnd].Position <= 0) then
      TargetSlot := SlotPos;
  if TargetSlot < 0 then TargetSlot := DeleteTheLongestUnusedKVSlot(ExcludeSlot);
  if TargetSlot < 0 then exit;
  // The recurrent state at the last-user point is copied, not moved: the
  // next prompt may share it and keep resuming from the live copy.
  KeepLastUserState := Assigned(LiveUserState) and
    (LivePoints[cspLastUser].Position > 0) and
    (LiveUserState.Position = LivePoints[cspLastUser].Position);
  // The slot stays free until every copy returns; a failed save costs this
  // conversation its slot, not the request.
  KVSlots[TargetSlot].Points[cspReplyEnd].Position := 0;
  try
    if KVSlots[TargetSlot].State.CacheLength > LiveLen then
      KVSlots[TargetSlot].State.Clear();
    Session.SnapshotInto(KVSlots[TargetSlot].State);
    if KeepLastUserState then
      CopyStateCheckpoint(LiveUserState, KVSlots[TargetSlot].LastUserState);
  except
    on E: Exception do
    begin
      Notice('[conversation slot save failed: ' + E.Message + ']');
      exit;
    end;
  end;
  KVSlots[TargetSlot].Points := LivePoints;
  if Assigned(LiveUserState) and not KeepLastUserState then
    KVSlots[TargetSlot].Points[cspLastUser].Position := 0;
  // The system point needs the recurrent state too; a net with recurrent
  // layers resumes it from the cache checkpoints instead.
  if Assigned(LiveUserState) then
    KVSlots[TargetSlot].Points[cspSystem].Position := 0;
  for Point := Low(TConversationSlotPoint) to High(TConversationSlotPoint) do
    if KVSlots[TargetSlot].Points[Point].Position > LiveLen then
      KVSlots[TargetSlot].Points[Point].Position := 0;
  KVSlots[TargetSlot].LastUsedTurn := CurrentTurn;
  Inc(KVSlotSaves);
end;

procedure TChatEngine.FreeKVSlots();
var
  SlotPos, MaxSlotPos: integer;
begin
  MaxSlotPos := High(KVSlots);
  for SlotPos := 0 to MaxSlotPos do
  begin
    KVSlots[SlotPos].State.Free;
    KVSlots[SlotPos].LastUserState.Free;
  end;
  SetLength(KVSlots, 0);
  FreeAndNil(LiveUserState);
  ClearLivePoints();
end;

procedure TChatEngine.KeepLivePointsUpTo(Limit: integer);
var
  Point: TConversationSlotPoint;
begin
  for Point := Low(TConversationSlotPoint) to High(TConversationSlotPoint) do
    if LivePoints[Point].Position > Limit then
      LivePoints[Point].Position := 0;
  if Assigned(LiveUserState) and
    ((LiveUserState.Position > Limit) or
     (LiveUserState.Position <> LivePoints[cspLastUser].Position)) then
  begin
    LiveUserState.Position := 0;
    LivePoints[cspLastUser].Position := 0;
  end;
end;

procedure TChatEngine.CopyStateCheckpoint(Src,
  Dst: TNNetDecoderStateCheckpoint);
begin
  {$IFDEF Debug}
  Assert(not ReuseOK, 'TChatEngine: CopyStateCheckpoint on a live-route net');
  {$ENDIF}
  Session.RestoreStateFrom(Src);
  Session.CaptureStateInto(Dst);
  Dst.Position := Src.Position;
end;

procedure TChatEngine.ClearLivePoints();
var
  Point: TConversationSlotPoint;
begin
  for Point := Low(TConversationSlotPoint) to High(TConversationSlotPoint) do
  begin
    LivePoints[Point].Position := 0;
    LivePoints[Point].PrefixHash := csTokenPrefixHashSeed;
    FillChar(LivePoints[Point].Guard, SizeOf(LivePoints[Point].Guard), 0);
  end;
  if Assigned(LiveUserState) then LiveUserState.Position := 0;
end;

procedure TChatEngine.KVSlotBytes(out HostBytes, OpenCLBytes: int64);
var
  SlotPos, MaxSlotPos: integer;
  procedure AddState(State: TNNetDecoderStateCheckpoint);
  begin
    if not Assigned(State) then exit;
    Inc(OpenCLBytes, State.OpenCLBytes());
    Inc(HostBytes, State.Bytes() - State.OpenCLBytes());
  end;
begin
  HostBytes := 0;
  OpenCLBytes := 0;
  MaxSlotPos := High(KVSlots);
  for SlotPos := 0 to MaxSlotPos do
  begin
    Inc(HostBytes, KVSlots[SlotPos].State.Bytes());
    AddState(KVSlots[SlotPos].LastUserState);
  end;
  AddState(LiveUserState);
end;

procedure TChatEngine.CheckpointStoreStats(out Stored: integer;
  out KindCounts: TCacheCheckpointKindCounts;
  out HostBytes, OpenCLBytes: int64);
var
  SlotPos, MaxSlotPos: integer;
begin
  Stored := 0;
  FillChar(KindCounts, SizeOf(KindCounts), 0);
  HostBytes := 0;
  OpenCLBytes := 0;
  MaxSlotPos := High(Checkpoints);
  for SlotPos := 0 to MaxSlotPos do
  begin
    Inc(OpenCLBytes, Checkpoints[SlotPos].OpenCLBytes());
    Inc(HostBytes, Checkpoints[SlotPos].Bytes() -
      Checkpoints[SlotPos].OpenCLBytes());
    if Checkpoints[SlotPos].Position > 0 then
    begin
      Inc(Stored);
      Inc(KindCounts[CheckpointInfo[SlotPos].Kind]);
    end;
  end;
end;

procedure TChatEngine.SwitchTo(Target: TNNetStreamingDecoder);
begin
  if Target = ActiveSession then exit;
  // One deep copy of the live state each way. The hint sizes TransferSnap for
  // the whole context on the first switch, so later switches allocate nothing.
  ActiveSession.SnapshotInto(TransferSnap, SeqLen);
  Target.RestoreSnapshot(TransferSnap);
  ActiveSession := Target;
end;

function TChatEngine.PlanPrefillLadder(TokenCount: integer; out WindowLen,
  WindowCount, TailLen, TailCount: integer): TNNetStreamingDecoder;
begin
  WindowLen := 0;
  WindowCount := 0;
  TailLen := 0;
  TailCount := 0;
  if Assigned(WindowSession) then
  begin
    WindowLen := WindowIn.SizeX;
    WindowCount := TokenCount div WindowLen;
    if Assigned(TailSession) then
    begin
      TailLen := TailIn.SizeX;
      TailCount := (TokenCount - WindowCount * WindowLen) div TailLen;
    end;
  end;
  if WindowCount > 0 then Result := WindowSession
  else if TailCount > 0 then Result := TailSession
  else Result := Session;
end;

// Whole windows of WindowLen through WindowSession, whole windows of TailLen
// of what is left through TailSession, then the fewer than TailLen ids left
// one at a time through Session (neuraldecode.FeedPrefillLadder); a window
// that would pass the SeqLen-row cache falls to the narrower rungs.
procedure TChatEngine.FeedPrefillLadder(const Tokens: TNeuralIntegerArray;
  FromPos, ToPos: integer; InV: TNNetVolume; OnFed: TNNetPrefillFedEvent;
  out WindowsFed, TailWindowsFed: integer);
var
  RungWindowsFed: array[0..2] of integer;

  // Fires OnPrefillStep, then arms the attachment rows of the window
  // (LoadPromptWindow) around the forward; text-only windows only step.
  procedure StepWindow(StepSession: TNNetStreamingDecoder; Window: TNNetVolume;
    FirstPos: integer);
  var
    Armed: TNNetEmbedding;
  begin
    if Assigned(OnPrefillStep) then OnPrefillStep();
    Armed := LoadPromptWindow(StepSession, Window, Tokens, FirstPos,
      Window.SizeX);
    try
      StepAtRopePositions(StepSession, Window, FirstPos, {WithLogits=}false);
    finally
      if Assigned(Armed) then Armed.ClearRowOverrides();
    end;
  end;

begin
  RungWindowsFed[0] := 0;
  RungWindowsFed[1] := 0;
  RungWindowsFed[2] := 0;
  try
    neuraldecode.FeedPrefillLadder([WindowSession, TailSession, Session],
      [WindowIn, TailIn, InV], Tokens, FromPos, ToPos, SeqLen, TransferSnap,
      ActiveSession, RungWindowsFed, OnFed, @StepWindow);
  finally
    // also after a raise: the windows fed before it
    WindowsFed := RungWindowsFed[0];
    TailWindowsFed := RungWindowsFed[1];
  end;
end;

procedure TChatEngine.ResetLiveState();
begin
  SetLength(CachedTokens, 0);
  FreeRetainedSoftTokens();
  ClearLivePoints();
  Session.Reset();
  if Assigned(WindowSession) then WindowSession.Reset();
  if Assigned(TailSession) then TailSession.Reset();
  ActiveSession := Session;
end;

function TChatEngine.GrammarStopIds(): TNeuralIntegerArray;
begin
  Result := nil;
  if Length(MarkerIds) = 1 then Result := Copy(MarkerIds);
  if Tokenizer.EosId >= 0 then
  begin
    SetLength(Result, Length(Result) + 1);
    Result[High(Result)] := Tokenizer.EosId;
  end;
end;

function TChatEngine.CreateGrammarProcessor(
  const GBNFText: string): TChatGrammarProcessor;
var
  StopIds: TNeuralIntegerArray;
begin
  StopIds := GrammarStopIds();
  if Length(StopIds) = 0 then
    raise ENeuralChatError.Create('it has no single token that ends a reply');
  Result := TChatGrammarProcessor.Create(GBNFText, Tokenizer, StopIds,
    csJSONSchemaMaxActiveCount);
end;

// The options that lower the OpenCL memory of a model with these weights.
function LessOpenCLMemoryAdvice(WeightMode: TChatWeightMode): string;
begin
  case WeightMode of
    cwmFP32: Result := '--int8, --int4 and a smaller --ctx need less GPU memory';
    cwmInt8: Result := '--int4 and a smaller --ctx need less GPU memory';
  else Result := 'a smaller --ctx needs less GPU memory';
  end;
end;

procedure TChatEngine.BeginCall(const Caller: string);
begin
  if not Loaded then
  begin
    // NN is there after a failed reply, and not before a load.
    if Assigned(NN) and (OpenCLProblem <> '') then
      raise EChatOpenCLFailure.Create(OpenCLProblem);
    raise Exception.Create('TChatEngine.' + Caller + ' before LoadModel');
  end;
  {$IFDEF OpenCL}
  OpenCLFailureMark := OpenCLFailureCount();
  {$ENDIF}
end;

procedure TChatEngine.CheckOpenCLStep();
{$IFDEF OpenCL}
var
  FailureCount: integer;
begin
  if not Assigned(GpuCL) then exit;
  FailureCount := OpenCLFailureCount() - OpenCLFailureMark;
  if FailureCount = 0 then exit;
  // A buffer whose upload failed counts as uploaded, so a later reply could be
  // wrong without a failing call: the engine takes no more calls.
  Loaded := false;
  OpenCLProblem := Format('the GPU failed during the reply (%d OpenCL call(s),' +
    ' most likely because GPU memory ran out), so the reply was stopped. Load' +
    ' the model again: %s, and --cpu needs none',
    [FailureCount, LessOpenCLMemoryAdvice(Opt.WeightMode)]);
  raise EChatOpenCLFailure.Create(OpenCLProblem);
end;
{$ELSE}
begin
end;
{$ENDIF}

{$IFDEF OpenCL}
type
  // The nets of a load could not run on the GPU; the message says why.
  // TChatEngine.LoadModel answers it with a load for the CPU.
  EChatOpenCLLoadError = class(Exception);

// Why the device cannot run neural.cl; '' when it can. The process keeps the
// compiled program, so the arming does not compile it again.
function OpenCLStartProblem(EasyCL: TEasyOpenCL;
  PlatformIdx, DeviceIdx: integer): string;
var
  Kernel: TNeuralKernel;
begin
  if FindNeuralKernelSource() = '' then
    exit('the file neural.cl was not found; it belongs next to the program');
  Kernel := TNeuralKernel.Create(EasyCL.PlatformIds[PlatformIdx],
    EasyCL.Devices[DeviceIdx], 'cai_dot_product', {pHideMessages=}true);
  if (Kernel.Context = nil) or (Kernel.Commands = nil) then
    Result := 'the GPU did not start OpenCL, most likely because it has no' +
      ' memory left'
  else if Kernel.Kernel = nil then
    Result := 'neural.cl did not compile for this GPU'
  else Result := '';
  Kernel.Free;
end;

// The count is of the whole process: a failure in another thread meanwhile
// only costs a load on the CPU that was not needed.
procedure TChatEngine.CheckOpenCLLoad(FailureMark: integer);
var
  FailureCount: integer;
begin
  FailureCount := OpenCLFailureCount() - FailureMark;
  if FailureCount <> 0 then
    raise EChatOpenCLLoadError.Create(Format('%d OpenCL call(s) failed while' +
      ' the model was loaded on the GPU, most likely because GPU memory ran' +
      ' out', [FailureCount]));
end;

function TChatEngine.LoadsNNInParts(): boolean;
begin
  Result := Assigned(GpuCL) and (Opt.WeightMode = cwmFP32) and
    Opt.LowMemory and PretrainedModelTypeUsesLlamaBuilderDirectly(ModelType);
end;

procedure TChatEngine.SetNNOpenCLOptions(Net: TNNet);
begin
  // Read by TNNetLayerConcatedWeights.EnableOpenCL when it acquires the half
  // kernel: it sizes the half B buffer, and a later write does nothing.
  Net.OpenCLFP16 := Opt.ExperimentalFP16;
  Net.ReleaseUploadedHostWeights := Opt.LowMemory;
  // No chat code reads a linear's output: the hidden state is the final
  // norm's. The twins are not armed: their tiled grid never fuses.
  Net.FuseOpenCLResidualSums := true;
end;

procedure TChatEngine.ArmLoadedLayers(Net: TNNet;
  FirstLayerIdx, LastLayerIdx: integer);
begin
  try
    if not Net.OpenCLArmingUnfinished then
    begin
      SetNNOpenCLOptions(Net);
      if not Net.BeginOpenCLArming(GpuCL.PlatformIds[Opt.GpuPlatform],
        GpuCL.Devices[Opt.GpuDevice], Opt.GpuSharedKernel) then
        raise EChatOpenCLLoadError.Create('OpenCL could not be started');
    end;
    Net.ArmOpenCLLayers(FirstLayerIdx, LastLayerIdx);
  except
    on Exception do
    begin
      CheckOpenCLLoad(OpenCLFailureMark);
      raise;
    end;
  end;
  CheckOpenCLLoad(OpenCLFailureMark);
end;

procedure TChatEngine.ArmNNAndCheck(FailureMark: integer);
begin
  try
    ArmNNOnOpenCL();
  except
    // Weights that cannot be read back raise: that is a failed call too.
    on Exception do
    begin
      CheckOpenCLLoad(FailureMark);
      raise;
    end;
  end;
  CheckOpenCLLoad(FailureMark);
  if not NN.OpenCLEnabled() then
    raise EChatOpenCLLoadError.Create('OpenCL could not be started');
end;

procedure TChatEngine.ArmNNOnOpenCL();
begin
  if NN.OpenCLArmingUnfinished then NN.FinishOpenCLArming()
  else
    NN.EnableOpenCL(GpuCL.PlatformIds[Opt.GpuPlatform],
      GpuCL.Devices[Opt.GpuDevice], Opt.GpuSharedKernel);
end;

procedure TChatEngine.ArmTwinsOnOpenCL();
begin
  if Assigned(WindowNN) then
  begin
    WindowNN.OpenCLFP16 := Opt.ExperimentalFP16;
    // A borrowing twin must live in NN's OpenCL context to retain
    // NN's resident codes (a context of its own cannot share cl_mem).
    if WindowBorrowsWeights then
      WindowNN.EnableOpenCLInContextOf(NN, Opt.GpuSharedKernel)
    else
      WindowNN.EnableOpenCL(GpuCL.PlatformIds[Opt.GpuPlatform],
        GpuCL.Devices[Opt.GpuDevice], Opt.GpuSharedKernel);
  end;
  if Assigned(TailNN) then // only built when it borrows
  begin
    TailNN.OpenCLFP16 := Opt.ExperimentalFP16;
    TailNN.EnableOpenCLInContextOf(NN, Opt.GpuSharedKernel);
  end;
end;

procedure TChatEngine.RunFirstOpenCLStep();
var
  Tokens: TNeuralIntegerArray;
  InV: TNNetVolume;
  FedCount, WindowLen, WindowCount, TailLen, TailCount, SlotPos: integer;
begin
  FedCount := 1;
  if Assigned(WindowIn) then Inc(FedCount, WindowIn.SizeX);
  if Assigned(TailIn) then Inc(FedCount, TailIn.SizeX);
  FedCount := Min(FedCount, SeqLen - 1);
  SetLength(Tokens, FedCount); // the ids do not matter: all 0
  InV := TNNetVolume.Create(1, 1, 1);
  try
    ActiveSession := PlanPrefillLadder(FedCount, WindowLen, WindowCount,
      TailLen, TailCount);
    ActiveSession.Reset();
    FeedPrefillLadder(Tokens, 0, FedCount, InV, nil, WindowCount, TailCount);
    for SlotPos := 0 to High(Checkpoints) do
      Session.CaptureStateInto(Checkpoints[SlotPos]);
    for SlotPos := 0 to High(KVSlots) do
      if Assigned(KVSlots[SlotPos].LastUserState) then
        Session.CaptureStateInto(KVSlots[SlotPos].LastUserState);
    if Assigned(LiveUserState) then Session.CaptureStateInto(LiveUserState);
    InV.FData[0] := 0;
    StepAtRopePositions(Session, InV, FedCount, not Opt.OmitLMHead);
    // Without logits the last output stays on the GPU: reading it waits for the
    // queue, whose failed launches are counted then.
    if Opt.OmitLMHead then NN.GetLastLayer().ForceOutputOnRAM();
  finally
    InV.Free;
  end;
  ResetLiveState();
end;

function TChatEngine.LoadModel(const AOpt: TChatOptions;
  out ErrorMsg: string): boolean;
const
  csCPULoadFailure = 'the GPU could not take the model, and loading it for' +
    ' the CPU failed too: ';
var
  CPUOpt: TChatOptions;
begin
  CPUOpt := AOpt; // AOpt may be Opt itself, which the load changes
  CPUOpt.Gpu := false;
  OpenCLProblem := '';
  try
    exit(LoadModelOnce(AOpt, ErrorMsg));
  except
    on E: EChatOpenCLLoadError do OpenCLProblem := E.Message;
  end;
  // Everything of the failed load goes first, so that neither host nor OpenCL
  // memory holds two models. The program cache holds the OpenCL context.
  FreeLoadedModel();
  ClearOpenCLProgramCache();
  ReturnFreedHostMemory();
  Notice('[--gpu: ' + OpenCLProblem + '. The model is loaded again and runs' +
    ' on the CPU, which is much slower; ' +
    LessOpenCLMemoryAdvice(CPUOpt.WeightMode) + ']');
  try
    Result := LoadModelOnce(CPUOpt, ErrorMsg);
    if not Result then ErrorMsg := csCPULoadFailure + ErrorMsg;
  except
    on E: Exception do
    begin
      Result := false;
      ErrorMsg := csCPULoadFailure + E.Message;
    end;
  end;
  if not Result then FreeLoadedModel();
end;
{$ELSE}
function TChatEngine.LoadModel(const AOpt: TChatOptions;
  out ErrorMsg: string): boolean;
begin
  Result := LoadModelOnce(AOpt, ErrorMsg);
end;
{$ENDIF}

function TChatEngine.LoadModelOnce(const AOpt: TChatOptions;
  out ErrorMsg: string): boolean;
var
  TokenizerFile, TokenizerConfigFile, Marker, Line: string;
  GGUFFile: string;             // the .gguf checkpoint file Opt.ModelDir names
  IsGGUF: boolean;              // ResolvePretrainedGGUFFile found GGUFFile
  GGUFSettings: TGGUFChatSettings;
  SamplingSource: string;       // where the sampling defaults come from
  LoadStart: QWord;             // per-phase load wall clock (tokenizer,
                                // checkpoint + caches, GPU weight upload)
  Cnt, LastIdx: integer;
  Int4LayerCount: integer;      // layers holding int4 weights after --int4
  Int4DirectLayerCount: integer; // of those, loaded straight from Q4_0 blocks
  Int4RowLayerCount: integer;   // of those, quantized from the checkpoint rows
  TwinBytes: int64;             // the prefill twins' NonWeightBytes
  CheckpointsGiven: boolean;    // --cache-checkpoints N was on the command line
  KVSlotsGiven: boolean;        // --kv-slots N was on the command line
  PrefillWindowIsDefault: boolean; // csDefaultPrefillWindow, not typed
  OpenCLOn: boolean;            // OpenCL offload is live (not fallen back)
  LoadedInParts: boolean;       // NN is on the GPU as soon as it is loaded
  {$IFDEF OpenCL}
  FailureMark: integer;         // OpenCLFailureCount before the arming
  HostPrefillStep: TChatNotifyEvent; // OnPrefillStep as the host set it
  Int4Layers, HalfScaleLayers: integer; // int4 layers of NN after the
                                // upload; of those, with half block scales
  {$ENDIF}
  SlotPos: integer;
  ChannelId: integer;           // a Gemma 4 thought-channel delimiter id
  MarkerTokenIds: TNeuralIntegerArray; // an attachment marker, encoded
  MMProblem: string;            // why the attachment config did not load
  VisionOffReason: string;      // ChatVisionOffReason of this load
  ImageInput: boolean;          // the nets take Qwen3.5 image rows (M-RoPE)
begin
  Result := false;
  ErrorMsg := '';
  Opt := AOpt;

  // A .gguf checkpoint file carries the tokenizer, chat template, context
  // length and architecture that a model directory keeps in JSON files.
  try
    IsGGUF := ResolvePretrainedGGUFFile(Opt.ModelDir, GGUFFile);
    if IsGGUF then GGUFSettings := ReadGGUFChatSettings(GGUFFile);
  except
    // Too little memory is no fault of the file: the caller words it.
    on E: EOutOfMemory do raise;
    on E: EAccessViolation do raise;
    on E: Exception do
    begin
      ErrorMsg := E.Message;
      exit;
    end;
  end;

  // Tokenizer + chat format.
  if not IsGGUF then
  begin
    TokenizerFile := IncludeTrailingPathDelimiter(Opt.ModelDir) +
      'tokenizer.json';
    if not FileExists(TokenizerFile) then
    begin
      ErrorMsg := 'No tokenizer.json found in ' + Opt.ModelDir;
      exit;
    end;
  end;
  Tokenizer := TNeuralHFTokenizer.Create();
  LoadStart := GetTickCount64();
  if IsGGUF then
  begin
    try
      Tokenizer.LoadFromGGUF(GGUFFile);
    except
      on E: EHFTokenizerError do
      begin
        ErrorMsg := E.Message;
        FreeAndNil(Tokenizer);
        exit;
      end;
    end;
  end
  else Tokenizer.LoadFromFile(TokenizerFile);
  Notice(Format('Tokenizer loaded in %.1fs.',
    [(GetTickCount64() - LoadStart) / 1000]));

  ChatTemplate := '';
  if IsGGUF then ChatTemplate := GGUFSettings.ChatTemplate
  else
  begin
    TokenizerConfigFile := IncludeTrailingPathDelimiter(Opt.ModelDir) +
      'tokenizer_config.json';
    if FileExists(TokenizerConfigFile) then
    try
      ChatTemplate := LoadChatTemplateString(TokenizerConfigFile);
    except
      // --format names the format, so it loads past a damaged file.
      on E: Exception do
        if Opt.FormatName = '' then raise;
    end;
  end;

  // 'raw' is a frontend-level mode, not a chat template, so it is
  // intercepted here and never reaches ChatFormatFromName (which returns
  // cfUnknown for it). ChatFormat stays cfUnknown in raw mode - that also
  // keeps EndOfTurnMarker() = '' (no stop marker, EOS/cap only).
  ChatFormat := cfUnknown;
  RawMode := LowerCase(Opt.FormatName) = 'raw';
  if RawMode then
  begin
    Notice('[raw completion mode (--format raw) - no chat template; the' +
      ' model continues the transcript; stops on EOS or --max-new-tokens]');
    if Opt.SystemPrompt <> '' then
    begin
      Notice('[--system ignored: no system role in raw mode]');
      Opt.SystemPrompt := '';
    end;
  end
  else if Opt.FormatName <> '' then
  begin
    ChatFormat := ChatFormatFromName(Opt.FormatName);
    if ChatFormat = cfUnknown then
    begin
      ErrorMsg := 'Unknown --format name: ' + Opt.FormatName;
      FreeAndNil(Tokenizer);
      exit;
    end;
  end
  else
  begin
    ChatFormat := DetectChatFormat(ChatTemplate);
    if ChatFormat = cfUnknown then
    begin
      Notice('[no chat template detected - defaulting to ChatML; override' +
        ' with --format]');
      ChatFormat := cfChatML;
    end;
  end;

  if Opt.Seed >= 0 then RandSeed := Opt.Seed
  else Randomize;

  // Default context window. KV-cache streamed decode (below) holds K/V for up
  // to CtxLen tokens PER HEAD PER LAYER, so cache memory grows as O(CtxLen)
  // (not the O(CtxLen^2) score buffers a full-recompute decode would allocate).
  // That linear cost buys the checkpoint's own context on the common models
  // (32768 for Qwen2.5), so with no --ctx we take max_position_embeddings
  // clamped to DefaultCtxCap (a .gguf: <arch>.context_length). Checkpoints
  // declaring more (Llama-3 at 131072) stop at the cap; --ctx N goes past it
  // if you have the RAM, and --kv-int8 quarters what the cache costs.
  if Opt.CtxLen <= 0 then
  begin
    if IsGGUF then Cnt := GGUFSettings.ContextLength
    else Cnt := ReadConfigInt(IncludeTrailingPathDelimiter(Opt.ModelDir) +
      'config.json', 'max_position_embeddings', DefaultCtxCap);
    if (Cnt <= 0) or (Cnt > DefaultCtxCap) then Cnt := DefaultCtxCap;
    Opt.CtxLen := Cnt;
    Notice(Format('[context not set - defaulting to %d tokens; override' +
      ' with --ctx N (KV-cache RAM grows ~O(ctx); --kv-int8 quarters it)]',
      [Opt.CtxLen]));
  end;

  // The OpenCL device is picked before the build: the default prefill window
  // below depends on whether OpenCL is on. EnableOpenCL runs after the build.
  {$IFDEF OpenCL}
  GpuCL := nil;
  if Opt.Gpu then
  begin
    Notice('[--gpu: starting OpenCL; the driver compiles neural.cl, which can' +
      ' take minutes the first time]');
    GpuCL := TEasyOpenCL.Create();
    if GpuCL.SelectPlatformAndDevice(Opt.GpuPlatform, Opt.GpuDevice,
      OpenCLProblem) then
      OpenCLProblem := OpenCLStartProblem(GpuCL, Opt.GpuPlatform,
        Opt.GpuDevice);
    if OpenCLProblem <> '' then
    begin
      Notice('[--gpu: ' + OpenCLProblem + ' - falling back to CPU]');
      FreeAndNil(GpuCL);
      Opt.Gpu := false; // the notices below speak of a CPU load
    end
    else
      Notice('[--gpu: OpenCL on ' + GpuCL.PlatformNames[Opt.GpuPlatform] +
        ' / ' + GpuCL.DeviceNames[Opt.GpuDevice] + ']');
  end;
  {$ENDIF}
  OpenCLOn := {$IFDEF OpenCL}Assigned(GpuCL){$ELSE}false{$ENDIF};
  if IsGGUF then ModelType := GGUFSettings.Architecture
  else ModelType := ReadModelType(IncludeTrailingPathDelimiter(Opt.ModelDir) +
    'config.json');
  if ModelType = '' then ModelType := 'unknown';
  // Attachments: read before the build, a Qwen3.5 vision checkpoint builds its
  // nets with M-RoPE layers. The towers load at first use.
  MMMarkersOK := false;
  HasMM := ReadChatAttachmentConfig(Opt.ModelDir, ModelType, MMConfig,
    MMProblem);
  VisionOffReason := ChatVisionOffReason(Opt.NoVision);
  if HasMM and MMConfig.HasVision and (VisionOffReason <> '') then
  begin
    MMConfig.HasVision := false;
    HasMM := MMConfig.HasAudio;
    Notice('[image attachments off: ' + VisionOffReason + ']');
  end;
  ImageInput := HasMM and MMConfig.HasVision and
    (MMConfig.Family = cafQwen3VL);
  ErrorMsg := ImageTokensProblem(Opt.ImageSoftTokens);
  if ErrorMsg <> '' then
  begin
    FreeAndNil(Tokenizer);
    exit;
  end;
  // A window must leave room in the cache for at least one more token: the
  // prompt is at most CtxLen-1 tokens and the last one is never prefilled.
  // A value the user typed that cannot be honoured is an error, not a
  // notice: a silently ignored window costs a full model load to discover.
  // The default window was not typed, so a tiny --ctx turns it off instead.
  PrefillWindowIsDefault := (not Opt.PrefillWindowSet) and
    (Opt.PrefillWindow = csDefaultPrefillWindow);
  if PrefillWindowIsDefault and (Opt.PrefillWindow >= Opt.CtxLen) then
    Opt.PrefillWindow := 0;
  if Opt.PrefillWindow >= Opt.CtxLen then
  begin
    ErrorMsg := Format('--prefill-window %d: must be below the context of' +
      ' %d tokens (raise it with --ctx N, or pick a smaller window)',
      [Opt.PrefillWindow, Opt.CtxLen]);
    FreeAndNil(Tokenizer);
    exit;
  end;
  // The tail twin's width: below the window, or there is none (1).
  if PrefillWindowFault(Opt.PrefillWindow, Opt.PrefillTailWindow) =
    pwfTailNotBelowWindow then
  begin
    if Opt.PrefillWindow = 0 then
    begin
      if PrefillWindowIsDefault then Line := Format(' (the default window' +
        ' %d is off: --ctx %d is not above it)',
        [csDefaultPrefillWindow, Opt.CtxLen])
      else Line := '';
      ErrorMsg := Format('--prefill-tail-window %d: needs --prefill-window N' +
        ' with N above it%s', [Opt.PrefillTailWindow, Line]);
    end
    else
    begin
      if PrefillWindowIsDefault then Line := ' (the default; raise it with' +
        ' --prefill-window N, or 1 builds no tail twin)'
      else Line := ' (1 builds no tail twin)';
      ErrorMsg := Format('--prefill-tail-window %d: must be below' +
        ' --prefill-window %d%s',
        [Opt.PrefillTailWindow, Opt.PrefillWindow, Line]);
    end;
    FreeAndNil(Tokenizer);
    exit;
  end;
  if Opt.PrefillWindow = 0 then Opt.PrefillTailWindow := 1
  else if Opt.PrefillTailWindow = 0 then
  begin
    Opt.PrefillTailWindow := DefaultPrefillTailWindow(Opt.PrefillWindow);
    // Every start with the default window would print it: typed only.
    if (Opt.PrefillTailWindow = 1) and not PrefillWindowIsDefault then
      Notice(Format('[--prefill-window %d: no tail twin, the default tail' +
        ' width %d is not below it (--prefill-tail-window T picks one)]',
        [Opt.PrefillWindow, csDefaultPrefillTailWindow]));
  end;
  // One slot cannot hold both turn-boundary checkpoints, and a store past
  // the cap is a typo; both stop the load like the window flags.
  CheckpointsGiven := Opt.CacheCheckpoints >= 0;
  if (Opt.CacheCheckpoints = 1) or
    (Opt.CacheCheckpoints > csMaxCacheCheckpoints) then
  begin
    ErrorMsg := Format('--cache-checkpoints %d: must be 0 (off) or 2 to %d',
      [Opt.CacheCheckpoints, csMaxCacheCheckpoints]);
    FreeAndNil(Tokenizer);
    exit;
  end;
  KVSlotsGiven := Opt.KVSlots >= 0;
  if not KVSlotsGiven then Opt.KVSlots := Opt.DefaultKVSlots;
  if (Opt.KVSlots < 0) or (Opt.KVSlots > csMaxKVSlots) then
  begin
    ErrorMsg := Format('--kv-slots %d: must be 0 (off) to %d',
      [Opt.KVSlots, csMaxKVSlots]);
    FreeAndNil(Tokenizer);
    exit;
  end;

  // The half B operand exists only inside the OpenCL matmuls. Reported and
  // cleared here: without OpenCL nothing would read the flag.
  if Opt.ExperimentalFP16 and (not Opt.Gpu) then
  begin
    Notice('[--experimental-fp16 ignored: OpenCL offload is off]');
    Opt.ExperimentalFP16 := false;
  end;
  if Opt.Int8Input and (Opt.WeightMode = cwmFP32) then
  begin
    Notice('[--int8-input ignored: it gives int8 input codes to layers with' +
      ' int8 weights, and --fp32 was requested]');
    Opt.Int8Input := false;
  end;

  // Model: generic architecture dispatch, inference-only, int8 by default.
  // Weight precision. Int8 is the default (less RAM and faster on CPU and
  // GPU); --fp32 opts into full-precision weights (more RAM, slower);
  // --int4 quantizes the convolution/projection layers further, on the CPU.
  case Opt.WeightMode of
    cwmInt8: Notice('[int8 weights (default) - less RAM, faster on CPU and GPU;' +
      ' on --gpu the codes stay resident on the device; --fp32 opts out]');
    cwmFP32: Notice('[--fp32: full-precision weights - more RAM, slower than int8]');
    cwmInt4: Notice('[--int4: Q4_0 tensors of a .gguf checkpoint load' +
      ' straight into int4 weight rows; the loader quantizes every other' +
      ' row-streamable tensor of an int4 layer straight to Q4_0, and' +
      ' TNNet.QuantizeWeightsInt4 requantizes the remaining int8 layers after' +
      ' the load; on --gpu the packed codes stay resident on the device;' +
      ' output quality below int8]');
  end;
  if IsGGUF then Notice(GGUFWeightDTypeNotice(GGUFSettings, Opt.WeightMode));
  if not Opt.LowMemory then
    Notice('[--max-fast-memory: concatenated weight cache kept - faster CPU' +
      ' forward, more RAM]')
  else if Opt.Gpu then
    Notice('[low-memory (default) - FP32 weights are freed from host memory' +
      ' once uploaded to the GPU; --max-fast-memory keeps them]')
  else
    Notice('[low-memory forward (default) - concatenated weight cache dropped,' +
      ' per-neuron compute; pass --max-fast-memory to keep the (faster)' +
      ' cache]');

  // Fused multi-head attention A/B (bit-identical output, performance only).
  // The global gates the importer's per-block fused-vs-per-head decision, so
  // it must be set BEFORE BuildFromPretrained. Restored after the build so a
  // second load in the same process is unaffected.
  // The direct Q4_0 -> int4 and FP32 row -> int4 weight routes read globals
  // too, for the same reason: they must reach LoadLlamaLinearWeights without
  // touching the signature of every importer between here and it. Restored
  // after the build.
  // The finally restores the globals even when the load raises.
  try
    NeuralAllowFusedAttention := not Opt.NoFusedAttn;
    if Opt.NoFusedAttn then
      Notice('[--no-fused-attn: per-head attention wiring (SplitChannels/SDPA/' +
        'DeepConcat) instead of the fused layer - bit-identical, A/B only]');

    Notice('Loading ' + Opt.ModelDir + ' ...');
    LoadStart := GetTickCount64();
    // Built at INPUT WIDTH 1 (pSeqLen=1): streamed decode feeds one token per
    // forward and the KV cache (budget = CtxLen, set on the session below) holds
    // the context. SeqLen is the cache budget, NOT the built input width.
    // A raising build must not leave the int4 routes on for the next load.
    try
      NeuralImportInt4FromQ4_0 := Opt.WeightMode = cwmInt4;
      NeuralImportInt4FromRows := Opt.WeightMode = cwmInt4;
      NeuralImportInt4LayerCount := 0;
      NeuralImportInt4FromRowsLayerCount := 0;
      NeuralPretrainedBnb4bitTensorCount := 0;
      if Opt.LoRAAdapterDir <> '' then
        Notice('[LoRA adapter ' + Opt.LoRAAdapterDir + ' merged into the' +
          ' weights as they load]');
      if Opt.OmitLMHead then
        Notice('[no LM head: the net ends at the final norm (hidden states' +
          ' for a decision head; no logits, no chat)]');
      LoadedInParts := false;
      {$IFDEF OpenCL}
      FailureMark := OpenCLFailureCount();
      if LoadsNNInParts() then
      begin
        OpenCLFailureMark := FailureMark;
        NeuralImportArmLayers := @ArmLoadedLayers;
      end;
      {$ENDIF}
      NN := BuildFromPretrained(Opt.ModelDir, {pSeqLen=}1,
        {pTrainable=}false, '', {pQuantizeInt8=}Opt.WeightMode <> cwmFP32,
        {pWeightOwner=}nil, Opt.LoRAAdapterDir, Opt.OmitLMHead, ImageInput,
        Opt.Mamba2FullWidthNorm);
      {$IFDEF OpenCL}
      NeuralImportArmLayers := nil; // a second full build is not NN
      LoadedInParts := NN.OpenCLArmingUnfinished;
      if LoadedInParts then ArmNNAndCheck(FailureMark);
      {$ENDIF}
      Int4DirectLayerCount := NeuralImportInt4LayerCount;
      Int4RowLayerCount := NeuralImportInt4FromRowsLayerCount;
      if NeuralPretrainedBnb4bitTensorCount > 0 then
        Notice(Format('[bnb 4-bit checkpoint: %d quantized linears decoded to' +
          ' FP32; under --int8 / --int4 their rows are quantized a second' +
          ' time]', [NeuralPretrainedBnb4bitTensorCount]));
      // --prefill-window: the width-N twin borrows NN's weights
      // (BuildFromPretrained with pWeightOwner: one checkpoint read, no weight
      // storage of its own) once NN's weight state is final, below. Model
      // types PretrainedModelTypeCanBuildWeightTwin refuses take the full
      // second build here instead; that twin then follows every step NN takes.
      // The default window does not pay for a second copy of the weights: it
      // turns itself off.
      if PrefillWindowIsDefault and (Opt.PrefillWindow > 0) and
        (not PretrainedModelTypeCanBuildWeightTwin(ModelType)) then
      begin
        if Opt.PrefillTailWindow > 1 then
          Notice(Format('[--prefill-tail-window %d ignored: model_type "%s"' +
            ' has no twin that shares the loaded weights, so the default' +
            ' prefill window is off (--prefill-window N builds a full second' +
            ' copy)]', [Opt.PrefillTailWindow, ModelType]));
        Opt.PrefillWindow := 0;
        Opt.PrefillTailWindow := 1;
      end;
      WindowBorrowsWeights := (Opt.PrefillWindow > 0) and
        PretrainedModelTypeCanBuildWeightTwin(ModelType);
      if (Opt.PrefillWindow > 0) and (not WindowBorrowsWeights) then
      begin
        Notice(Format('[--prefill-window %d: model_type "%s" has no twin that' +
          ' shares the loaded weights, so the width-%d twin is a full second' +
          ' build: checkpoint read twice, weights held twice in RAM and on the' +
          ' device]',
          [Opt.PrefillWindow, ModelType, Opt.PrefillWindow]));
        if Opt.PrefillTailWindow > 1 then
          Notice(Format('[--prefill-tail-window %d: no tail twin on the full' +
            ' second build, a third copy of the weights is not worth the' +
            ' leftover single steps]', [Opt.PrefillTailWindow]));
        Opt.PrefillTailWindow := 1;
        NeuralImportInt4LayerCount := 0;
        NeuralImportInt4FromRowsLayerCount := 0;
        WindowNN := BuildFromPretrained(Opt.ModelDir, {pSeqLen=}Opt.PrefillWindow,
          {pTrainable=}false, '', {pQuantizeInt8=}Opt.WeightMode <> cwmFP32,
          {pWeightOwner=}nil, Opt.LoRAAdapterDir, Opt.OmitLMHead, ImageInput,
          Opt.Mamba2FullWidthNorm);
      end;
    finally
      NeuralImportInt4FromQ4_0 := false;
      NeuralImportInt4FromRows := false;
      {$IFDEF OpenCL} NeuralImportArmLayers := nil; {$ENDIF}
    end;
    // Low-memory forward path, set independently of trainability. The importer
    // built inference-only with low memory ON (SetTrainable's pLowMemory default);
    // honor --max-fast-memory by re-sweeping the layers, then flush each weight
    // cache so the concatenated-weight cache is (re)built or dropped to match.
    // A net loaded in parts is in its final state: a flush would read every
    // uploaded weight back.
    if not LoadedInParts then
    begin
      NN.SetTrainable({pTrainable=}false, {pLowMemory=}Opt.LowMemory);
      LastIdx := NN.GetLastLayerIdx();
      for Cnt := 0 to LastIdx do
        NN.Layers[Cnt].FlushWeightCache();
    end;
    if Assigned(WindowNN) then
    begin
      WindowNN.SetTrainable({pTrainable=}false, {pLowMemory=}Opt.LowMemory);
      LastIdx := WindowNN.GetLastLayerIdx();
      for Cnt := 0 to LastIdx do
        WindowNN.Layers[Cnt].FlushWeightCache();
    end;
    if LoadedInParts then Line := ' and uploaded to the GPU part by part'
    else Line := '';
    Notice(Format('Model loaded in %.1fs%s.',
      [(GetTickCount64() - LoadStart) / 1000, Line]));

    // --int4 runs BEFORE EnableOpenCL: TNNetLayerConcatedWeights.QuantizeWeightsInt4
    // refuses a layer that already has OpenCL enabled.
    if Opt.WeightMode = cwmInt4 then
    begin
      // Counts the layers the loader already direct-loaded too: they exit
      // QuantizeWeightsInt4 immediately and it counts them as int4.
      Int4LayerCount := NN.QuantizeWeightsInt4();
      // The fallback twin quantizes its own copy; a borrowing twin does not
      // exist yet and will link NN's int4 tables as it is built.
      if Assigned(WindowNN) then WindowNN.QuantizeWeightsInt4();
      Notice('[--int4: Q4_0 int4 weights on ' + IntToStr(Int4LayerCount) +
        ' layers (' + IntToStr(Int4DirectLayerCount) +
        ' loaded directly from the checkpoint Q4_0 blocks, ' +
        IntToStr(Int4RowLayerCount) +
        ' quantized from the checkpoint rows by the loader, ' +
        IntToStr(Int4LayerCount - Int4DirectLayerCount - Int4RowLayerCount) +
        ' requantized from int8); the other weight layers' +
        ' stay int8; int8 input copy enabled on the int4 layers]');
    end;

    // The borrowing twin: NN's weight state is final (int8, or int4 above) and
    // OpenCL is not enabled on the twin yet, the order TNNetLayer.LinkWeightsFrom
    // needs. NN may be armed already: linking reads none of the weights that are
    // in OpenCL memory only.
    // NeuralAllowFusedAttention is still the build-time value, so the twin
    // gets the same graph. It takes no quantize step of its own (its layers
    // borrow), only the low-memory sweep that decides its own caches.
    if WindowBorrowsWeights then
    begin
      LoadStart := GetTickCount64();
      WindowNN := BuildFromPretrained(Opt.ModelDir, {pSeqLen=}Opt.PrefillWindow,
        {pTrainable=}false, '', {pQuantizeInt8=}Opt.WeightMode <> cwmFP32,
        {pWeightOwner=}NN, '', Opt.OmitLMHead, ImageInput);
      WindowNN.SetTrainable({pTrainable=}false, {pLowMemory=}Opt.LowMemory);
      LastIdx := WindowNN.GetLastLayerIdx();
      for Cnt := 0 to LastIdx do
        WindowNN.Layers[Cnt].FlushWeightCache();
      if Opt.PrefillTailWindow > 1 then
      begin
        TailNN := BuildFromPretrained(Opt.ModelDir,
          {pSeqLen=}Opt.PrefillTailWindow, {pTrainable=}false, '',
          {pQuantizeInt8=}Opt.WeightMode <> cwmFP32, {pWeightOwner=}NN, '',
          Opt.OmitLMHead, ImageInput);
        TailNN.SetTrainable({pTrainable=}false, {pLowMemory=}Opt.LowMemory);
        LastIdx := TailNN.GetLastLayerIdx();
        for Cnt := 0 to LastIdx do
          TailNN.Layers[Cnt].FlushWeightCache();
      end;
      Line := '';
      if Assigned(TailNN) then
        Line := Format(' and the width-%d tail twin', [Opt.PrefillTailWindow]);
      Notice(Format('[--prefill-window %d: width-%d twin%s built in %.1fs' +
        ' sharing the loaded weights (checkpoint read once; the twins hold' +
        ' %d weights of their own, plus their activations and KV caches)]',
        [Opt.PrefillWindow, Opt.PrefillWindow, Line,
         (GetTickCount64() - LoadStart) / 1000, WindowNN.CountWeights()]));
    end;
  finally
    NeuralAllowFusedAttention := true; // the global default
  end;

  {$IFDEF OpenCL}
  // OpenCL offload of the conv/linear matmuls. Enabling it builds each FP32
  // layer's concatenated weight cache for the upload; low memory frees it and
  // the host weights again layer by layer (ReleaseUploadedHostWeights), and a
  // pass that stays on the CPU reads them back. With --int8 the layers instead
  // arm the resident int8 device mode (cai_dot_product_int8): the quantized
  // codes + per-row scales are uploaded once and stay on the device.
  if Assigned(GpuCL) then
  begin
    if not Opt.GpuSharedKernel then
      Notice('[--no-gpu-shared-kernel: per-layer kernels and command queues - ' +
        'each layer waits for its sources, so --profile charges GPU time to ' +
        'layers instead of the queue drain; slower than shared]');
    if Opt.WeightMode = cwmInt4 then
      Notice('[--int4 with --gpu: cai_dot_product_int4_splitk reads the' +
        ' packed codes at half the int8 traffic; activations stay FP32 without' +
        ' --experimental-fp16]');
    LoadStart := GetTickCount64();
    // Before the arming; a borrowing twin uses NN's uploaded weights.
    if Assigned(WindowNN) then
      WindowNN.ReleaseUploadedHostWeights := Opt.LowMemory;
    if Assigned(TailNN) then
      TailNN.ReleaseUploadedHostWeights := Opt.LowMemory;
    if not LoadedInParts then
    begin
      SetNNOpenCLOptions(NN);
      FailureMark := OpenCLFailureCount();
      // A twin would upload again what failed here.
      ArmNNAndCheck(FailureMark);
    end;
    try
      ArmTwinsOnOpenCL();
    except
      // Weights that cannot be read back raise: that is a failed call too.
      on Exception do
      begin
        CheckOpenCLLoad(FailureMark);
        raise;
      end;
    end;
    CheckOpenCLLoad(FailureMark);
    if not LoadedInParts then
      Notice(Format('GPU weights uploaded in %.1fs.',
        [(GetTickCount64() - LoadStart) / 1000]));
    // After EnableOpenCL, which decides per layer whether the half kernel runs.
    if Opt.ExperimentalFP16 then
      Notice('[--experimental-fp16: the OpenCL matmuls of ' +
        IntToStr(NN.CountOpenCLFP16Layers()) + ' layers read their' +
        ' activations as half; weights, sums and results keep their type,' +
        ' logits are not bit-exact. A layer whose half kernel the OpenCL' +
        ' device rejects keeps FP32 activations. The speed effect depends on' +
        ' the device: compare --stats with and without the flag]');
    if Opt.WeightMode = cwmInt4 then
    begin
      Int4Layers := 0;
      HalfScaleLayers := 0;
      for Cnt := 0 to NN.CountLayers() - 1 do
        if (NN.Layers[Cnt] is TNNetLayerConcatedWeights) and
          TNNetLayerConcatedWeights(NN.Layers[Cnt]).WeightsQuantizedInt4 then
        begin
          Inc(Int4Layers);
          if NN.Layers[Cnt].OpenCLHalfBlockScales() then
            Inc(HalfScaleLayers);
        end;
      // PrepareForComputeInt4 keeps FP32 scales for a layer with a scale a
      // half cannot store exactly, so the logits do not change.
      Notice(Format('[--int4 with --gpu: block scales stored as half in %d of' +
        ' %d int4 layers, where every scale is exact in half' +
        ' (NEURAL_INT4_HALF_SCALES=0 keeps FP32)]',
        [HalfScaleLayers, Int4Layers]));
    end;
  end;
  {$ENDIF}

  // After EnableOpenCL: SetLayerProfiling caches each layer's OpenCL sources.
  if Opt.ProfileSync then
  begin
    NN.LayerProfiling := true;
    NNGroupNames := LinearShapeGroupNames(NN);
    if Assigned(WindowNN) then
    begin
      WindowNN.LayerProfiling := true;
      WindowGroupNames := LinearShapeGroupNames(WindowNN);
    end;
    if Assigned(TailNN) then
    begin
      TailNN.LayerProfiling := true;
      TailGroupNames := LinearShapeGroupNames(TailNN);
    end;
  end;

  // After BuildQuantInt8/QuantizeWeightsInt8 (an FP32 layer is skipped) and
  // after EnableOpenCL (the CPU verdict is what routes to the int8 x int8
  // kernel). The armed count is the user's confirmation that ordering held.
  if Opt.Int8Input then
  begin
    Line := IntToStr(NN.EnableInt8Input()) + ' layers hold int8 codes of' +
      ' their input (one scale per token)';
    // Whether a layer runs on OpenCL can change per forward (WillOpenCL), so
    // with OpenCL on the notice claims no count of int8 x int8 layers.
    if OpenCLOn then
      Line := Line + '; a layer that runs on OpenCL ignores them, a layer' +
        ' that runs on the CPU multiplies them by its quantized weights' +
        ' instead of the FP32 input, which changes the logits'
    else
      Line := Line + ' and multiply them by their quantized weights instead' +
        ' of the FP32 input: this speeds up prompt processing, not' +
        ' decode, and changes the logits (int4 linears do so without the' +
        ' option)';
    Notice('[--int8-input: ' + Line + ']');
    if Assigned(WindowNN) then WindowNN.EnableInt8Input();
    if Assigned(TailNN) then TailNN.EnableInt8Input();
  end;

  SeqLen := Opt.CtxLen;
  if Opt.OmitLMHead then VocabSize := 0
  else VocabSize := NN.GetLastLayer().Output.Depth;
  // int8 KV cache is armed at construction so the FP32 K/V buffers are never
  // allocated (a post-Create switch frees them, but the allocator arena may
  // keep the pages). Reset and cache-reuse truncation keep the int8 mode
  // (they only rewind the cache length).
  Session := TNNetStreamingDecoder.Create(NN, SeqLen, Opt.KVInt8);
  ActiveSession := Session;
  if Assigned(WindowNN) then
  begin
    WindowSession := TNNetStreamingDecoder.Create(WindowNN, SeqLen, Opt.KVInt8);
    WindowIn := TNNetVolume.Create(Opt.PrefillWindow, 1, 1);
    TransferSnap := TNNetDecoderSessionSnapshot.Create();
    if Assigned(TailNN) then
    begin
      TailSession := TNNetStreamingDecoder.Create(TailNN, SeqLen, Opt.KVInt8);
      TailIn := TNNetVolume.Create(Opt.PrefillTailWindow, 1, 1);
      Notice(Format('[--prefill-window %d: the prompt is prefilled %d tokens' +
        ' per forward on the width-%d twin, what those windows leave over %d' +
        ' tokens per forward on the tail twin, and the fewer than %d tokens' +
        ' left go one token at a time]',
        [Opt.PrefillWindow, Opt.PrefillWindow, Opt.PrefillWindow,
         Opt.PrefillTailWindow, Opt.PrefillTailWindow]));
    end
    else
      Notice(Format('[--prefill-window %d: the prompt is prefilled %d tokens' +
        ' per forward on the width-%d twin; the tail that does not fill a' +
        ' window goes one token at a time]',
        [Opt.PrefillWindow, Opt.PrefillWindow, Opt.PrefillWindow]));
    // The twins' whole host footprint besides the borrowed weights: layer
    // outputs, the convolution kernels' raw outputs and bias rows, the KV
    // caches their sessions just sized; inference-only layers keep no
    // per-step backward caches.
    TwinBytes := WindowNN.NonWeightBytes();
    if Assigned(TailNN) then TwinBytes := TwinBytes + TailNN.NonWeightBytes();
    Notice(Format('[--prefill-window %d: the twins hold %.1f MB of' +
      ' activations and caches in host memory besides the borrowed weights]',
      [Opt.PrefillWindow, TwinBytes / (1024 * 1024)]));
  end;
  // LMHeadInputLayer would pick the layer before the final norm.
  if Opt.OmitLMHead then
  begin
    Session.SetHiddenLayer(NN.GetLastLayer());
    if Assigned(WindowSession) then
      WindowSession.SetHiddenLayer(WindowNN.GetLastLayer());
    if Assigned(TailSession) then
      TailSession.SetHiddenLayer(TailNN.GetLastLayer());
  end;
  if Opt.KVInt8 then
    Notice('[int8 KV cache (default with int8 weights) - ~1/4 the KV RAM, ' +
      'logits not bit-exact; --kv-fp32 opts out]');
  // Layer-graph parallel forward by default: independent layers of one token
  // step (e.g. an MHA block's sibling heads) run across cores. --serial keeps
  // the classic in-order layer loop. The compute path also drives intra-layer
  // threading automatically: ComputeParallel enables it (big WillThread
  // conv/linear layers above the MinWork threshold split across the pool via
  // worker 0), ComputeSerial runs fully single-threaded. No separate flag.
  Session.Parallel := not Opt.Serial;
  if Assigned(WindowSession) then WindowSession.Parallel := Session.Parallel;
  if Assigned(TailSession) then TailSession.Parallel := Session.Parallel;
  // --max-threads: cap the scheduler pool (and with it the per-layer chunk
  // count). Set BEFORE StartThreadWorkers so the pool is created at the capped
  // size instead of being built wide and resized on the next pass.
  if Opt.MaxThreads > 0 then NN.MaxThreadNum := Opt.MaxThreads;
  if Assigned(WindowNN) and (Opt.MaxThreads > 0) then
    WindowNN.MaxThreadNum := Opt.MaxThreads;
  if Assigned(TailNN) and (Opt.MaxThreads > 0) then
    TailNN.MaxThreadNum := Opt.MaxThreads;
  // Keep the scheduler's worker pool alive and HOT between decode steps (default
  // policy: ~50% of the pool hot, worker 0 always) so each token's parallel
  // forward reaches the workers without re-warming the pool every step.
  if Session.Parallel then NN.StartThreadWorkers();
  if Assigned(WindowNN) and Session.Parallel then WindowNN.StartThreadWorkers();
  if Assigned(TailNN) and Session.Parallel then TailNN.StartThreadWorkers();
  // KV-cache reuse across turns needs position-truncatable attention K/V and no
  // recurrent (SSM) state to rewind. Pure-attention nets qualify; NoCacheReuse
  // forces the full re-prefill at the call site.
  ReuseOK := (Session.SSMCount = 0) and (Session.SDPACount > 0);
  // Hybrid / pure-recurrent nets take the checkpoint route instead: the
  // attention K/V (FP32 or int8) is still truncated in place, and the
  // recurrent state, which has no per-position history, is put back from a
  // checkpoint captured at the resume position.
  StateReuseOK := Session.SSMCount > 0;
  FreeCheckpoints();
  SetLength(CachedTokens, 0);
  FreeRetainedSoftTokens();
  // --cache-checkpoints: resolved here because the default follows the
  // OpenCL decision above (a fallen-back --gpu counts as CPU).
  if Opt.CacheCheckpoints < 0 then
  begin
    if OpenCLOn then Opt.CacheCheckpoints := csDefaultCacheCheckpointsOpenCL
    else Opt.CacheCheckpoints := csDefaultCacheCheckpointsCPU;
  end;
  if StateReuseOK and (Opt.CacheCheckpoints > 0) and not Opt.NoCacheReuse then
  begin
    SetLength(Checkpoints, Opt.CacheCheckpoints);
    for SlotPos := 0 to High(Checkpoints) do
      Checkpoints[SlotPos] := Session.NewStateCheckpoint();
    SetLength(CheckpointInfo, Opt.CacheCheckpoints);
  end;
  // A twin built in its own OpenCL context cannot read a checkpoint owned by
  // NN's context, so a capture at a window end is skipped on that fallback.
  CheckpointOnTwins := (not OpenCLOn) or WindowBorrowsWeights;
  FreeKVSlots();
  if (ReuseOK or StateReuseOK) and (Opt.KVSlots > 0) and not Opt.NoCacheReuse
    then
  begin
    SetLength(KVSlots, Opt.KVSlots);
    for SlotPos := 0 to High(KVSlots) do
    begin
      KVSlots[SlotPos].State := TNNetDecoderSessionSnapshot.Create();
      KVSlots[SlotPos].LastUserState := nil;
      if StateReuseOK then
        KVSlots[SlotPos].LastUserState := Session.NewStateCheckpoint();
      KVSlots[SlotPos].Points[cspReplyEnd].Position := 0;
      KVSlots[SlotPos].LastUsedTurn := 0;
    end;
    if StateReuseOK then LiveUserState := Session.NewStateCheckpoint();
    ClearLivePoints();
  end;
  SetLength(CandidateOrder, Length(Checkpoints) +
    Length(KVSlots) * (Ord(High(TConversationSlotPoint)) + 1));
  {$IFDEF OpenCL}
  if OpenCLOn then
  begin
    HostPrefillStep := OnPrefillStep; // it belongs to replies
    OnPrefillStep := nil;
    OpenCLFailureMark := FailureMark;
    try
      try
        RunFirstOpenCLStep();
      except
        on Exception do
        begin
          CheckOpenCLLoad(FailureMark);
          raise;
        end;
      end;
    finally
      OnPrefillStep := HostPrefillStep;
    end;
    CheckOpenCLLoad(FailureMark);
  end;
  {$ENDIF}
  if Opt.OmitLMHead then Line := 'no LM head'
  else Line := 'vocab ' + IntToStr(VocabSize);
  Line := Format('Model: %s, %d params, %s, context %d, chat format ',
    [ModelType, NN.CountWeights(), Line, SeqLen]);
  if RawMode then Line := Line + 'raw (completion)'
  else Line := Line + ChatFormatName(ChatFormat);
  Notice(Line + ', ' + ChatWeightModeName(Opt.WeightMode) + ' weights.');
  // The reasoning effort is a no-op on a template without a reasoning
  // control, so say which of the two happened rather than dropping it
  // silently.
  if FormatHasReasoningControl(ChatFormat) then
    Notice('[reasoning effort ' + ReasoningEffortName(
      ResolveReasoningEffort(ChatFormat, Opt.ReasoningEffort)) + ']')
  else if Opt.ReasoningEffort <> reDefault then
    Notice('[reasoning effort ' + ReasoningEffortName(Opt.ReasoningEffort) +
      ' ignored - ' + BoolToStr(RawMode, 'raw mode',
      ChatFormatName(ChatFormat)) + ' has no reasoning control]');
  if Opt.PlainTextContent and not RawMode then
  begin
    Line := OrdinaryTextMarkup(Tokenizer, ChatFormat);
    if Line <> '' then
      Notice('[plain text content: this tokenizer has no control token for ' +
        Line + ' of the ' + ChatFormatName(ChatFormat) + ' format - a message' +
        ' that holds the same text can still imitate the template]');
  end;
  if Opt.NoCacheReuse then
    Notice('[KV-cache reuse OFF (--no-cache-reuse) - full re-prefill each turn]')
  else if ReuseOK then
    Notice('[KV-cache reuse ON - only the new prompt tail is prefilled each turn]')
  else if StateReuseOK then
  begin
    if Opt.CacheCheckpoints = 0 then
      Notice('[cache checkpoints OFF (--cache-checkpoints 0) - full' +
        ' re-prefill each turn]')
    else
    begin
      if Checkpoints[0].OpenCLSlotCount > 0 then
        Line := Format('%.1f MB of it in OpenCL memory',
          [Opt.CacheCheckpoints * Checkpoints[0].OpenCLBytes() / (1024 * 1024)])
      else Line := 'in host RAM';
      Notice(Format('[cache checkpoints ON - up to %d checkpoints of the' +
        ' recurrent state (%.1f MB each, %.1f MB in all, %s), captured at the' +
        ' end of the system prompt, of the last user message, of the prompt' +
        ' and of the reply;' +
        ' a full store frees the checkpoint unused for the most turns; a' +
        ' prompt resumes from the deepest checkpoint whose tokens it starts' +
        ' with (on a net with attention layers, only within the prefix shared' +
        ' with the cached ids) and only the tail after it is prefilled]',
        [Opt.CacheCheckpoints, Checkpoints[0].Bytes() / (1024 * 1024),
         Opt.CacheCheckpoints * Checkpoints[0].Bytes() / (1024 * 1024), Line]));
      if not CheckpointOnTwins then
        Notice('[--cache-checkpoints: the prefill twins run in their own' +
          ' OpenCL context, so a system-prompt checkpoint below the last' +
          ' prefill window end is not captured]');
    end;
  end
  else
    Notice('[cache reuse N/A for this architecture - full re-prefill each turn]');
  if Length(KVSlots) > 0 then
  begin
    Line := '';
    if Assigned(LiveUserState) then
    begin
      if LiveUserState.OpenCLSlotCount > 0 then Line := 'OpenCL memory'
      else Line := 'host RAM';
      Line := Format('; plus %d copies of the recurrent state at a last' +
        ' user message (%.1f MB each) in %s', [Opt.KVSlots + 1,
        LiveUserState.Bytes() / (1024 * 1024), Line]);
    end;
    Notice(Format('[conversation slots ON - up to %d other conversations' +
      ' kept whole (KV cache and recurrent state in host RAM, each sized to' +
      ' its conversation%s); when a prompt leaves the cached conversation,' +
      ' the engine saves it to a slot; a prompt that starts with a saved' +
      ' one resumes from it (at the end of its last user message or of its' +
      ' reply, and on pure-attention nets also of its system prompt); a' +
      ' full set frees the slot unused for the most turns]',
      [Opt.KVSlots, Line]));
  end
  else if KVSlotsGiven and (Opt.KVSlots > 0) then
  begin
    if Opt.NoCacheReuse then
      Notice(Format('[--kv-slots %d ignored: --no-cache-reuse]',
        [Opt.KVSlots]))
    else Notice(Format('[--kv-slots %d ignored: cache reuse N/A for this' +
      ' architecture]', [Opt.KVSlots]));
  end;
  if CheckpointsGiven and not StateReuseOK then
    Notice(Format('[--cache-checkpoints %d ignored: no recurrent state in' +
      ' this net; the KV cache is truncated to the shared prefix instead]',
      [Opt.CacheCheckpoints]));
  if Opt.Serial then
    Notice('[serial layer loop (--serial) - fully single-threaded]')
  else
  begin
    Notice('[layer-graph parallel forward (default) - independent layers and' +
      ' large conv/linear layers threaded; pass --serial for the serial loop]');
    if Opt.MaxThreads > 0 then
      Notice(Format('[--max-threads %d - worker pool capped at %d thread(s)]',
        [Opt.MaxThreads, Opt.MaxThreads]));
  end;

  // Sampling defaults: explicit flag > the model's generation_config.json >
  // built-in fallback (top-p 0.2 + repetition-penalty 1.05); --greedy
  // overrides everything (deterministic argmax, the CPU/GPU parity mode).
  // A .gguf takes its defaults from GGUFSettings, never generation_config.json.
  if IsGGUF then
  begin
    GenCfg := GGUFSettings.GenCfg;
    ApplySamplingDefaults(Opt, GenCfg);
  end
  else ApplyModelSamplingDefaults(Opt, GenCfg);
  if Opt.Greedy then
    Notice('[sampling: greedy argmax (--greedy) - deterministic]')
  else
  begin
    Line := '[sampling:';
    if Opt.TopK > 0 then
      Line := Line + Format(' top-k %d%s',
        [Opt.TopK, BoolToStr(Opt.WeightedTopK, ' weighted', ' uniform')])
    else if Opt.TopP > 0 then Line := Line + Format(' top-p %.2f', [Opt.TopP])
    else if Opt.MinP > 0 then Line := Line + Format(' min-p %.2f', [Opt.MinP])
    else Line := Line + ' greedy argmax';
    if Opt.Temperature <> 1.0 then
      Line := Line + Format(', temperature %.2f', [Opt.Temperature]);
    if Opt.RepetitionPenalty <> 1.0 then
      Line := Line + Format(', repetition-penalty %.2f',
        [Opt.RepetitionPenalty]);
    if IsGGUF then SamplingSource := 'general.sampling.* in the GGUF metadata'
    else SamplingSource := 'generation_config.json';
    if GenCfg.Found then
      Notice(Line + ' - flags > ' + SamplingSource + ' > fallback]')
    else
      Notice(Line + ' - flags > built-in fallback (no ' + SamplingSource + ')]');
  end;

  // End-of-turn marker as a token-id stop sequence (single id when the
  // tokenizer has it as an added token, a multi-id sequence otherwise).
  Marker := EndOfTurnMarker(ChatFormat);
  if Marker <> '' then MarkerIds := Tokenizer.Encode(Marker)
  else SetLength(MarkerIds, 0);
  // Gemma 4 thinks in a '<|channel>thought ... <channel|>' block: special
  // tokens, kept in the reply text so that the template's strip_thinking
  // (Gemma4StripThinking) can cut the thought from the next turn's history.
  if ChatFormat = cfGemma4 then
  begin
    ChannelId := Tokenizer.TokenToId(csGemma4ThinkingStart);
    if ChannelId >= 0 then Tokenizer.KeepOnDecode(ChannelId);
    ChannelId := Tokenizer.TokenToId(csGemma4ThinkingEnd);
    if ChannelId >= 0 then Tokenizer.KeepOnDecode(ChannelId);
  end;

  if Opt.GrammarFile <> '' then
  begin
    try
      // No stop id is no error here: the user's grammar may spell the
      // end-of-turn marker out, and GenerateFromIds stops on its tokens.
      Grammar := TChatGrammarProcessor.Create(
        ReadGrammarFile(Opt.GrammarFile), Tokenizer, GrammarStopIds());
    except
      on E: EOutOfMemory do raise;
      on E: EAccessViolation do raise;
      on E: Exception do
      begin
        ErrorMsg := '--grammar ' + Opt.GrammarFile + ': ' + E.Message;
        exit(false);
      end;
    end;
    Notice('[--grammar ' + Opt.GrammarFile + ']');
  end;

  // Attachments (read before the build): the markers must encode to the
  // placeholder ids.
  if MMProblem <> '' then Notice('[attachments off: ' + MMProblem + ']');
  if HasMM then
  begin
    MMMarkersOK := not RawMode;
    if MMMarkersOK and MMConfig.HasVision then
    begin
      MarkerTokenIds := Tokenizer.Encode(MMConfig.ImagePlaceholderText);
      MMMarkersOK := (Length(MarkerTokenIds) = 1) and
        (MarkerTokenIds[0] = MMConfig.TokenIds.ImagePlaceholder);
    end;
    if MMMarkersOK and MMConfig.HasAudio then
    begin
      MarkerTokenIds := Tokenizer.Encode(ChatAttachmentMarker(cakAudio));
      MMMarkersOK := (Length(MarkerTokenIds) = 1) and
        (MarkerTokenIds[0] = MMConfig.TokenIds.AudioPlaceholder);
    end;
    Line := '';
    if MMConfig.HasVision and (MMConfig.Family = cafQwen3VL) then
      Line := Format('images (resized to %d..%d pixels)',
        [MMConfig.Qwen3VLProcessor.MinPixels,
         Qwen3VLImageProcessor(Opt.ImageSoftTokens).MaxPixels])
    else if MMConfig.HasVision then
    begin
      Cnt := Opt.ImageSoftTokens;
      if Cnt <= 0 then Cnt := MMConfig.Gemma4.VisionSoftTokensPerImage;
      Line := Format('images (%d soft tokens each)', [Cnt]);
    end;
    if MMConfig.HasAudio then
    begin
      if Line <> '' then Line := Line + ' and ';
      Line := Line + 'audio (16 kHz, up to 30 s)';
    end;
    if MMMarkersOK then
      Notice('[attachments: ' + Line + '; the towers load at first use]')
    else
      Notice('[attachments: ' + Line + ' by placeholder ids only - the' +
        ' tokenizer does not encode the ' + PlaceholderTextNames() +
        ' markers to them]');
  end;

  Loaded := true;
  Result := true;
end;

function TChatEngine.ChatReply(const Msgs: TChatMessages;
  const GenOpt: TChatOptions): string;
begin
  Result := ReplyFromMessages(Msgs, [], GenOpt);
end;

function TChatEngine.ChatReply(const Msgs: TChatMessages;
  const Attachments: array of TChatAttachment;
  const GenOpt: TChatOptions): string;
begin
  if (Length(Attachments) > 0) and not MMMarkersOK then
  begin
    if not HasMM then
      raise ENeuralChatError.Create('TChatEngine.ChatReply: attachments need' +
        ' a checkpoint with a vision or audio tower that is on');
    raise ENeuralChatError.Create('TChatEngine.ChatReply: the tokenizer does' +
      ' not encode ' + PlaceholderTextNames() +
      ' to the placeholder ids of config.json');
  end;
  Result := ReplyFromMessages(Msgs, Attachments, GenOpt);
end;

function TChatEngine.PlaceholderTextNames(): string;
begin
  Result := '';
  if MMConfig.HasVision then Result := MMConfig.ImagePlaceholderText;
  if MMConfig.HasAudio then
  begin
    if Result <> '' then Result := Result + ' / ';
    Result := Result + ChatAttachmentMarker(cakAudio);
  end;
end;

procedure TChatEngine.CheckQwen3VLMessageText(const Msgs: TChatMessages;
  ImageCount: integer; IsPlainText: boolean);
const
  // Typed, the tokenizer encodes each to its special id.
  csReservedVisionTexts: array[0..4] of string = ('<|image_pad|>',
    '<|video_pad|>', '<|vision_start|>', '<|vision_end|>', '<|vision_pad|>');
var
  MsgPos, TextPos, MarkerCount, SearchFrom: integer;
  Marker, LeadingToken: string;
begin
  if not (HasMM and MMConfig.HasVision and (MMConfig.Family = cafQwen3VL)) then
    exit;
  Marker := ChatAttachmentMarker(cakImage);
  MarkerCount := 0;
  for MsgPos := 0 to High(Msgs) do
  begin
    for LeadingToken in Msgs[MsgPos].LeadingTokens do
      if LeadingToken = MMConfig.ImagePlaceholderText then Inc(MarkerCount);
    if IsPlainText then continue;
    for TextPos := 0 to High(csReservedVisionTexts) do
      if Pos(csReservedVisionTexts[TextPos], Msgs[MsgPos].Content) > 0 then
        raise ENeuralChatError.CreateFmt('message %d (%s) contains the' +
          ' reserved text %s: attach images instead', [MsgPos,
          Msgs[MsgPos].Role, csReservedVisionTexts[TextPos]]);
    SearchFrom := Pos(Marker, Msgs[MsgPos].Content);
    while SearchFrom > 0 do
    begin
      Inc(MarkerCount);
      SearchFrom := Pos(Marker, Msgs[MsgPos].Content,
        SearchFrom + Length(Marker));
    end;
  end;
  if MarkerCount <> ImageCount then
    raise ENeuralChatError.CreateFmt('the messages hold %d %s markers and %d' +
      ' images are attached', [MarkerCount, Marker, ImageCount]);
end;

function TChatEngine.ImageTokensProblem(ImageTokens: integer): string;
const
  csGemma4ImageSoftTokenBudgets: array[0..4] of integer =
    (70, 140, 280, 560, 1120);
var
  UnitPixels, MinRows, MaxRows, BudgetPos: integer;
begin
  Result := '';
  if (ImageTokens = 0) or not (HasMM and MMConfig.HasVision) then exit;
  if ImageTokens < 0 then exit('--image-tokens: must be 0 or more');
  if MMConfig.Family = cafQwen3VL then
  begin
    UnitPixels := Sqr(MMConfig.Qwen3VLProcessor.PatchSize *
      MMConfig.Qwen3VLProcessor.MergeSize);
    MinRows := (MMConfig.Qwen3VLProcessor.MinPixels + UnitPixels - 1) div
      UnitPixels;
    MaxRows := MMConfig.Qwen3VLProcessor.MaxPixels div UnitPixels;
    if ImageTokens < MinRows then
      Result := Format('--image-tokens %d: this Qwen3.5 checkpoint gives an' +
        ' image %d to %d rows; N (at most N rows per image) must be 0 or %d' +
        ' or more', [ImageTokens, MinRows, MaxRows, MinRows]);
    exit;
  end;
  for BudgetPos := 0 to High(csGemma4ImageSoftTokenBudgets) do
    if ImageTokens = csGemma4ImageSoftTokenBudgets[BudgetPos] then exit;
  Result := Format('--image-tokens %d: a Gemma 4 checkpoint takes 70, 140,' +
    ' 280, 560 or 1120 (0 = the checkpoint''s default)', [ImageTokens]);
end;

function TChatEngine.Qwen3VLImageProcessor(
  ImageRowCap: integer): TQwen3VLImageProcessorConfig;
begin
  Result := MMConfig.Qwen3VLProcessor;
  if ImageRowCap > 0 then
    Result.MaxPixels := Min(Result.MaxPixels, int64(ImageRowCap) *
      Sqr(Result.PatchSize * Result.MergeSize));
end;

function TChatEngine.MessagesWithImagePlaceholders(
  const Msgs: TChatMessages): TChatMessages;
var
  MsgPos: integer;
begin
  Result := Msgs;
  if not (HasMM and MMConfig.HasVision) or
    (MMConfig.ImagePlaceholderText = ChatAttachmentMarker(cakImage)) then exit;
  Result := Copy(Msgs);
  for MsgPos := 0 to High(Result) do
    Result[MsgPos].Content := StringReplace(Result[MsgPos].Content,
      ChatAttachmentMarker(cakImage), MMConfig.ImagePlaceholderText,
      [rfReplaceAll]);
end;

function TChatEngine.ReplyFromMessages(const Msgs: TChatMessages;
  const Attachments: array of TChatAttachment;
  const GenOpt: TChatOptions): string;
var
  // Msgs as the tokenizer sees them: the encode and every boundary count
  // must render the same text.
  ChatMsgs: TChatMessages;
  PromptIds: TNeuralIntegerArray;
  SystemTokens, LastUserTokens: integer;
  AllButLastTwoTokens, FirstHalfTokens: integer;
  // Tokenizer timing (microseconds), kept in locals because GenerateFromIds
  // zeroes the Last* fields; copied to LastEncodeUs etc. after it returns.
  EncodeStartUs, EncodeUs, BoundaryStartUs, BoundaryUs: Int64;
  AttachmentPos, ImageCount: integer;
begin
  ImageCount := 0;
  for AttachmentPos := 0 to High(Attachments) do
    if Attachments[AttachmentPos].Kind = cakImage then Inc(ImageCount);
  CheckQwen3VLMessageText(Msgs, ImageCount, GenOpt.PlainTextContent);
  EncodeStartUs := ChatClockMicroseconds();
  if GenOpt.PlainTextContent then ChatMsgs := Msgs
  else ChatMsgs := MessagesWithImagePlaceholders(Msgs);
  PromptIds := EncodeChat(Tokenizer, ChatFormat, ChatMsgs,
    ChatTemplateOptions({AddGenerationPrompt=}true,
      {ContinueFinalMessage=}false, GenOpt.ReasoningEffort,
      GenOpt.PlainTextContent));
  BoundaryStartUs := ChatClockMicroseconds();
  EncodeUs := BoundaryStartUs - EncodeStartUs;
  SystemTokens := 0;
  LastUserTokens := 0;
  AllButLastTwoTokens := 0;
  FirstHalfTokens := 0;
  // The message boundaries only matter to the checkpoint and slot routes.
  if ((StateReuseOK and (Length(Checkpoints) > 0)) or (Length(KVSlots) > 0))
    and not GenOpt.NoCacheReuse then
  begin
    SystemTokens := CountSystemPromptTokens(ChatMsgs, PromptIds, GenOpt);
    LastUserTokens := CountLastUserTokens(ChatMsgs, PromptIds, GenOpt);
    // Checkpoint-only boundaries: a client that inserts a message before the
    // last one every turn, or edits the history, still resumes from these.
    if StateReuseOK and (Length(Checkpoints) > 0) then
    begin
      AllButLastTwoTokens := CountMessagePrefixTokens(ChatMsgs,
        High(ChatMsgs) - 2, PromptIds, GenOpt);
      FirstHalfTokens := CountMessagePrefixTokens(ChatMsgs,
        High(ChatMsgs) div 2, PromptIds, GenOpt);
    end;
  end;
  BoundaryUs := ChatClockMicroseconds() - BoundaryStartUs;
  if Length(Attachments) > 0 then
    Result := GenerateFromIdsWithAttachments(PromptIds, Attachments, GenOpt,
      SystemTokens, LastUserTokens, AllButLastTwoTokens, FirstHalfTokens)
  else
    Result := GenerateFromIds(PromptIds, GenOpt, SystemTokens, LastUserTokens,
      AllButLastTwoTokens, FirstHalfTokens);
  LastEncodeUs := EncodeUs;
  LastEncodeTokens := Length(PromptIds);
  LastBoundaryEncodeUs := BoundaryUs;
end;

// ---------------------------------------------------------------------------
// Attachments (Gemma 4 / MedGemma 2, Qwen3.5)
// ---------------------------------------------------------------------------

function ChatAttachmentMarker(Kind: TChatAttachmentKind): string;
begin
  if Kind = cakImage then Result := '<|image|>'
  else Result := '<|audio|>';
end;

function ChatAttachment(Kind: TChatAttachmentKind;
  Data: TNNetVolume): TChatAttachment;
begin
  Result.Kind := Kind;
  Result.Data := Data;
  Result.ImageSource := nil;
end;

function ChatImageAttachment(ImageSource: TChatImageSource): TChatAttachment;
begin
  Result := ChatAttachment(cakImage, nil);
  Result.ImageSource := ImageSource;
end;

{$PUSH}{$Q-}{$R-}
function SoftTokenKeyId(Key: UInt64; Row: integer): integer;
begin
  Result := -1 - integer(SplitMix64(Key + UInt64(Row)) and $3FFFFFFF);
end;

// Extends Hash by the bytes at Data, 8 at a time.
function ExtendHashByBytes(Hash: UInt64; Data: pointer;
  ByteCount: PtrInt): UInt64;
var
  Words: PQWord;
  Bytes: PByte;
  WordCnt, ByteCnt: PtrInt;
begin
  Words := PQWord(Data);
  for WordCnt := 0 to ByteCount div 8 - 1 do
    Hash := (Hash xor Words[WordCnt]) * QWord($100000001B3);
  Bytes := PByte(Data);
  for ByteCnt := (ByteCount div 8) * 8 to ByteCount - 1 do
    Hash := (Hash xor Bytes[ByteCnt]) * QWord($100000001B3);
  Result := Hash;
end;

function ChatContentHash(Data: pointer; ByteCount: PtrInt): UInt64;
begin
  Result := SplitMix64(ExtendHashByBytes(
    SplitMix64(csTokenPrefixHashSeed xor UInt64(ByteCount)), Data, ByteCount));
end;

// The content key of an attachment: kind, shape, the settings that size its
// soft tokens and every byte of the data (an ImageSource: its ContentHash).
function ChatAttachmentKey(const Attachment: TChatAttachment;
  const SizeSettings: array of Int64): UInt64;
var
  ByteCount: PtrInt;
  SettingPos: integer;
  Hash: UInt64;
begin
  Hash := csTokenPrefixHashSeed;
  if Assigned(Attachment.ImageSource) then
  begin
    // Its own first word: never the key of an attachment with Data.
    Hash := SplitMix64(Hash xor UInt64(Ord(High(TChatAttachmentKind)) + 2));
    Hash := SplitMix64(Hash xor Attachment.ImageSource.ContentHash);
    for SettingPos := 0 to High(SizeSettings) do
      Hash := SplitMix64(Hash xor UInt64(SizeSettings[SettingPos]));
    exit(Hash);
  end;
  Hash := SplitMix64(Hash xor UInt64(Ord(Attachment.Kind) + 1));
  Hash := SplitMix64(Hash xor UInt64(UInt32(Attachment.Data.SizeX)));
  Hash := SplitMix64(Hash xor UInt64(UInt32(Attachment.Data.SizeY)));
  Hash := SplitMix64(Hash xor UInt64(UInt32(Attachment.Data.Depth)));
  for SettingPos := 0 to High(SizeSettings) do
    Hash := SplitMix64(Hash xor UInt64(SizeSettings[SettingPos]));
  ByteCount := PtrInt(Attachment.Data.Size) * SizeOf(TNeuralFloat);
  if ByteCount > 0 then
    Hash := ExtendHashByBytes(Hash, @Attachment.Data.FData[0], ByteCount);
  Result := SplitMix64(Hash);
end;
{$POP}

procedure TChatEngine.SizeImageSource(Width, Height: integer;
  const GenOpt: TChatOptions; var Source: TChatSoftSource;
  out SizeSettings: TChatSizeSettings);
var
  PatchSize, PoolK, ResizedH, ResizedW, TargetH, TargetW: integer;
  Processor: TQwen3VLImageProcessorConfig;
  BudgetProblem: string;
begin
  if not MMConfig.HasVision then
    raise ENeuralChatError.Create('TChatEngine: this checkpoint has no' +
      ' vision tower');
  // The sizes Qwen3VLResizeImageForProcessor and Gemma4PreprocessImage
  // resize to, without the pixels: EncodeSoftSource preprocesses.
  BudgetProblem := ImageTokensProblem(GenOpt.ImageSoftTokens);
  if BudgetProblem <> '' then raise ENeuralChatError.Create(BudgetProblem);
  Source.ImageSoftTokenBudget := GenOpt.ImageSoftTokens;
  if MMConfig.Family = cafQwen3VL then
  begin
    Processor := Qwen3VLImageProcessor(Source.ImageSoftTokenBudget);
    Qwen3VLSmartResize(Height, Width,
      Processor.PatchSize * Processor.MergeSize, Processor.MinPixels,
      Processor.MaxPixels, ResizedH, ResizedW);
    Source.Count := Qwen3VLImageSlotCount(ResizedH div Processor.PatchSize,
      ResizedW div Processor.PatchSize, Processor.MergeSize);
    Source.MergedGridH := ResizedH div
      (Processor.PatchSize * Processor.MergeSize);
    Source.MergedGridW := ResizedW div
      (Processor.PatchSize * Processor.MergeSize);
    SizeSettings := [Processor.MinPixels, Processor.MaxPixels];
    exit;
  end;
  if Source.ImageSoftTokenBudget <= 0 then
    Source.ImageSoftTokenBudget := MMConfig.Gemma4.VisionSoftTokensPerImage;
  PatchSize := MMConfig.Gemma4.Vision.PatchSize;
  PoolK := MMConfig.Gemma4.Vision.PoolingKernelSize;
  Gemma4ImageTargetSize(Height, Width, PatchSize,
    Source.ImageSoftTokenBudget * PoolK * PoolK, PoolK, TargetH, TargetW);
  Source.Count := ((TargetH div PatchSize) * (TargetW div PatchSize)) div
    (PoolK * PoolK);
  SizeSettings := [Source.ImageSoftTokenBudget];
end;

function TChatEngine.ImagePromptTokens(Width, Height: integer;
  const GenOpt: TChatOptions): integer;
var
  Source: TChatSoftSource;
  SizeSettings: TChatSizeSettings;
begin
  Source := Default(TChatSoftSource);
  SizeImageSource(Width, Height, GenOpt, Source, SizeSettings);
  Result := Source.Count + 2;
end;

procedure TChatEngine.PrepareSoftSource(const Attachment: TChatAttachment;
  const GenOpt: TChatOptions; var Source: TChatSoftSource);
var
  SizeSettings: TChatSizeSettings;
begin
  Source.Kind := Attachment.Kind;
  Source.Count := 0;
  Source.Data := Attachment.Data;
  Source.ImageSource := Attachment.ImageSource;
  Source.ImageSoftTokenBudget := 0;
  Source.MergedGridH := 0;
  Source.MergedGridW := 0;
  Source.Mel := nil;
  Source.Tokens := nil;
  SetLength(Source.Mask, 0);
  if Assigned(Attachment.ImageSource) and (Attachment.Kind = cakImage) then
  begin
    if (Attachment.ImageSource.Width < 1) or
      (Attachment.ImageSource.Height < 1) then
      raise ENeuralChatError.Create('TChatEngine: an image source without' +
        ' Width and Height');
    SizeImageSource(Attachment.ImageSource.Width, Attachment.ImageSource.Height,
      GenOpt, Source, SizeSettings);
  end
  else if Attachment.Data = nil then
    raise ENeuralChatError.Create('TChatEngine: an attachment without data')
  else if Attachment.Kind = cakImage then
  begin
    if (Attachment.Data.Depth <> 3) or (Attachment.Data.SizeX < 1) or
      (Attachment.Data.SizeY < 1) then
      raise ENeuralChatError.Create('TChatEngine: an image attachment must be' +
        ' (W,H,3) RGB');
    SizeImageSource(Attachment.Data.SizeX, Attachment.Data.SizeY, GenOpt,
      Source, SizeSettings);
  end
  else
  begin
    if not MMConfig.HasAudio then
      raise ENeuralChatError.Create('TChatEngine: this checkpoint has no' +
        ' audio tower');
    if (Attachment.Data.SizeY <> 1) or (Attachment.Data.Depth <> 1) then
      raise ENeuralChatError.Create('TChatEngine: an audio attachment must be' +
        ' (N,1,1) mono samples at 16 kHz');
    SizeSettings := [0];
    Source.Mel := TNNetVolume.Create();
    Gemma4AudioLogMel(Attachment.Data, Source.Mel, Source.Mask);
    Source.Count := Gemma4AudioSoftTokenCount(Source.Mask);
  end;
  if Source.Count <= 0 then
    raise ENeuralChatError.Create('TChatEngine: an attachment that yields no' +
      ' soft tokens (too short?)');
  Source.Key := ChatAttachmentKey(Attachment, SizeSettings);
end;

procedure TChatEngine.EncodeSoftSource(var Source: TChatSoftSource);
var
  StartMs, LoadMs: QWord;
  Reader: TNNetSafeTensorsReader;
  What: string;
  RetainedPos, PatchedSoftTokens, GridH, GridW: integer;
  Pixels, SourcePixels, TowerInput, Patches: TNNetVolume;
  PosX, PosY: TNeuralIntegerArray;
  Processor: TQwen3VLImageProcessorConfig;
begin
  if Assigned(Source.Tokens) then exit;
  for RetainedPos := 0 to High(RetainedSoftTokens) do
    if RetainedSoftTokens[RetainedPos].Key = Source.Key then
    begin
      // Source owns them for the call; RetainSoftTokensOfCachedTokens hands
      // them back.
      Source.Tokens := RetainedSoftTokens[RetainedPos].Tokens;
      Delete(RetainedSoftTokens, RetainedPos, 1);
      exit;
    end;
  StartMs := GetTickCount64();
  if ((Source.Kind = cakImage) and (VisionTower = nil) and
      (Qwen3VLVisionTower = nil)) or
    ((Source.Kind = cakAudio) and (AudioTower = nil)) then
  begin
    if (Source.Kind = cakImage) and (MMConfig.Family = cafQwen3VL) then
      LoadQwen3VLVisionTower()
    else
    begin
      Reader := CreatePretrainedTensorReader(MMConfig.WeightsFile);
      try
        if Source.Kind = cakAudio then
          AudioTower := TGemma4AudioTower.Create(Reader, MMConfig.Gemma4)
        else VisionTower := TGemma4VisionTower.Create(Reader, MMConfig.Gemma4);
      finally
        Reader.Free;
      end;
    end;
    LoadMs := GetTickCount64() - StartMs;
    if Source.Kind = cakImage then What := 'vision' else What := 'audio';
    Notice(Format('[%s tower loaded in %.1fs, kept for the next attachments]',
      [What, LoadMs / 1000]));
  end;
  Source.Tokens := TNNetVolume.Create();
  if Source.Kind = cakImage then
  begin
    TowerInput := TNNetVolume.Create();
    Patches := TNNetVolume.Create();
    Pixels := Source.Data;
    SourcePixels := nil; // of ImageSource, freed before the tower runs
    try
      if Assigned(Source.ImageSource) then
      begin
        SourcePixels := Source.ImageSource.CreatePixels();
        Pixels := SourcePixels;
        if (Pixels = nil) or (Pixels.SizeX <> Source.ImageSource.Width) or
          (Pixels.SizeY <> Source.ImageSource.Height) or (Pixels.Depth <> 3) then
          raise ENeuralChatError.Create('TChatEngine: the pixels of an image' +
            ' source are not (Width,Height,3) RGB');
      end;
      if MMConfig.Family = cafQwen3VL then
      begin
        Processor := Qwen3VLImageProcessor(Source.ImageSoftTokenBudget);
        Qwen3VLResizeImageForProcessor(Pixels, Processor, TowerInput);
        FreeAndNil(SourcePixels);
        // The max_pixels branch of smart_resize can end below min_pixels;
        // transformers keeps that size, and MinPixels 0 keeps it here.
        Processor.MinPixels := 0;
        Qwen3VLPreprocessImage(TowerInput, Processor, Patches, GridH, GridW);
        EncodeQwen3VLPatches(Patches, GridH, GridW, Source.Tokens);
      end
      else
      begin
        Gemma4PreprocessImage(Pixels, MMConfig.Gemma4.Vision.PatchSize,
          Source.ImageSoftTokenBudget,
          MMConfig.Gemma4.Vision.PoolingKernelSize, TowerInput, PosX, PosY,
          PatchedSoftTokens);
        FreeAndNil(SourcePixels);
        VisionTower.Encode(TowerInput, PosX, PosY, Source.Tokens);
      end;
    finally
      SourcePixels.Free;
      Patches.Free;
      TowerInput.Free;
    end;
    What := 'image';
  end
  else
  begin
    AudioTower.Encode(Source.Mel, Source.Mask, Source.Tokens);
    What := 'audio';
  end;
  if Source.Tokens.SizeX <> Source.Count then
    raise ENeuralChatError.CreateFmt('TChatEngine: the %s tower gave %d soft' +
      ' tokens for %d placeholders', [What, Source.Tokens.SizeX, Source.Count]);
  Inc(LastEncodedAttachments);
  LastAttachmentMs := LastAttachmentMs + (GetTickCount64() - StartMs);
  Notice(Format('[%s attachment: %d soft tokens in %.1fs]', [What,
    Source.Count, (GetTickCount64() - StartMs) / 1000]));
end;

// FP32, with the processor of the checkpoint folder.
procedure TChatEngine.LoadQwen3VLVisionTower();
var
  Reader: TNNetSafeTensorsReader;
begin
  Reader := CreatePretrainedTensorReader(MMConfig.WeightsFile);
  try
    Qwen3VLVisionTower := TQwen3VLVisionTower.CreateFromReader(Reader,
      MMConfig.Qwen3VL.Vision, MMConfig.Qwen3VLProcessor);
  finally
    Reader.Free;
  end;
end;

{$IFDEF OpenCL}
procedure TChatEngine.EncodeQwen3VLPatchesOnOpenCL(Patches: TNNetVolume;
  GridH, GridW: integer; Merged: TNNetVolume);
begin
  Qwen3VLVisionTower.EncodePatches(Patches, GridH, GridW, Merged, []);
end;
{$ENDIF}

procedure TChatEngine.EncodeQwen3VLPatches(Patches: TNNetVolume;
  GridH, GridW: integer; Merged: TNNetVolume);
{$IFDEF OpenCL}
var
  FailureMark: integer;
{$ENDIF}
begin
  {$IFDEF OpenCL}
  if NN.OpenCLEnabled() then
  begin
    Qwen3VLVisionTower.ReleaseUploadedHostWeights := Opt.LowMemory;
    Qwen3VLVisionTower.EnableOpenCLInContextOf(NN, Opt.GpuSharedKernel);
    FailureMark := OpenCLFailureCount();
    try
      EncodeQwen3VLPatchesOnOpenCL(Patches, GridH, GridW, Merged);
      if OpenCLFailureCount() = FailureMark then exit;
    except
      // A layer left on the CPU could not read its weights from the GPU.
      if OpenCLFailureCount() = FailureMark then raise;
    end;
    // Error -4 or -5 is OpenCL memory running out; the next image tries again.
    Notice(Format('[vision tower: %d OpenCL call(s) failed on the %dx%d ' +
      'patch grid (the ERROR lines above); this image is encoded on the CPU]',
      [OpenCLFailureCount() - FailureMark, GridH, GridW]));
    try
      Qwen3VLVisionTower.DisableOpenCL();
    except
      on E: Exception do
      begin
        Notice('[vision tower: ' + E.Message + ' Reading them from the' +
          ' checkpoint again]');
        FreeAndNil(Qwen3VLVisionTower);
        LoadQwen3VLVisionTower();
      end;
    end;
    // Answered here: the reply goes on.
    Inc(OpenCLFailureMark, OpenCLFailureCount() - FailureMark);
  end;
  {$ENDIF}
  Qwen3VLVisionTower.EncodePatches(Patches, GridH, GridW, Merged, []);
end;

procedure TChatEngine.ClearSoftSources();
var
  SourceCnt: integer;
begin
  for SourceCnt := 0 to High(SoftSources) do
  begin
    FreeAndNil(SoftSources[SourceCnt].Mel);
    FreeAndNil(SoftSources[SourceCnt].Tokens);
  end;
  SetLength(SoftSources, 0);
  SetLength(SoftSourceOf, 0);
  SetLength(SoftRowOf, 0);
  SetLength(RopeT, 0);
  SetLength(RopeH, 0);
  SetLength(RopeW, 0);
  RopeDelta := 0;
end;

procedure TChatEngine.RetainSoftTokensOfCachedTokens();
var
  Candidates: array of TChatRetainedSoftTokens;
  FirstRowIds: TNeuralIntegerArray;
  InCache: array of boolean;
  CandidateCount, CandidatePos, SourceCnt, TokenPos, KeptPos: integer;
  IsKept: boolean;
begin
  Candidates := Copy(RetainedSoftTokens);
  CandidateCount := Length(Candidates);
  SetLength(Candidates, CandidateCount + Length(SoftSources));
  for SourceCnt := 0 to High(SoftSources) do
    if Assigned(SoftSources[SourceCnt].Tokens) then
    begin
      Candidates[CandidateCount].Key := SoftSources[SourceCnt].Key;
      Candidates[CandidateCount].Tokens := SoftSources[SourceCnt].Tokens;
      SoftSources[SourceCnt].Tokens := nil;
      Inc(CandidateCount);
    end;
  SetLength(RetainedSoftTokens, 0);
  if CandidateCount = 0 then exit;
  SetLength(FirstRowIds, CandidateCount);
  SetLength(InCache, CandidateCount);
  for CandidatePos := 0 to CandidateCount - 1 do
  begin
    FirstRowIds[CandidatePos] := SoftTokenKeyId(Candidates[CandidatePos].Key, 0);
    InCache[CandidatePos] := false;
  end;
  for TokenPos := 0 to High(CachedTokens) do
    if CachedTokens[TokenPos] < 0 then
      for CandidatePos := 0 to CandidateCount - 1 do
        if CachedTokens[TokenPos] = FirstRowIds[CandidatePos] then
          InCache[CandidatePos] := true;
  for CandidatePos := 0 to CandidateCount - 1 do
  begin
    // The same picture twice in one call was encoded twice: keep one.
    IsKept := false;
    if InCache[CandidatePos] then
    begin
      IsKept := true;
      for KeptPos := 0 to High(RetainedSoftTokens) do
        if RetainedSoftTokens[KeptPos].Key = Candidates[CandidatePos].Key then
          IsKept := false;
    end;
    if IsKept then
      Insert(Candidates[CandidatePos], RetainedSoftTokens,
        Length(RetainedSoftTokens))
    else Candidates[CandidatePos].Tokens.Free;
  end;
end;

procedure TChatEngine.FreeRetainedSoftTokens();
var
  RetainedPos: integer;
begin
  for RetainedPos := 0 to High(RetainedSoftTokens) do
    RetainedSoftTokens[RetainedPos].Tokens.Free;
  SetLength(RetainedSoftTokens, 0);
end;

function TChatEngine.RetainedAttachmentCount(): integer;
begin
  Result := Length(RetainedSoftTokens);
end;

procedure TChatEngine.BuildRopePositions(const PromptIds: TNeuralIntegerArray);
var
  GridHeights, GridWidths: TNeuralIntegerArray;
  SourceCnt, ImageCount, PromptLen: integer;
begin
  SetLength(GridHeights, Length(SoftSources));
  SetLength(GridWidths, Length(SoftSources));
  ImageCount := 0;
  for SourceCnt := 0 to High(SoftSources) do
    if SoftSources[SourceCnt].Kind = cakImage then
    begin
      GridHeights[ImageCount] := SoftSources[SourceCnt].MergedGridH;
      GridWidths[ImageCount] := SoftSources[SourceCnt].MergedGridW;
      Inc(ImageCount);
    end;
  PromptLen := Length(PromptIds);
  SetLength(RopeT, PromptLen);
  SetLength(RopeH, PromptLen);
  SetLength(RopeW, PromptLen);
  BuildQwen2VLMRoPEPositionIds(PlaceholderPromptIds(PromptIds),
    MMConfig.TokenIds.ImagePlaceholder, Copy(GridHeights, 0, ImageCount),
    Copy(GridWidths, 0, ImageCount), RopeT, RopeH, RopeW);
  // The last prompt row is text (T = H = W); the rows after it follow on.
  RopeDelta := RopeT[PromptLen - 1] + 1 - PromptLen;
end;

procedure TChatEngine.StepAtRopePositions(ASession: TNNetStreamingDecoder;
  InV: TNNetVolume; FirstRow: integer; WithLogits: boolean);
var
  RowCount, WindowRow, Row: integer;
  PosT, PosH, PosW: TNeuralIntegerArray;
  IsTextRun: boolean;
begin
  RowCount := InV.SizeX;
  if FirstRow >= Length(RopeT) then
  begin
    // No mapping (RopeDelta 0), or rows past the prompt.
    if WithLogits then ASession.StepForward(InV, FirstRow + RopeDelta)
    else ASession.StepForwardToHidden(InV, FirstRow + RopeDelta);
    CheckOpenCLStep();
    exit;
  end;
  SetLength(PosT, RowCount);
  SetLength(PosH, RowCount);
  SetLength(PosW, RowCount);
  IsTextRun := true;
  for WindowRow := 0 to RowCount - 1 do
  begin
    Row := FirstRow + WindowRow;
    if Row < Length(RopeT) then
    begin
      PosT[WindowRow] := RopeT[Row];
      PosH[WindowRow] := RopeH[Row];
      PosW[WindowRow] := RopeW[Row];
    end
    else
    begin
      PosT[WindowRow] := Row + RopeDelta;
      PosH[WindowRow] := PosT[WindowRow];
      PosW[WindowRow] := PosT[WindowRow];
    end;
    IsTextRun := IsTextRun and (PosT[WindowRow] = PosT[0] + WindowRow) and
      (PosH[WindowRow] = PosT[WindowRow]) and (PosW[WindowRow] = PosT[WindowRow]);
  end;
  if IsTextRun then
  begin
    if WithLogits then ASession.StepForward(InV, PosT[0])
    else ASession.StepForwardToHidden(InV, PosT[0]);
  end
  else if WithLogits then ASession.StepForward(InV, PosT, PosH, PosW)
  else ASession.StepForwardToHidden(InV, PosT, PosH, PosW);
  CheckOpenCLStep();
end;

function TChatEngine.LoadPromptWindow(ASession: TNNetStreamingDecoder;
  InV: TNNetVolume; const Tokens: TNeuralIntegerArray;
  FirstPos, Count: integer): TNNetEmbedding;
var
  Row, Id, TokenPos, SourceIdx, Armed, Hidden: integer;
  Rows: array of integer;
  Rowptrs: array of TNeuralFloatArrPtr;
begin
  Result := nil;
  Armed := 0;
  for Row := 0 to Count - 1 do
  begin
    TokenPos := FirstPos + Row;
    Id := Tokens[TokenPos];
    if Id >= 0 then
    begin
      InV.FData[Row] := Id;
      continue;
    end;
    // An attachment row: the call in progress must know its source.
    if (TokenPos >= Length(SoftSourceOf)) or (SoftSourceOf[TokenPos] < 0) then
      raise ENeuralChatError.CreateFmt('TChatEngine: attachment key %d at' +
        ' position %d without its attachment', [Id, TokenPos]);
    SourceIdx := SoftSourceOf[TokenPos];
    EncodeSoftSource(SoftSources[SourceIdx]);
    if Armed = 0 then
    begin
      SetLength(Rows, Count);
      SetLength(Rowptrs, Count);
    end;
    Hidden := SoftSources[SourceIdx].Tokens.Depth;
    InV.FData[Row] := MMConfig.TokenIds.OverrideRowId;
    Rows[Armed] := Row;
    Rowptrs[Armed] := TNeuralFloatArrPtr(
      @SoftSources[SourceIdx].Tokens.FData[SoftRowOf[TokenPos] * Hidden]);
    Inc(Armed);
  end;
  if Armed = 0 then exit;
  if (ASession.Net.Layers.Count <= 2) or
    not (ASession.Net.Layers[1] is TNNetEmbedding) then
    raise ENeuralChatError.Create('TChatEngine: attachments need a decoder' +
      ' whose layer 1 is the token embedding');
  Result := TNNetEmbedding(ASession.Net.Layers[1]);
  if Result.EmbeddingSize <> Hidden then
    raise ENeuralChatError.CreateFmt('TChatEngine: soft tokens of width %d,' +
      ' the embedding is %d wide', [Hidden, Result.EmbeddingSize]);
  SetLength(Rows, Armed);
  SetLength(Rowptrs, Armed);
  Result.ClearRowOverrides();
  Result.OverrideNextRows(Rows, Rowptrs);
end;

function TChatEngine.PlaceholderPromptIds(
  const PromptIds: TNeuralIntegerArray): TNeuralIntegerArray;
var
  TokenPos: integer;
begin
  Result := Copy(PromptIds);
  for TokenPos := 0 to High(Result) do
    if (Result[TokenPos] < 0) and (TokenPos < Length(SoftSourceOf)) and
      (SoftSourceOf[TokenPos] >= 0) then
    begin
      if SoftSources[SoftSourceOf[TokenPos]].Kind = cakImage then
        Result[TokenPos] := MMConfig.TokenIds.ImagePlaceholder
      else Result[TokenPos] := MMConfig.TokenIds.AudioPlaceholder;
    end;
end;

function TChatEngine.GenerateFromIdsWithAttachments(
  const PromptIds: TNeuralIntegerArray;
  const Attachments: array of TChatAttachment; const GenOpt: TChatOptions;
  SystemPromptTokenCount, LastUserTokenCount, AllButLastTwoTokenCount,
  FirstHalfTokenCount: integer): string;
var
  Expanded: TNeuralIntegerArray;
  // Per given id: the expanded position it moves to.
  MovedTo: TNeuralIntegerArray;
  IdPos, Id, Next, OutPos, Row, Total: integer;
  Kind: TChatAttachmentKind;

  function MapCount(Count: integer): integer;
  begin
    if Count <= 0 then Result := Count
    else if Count >= Length(PromptIds) then Result := Length(Expanded)
    else Result := MovedTo[Count];
  end;
begin
  if Length(Attachments) = 0 then
    exit(GenerateFromIds(PromptIds, GenOpt, SystemPromptTokenCount,
      LastUserTokenCount, AllButLastTwoTokenCount, FirstHalfTokenCount));
  BeginCall('GenerateFromIdsWithAttachments');
  if not HasMM then
    raise ENeuralChatError.Create('TChatEngine: attachments need a' +
      ' checkpoint with a vision or audio tower that is on');
  ClearSoftSources();
  try
    SetLength(SoftSources, Length(Attachments));
    for Next := 0 to High(SoftSources) do
    begin
      SoftSources[Next].Mel := nil;
      SoftSources[Next].Tokens := nil;
    end;
    Total := Length(PromptIds);
    for Next := 0 to High(Attachments) do
    begin
      PrepareSoftSource(Attachments[Next], GenOpt, SoftSources[Next]);
      Inc(Total, SoftSources[Next].Count + 1);
    end;
    // One placeholder per attachment becomes begin, Count rows, end.
    SetLength(Expanded, Total);
    SetLength(SoftSourceOf, Total);
    SetLength(SoftRowOf, Total);
    SetLength(MovedTo, Length(PromptIds));
    OutPos := 0;
    Next := 0;
    for IdPos := 0 to High(PromptIds) do
    begin
      MovedTo[IdPos] := OutPos;
      Id := PromptIds[IdPos];
      if (Id = MMConfig.TokenIds.VideoPlaceholder) and (Id >= 0) then
        raise ENeuralChatError.Create('TChatEngine: video attachments are not' +
          ' supported yet');
      if (Id < 0) or ((Id <> MMConfig.TokenIds.ImagePlaceholder) and
        (Id <> MMConfig.TokenIds.AudioPlaceholder)) then
      begin
        Expanded[OutPos] := Id;
        SoftSourceOf[OutPos] := -1;
        SoftRowOf[OutPos] := 0;
        Inc(OutPos);
        continue;
      end;
      if Id = MMConfig.TokenIds.ImagePlaceholder then Kind := cakImage
      else Kind := cakAudio;
      if Next > High(Attachments) then
        raise ENeuralChatError.CreateFmt('TChatEngine: the prompt has more' +
          ' attachment markers than the %d attachments given',
          [Length(Attachments)]);
      if Attachments[Next].Kind <> Kind then
        raise ENeuralChatError.CreateFmt('TChatEngine: attachment %d is' +
          ' %s, its marker in the prompt is %s', [Next,
          ChatAttachmentMarker(Attachments[Next].Kind),
          ChatAttachmentMarker(Kind)]);
      if Kind = cakImage then Expanded[OutPos] := MMConfig.TokenIds.ImageBegin
      else Expanded[OutPos] := MMConfig.TokenIds.AudioBegin;
      SoftSourceOf[OutPos] := -1;
      SoftRowOf[OutPos] := 0;
      Inc(OutPos);
      for Row := 0 to SoftSources[Next].Count - 1 do
      begin
        Expanded[OutPos] := SoftTokenKeyId(SoftSources[Next].Key, Row);
        SoftSourceOf[OutPos] := Next;
        SoftRowOf[OutPos] := Row;
        Inc(OutPos);
      end;
      if Kind = cakImage then Expanded[OutPos] := MMConfig.TokenIds.ImageEnd
      else Expanded[OutPos] := MMConfig.TokenIds.AudioEnd;
      SoftSourceOf[OutPos] := -1;
      SoftRowOf[OutPos] := 0;
      Inc(OutPos);
      Inc(Next);
    end;
    if Next <> Length(Attachments) then
      raise ENeuralChatError.CreateFmt('TChatEngine: %d attachments given,' +
        ' the prompt has %d markers', [Length(Attachments), Next]);
    if MMConfig.Family = cafQwen3VL then BuildRopePositions(Expanded);
    Result := GenerateFromIds(Expanded, GenOpt,
      MapCount(SystemPromptTokenCount), MapCount(LastUserTokenCount),
      MapCount(AllButLastTwoTokenCount), MapCount(FirstHalfTokenCount));
  finally
    ClearSoftSources();
  end;
end;

function TChatEngine.CountLastUserTokens(const Msgs: TChatMessages;
  const PromptIds: TNeuralIntegerArray; const GenOpt: TChatOptions): integer;
var
  MessageIds: TNeuralIntegerArray;
begin
  Result := 0;
  if (Length(Msgs) > 0) and (Msgs[High(Msgs)].Role = 'user') and
    RenderMessagePrefix(Msgs, High(Msgs), GenOpt, MessageIds) then
    Result := MessageBoundaryPrefixLen(MessageIds, PromptIds);
end;

function TChatEngine.CountSystemPromptTokens(const Msgs: TChatMessages;
  const PromptIds: TNeuralIntegerArray; const GenOpt: TChatOptions): integer;
var
  SystemIds: TNeuralIntegerArray;
begin
  Result := 0;
  if (Length(Msgs) > 0) and (Msgs[0].Role = 'system') and
    RenderMessagePrefix(Msgs, 0, GenOpt, SystemIds) then
    Result := MessageBoundaryPrefixLen(SystemIds, PromptIds);
end;

function TChatEngine.CountMessagePrefixTokens(const Msgs: TChatMessages;
  LastMessagePos: integer; const PromptIds: TNeuralIntegerArray;
  const GenOpt: TChatOptions): integer;
var
  PrefixIds: TNeuralIntegerArray;
begin
  Result := 0;
  if RenderMessagePrefix(Msgs, LastMessagePos, GenOpt, PrefixIds) then
    Result := Min(CommonPrefixLen(PrefixIds, PromptIds), Length(PromptIds) - 1);
end;

function TChatEngine.RenderMessagePrefix(const Msgs: TChatMessages;
  LastMessagePos: integer; const GenOpt: TChatOptions;
  out PrefixIds: TNeuralIntegerArray): boolean;
begin
  PrefixIds := nil;
  Result := false;
  if RawMode or (LastMessagePos < 0) or (LastMessagePos > High(Msgs)) then
    exit;
  try
    PrefixIds := EncodeChat(Tokenizer, ChatFormat, Msgs[0..LastMessagePos],
      ChatTemplateOptions({AddGenerationPrompt=}false,
        {ContinueFinalMessage=}false, GenOpt.ReasoningEffort,
        GenOpt.PlainTextContent));
  except
    // A format that folds the system message into the first user turn
    // cannot render it alone: there is no boundary to capture at.
    on ENeuralChatError do exit;
  end;
  Result := true;
end;

// Decision scoring keeps the chat cache truthful: CachedTokens always lists
// the ids Session holds, so a later chat call reuses what it can, and
// ScoreDecisionBranch finds its prefix gone when a chat call replaced it.
procedure TChatEngine.PrefillDecisionPrefix(
  const PrefixIds: TNeuralIntegerArray);
var
  PrefixLen, WindowLen, WindowCount, TailLen, TailCount: integer;
  InV: TNNetVolume;
begin
  BeginCall('PrefillDecisionPrefix');
  PrefixLen := Length(PrefixIds);
  if PrefixLen >= SeqLen then
    raise Exception.CreateFmt('TChatEngine.PrefillDecisionPrefix: %d prefix' +
      ' ids leave no room for a branch in the %d-token context',
      [PrefixLen, SeqLen]);
  InV := TNNetVolume.Create(1, 1, 1);
  try
    try
      SaveLiveConversation(-1);
      SetLength(CachedTokens, 0);
      FreeRetainedSoftTokens();
      ClearLivePoints();
      SetLength(DecisionPrefixIds, 0);
      ActiveSession := PlanPrefillLadder(PrefixLen, WindowLen, WindowCount,
        TailLen, TailCount);
      ActiveSession.Reset();
      FeedPrefillLadder(PrefixIds, 0, PrefixLen, InV, nil, LastPrefillWindows,
        LastPrefillTailWindows);
      if Session.SSMCount > 0 then
      begin
        if not Assigned(DecisionPrefixState) then
          DecisionPrefixState := Session.NewStateCheckpoint();
        Session.CaptureStateInto(DecisionPrefixState);
      end;
      CheckOpenCLStep();
      DecisionPrefixIds := Copy(PrefixIds);
      CachedTokens := Copy(PrefixIds);
    except
      ResetLiveState();
      CheckOpenCLStep(); // when a failed call is behind the exception
      raise;
    end;
  finally
    InV.Free;
  end;
end;

procedure TChatEngine.ScoreDecisionBranch(const BranchIds,
  HiddenPositions: TNeuralIntegerArray; Logits, Hidden: TNNetVolume);
var
  PrefixLen, BranchLen, LastPos, HiddenDepth, PositionPos: integer;
  MaxHiddenPos, HiddenRowBytes: integer;
  InV: TNNetVolume;
  // Copies the requested hidden-state rows among the ids ASession fed at
  // FirstPos..FedPos-1 (row r of its window holds position FirstPos + r).
  procedure CopyHiddenRows(ASession: TNNetStreamingDecoder;
    FirstPos, FedPos: integer);
  var
    HiddenOut: TNNetVolume;
    RequestPos, FedRowPos: integer;
  begin
    HiddenOut := nil;
    for RequestPos := 0 to MaxHiddenPos do
    begin
      FedRowPos := PrefixLen + HiddenPositions[RequestPos];
      if (FedRowPos < FirstPos) or (FedRowPos >= FedPos) then continue;
      if HiddenOut = nil then
      begin
        // Not the last layer: under OpenCL its output may be resident only.
        ASession.HiddenLayer().ForceOutputOnRAM();
        HiddenOut := ASession.HiddenState();
      end;
      Move(HiddenOut.FData[(FedRowPos - FirstPos) * HiddenDepth],
        Hidden.FData[RequestPos * HiddenDepth], HiddenRowBytes);
    end;
  end;
begin
  BeginCall('ScoreDecisionBranch');
  PrefixLen := Length(DecisionPrefixIds);
  BranchLen := Length(BranchIds);
  if BranchLen = 0 then
    raise Exception.Create('TChatEngine.ScoreDecisionBranch: empty branch');
  if Assigned(Logits) and Opt.OmitLMHead then
    raise Exception.Create('TChatEngine.ScoreDecisionBranch: logits asked of' +
      ' a model loaded without its LM head (TChatOptions.OmitLMHead)');
  if PrefixLen + BranchLen > SeqLen then
    raise Exception.CreateFmt('TChatEngine.ScoreDecisionBranch: %d prefix +' +
      ' %d branch ids exceed the %d-token context',
      [PrefixLen, BranchLen, SeqLen]);
  if (Length(CachedTokens) < PrefixLen) or
    (CommonPrefixLen(CachedTokens, DecisionPrefixIds) < PrefixLen) then
    raise Exception.Create('TChatEngine.ScoreDecisionBranch: the decision' +
      ' prefix is no longer cached; call PrefillDecisionPrefix again');
  MaxHiddenPos := -1;
  HiddenDepth := Session.HiddenState().Depth;
  HiddenRowBytes := HiddenDepth * csNeuralFloatSize;
  if Assigned(Hidden) then
  begin
    MaxHiddenPos := High(HiddenPositions);
    for PositionPos := 0 to MaxHiddenPos do
      if (HiddenPositions[PositionPos] < 0) or
        (HiddenPositions[PositionPos] >= BranchLen) then
        raise Exception.CreateFmt('TChatEngine.ScoreDecisionBranch: hidden' +
          ' position %d outside the %d-id branch',
          [HiddenPositions[PositionPos], BranchLen]);
    Hidden.ReSize(Length(HiddenPositions), 1, HiddenDepth);
  end;
  LastPos := PrefixLen + BranchLen - 1;
  InV := TNNetVolume.Create(1, 1, 1);
  try
    try
      SaveLiveConversation(-1);
      ClearLivePoints();
      // The prefix state: its K/V rows (TruncateTo), and its recurrent state.
      Session.TruncateTo(PrefixLen);
      if PrefixLen = 0 then Session.Reset()
      else if Assigned(DecisionPrefixState) then
        Session.RestoreStateFrom(DecisionPrefixState);
      // CachedTokens lists the branch before it is fed; a failure clears it.
      SetLength(CachedTokens, LastPos + 1);
      Move(BranchIds[0], CachedTokens[PrefixLen], BranchLen * csIntegerSize);
      RetainSoftTokensOfCachedTokens();
      FeedPrefillLadder(CachedTokens, PrefixLen, LastPos, InV, @CopyHiddenRows,
        LastPrefillWindows, LastPrefillTailWindows);
      InV.FData[0] := BranchIds[BranchLen - 1];
      StepAtRopePositions(Session, InV, LastPos, Assigned(Logits));
      CopyHiddenRows(Session, LastPos, LastPos + 1);
      if Assigned(Logits) then
      begin
        NN.GetLastLayer().ForceOutputOnRAM();
        Logits.Copy(Session.Output());
      end;
      CheckOpenCLStep();
    except
      ResetLiveState();
      CheckOpenCLStep();
      raise;
    end;
  finally
    InV.Free;
  end;
end;

// ---------------------------------------------------------------------------
// Generation: one assistant reply, streamed through OnToken as it decodes.
// ---------------------------------------------------------------------------
// Full-recompute decode (one fixed-width forward per token, the GPT2Import
// convention). The sampler and logits-processor chain are built HERE, per
// call, from GenOpt (cheap - a handful of tiny objects), so every call can
// carry its own sampling parameters (a server overlays per-request fields
// on the launch defaults in Opt). Probability pipeline per step, matching
// the TGenerationConfig order (penalty -> temperature -> sampler):
//   logits row -> softmax -> Chain.ProcessRow -> Sampler/argmax.
// Stops on EOS (tokenizer's eos id), on the end-of-turn marker token
// sequence, or after GenOpt.MaxNewTokens. Returns the decoded reply (marker
// trimmed); streamed emission fires after every token so the host can print
// live. The host prints its own trailing newline - the reply text is exactly
// what the model produced.
// Prefill reuse, two routes, both keyed on CachedTokens (the token-id
// sequence currently resident in the session, updated here):
//   ReuseOK (pure attention): keep the KV cache across calls, TruncateTo the
//     common prefix and prefill only the diverging tail.
//   StateReuseOK (hybrid/recurrent): recurrent state has no per-position
//     history to truncate, so resume from the deepest cache checkpoint whose
//     token prefix the prompt starts with (on a net with attention, at or
//     below the common prefix with CachedTokens): TruncateTo it, restore the
//     recurrent state it holds, and prefill from there; with none, a full
//     reset.
// Either way a conversation slot (--kv-slots) deeper than that route is
// restored whole instead. NoCacheReuse disables all: full re-prefill.
function TChatEngine.GenerateFromIds(const PromptIds: TNeuralIntegerArray;
  const GenOpt: TChatOptions; SystemPromptTokenCount, LastUserTokenCount,
  AllButLastTwoTokenCount, FirstHalfTokenCount: integer): string;
var
  Chain: TNNetLogitsProcessorChain;
  Penalty: TNNetTokenHistoryPenalty;
  Sampler: TNNetSamplerBase;
  CacheReuse: boolean;
  StateReuse: boolean;         // the checkpoint route: resume AND capture
  ResumeChk: TNNetDecoderStateCheckpoint; // the checkpoint this call resumes
  ResumeSlot: integer;         // its slot, -1 when none
  ResumedCheckpointKind: TCacheCheckpointKind; // its kind, for the [stats]
  SlotReuse: boolean;          // the conversation-slot route: save AND resume
  ResumeKVSlot: integer;       // the conversation slot this call resumes, -1
  ResumeKVPoint: TConversationSlotPoint; // and the point it resumes at
  SlotPointPosition: integer;
  SlotTarget: TNNetStreamingDecoder; // the session a slot is restored into
  SlotHostBytes, SlotOpenCLBytes: int64;
  CaptureHash: UInt64;         // TokenPrefixHash of Tokens[0..CaptureHashPos-1]
  CaptureHashPos: integer;
  // The fed positions of the message-boundary captures: the last window end
  // at or below each boundary, or the boundary itself; -1 = none.
  SystemCapturePos, UserCapturePos: integer;
  AllButLastTwoCapturePos, FirstHalfCapturePos: integer;
  GreedyFast: boolean;
  Tokens: TNeuralIntegerArray;
  Generated: TNeuralIntegerArray;
  GenCount, GenCap: integer;   // Generated is grown with spare capacity
  OneId: array[0..0] of integer;
  Incremental: boolean;
  InV, Output, Row: TNNetVolume;
  Len, StepCnt, NewToken: integer;
  Reused, PromptLen: integer;  // KV-cache reuse bookkeeping (and --stats)
  WindowLen, WindowCount: integer; // --prefill-window: the width-N twin
  TailLen, TailCount: integer;     // and its width-T tail twin
  SingleSteps: integer;            // prefill tokens fed one at a time
  FirstSession: TNNetStreamingDecoder; // the session the prefill steps first
  PrefillMs: double;           // --stats: TStart..TPrefillEnd
  PrefillTokens: integer;      // tokens fed by this call's prefill
  LenM2, MarkerLen, EmLen, DecLen: integer;
  LastPos, RowBytes: integer;
  Decoded, Emitted, Piece: string;
  // --stats timing (monotonic ms). TStart: before prefill; TPrefillEnd:
  // after the last prefill step; TFirst: when the first reply token is
  // produced (so TTFT covers prefill + first step); TEnd: after the decode
  // loop. Produced counts emitted tokens.
  TStart, TPrefillEnd, TFirst, TEnd: QWord;
  Produced: integer;
  DecodeSecs: double;
  TotalEngineMs: double;       // TotalInputMs + TotalOutputMs, for the shares
  StoredCheckpoints: integer;
  StoredKindCounts: TCacheCheckpointKindCounts;
  CheckpointHostBytes, CheckpointOpenCLBytes: int64;
  Kind: TCacheCheckpointKind;
  KindSeparator: string;
  // --stats per-phase split of one decode step, accumulated over the loop in
  // ms: the net forward, the logits row copy + softmax, the processor chain
  // (repetition penalty), the sampler, the detokenize + emit, and the rest.
  PhaseMark, StepMark: TDateTime;
  ForwardMs, SoftMaxMs, ChainMs, SamplerMs, EmitMs, StepMs: double;
  DetokStartUs: Int64;         // ChatClockMicroseconds before a decode call
  function PhaseElapsedMs(): double;
  var
    NowMark: TDateTime;
  begin
    NowMark := Now();
    Result := (NowMark - PhaseMark) * MSecsPerDay;
    PhaseMark := NowMark;
  end;
  // --profile output: to stderr and into LastProfileReport.
  procedure ProfileWrite(const Text: string);
  begin
    Write(StdErr, Text);
    LastProfileReport := LastProfileReport + Text;
  end;
  // Net's layer report over PassCount forwards (per group under
  // --profile-sync, per class otherwise) and its [sched] line.
  procedure ProfileWriteNet(Net: TNNet; const GroupNames: TStringArray;
    PassCount: integer);
  begin
    if GenOpt.ProfileSync
      then ProfileWrite(TNNet.LayerGroupTimingReport(Net, GroupNames,
        PassCount))
      else ProfileWrite(TNNet.LayerClassTimingReport(Net));
    ProfileWrite('[sched] ' + Net.SchedulerStatsReport() + LineEnding);
  end;
  // The OpenCL kernel table since ClearOpenCLKernelProfile; nothing when no
  // launch was timed (NEURAL_OPENCL_EVENT_PROFILE off, or no OpenCL).
  procedure ProfileWriteKernels(PassCount: integer);
  {$IFDEF OpenCL}
  var
    KernelReport: string;
  begin
    KernelReport := OpenCLKernelProfileReport(PassCount);
    if KernelReport <> '' then ProfileWrite(KernelReport);
  end;
  {$ELSE}
  begin
  end;
  {$ENDIF}
  // Folds Tokens into CaptureHash up to FedPos; the captures and points of
  // one call come at increasing positions.
  procedure AdvanceCaptureHash(FedPos: integer);
  begin
    {$IFDEF Debug}
    Assert(FedPos >= CaptureHashPos,
      'TChatEngine: a checkpoint capture behind the previous one');
    {$ENDIF}
    while CaptureHashPos < FedPos do
    begin
      CaptureHash := FoldTokenIntoPrefixHash(CaptureHash,
        Tokens[CaptureHashPos]);
      Inc(CaptureHashPos);
    end;
  end;
  // Records FedPos as the cached conversation's resume point Point.
  procedure RecordLivePoint(Point: TConversationSlotPoint; FedPos: integer);
  begin
    AdvanceCaptureHash(FedPos);
    LivePoints[Point].Position := FedPos;
    LivePoints[Point].PrefixHash := CaptureHash;
    FillTokenPrefixGuard(Tokens, FedPos, LivePoints[Point].Guard);
  end;
  // Captures ASession's recurrent state at FedPos into the checkpoint store.
  procedure CaptureAt(ASession: TNNetStreamingDecoder; FedPos: integer;
    Kind: TCacheCheckpointKind);
  begin
    AdvanceCaptureHash(FedPos);
    if StateReuse then
      CaptureCheckpoint(ASession, Tokens, FedPos, CaptureHash, Kind);
  end;
  // The highest-priority message boundary captured at FedPos.
  function BoundaryCaptureKind(FedPos: integer): TCacheCheckpointKind;
  begin
    // LastUser checkpoints are not stored (see CaptureBoundary).
    // if FedPos = UserCapturePos then Result := cckLastUser else
    if FedPos = AllButLastTwoCapturePos then Result := cckAllButLastTwo
    else if FedPos = FirstHalfCapturePos then Result := cckFirstHalf
    else Result := cckSystem;
  end;
  // A message boundary: the checkpoint, and at the last-user end the live
  // point with its recurrent state for a later slot save.
  procedure CaptureBoundary(ASession: TNNetStreamingDecoder; FedPos: integer);
  begin
    // LastUser checkpoints are not stored: they took store entries and were
    // never resumed under BPSA. Thinking-template clients resume from them.
    // CaptureAt(ASession, FedPos, BoundaryCaptureKind(FedPos));
    if (FedPos = SystemCapturePos) or (FedPos = AllButLastTwoCapturePos) or
      (FedPos = FirstHalfCapturePos) then
      CaptureAt(ASession, FedPos, BoundaryCaptureKind(FedPos));
    if (FedPos = UserCapturePos) and SlotReuse and Assigned(LiveUserState) then
    begin
      ASession.CaptureStateInto(LiveUserState);
      LiveUserState.Position := FedPos;
      RecordLivePoint(cspLastUser, FedPos);
    end;
  end;
  // The resumed slot's points at or below Reused become the live ones; its
  // last-user state is copied before the slot is restored (Session's own
  // recurrent state is about to be replaced anyway).
  procedure InheritSlotPoints();
  var
    Point: TConversationSlotPoint;
  begin
    LivePoints := KVSlots[ResumeKVSlot].Points;
    for Point := Low(TConversationSlotPoint) to High(TConversationSlotPoint) do
      if LivePoints[Point].Position > Reused then
        LivePoints[Point].Position := 0;
    if Assigned(LiveUserState) then
    begin
      LiveUserState.Position := 0;
      if LivePoints[cspLastUser].Position > 0 then
        CopyStateCheckpoint(KVSlots[ResumeKVSlot].LastUserState,
          LiveUserState);
    end;
  end;
  // True when FedPos is one of this call's message-boundary captures.
  function IsBoundaryCapture(FedPos: integer): boolean;
  begin
    Result := (FedPos = SystemCapturePos) or (FedPos = UserCapturePos) or
      (FedPos = AllButLastTwoCapturePos) or (FedPos = FirstHalfCapturePos);
  end;
  // The prefill ladder reached FedPos: a message boundary there is captured
  // from Session, and from a twin when the twins' captures are legal.
  procedure CaptureFedBoundary(ASession: TNNetStreamingDecoder;
    FirstPos, FedPos: integer);
  begin
    if IsBoundaryCapture(FedPos) and
      ((ASession = Session) or CheckpointOnTwins) then
      CaptureBoundary(ASession, FedPos);
  end;
begin
  Result := '';
  BeginCall('GenerateFromIds');
  if Opt.OmitLMHead then
    raise Exception.Create('TChatEngine.GenerateFromIds: the model was loaded' +
      ' without its LM head (TChatOptions.OmitLMHead), so it has no logits' +
      ' to generate from');
  Inc(CurrentTurn);
  ContextFull := false;
  LastPromptTokens := Length(PromptIds);
  LastCompletionTokens := 0;
  LastFinishReason := 'length';
  LastReusedTokens := 0;
  LastPrefixTokens := 0;
  LastCachedTokens := 0;
  LastPrefillTokens := 0;
  LastPrefillWindows := 0;
  LastPrefillTailWindows := 0;
  LastPrefillMs := 0;
  LastTTFTMs := 0;
  LastDecodeMs := 0;
  LastDecodeTokens := 0;
  LastEncodeUs := 0;
  LastEncodeTokens := 0;
  LastBoundaryEncodeUs := 0;
  LastDetokenizeUs := 0;
  LastEncodedAttachments := 0;
  LastAttachmentMs := 0;
  Len := Length(PromptIds);
  // An empty prompt has no last token to feed as the first decode step's
  // input (a BOS-less tokenizer encodes '' to zero ids): decoding cannot
  // start. Reject here - proceeding would index Tokens[-1] and feed the
  // session a negative position.
  if Len = 0 then
  begin
    Notice('[empty prompt - nothing to decode]');
    exit;
  end;
  if Len >= SeqLen then
  begin
    ContextFull := true;
    Notice(Format('[context window full (%d >= %d tokens) - /reset the' +
      ' conversation or rebuild with a larger --ctx]', [Len, SeqLen]));
    exit;
  end;
  // The last prompt id is the first decode step's input, fed as a plain id:
  // never an attachment row (a template always closes an attachment).
  if PromptIds[Len - 1] < 0 then
    raise ENeuralChatError.Create('TChatEngine.GenerateFromIds: the prompt' +
      ' ends inside an attachment');
  CacheReuse := ReuseOK and not GenOpt.NoCacheReuse;
  // The checkpoint route needs a store (LoadModel sizes none at
  // --cache-checkpoints 0); --no-cache-reuse disables both routes.
  StateReuse := StateReuseOK and not GenOpt.NoCacheReuse and
    (Length(Checkpoints) > 0);
  SlotReuse := (Length(KVSlots) > 0) and not GenOpt.NoCacheReuse;
  ResumeChk := nil;
  ResumeSlot := -1;
  ResumedCheckpointKind := cckSystem;
  ResumeKVSlot := -1;
  LastResumeRoute := crrNone;
  CaptureHash := csTokenPrefixHashSeed;
  CaptureHashPos := 0;
  SystemCapturePos := -1;
  UserCapturePos := -1;
  AllButLastTwoCapturePos := -1;
  FirstHalfCapturePos := -1;
  ResumeKVPoint := cspReplyEnd;
  // Distribution pipeline (TGenerationConfig order: penalty -> temperature
  // -> sampler).
  Chain := TNNetLogitsProcessorChain.Create();
  Penalty := nil;
  Sampler := nil;
  if (GenOpt.RepetitionPenalty <> 1.0) or (GenOpt.FrequencyPenalty <> 0) or
    (GenOpt.PresencePenalty <> 0) then
  begin
    Penalty := TNNetTokenHistoryPenalty.Create(GenOpt.RepetitionPenalty,
      GenOpt.FrequencyPenalty, GenOpt.PresencePenalty);
    Chain.Add(TNNetPenaltyProcessor.Create(Penalty, {OwnsPenalty=}true),
      {OwnsProcessor=}true);
  end;
  if GenOpt.Temperature <> 1.0 then
    Chain.Add(TNNetTemperatureProcessor.Create(GenOpt.Temperature), true);
  // Last, so that it filters what the sampler really sees.
  if Assigned(Grammar) then Chain.Add(Grammar, {OwnsProcessor=}false);
  if GenOpt.TopK > 0 then
  begin
    if GenOpt.WeightedTopK then
      Sampler := TNNetSamplerWeightedTopK.Create(GenOpt.TopK)
    else Sampler := TNNetSamplerTopK.Create(GenOpt.TopK);
  end
  else if GenOpt.TopP > 0 then Sampler := TNNetSamplerTopP.Create(GenOpt.TopP)
  else if GenOpt.MinP > 0 then Sampler := TNNetSamplerMinP.Create(GenOpt.MinP);
  SetLength(Tokens, SeqLen);
  LenM2 := Len - 2;
  MarkerLen := Length(MarkerIds);
  if Len > 0 then Move(PromptIds[0], Tokens[0], Len * csIntegerSize);
  SetLength(Generated, 0);
  GenCount := 0;
  GenCap := 0;
  Emitted := '';
  EmLen := 0;
  PendingUtf8 := '';
  // Streamed emission strategy, resolved once (#20/#27). When Decode is an
  // exact left-to-right concatenation of the per-id pieces, each step needs
  // to detokenize ONLY the new id; otherwise (WordPiece space-join, or a
  // decoder that strips leading spaces at position 0) the whole generated
  // region has to be re-decoded and diffed against what was already emitted.
  Incremental := Tokenizer.DecodeIsConcatenative();
  InV := TNNetVolume.Create(1, 1, 1);
  Output := nil; // a reference into the net, returned by Session.Output()
  Row := TNNetVolume.Create(VocabSize, 1, 1);
  TStart := GetTickCount64();
  TPrefillEnd := TStart;
  TFirst := 0;
  TEnd := 0;
  // --profile: the prefill gets its own layer-class report, so both nets
  // start this call with clean timers (the twin runs the windows, NN the
  // tail).
  LastProfileReport := '';
  if GenOpt.Profile then
  begin
    {$IFDEF OpenCL}
    ClearOpenCLKernelProfile();
    {$ENDIF}
    NN.ClearTime();
    NN.ResetSchedulerStats();
    if Assigned(WindowNN) then
    begin
      WindowNN.ClearTime();
      WindowNN.ResetSchedulerStats();
    end;
    if Assigned(TailNN) then
    begin
      TailNN.ClearTime();
      TailNN.ResetSchedulerStats();
    end;
  end;
  Produced := 0;
  PromptLen := Len;
  // Outer except: past this point the session's KV cache is mutated
  // (TruncateTo + partial prefill) while CachedTokens is only updated on
  // success. A long-lived host that catches the exception and keeps serving
  // (the server's 500 path) would reuse poisoned cache positions on the
  // next call, so invalidate both before re-raising.
  try
  try
    // The penalty history sees the placeholder ids, as HF's input_ids do.
    if Length(SoftSourceOf) > 0 then
      Chain.Reset(PlaceholderPromptIds(PromptIds))
    else Chain.Reset(PromptIds);
    // Prefill the prompt, reusing the KV-cache prefix shared with the last
    // call when possible. Reused = length of the cached prefix that still
    // matches this prompt. The LAST prompt token is fed as the first decode
    // step's input, so the cache must not already hold it - cap reuse at
    // Len-1. Tokens Reused..LenM2 are fed down a ladder of widths: whole
    // windows of WindowLen through WindowSession, whole windows of TailLen
    // of what is left through TailSession, then the fewer than TailLen
    // tokens left one at a time through Session (never padded). The reused
    // state goes straight into whichever session steps first. No prefill
    // logits are read, so every prefill forward stops at the LM-head input
    // (StepForwardToHidden): the vocab projection runs only in the decode
    // steps.
    LastCachedTokens := Length(CachedTokens);
    if StateReuse or SlotReuse then
    begin
      // One pass finds the live-cache prefix, the deepest resumable
      // checkpoint (it holds the recurrent state at exactly its position)
      // and the deepest conversation slot whose ids the prompt starts with.
      // The deepest of the three routes is resumed and only the tail after
      // it is prefilled; checkpoints and slots of other sequences stay held.
      MatchPromptAgainstCache(PromptIds, LastPrefixTokens, ResumeSlot,
        ResumeKVSlot, ResumeKVPoint);
      Reused := 0;
      if ResumeSlot >= 0 then
      begin
        Reused := Checkpoints[ResumeSlot].Position;
        LastResumeRoute := crrCheckpoint;
      end
      else if CacheReuse then
      begin
        Reused := Min(LastPrefixTokens, Len - 1);
        if Reused > 0 then LastResumeRoute := crrLive;
      end;
      SlotPointPosition := 0;
      if ResumeKVSlot >= 0 then
        SlotPointPosition :=
          KVSlots[ResumeKVSlot].Points[ResumeKVPoint].Position;
      if SlotPointPosition > Reused then
      begin
        ResumeSlot := -1;
        Reused := SlotPointPosition;
        LastResumeRoute := crrSlot;
        KVSlots[ResumeKVSlot].LastUsedTurn := CurrentTurn;
        CaptureHash := KVSlots[ResumeKVSlot].Points[ResumeKVPoint].PrefixHash;
        CaptureHashPos := Reused;
      end
      else ResumeKVSlot := -1;
      // Only the resumed checkpoint or slot is refreshed: a matching one that
      // is never resumed ages out.
      if ResumeSlot >= 0 then
      begin
        ResumeChk := Checkpoints[ResumeSlot];
        ResumedCheckpointKind := CheckpointInfo[ResumeSlot].Kind;
        CheckpointInfo[ResumeSlot].LastUsedTurn := CurrentTurn;
        CaptureHash := CheckpointInfo[ResumeSlot].PrefixHash;
        CaptureHashPos := Reused;
      end;
      // The prompt leaves the cached conversation before its end, so the
      // prefill below overwrites it: save it first (a growing conversation
      // never gets here).
      if SlotReuse and (LastPrefixTokens < Length(CachedTokens)) then
        SaveLiveConversation(ResumeKVSlot);
    end
    else
    begin
      LastPrefixTokens := CommonPrefixLen(CachedTokens, PromptIds);
      Reused := LastPrefixTokens;
      if Reused > Len - 1 then Reused := Len - 1;
      if not CacheReuse then Reused := 0;
      if Reused > 0 then LastResumeRoute := crrLive;
    end;
    // From here Session stops holding CachedTokens until the call ends. The
    // live points still on the ids this prompt shares with it stay; a slot
    // resume takes the slot's points at or below its resume position.
    if ResumeKVSlot >= 0 then InheritSlotPoints()
    else KeepLivePointsUpTo(Min(Reused, LastPrefixTokens));
    PrefillTokens := LenM2 + 1 - Reused;
    LastReusedTokens := Reused;
    LastPrefillTokens := PrefillTokens;
    FirstSession := PlanPrefillLadder(PrefillTokens, WindowLen, WindowCount,
      TailLen, TailCount);
    if StateReuse then
    begin
      SystemCapturePos := MessageBoundaryCapturePosition(SystemPromptTokenCount,
        Reused, LenM2 + 1, WindowLen, WindowCount, TailLen, TailCount);
      AllButLastTwoCapturePos := MessageBoundaryCapturePosition(
        AllButLastTwoTokenCount, Reused, LenM2 + 1, WindowLen, WindowCount,
        TailLen, TailCount);
      FirstHalfCapturePos := MessageBoundaryCapturePosition(FirstHalfTokenCount,
        Reused, LenM2 + 1, WindowLen, WindowCount, TailLen, TailCount);
    end;
    if StateReuse or (SlotReuse and Assigned(LiveUserState)) then
      UserCapturePos := MessageBoundaryCapturePosition(LastUserTokenCount,
        Reused, LenM2 + 1, WindowLen, WindowCount, TailLen, TailCount);
    // Without recurrent layers a point needs no state: the slot truncates its
    // K/V to it, so the boundaries are recorded exactly.
    if SlotReuse and not Assigned(LiveUserState) then
    begin
      if (SystemPromptTokenCount > 0) and
        (SystemPromptTokenCount >= CaptureHashPos) and
        (SystemPromptTokenCount <= LenM2 + 1) then
        RecordLivePoint(cspSystem, SystemPromptTokenCount);
      if (LastUserTokenCount > 0) and (LastUserTokenCount >= CaptureHashPos) and
        (LastUserTokenCount <= LenM2 + 1) then
        RecordLivePoint(cspLastUser, LastUserTokenCount);
    end;
    ActiveSession := FirstSession;
    if Reused = 0 then ActiveSession.Reset() // SSM state cannot be truncated
    else if ResumeKVSlot >= 0 then
    begin
      // A slot is a host snapshot, so it restores straight into the session
      // that steps first, unless that twin cannot take the recurrent state at
      // the last-user point (its own OpenCL context).
      SlotTarget := FirstSession;
      if (ResumeKVPoint = cspLastUser) and
        Assigned(KVSlots[ResumeKVSlot].LastUserState) and
        not CheckpointOnTwins then SlotTarget := Session;
      SlotTarget.RestoreSnapshot(KVSlots[ResumeKVSlot].State);
      if ResumeKVPoint <> cspReplyEnd then
      begin
        SlotTarget.TruncateTo(Reused);
        if (ResumeKVPoint = cspLastUser) and
          Assigned(KVSlots[ResumeKVSlot].LastUserState) then
          SlotTarget.RestoreStateFrom(KVSlots[ResumeKVSlot].LastUserState);
      end;
      SetLength(CachedTokens, Reused);
      Move(PromptIds[0], CachedTokens[0], Reused * csIntegerSize);
      ActiveSession := SlotTarget;
      SwitchTo(FirstSession);
    end
    else
    begin
      // The prefix lives in Session's cache (rows 0..Reused-1 of what
      // CachedTokens lists): truncate there, put the checkpoint's recurrent
      // state back when this is the checkpoint route, then carry it.
      Session.TruncateTo(Reused);
      if Assigned(ResumeChk) then Session.RestoreStateFrom(ResumeChk);
      ActiveSession := Session;
      SwitchTo(FirstSession);
    end;
    FeedPrefillLadder(Tokens, Reused, LenM2 + 1, InV, @CaptureFedBoundary,
      LastPrefillWindows, LastPrefillTailWindows);
    TPrefillEnd := GetTickCount64();
    // End-of-prompt checkpoint for the next call's resume: Session now holds
    // exactly PromptIds[0..Len-2], a prefix of what CachedTokens will list
    // after the decode loop, so the prefix test above stays truthful for
    // it. The time counts toward TTFT (--stats prefill excludes it).
    // PromptEnd checkpoints are not stored: they took store entries and were
    // never resumed under BPSA, which echoes the reply (ReplyEnd matches).
    // if StateReuse then CaptureAt(Session, LenM2 + 1, cckPromptEnd);
    SingleSteps := PrefillTokens - LastPrefillWindows * WindowLen -
      LastPrefillTailWindows * TailLen;
    // --profile: the prefill's own layer-class report, one table per net
    // that ran (the width-N twin, the tail twin, NN for the single steps),
    // then clean timers so the report after the decode loop covers only the
    // repeated single-token decode steps.
    if GenOpt.Profile then
    begin
      if PrefillTokens > 0 then
      begin
        ProfileWrite(LineEnding);
        ProfileWrite(Format('[profile] prefill: %d tokens in %d ms',
          [PrefillTokens, TPrefillEnd - TStart]));
        if WindowLen > 0 then
        begin
          ProfileWrite(Format(' (%d windows of %d', [LastPrefillWindows,
            WindowLen]));
          if TailLen > 0 then
            ProfileWrite(Format(', %d tail windows of %d',
              [LastPrefillTailWindows, TailLen]));
          ProfileWrite(Format(', %d single steps)', [SingleSteps]));
        end;
        ProfileWrite(LineEnding);
        if LastPrefillWindows > 0 then
        begin
          ProfileWrite(Format('[profile] width-%d twin: %d windows',
            [WindowLen, LastPrefillWindows]) + LineEnding);
          ProfileWriteNet(WindowNN, WindowGroupNames, LastPrefillWindows);
        end;
        if LastPrefillTailWindows > 0 then
        begin
          ProfileWrite(Format('[profile] width-%d tail twin: %d windows',
            [TailLen, LastPrefillTailWindows]) + LineEnding);
          ProfileWriteNet(TailNN, TailGroupNames, LastPrefillTailWindows);
        end;
        if SingleSteps > 0 then
        begin
          if WindowLen > 0 then
            ProfileWrite(Format('[profile] width-1 net: %d single steps',
              [SingleSteps]) + LineEnding);
          ProfileWriteNet(NN, NNGroupNames, SingleSteps);
        end;
        // One kernel table for every net of the prefill; a pass = a token.
        ProfileWriteKernels(PrefillTokens);
        Flush(StdErr);
      end;
      {$IFDEF OpenCL}
      ClearOpenCLKernelProfile();
      {$ENDIF}
      NN.ClearTime();
      NN.ResetSchedulerStats();
    end;
    RowBytes := VocabSize * csNeuralFloatSize;
    // #14: pure-greedy decode (no sampler, empty processor chain) needs only
    // argmax(logits); softmax and its full-vocab Move are order-preserving, so
    // argmax(softmax(L)) = argmax(L). Skip both on this hot per-token path.
    GreedyFast := (Sampler = nil) and (Chain.Count = 0);
    ForwardMs := 0; SoftMaxMs := 0; ChainMs := 0; SamplerMs := 0;
    EmitMs := 0; StepMs := 0;
    for StepCnt := 1 to GenOpt.MaxNewTokens do
    begin
      if Len >= SeqLen then break;
      StepMark := Now();
      PhaseMark := StepMark;
      // One width-1 forward of the last committed token over the cached past.
      LastPos := Len - 1;
      InV.FData[0] := Tokens[LastPos];
      StepAtRopePositions(Session, InV, LastPos, {WithLogits=}true);
      ForwardMs := ForwardMs + PhaseElapsedMs();
      Output := Session.Output(); // (1,1,vocab) -- the single logits row
      if GreedyFast then
      begin
        NewToken := ArgMaxRow(Output);  // #14: argmax(softmax)=argmax(logits)
        SamplerMs := SamplerMs + PhaseElapsedMs();
      end
      else
      begin
        Move(Output.FData[0], Row.FData[0], RowBytes);
        RowSoftMax(Row);
        SoftMaxMs := SoftMaxMs + PhaseElapsedMs();
        Chain.ProcessRow(Row);
        ChainMs := ChainMs + PhaseElapsedMs();
        if Assigned(Sampler) then NewToken := Sampler.GetToken(Row)
        else NewToken := ArgMaxRow(Row);
        SamplerMs := SamplerMs + PhaseElapsedMs();
      end;
      Chain.Commit(NewToken);
      ChainMs := ChainMs + PhaseElapsedMs();
      Tokens[Len] := NewToken;
      Inc(Len);
      Inc(Produced);
      if Produced = 1 then TFirst := GetTickCount64(); // TTFT boundary
      if Assigned(OnDecodeStep) then OnDecodeStep();
      // Grow by doubling: an exact regrow per token copies the whole reply
      // again on every step.
      if GenCount >= GenCap then
      begin
        if GenCap = 0 then GenCap := 32 else GenCap := GenCap * 2;
        SetLength(Generated, GenCap);
      end;
      Generated[GenCount] := NewToken;
      Inc(GenCount);
      // EOS / end-of-turn checks BEFORE emitting so markers never echo.
      if (Tokenizer.EosId >= 0) and (NewToken = Tokenizer.EosId) then
      begin
        LastFinishReason := 'stop';
        break;
      end;
      if TailMatches(Generated, GenCount, MarkerIds) then
      begin
        Dec(GenCount, MarkerLen);
        LastFinishReason := 'stop';
        break;
      end;
      if Incremental then
      begin
        // The new id's own piece IS the delta, so no re-decode and no prefix
        // test: Decode over this tokenizer concatenates the per-id pieces, so
        // the emitted text stays exactly Decode(Generated[0..GenCount-1]).
        // The piece may be an incomplete UTF-8 sequence when a codepoint
        // straddles two tokens - that is what the old whole-string diff
        // emitted too, byte for byte.
        OneId[0] := NewToken;
        DetokStartUs := ChatClockMicroseconds();
        Piece := Tokenizer.Decode(OneId, {SkipSpecialTokens=}true);
        Inc(LastDetokenizeUs, ChatClockMicroseconds() - DetokStartUs);
        if Piece <> '' then
        begin
          EmitToken(Piece);
          Inc(EmLen, Length(Piece));
        end;
      end
      else
      begin
        // Non-concatenative decoder: re-decode the whole generated region and
        // emit the delta. The join/cleanup can rewrite the tail, so only emit
        // while the previous text is still a prefix.
        DetokStartUs := ChatClockMicroseconds();
        Decoded := Tokenizer.DecodeCount(Generated, GenCount,
          {SkipSpecialTokens=}true);
        Inc(LastDetokenizeUs, ChatClockMicroseconds() - DetokStartUs);
        DecLen := Length(Decoded);
        if (DecLen > EmLen) and
          ((EmLen = 0) or CompareMem(@Decoded[1], @Emitted[1], EmLen)) then
        begin
          EmitToken(Copy(Decoded, EmLen + 1, DecLen - EmLen));
          Emitted := Decoded;
          EmLen := DecLen;
        end;
      end;
      EmitMs := EmitMs + PhaseElapsedMs();
      StepMs := StepMs + (Now() - StepMark) * MSecsPerDay;
    end;
    LastCompletionTokens := Produced;
    DetokStartUs := ChatClockMicroseconds();
    Result := Tokenizer.DecodeCount(Generated, GenCount,
      {SkipSpecialTokens=}true);
    Inc(LastDetokenizeUs, ChatClockMicroseconds() - DetokStartUs);
    // Anything the prefix-guard held back (or trimmed markers shortened). On
    // the incremental path the emitted text is by construction the decode of
    // a PREFIX of Generated, so a longer Result always extends it.
    DecLen := Length(Result);
    if (DecLen > EmLen) and
      (Incremental or (EmLen = 0) or CompareMem(@Result[1], @Emitted[1], EmLen))
      then EmitToken(Copy(Result, EmLen + 1, DecLen - EmLen));
    // A reply can end on a stray lead byte (a byte-level BPE model may stop
    // mid-codepoint). The stream and the returned text both get U+FFFD in
    // its place, so a JSON body built from either stays valid UTF-8.
    FlushPendingUtf8();
    EmLen := Utf8IncompleteTailLen(Result);
    if EmLen > 0 then
      Result := Copy(Result, 1, DecLen - EmLen) + Utf8ReplacementChar;
    if Assigned(OnReplyDone) then OnReplyDone();
    // Record the sequence now resident in the cache for the next call's
    // prefix diff: every token that was FED is cached (positions 0..Len-2);
    // the final produced token (Tokens[Len-1]) was sampled but never fed, so
    // it is not.
    SetLength(CachedTokens, Len - 1);
    if Len > 1 then Move(Tokens[0], CachedTokens[0], (Len - 1) * csIntegerSize);
    RetainSoftTokensOfCachedTokens();
    // End-of-reply checkpoint for the next call's resume. Taken HERE, after
    // the decode loop, so the session holds exactly the tokens CachedTokens
    // lists (positions 0..Len-2) - the two must agree or the prefix test
    // above would validate a boundary the session is not actually at.
    if StateReuse then CaptureAt(Session, Len - 1, cckReplyEnd);
    // The cached conversation's reply end, for SaveLiveConversation.
    if Length(KVSlots) > 0 then RecordLivePoint(cspReplyEnd, Len - 1);
    // The text is right but the checkpoint above is not: the next call raises.
    try
      CheckOpenCLStep();
    except
      on EChatOpenCLFailure do ;
    end;
    // Lifetime usage totals, kept whether or not --stats prints them.
    // Input time is the prefill; output time runs from the end of prefill
    // to the end of decode (it includes the first decode step).
    TEnd := GetTickCount64();
    PrefillMs := TPrefillEnd - TStart;
    if Produced > 0 then
    begin
      Inc(TotalInputTokens, PromptLen);
      Inc(TotalCachedInputTokens, Reused);
      TotalInputMs := TotalInputMs + PrefillMs;
      Inc(TotalOutputTokens, Produced);
      TotalOutputMs := TotalOutputMs + (TEnd - TPrefillEnd);
      LastPrefillMs := TPrefillEnd - TStart;
      LastTTFTMs := TFirst - TStart;
      if Produced > 1 then
      begin
        LastDecodeMs := TEnd - TFirst;
        LastDecodeTokens := Produced - 1;
      end;
      if LastResumeRoute = crrCheckpoint then
        Inc(CheckpointResumes[ResumedCheckpointKind]);
    end;
    // Per-turn timing to stderr (keeps stdout = pure model output). TTFT =
    // prefill + first decode step; decode tok/s measures the steady-state
    // decode of the tokens AFTER the first, so prefill cost is excluded.
    // prompt N (reused K, prefix P of C cached): K tokens were resumed from
    // the cache or a checkpoint; P is where the prompt's ids diverged from
    // the C cached ids, so a small K next to a large P names a divergence
    // the checkpoints did not cover. K can exceed P on a pure recurrent net,
    // whose checkpoints resume past the ids it shares with the cache, and
    // after a conversation-slot resume.
    if GenOpt.Stats and (Produced > 0) then
    begin
      Write(StdErr, Format('[stats] input: prompt %d tokens (reused %d,' +
        ' prefix %d of %d cached), TTFT %d ms',
        [PromptLen, Reused, LastPrefixTokens, LastCachedTokens,
         TFirst - TStart]));
      if (PrefillTokens > 0) and (PrefillMs > 0) then
        Write(StdErr, Format(', prefill %.1f tok/s',
          [PrefillTokens * 1000.0 / PrefillMs]));
      WriteLn(StdErr);
      Write(StdErr, '[stats] resumed from: ' +
        ChatResumeRouteName(LastResumeRoute));
      if Length(KVSlots) > 0 then
      begin
        KVSlotBytes(SlotHostBytes, SlotOpenCLBytes);
        Write(StdErr, Format(' (conversation slots: %.1f MB in host RAM,' +
          ' %.1f MB in OpenCL memory)', [SlotHostBytes / (1024 * 1024),
          SlotOpenCLBytes / (1024 * 1024)]));
      end;
      WriteLn(StdErr);
      // The checkpoint store now, then the lifetime resumes per capture kind.
      if StateReuse then
      begin
        CheckpointStoreStats(StoredCheckpoints, StoredKindCounts,
          CheckpointHostBytes, CheckpointOpenCLBytes);
        Write(StdErr, Format('[stats] checkpoints: capacity %d, stored %d,' +
          ' free %d (%.1f MB host, %.1f MB OpenCL)',
          [Length(Checkpoints), StoredCheckpoints,
           Length(Checkpoints) - StoredCheckpoints,
           CheckpointHostBytes / (1024 * 1024),
           CheckpointOpenCLBytes / (1024 * 1024)]));
        KindSeparator := '; ';
        for Kind := Low(TCacheCheckpointKind) to High(TCacheCheckpointKind) do
        begin
          Write(StdErr, Format('%s%s %d', [KindSeparator,
            CacheCheckpointKindName(Kind), StoredKindCounts[Kind]]));
          KindSeparator := ', ';
        end;
        WriteLn(StdErr);
        Write(StdErr, '[stats] checkpoint resumes:');
        KindSeparator := ' ';
        for Kind := Low(TCacheCheckpointKind) to High(TCacheCheckpointKind) do
        begin
          Write(StdErr, Format('%s%s %d', [KindSeparator,
            CacheCheckpointKindName(Kind), CheckpointResumes[Kind]]));
          KindSeparator := ', ';
        end;
        WriteLn(StdErr);
      end;
      Write(StdErr, Format('[stats] output: %d tokens in %.1f s',
        [Produced, (TEnd - TPrefillEnd) / 1000.0]));
      if Produced > 1 then
      begin
        DecodeSecs := (TEnd - TFirst) / 1000.0;
        if DecodeSecs > 0 then
          Write(StdErr, Format(', decode %.1f tok/s',
            [(Produced - 1) / DecodeSecs]));
      end;
      WriteLn(StdErr);
      // The same decode steps split by phase, so the host work outside the
      // net forward is visible next to it. A step that broke on EOS before
      // its emit phase counts in "other".
      WriteLn(StdErr, Format('[stats] per decode step (ms): forward %.2f,' +
        ' softmax %.2f, processors %.2f, sampler %.2f, emit %.2f, other %.2f,' +
        ' step %.2f',
        [ForwardMs / Produced, SoftMaxMs / Produced, ChainMs / Produced,
         SamplerMs / Produced, EmitMs / Produced,
         (StepMs - ForwardMs - SoftMaxMs - ChainMs - SamplerMs - EmitMs) / Produced,
         StepMs / Produced]));
      // TotalInputTokens > 0 here: this turn produced, so it added PromptLen.
      // The input and output shares split the engine time; they sum to 100%.
      TotalEngineMs := TotalInputMs + TotalOutputMs;
      Write(StdErr, Format('[stats] total input: %d tokens (cached %d, %.1f%%),' +
        ' %.1f s', [TotalInputTokens, TotalCachedInputTokens,
        TotalCachedInputTokens * 100.0 / TotalInputTokens,
        TotalInputMs / 1000.0]));
      if TotalEngineMs > 0 then
        Write(StdErr, Format(' (%.1f%%)', [TotalInputMs * 100.0 / TotalEngineMs]));
      if TotalInputMs > 0 then
        Write(StdErr, Format(', %.1f avg. input tok/s',
          [TotalInputTokens * 1000.0 / TotalInputMs]));
      WriteLn(StdErr);
      Write(StdErr, Format('[stats] total output: %d tokens, %.1f s',
        [TotalOutputTokens, TotalOutputMs / 1000.0]));
      if TotalEngineMs > 0 then
        Write(StdErr, Format(' (%.1f%%)', [TotalOutputMs * 100.0 / TotalEngineMs]));
      if TotalOutputMs > 0 then
        Write(StdErr, Format(', %.1f avg. output tok/s',
          [TotalOutputTokens * 1000.0 / TotalOutputMs]));
      WriteLn(StdErr);
      Flush(StdErr);
    end;
    // --profile: per-layer-class forward timing accumulated over this call's
    // decode steps (prefill was cleared above). Printed to stderr so stdout
    // stays pure model output. Ranks layer classes by aggregate forward cost -
    // the actionable signal for picking the next class to optimize (e.g. OpenCL).
    if GenOpt.Profile and (Produced > 0) then
    begin
      ProfileWrite(LineEnding);
      // The [sched] line: layer-graph scheduler parallelism for this call's
      // decode steps (graph width, parallel vs serial passes, peak in-flight,
      // share of layers computed off the primary worker).
      ProfileWriteNet(NN, NNGroupNames, Produced);
      ProfileWriteKernels(Produced);
      Flush(StdErr);
    end;
  finally
    Row.Free;
    InV.Free;
    Sampler.Free;
    Chain.Free; // owns the processors, which own the penalty
  end;
  except
    ResetLiveState();
    CheckOpenCLStep(); // when a failed call is behind the exception
    raise;
  end;
end;

end.
