unit neuraldecode;

(*
neuraldecode
Deterministic, sequence-level decoding strategies for char-level next-token
models built with neural-api. The flagship routine is DecodeBeamSearch, the
missing counterpart to the per-token stochastic TNNetSamplerBase family
(Greedy / TopK / TopP).

Beam search keeps the B highest CUMULATIVE-log-probability partial sequences,
expands each by every candidate next token, then re-prunes to the top B. Unlike
a per-token argmax, it can RECOVER from a locally-greedy first-token mistake
that a single argmax would lock in forever. Because it scores whole sequences
rather than one token, it does NOT fit the GetToken(Origin) interface and is a
standalone routine rather than a TNNetSamplerBeam subclass.

Honest v1 scope notes ("what did NOT fit"):
  (a) All scoring is in LOG space and log-probs are SUMMED (never multiply raw
      probabilities -> underflow). Model softmax outputs are converted to
      log-probs with a numerically-safe log of a clamped probability.
  (b) Wu et al. 2016 length penalty:  score = sum_logp / ((5+L)/6)^alpha .
      alpha = 0 reproduces the raw, short-sequence-biased sum; alpha > 0 lifts
      longer beams. See LengthPenaltyDenominator.
  (c) v1 RE-ENCODES each candidate prefix on every step (O(L^2) total forward
      passes). The KV-cache incremental-decode plumbing now lives in
      TNNetStreamingDecoder below, and GenerateTokensStreamed /
      GenerateStringStreamed are the streamed (never-re-encode) greedy/sampled
      generation routines built on it; wiring BEAM search onto the session is
      the remaining follow-up.
  (d) A beam that emits the EOS token is moved to a finished pool and ranked
      there against still-growing beams; growth stops once enough finished
      beams dominate or MaxLen is reached.

The forward-pass / encoding convention matches GenerateStringFromChars in
neuraldatasets: the prompt+generated text is one-hot encoded right-aligned via
OneHotEncodingReversed, NN.Compute produces a single SoftMax distribution over
the vocabulary, and EOS is token 1 (chr(1)), terminating like the
"NextTokenInt < 2" rule used elsewhere in the codebase.

MODERN SAMPLING CONTROLS. The high-level generation routines also expose:
  - Repetition / frequency / presence penalties via an optional
    TNNetTokenHistoryPenalty (neuralvolume). The streamed routines see the
    model's POST-SOFTMAX probabilities, so they call ApplyToProbabilities
    (the probability-domain image of the CTRL logit rule: p := p^r, then
    p := p * exp(-alpha_f*count - alpha_p), then renormalize) before the
    sampler runs; the routine resets the history and registers the prompt
    tokens, then registers every emitted token.
  - Min-p sampling via TNNetSamplerMinP (neuralvolume): keep tokens with
    p >= MinP * max(p), renormalize, weighted draw. It is a plain
    TNNetSamplerBase, so it plugs into the existing Sampler arguments.
  - Stop sequences: GenerateTokensStreamed accepts token-id stop sequences
    (TNNetTokenSequences) matched against the tail of the GENERATED region;
    on a match generation terminates and the stop tokens are trimmed from
    the returned length. GenerateStringStreamed and DecodeGreedy accept stop
    STRINGS (tokenized for early termination in the streamed wrapper, plus a
    string-level scan that trims even when token boundaries differ).
All of these default to "off", leaving the original behavior bit-for-bit
unchanged.

CONSTRAINED (STRUCTURED) DECODING. The generation routines also accept an
optional TNNetTokenConstraint, a caller-supplied "allowed next tokens" hook
applied AFTER the penalties and BEFORE the sampler:
  - The loop calls Reset(PromptTokens) once, then per step MaskAllowed(Probs)
    on the post-softmax probability row (zero every disallowed token, then
    renormalize the survivors to sum 1), and Commit(Token) after each emitted
    token so stateful constraints advance.
  - FALLBACK: when the allowed probability mass of a row is zero (every token
    disallowed, or every allowed token has zero probability), MaskAllowed
    leaves the row UNTOUCHED - generation degrades to unconstrained for that
    step rather than producing an all-zero / NaN row.
  - Constraint = nil is bit-for-bit the unconstrained behavior.
Ready-made constraints:
  - TNNetAllowedTokensConstraint: a static token-id whitelist.
  - TNNetForcedSequenceConstraint: forces generation down one of N candidate
    token sequences (a trie over candidate continuations) - multiple-choice
    answering; once a candidate is fully emitted only special/EOS tokens
    (< 2) are allowed.
  - TNNetJSONConstraint: JSON-mode generation. A character-level JSON
    pushdown automaton (TNNetJSONStateMachine, public for direct use) tracks
    the brace/bracket stack and the object/array/string/number/literal
    context; a token is allowed exactly when feeding its characters through a
    clone of the automaton accepts all of them, so multi-character (BPE)
    tokens are validated transitively and NO INVALID JSON can ever be
    emitted. Special/EOS tokens (< 2) are allowed only once a complete
    top-level value has been emitted. Documented deviations from full JSON:
    the grammar is STRICTER in places (no leading '+' or leading zeros in
    numbers - per spec; raw control characters < #32 are rejected inside
    strings; \u must be followed by exactly 4 hex digits) and it does not
    check UTF-8 multi-byte well-formedness (any byte >= #32 is accepted as
    string content) nor surrogate pairing of \u escapes. Trailing whitespace
    after the top-level value is accepted. Intended for char-level or BPE
    (no-separator) vocabularies: token strings are validated as-is, with no
    separator inserted between tokens.
  - TNNetGrammarConstraint: GENERAL grammar-constrained generation, the
    generalization of the JSON machine to an arbitrary GBNF-subset grammar
    (llama.cpp style). TNNetGrammar compiles GBNF text to a flat pushdown
    representation; TNNetGrammarMachine runs it as an NFA-of-stacks (the active
    set is a SET of parse stacks, so alternation / optional / repetition are
    handled exactly), reusing the same char-by-char token-feasibility walk: a
    token is allowed iff feeding its characters through a FORK of the machine
    accepts all of them, and EOS (< 2) iff the machine is in an accepting
    (complete) state. The grammar constrains ONLY the generated text (the
    prompt is plain conditioning). Supported subset: rule defs name ::= body
    (entry rule MUST be 'root'); sequence + alternation '|'; char literals
    "abc" (\n \r \t \" \\ escapes); classes [a-z], negation [^...], '.' any;
    repetition * + ?, bounded repetition (curly braces around m, "m," or
    "m,n") and grouping ( ... ); rule references (recursion -> the pushdown
    stack); '#' comments and free whitespace. NOT in v1: regex->DFA, and numeric \xNN/\uNNNN class escapes.

LOGITS-PROCESSOR CHAIN + GENERATION CONFIG. The penalties / temperature /
constraints above also compose through TNNetLogitsProcessor, a chainable
per-step distribution transform (the transformers GenerationMixin
"logits processor" idea):
  - DOMAIN CONVENTION: on the causal-LM streamed paths the model ends in a
    SoftMax, so processors receive the POST-SOFTMAX PROBABILITY row, not raw
    logits. Every shipped processor implements the probability-domain image
    of its logit rule (documented per class), and ExpectsProbabilities()
    makes the domain explicit: the streamed loop refuses a processor that
    declares a raw-logit domain instead of silently misapplying it.
  - TNNetTemperatureProcessor is the temperature knob (probability-domain
    image of logits/T: p^(1/T) renormalized, computed stably in log space).
    Temperature is clamped to >= csDecodeMinTemperature and Temperature -> 0
    degenerates to greedy argmax - the same convention as
    DecodeSeq2SeqSampled. Convenience GenerateTokensStreamed /
    GenerateStringStreamed overloads take a Temperature argument directly.
  - TNNetPenaltyProcessor / TNNetConstraintProcessor are thin adapters over
    the existing TNNetTokenHistoryPenalty / TNNetTokenConstraint (which keep
    their public interfaces unchanged).
  - TNNetLogitsProcessorChain runs processors IN ORDER (it is itself a
    processor, so chains nest). The pre-existing penalty/constraint overloads
    now delegate through adapter chains built in the historical order
    (penalty, then constraint), keeping them bit-for-bit unchanged.
  - TGenerationConfig bundles sampler + temperature + penalties + constraint
    + extra processors + stopping criteria (EOS-id list, stop sequences /
    strings, max new tokens) into one record consumed by
    GenerateTokensWithConfig / GenerateStringWithConfig. The implied pipeline
    order is: penalty -> temperature -> extra processors -> constraint ->
    sampler (the constraint runs LAST so its structural guarantees - e.g.
    JSON validity - cannot be broken by a later transform).
  - TNNetCFGProcessor is CLASSIFIER-FREE GUIDANCE (the transformers
    UnbatchedClassifierFreeGuidanceLogitsProcessor): it owns a SECOND width-1
    streaming session for an unconditional / negative prompt, runs it forward
    alongside the conditional loop each step, and combines the two
    distributions in LOGIT space (logits := uncond + scale*(cond-uncond))
    before the sampler. GuidanceScale=1 is bit-for-bit conditional-only
    decoding; GuidanceScale=0 ignores the conditional prompt entirely. As a
    plain TNNetLogitsProcessor it plugs into any processor-accepting overload.

Coded by Claude (AI).
*)

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  {$IFDEF OpenCL} cl, {$ENDIF}
  Classes, SysUtils, neuralvolume, neuralnetwork, neuralhftokenizer;

type
  // Forward declaration: TNNetCFGProcessor (below) holds an unconditional
  // streaming session, but the session class is declared further down.
  TNNetStreamingDecoder = class;

  // External per-candidate scorer for Best-of-N reranking (the Bradley-Terry /
  // reward-model plug). Returns a scalar reward for a generated continuation;
  // Best-of-N returns the candidate with the MAXIMUM scorer value. Plain (not
  // "of object") so a bare function can be passed. Coded by Claude (AI).
  TNNetSequenceScorer = function(const Prompt, Generated: string): TNeuralFloat;

  // DoLa candidate-layer bucket selection (Chuang et al. 2023, the paper's
  // DoLa-low / DoLa-high dynamic premature-layer pools). The lens-compatible
  // earlier layers (those whose Output.Size matches the head-input slot) are
  // ordered by depth and split at the midpoint:
  //   dlbFull - all lens-compatible layers (the v1 fixed bucket; default).
  //   dlbLow  - the SHALLOW half (early layers, index < count div 2).
  //   dlbHigh - the DEEP half (later layers, index >= count div 2).
  // With a single candidate layer dlbLow keeps it and dlbHigh is empty (an
  // empty bucket degrades DoLa to greedy, same invariant as Alpha<=0).
  // Coded by Claude (AI).
  TDoLaLayerBucket = (dlbFull, dlbLow, dlbHigh);

  // Answer-extraction callback for the self-consistency variant: maps a full
  // generated continuation to its canonical ANSWER string (e.g. the final
  // number after "####"). Candidates whose extracted answer is the empty string
  // are ignored in the vote. Coded by Claude (AI).
  TNNetAnswerExtractor = function(const Generated: string): string;

  // A scored decode candidate: the generated text (excluding the prompt) and
  // its cumulative log-probability.
  TNNetDecodeResult = record
    Text: string;        // generated continuation (prompt NOT included)
    SumLogProb: TNeuralFloat; // sum of per-step log-probabilities
    Score: TNeuralFloat; // length-penalised score actually ranked on
    Finished: boolean;   // True if the beam emitted EOS
  end;

  TNNetDecodeResultArray = array of TNNetDecodeResult;

  // SELF-SPECULATIVE / EARLY-EXIT decode statistics (LayerSkip/CALM style).
  // The SAME network is its own draft model: a token drafted from an
  // INTERMEDIATE layer's logits (read through the LM head, frozen-body splice)
  // is verified against the full-depth argmax. Because every emitted token is
  // the full-depth argmax, the output is BIT-IDENTICAL to plain greedy; only
  // the COUNTERS below describe the speed story. Coded by Claude (AI).
  TNNetEarlyExitStats = record
    Steps: integer;          // generated tokens (= full-depth forwards)
    DraftProposals: integer; // steps where the early-exit was confident enough
                             // to PROPOSE a draft (max p_exit >= Confidence)
    Accepted: integer;       // confident drafts that matched the full argmax
                             // (these would be free in a cached implementation)
    Rejected: integer;       // confident drafts that DISAGREED (fell back)
    AcceptanceRate: TNeuralFloat; // Accepted / max(1, DraftProposals)
  end;

  // -------------------------------------------------------------------------
  // NEEDLE-IN-A-HAYSTACK long-context evaluation (NeedleInHaystackReport).
  //
  // Places a FACT ("needle") at varying depths inside a synthetic long
  // context ("haystack" filler), appends a retrieval question, runs
  // generation, and checks whether the answer was recovered. The result is a
  // (depth x context-length) accuracy grid - the standard probe for whether a
  // position-extrapolation scheme (RoPE scaling) or a KV-cache-eviction policy
  // actually preserves access to information far from the query position.
  //
  // Pluggable callbacks keep it model-agnostic so it can be exercised both by
  // a real char-level TNNet (via the convenience overload that wraps
  // DecodeGreedy) and by a deterministic stand-in in tests:
  //   TNeedleFillerCallback   builds CharCount characters of distractor text
  //                           (must NOT contain the needle answer);
  //   TNeedleGenerateCallback runs the model on a fully-assembled prompt and
  //                           returns its generated continuation.
  // Coded by Claude (AI).
  TNeedleFillerCallback =
    function(CharCount: integer; Data: Pointer): string;
  TNeedleGenerateCallback =
    function(const Prompt: string; Data: Pointer): string;

  // Outcome of a single (length,depth) probe plus the assembled prompt and the
  // raw model output, so callers can inspect individual cells.
  // Coded by Claude (AI).
  TNeedleCell = record
    ContextLen: integer;       // requested filler length in characters
    DepthFraction: TNeuralFloat; // needle insertion depth in [0,1]
    Prompt: string;            // the fully-assembled probe prompt
    Output: string;            // the model's generated continuation
    Hit: boolean;              // True if Output contained the needle answer
  end;

  // Full grid result: Cells[depthRow][lenCol], the requested axes, and the
  // overall hit rate (HitCount/TotalCount). Report is the rendered grid.
  // Coded by Claude (AI).
  TNeedleInHaystackResult = record
    Cells: array of array of TNeedleCell; // [depth][length]
    DepthFractions: TNeuralFloatDynArr;
    ContextLengths: TNeuralIntegerArray;
    HitCount: integer;
    TotalCount: integer;
    Accuracy: TNeuralFloat;    // HitCount / TotalCount (0 if empty)
    Report: string;            // rendered ASCII grid + summary
  end;

  // A scored TOKEN-ID decode candidate - the seq2seq (encoder-decoder) beam
  // counterpart of the char-level TNNetDecodeResult above. Tokens holds the
  // GENERATED target ids only (StartTokenId excluded; the EOS token IS
  // included when the beam finished by emitting it, mirroring
  // DecodeSeq2SeqGreedy's "EOS is appended" convention - so a finished
  // beam's Tokens compares token-for-token with a greedy result).
  // Coded by Claude (AI).
  TNNetTokenDecodeResult = record
    Tokens: TNeuralIntegerArray; // generated ids (StartTokenId NOT included)
    SumLogProb: TNeuralFloat;    // sum of per-step log-probabilities
    Score: TNeuralFloat;         // length-penalised score actually ranked on
    Finished: boolean;           // True if the beam emitted EOSTokenId
  end;

  TNNetTokenDecodeResultArray = array of TNNetTokenDecodeResult;

  // A list of token-id stop sequences for GenerateTokensStreamed: generation
  // terminates (and the matched tokens are trimmed) as soon as the tail of
  // the GENERATED region equals one of the entries.
  TNNetTokenSequences = array of TNeuralIntegerArray;

  { TNNetTokenConstraint }
  // Abstract CONSTRAINED-DECODING hook: a caller-supplied "allowed next
  // tokens" filter the generation loop applies to the POST-SOFTMAX
  // probability row AFTER the penalties and BEFORE the sampler. Subclasses
  // implement TokenAllowed (and optionally Reset/Commit for stateful
  // grammars); the base MaskAllowed zeroes every disallowed token and
  // renormalizes the survivors to sum 1.
  // FALLBACK POLICY: when the allowed probability mass is zero (every token
  // disallowed, or every allowed token already at probability zero), the row
  // is left UNTOUCHED - the step degrades to unconstrained sampling instead
  // of producing an all-zero row (whose argmax would degenerate to token 0).
  // Coded by Claude (AI).
  TNNetTokenConstraint = class(TObject)
    private
      // Lazily-sized scratch reused across MaskAllowed calls (rule #17): a
      // vocab-size membership buffer, grown only when a larger row is seen,
      // never re-allocated per token.
      FAllowedBuf: array of boolean;
    protected
      // Applies the membership a MaskAllowed implementation recorded in
      // FAllowedBuf[0..Probs.Size-1], including both fallbacks above: nothing
      // blocked or zero allowed mass leave the row untouched.
      procedure ApplyAllowedMask(Probs: TNNetVolume; AnyBlocked: boolean;
        AllowedMass: TNeuralFloat);
    public
      // Called once at the start of generation with the prompt token ids so
      // stateful constraints can start a fresh sequence. Default: no-op.
      procedure Reset(const PromptTokens: array of integer); virtual;
      // True when TokenId may be emitted next. Token ids < 2 are the
      // codebase's special/EOS ids; each constraint decides when they are
      // legal (e.g. the JSON constraint allows them only once a complete
      // top-level value has been emitted).
      function TokenAllowed(TokenId: integer): boolean; virtual; abstract;
      // Zeroes the probability of every disallowed token in the row and
      // renormalizes the allowed ones to sum 1 (see the fallback policy
      // above). Element index = token id, as everywhere in the decoder.
      procedure MaskAllowed(Probs: TNNetVolume); virtual;
      // Advances the constraint state after a token was emitted. Default:
      // no-op.
      procedure Commit(TokenId: integer); virtual;
  end;

  { TNNetAllowedTokensConstraint }
  // Static whitelist constraint: only the token ids passed to Create are ever
  // allowed (include the EOS id yourself if generation should be able to
  // stop before the length caps). Stateless - Reset/Commit are no-ops.
  // Coded by Claude (AI).
  TNNetAllowedTokensConstraint = class(TNNetTokenConstraint)
    private
      FAllowed: array of boolean;
    public
      constructor Create(const AllowedTokens: array of integer);
      function TokenAllowed(TokenId: integer): boolean; override;
  end;

  { TNNetTokenHealingConstraint }
  // ONE-SHOT whitelist for guidance-style TOKEN HEALING: like
  // TNNetAllowedTokensConstraint, but the restriction applies to the FIRST
  // emitted token only - Commit lifts it, and Reset re-arms it for the next
  // generation run. Token healing backs up over the LAST prompt token and
  // constrains the first generated token to vocabulary entries whose text
  // EXTENDS the dropped token's text (the dropped token itself included, so
  // generation can never get stuck), fixing the classic BPE boundary
  // artifact ("http:" never continuing with "//" because the prompt split
  // mid-merge). Build the allowed set yourself, or use PrepareTokenHealing
  // for the dict-driven prefix scan + prompt trim in one call.
  // Coded by Claude (AI).
  TNNetTokenHealingConstraint = class(TNNetTokenConstraint)
    private
      FAllowed: array of boolean;
      FDone: boolean;
    public
      constructor Create(const AllowedTokens: array of integer);
      procedure Reset(const PromptTokens: array of integer); override;
      function TokenAllowed(TokenId: integer): boolean; override;
      procedure Commit(TokenId: integer); override;
  end;

  { TNNetForcedSequenceConstraint }
  // Forces generation to follow ONE of N candidate token sequences (a trie
  // over the candidate continuations) - the standard multiple-choice
  // answering constraint. At depth D a token is allowed iff some still-active
  // candidate has it at position D; Commit deactivates the candidates that
  // did not match the emitted token. Once an active candidate has been fully
  // emitted (Completed = True) the special/EOS ids (< 2) become allowed -
  // longer candidates sharing the emitted prefix may still be continued.
  // Build from token sequences directly or from strings via a Dict
  // (Dict.Tokenize per candidate). Reset rewinds to the trie root.
  // Coded by Claude (AI).
  TNNetForcedSequenceConstraint = class(TNNetTokenConstraint)
    private
      FCandidates: TNNetTokenSequences;
      FActive: array of boolean;
      FDepth: integer;
      // The allowed ids of one step and their probabilities: at most one per
      // candidate plus the two special ids, sized once in Create (rule #17).
      FStepIds: TNeuralIntegerArray;
      FStepProbs: array of TNeuralFloat;
      // Collects this step's distinct allowed ids into FStepIds/FStepProbs and
      // returns how many; marks them in FAllowedBuf and clears the marks again.
      function CollectAllowedIds(Probs: TNNetVolume;
        out AllowedMass: TNeuralFloat): integer;
    public
      constructor Create(const Candidates: TNNetTokenSequences); overload;
      constructor Create(Dict: TStringListInt;
        const Candidates: array of string); overload;
      procedure Reset(const PromptTokens: array of integer); override;
      function TokenAllowed(TokenId: integer): boolean; override;
      procedure MaskAllowed(Probs: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      // True when some still-active candidate has been emitted in full.
      function Completed(): boolean;
  end;

  // Main states of the character-level JSON automaton (public so tests and
  // diagnostics can inspect where the machine is).
  TNNetJSONMainState = (
    jmsValue,             // expecting a value (top level, after ':' or after ',' in an array)
    jmsValueOrArrayClose, // right after '[': a value or an immediate ']'
    jmsObjectKeyOrClose,  // right after '{': a key string or an immediate '}'
    jmsObjectKey,         // after ',' in an object: a key string only
    jmsObjectColon,       // after a key string: ':' only
    jmsString,            // inside a string (key or value)
    jmsStringEscape,      // right after '\' inside a string
    jmsStringUnicode,     // inside the 4 hex digits of a \u escape
    jmsNumber,            // inside a number (see TNNetJSONNumberState)
    jmsLiteral,           // inside true/false/null
    jmsAfterValue,        // a value completed inside an object/array: ',' or the matching close
    jmsDone);             // a complete top-level value was consumed: whitespace only

  // Sub-states of the JSON number grammar [-] int frac? exp? . The number is
  // a complete value in jnsZero/jnsInt/jnsFrac/jnsExpDigits; a delimiter
  // (whitespace, ',', '}', ']') arriving in those states first completes the
  // number, then is processed in the successor state.
  TNNetJSONNumberState = (jnsMinus, jnsZero, jnsInt, jnsDot, jnsFrac,
    jnsExp, jnsExpSign, jnsExpDigits);

  { TNNetJSONStateMachine }
  // Character-level JSON grammar automaton: a pushdown automaton over the
  // brace/bracket stack with states for the object/array/string/number/
  // literal contexts. FeedChar advances by one character and returns False
  // when the character is not a legal continuation of valid JSON (the state
  // is undefined after a rejected feed - probe with CharAllowed or a copy
  // when unsure). It accepts any single JSON value at top level. Deviations
  // from the full spec are listed in the unit header (stricter in places,
  // never accepting invalid JSON).
  // Coded by Claude (AI).
  TNNetJSONStateMachine = class(TObject)
    private
      FState: TNNetJSONMainState;
      FNumState: TNNetJSONNumberState;
      FHexRemain: integer;     // hex digits left in a \u escape
      FLitRemain: string;      // characters left in true/false/null
      FKeyString: boolean;     // is the current string an object key?
      FStack: array of char;   // '{' / '[' nesting stack
      FStackLen: integer;
      // Bumped by every state change (Reset/CopyFrom/FeedChar) and RESTORED by
      // the non-destructive CharAllowed probe, so it identifies the observable
      // state: callers cache per-state work and rebuild when it moves.
      FVersion: int64;
      procedure Push(C: char);
      procedure Pop();
      function Top(): char;
      // A value just completed: jmsDone at top level, jmsAfterValue inside
      // an object/array.
      procedure CompleteValue();
      function FeedNumberChar(C: char): boolean;
      // The number ended on a delimiter: complete it, then process the
      // delimiter in the successor state.
      function EndNumberAndRefeed(C: char): boolean;
    public
      constructor Create();
      procedure Reset();
      procedure CopyFrom(Source: TNNetJSONStateMachine);
      // Advances by one character; False = not a legal JSON continuation
      // (state undefined afterwards).
      function FeedChar(C: char): boolean;
      // Feeds every character of S; False at the first rejection.
      function FeedString(const S: string): boolean;
      // Non-destructive probe: would FeedChar(C) succeed from here?
      function CharAllowed(C: char): boolean;
      // True when a complete top-level JSON value has been consumed (jmsDone,
      // or an unterminated but complete top-level number such as "42").
      function IsComplete(): boolean;
      function StackDepth(): integer;
      property State: TNNetJSONMainState read FState;
      // Monotonic state-change counter (see FVersion): equal versions on the
      // same machine mean the automaton state is unchanged.
      property Version: int64 read FVersion;
  end;

  { TNNetJSONConstraint }
  // Grammar-driven JSON-mode constraint: given the tokenizer's id->string
  // mapping, allows exactly the tokens whose string is a legal continuation
  // of valid JSON from the current state. Multi-character tokens are
  // validated transitively: the automaton state is cloned and the token's
  // characters are fed one by one - all must be accepted. Special/EOS ids
  // (< 2) are allowed only when a complete top-level value has been emitted;
  // empty-string tokens are never allowed (they would not advance
  // generation). Intended for char-level or BPE (no-separator) vocabularies;
  // word-level dicts whose detokenizer inserts separators would be validated
  // without the separators. Create(Dict) snapshots Dict.DeTokenize(id) for
  // every id; CreateCharLevel(VocabSize) is the char-level model convention
  // (token id = character code, ids < 2 special) and therefore accepts at most
  // 256 ids.
  // Coded by Claude (AI).
  TNNetJSONConstraint = class(TNNetTokenConstraint)
    private
      FTokenStr: array of string;
      FMachine: TNNetJSONStateMachine;
      FProbe: TNNetJSONStateMachine;
      // Rule #27: the answer to "can a token starting with byte B be fed?"
      // depends only on the machine state, so it has 256 possible answers per
      // decode step, not one per vocabulary id. Built lazily on the first
      // TokenAllowed after the state moves, keyed on the machine's version.
      FFirstOK: array[0..255] of boolean;
      FFirstOKVersion: int64;
      // Rule #27: the same reasoning one field up, for the token text itself.
      // A vocabulary-sized array of strings is a pointer chase per id, while
      // the gates only ever ask for the first byte and whether the text is
      // empty, one character, or longer - so both answers are precomputed into
      // flat byte tables. FTokTextKind is 0, 1 or 2 for those three cases.
      FTokFirstByte: array of byte;
      FTokTextKind: array of byte;
      procedure BuildFirstOK();
      procedure BuildTokenTables();
      // Decides a token that carries text (2 <= TokenId <= High(FTokenStr));
      // the caller must have refreshed FFirstOK for the machine's version.
      function TextTokenAllowed(TokenId: integer): boolean;
    public
      constructor Create(Dict: TStringListInt); overload;
      constructor CreateCharLevel(VocabSize: integer);
      destructor Destroy(); override;
      procedure Reset(const PromptTokens: array of integer); override;
      function TokenAllowed(TokenId: integer): boolean; override;
      procedure MaskAllowed(Probs: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      // The live automaton (after the committed tokens) for inspection.
      property Machine: TNNetJSONStateMachine read FMachine;
  end;

  // Flat compiled-grammar element kind (the llama.cpp GBNF encoding: a grammar
  // rule body is a flat array of these, alternates separated by getAlt and
  // terminated by getEnd). Coded by Claude (AI).
  TNNetGrammarElemType = (
    getEnd,        // end of a rule body (an alternate completes here)
    getAlt,        // separates the alternates of a rule body
    getRuleRef,    // a reference to another rule (Value = rule index)
    getChar,       // a single literal character (Value = ord(char))
    getCharSet,    // a character class: Value = index into FCharSets
    getCharSetNot, // a negated character class (Value = index into FCharSets)
    getCharAny);   // '.' : any character (rejects only nothing; impl excludes #0)

  // One compiled grammar element. Coded by Claude (AI).
  TNNetGrammarElem = record
    ElemType: TNNetGrammarElemType;
    Value: integer;
  end;
  TNNetGrammarElemArray = array of TNNetGrammarElem;

  // A character-class entry: an inclusive [Lo..Hi] range (a single char is
  // Lo=Hi). A class is a contiguous run of these in FRanges. Coded by Claude (AI).
  TNNetGrammarRange = record
    Lo, Hi: char;
  end;

  // Membership of one compiled character class, one entry per byte value: the
  // run-time answer to "is C in this class?" without walking the ranges.
  TNNetGrammarCharSetTable = array[0..255] of boolean;

  { TNNetGrammar }
  // A GBNF-subset grammar COMPILED to a flat pushdown representation. Supported
  // subset (llama.cpp-style, v1):
  //   - rule definitions:  name ::= body  (one per logical line; the entry
  //     rule MUST be named 'root')
  //   - sequence (concatenation) and alternation '|'
  //   - char literals "abc" (each char a literal; \n \r \t \" \\ \] escapes)
  //   - character classes [a-z0-9_], negation [^...], '.' any-char
  //   - repetition postfix '*', '+', '?' and grouping '( ... )'
  //   - bounded repetition postfix '{m}', '{m,}', '{,n}' and '{m,n}'. The bounds
  //     count repetitions of the atom, so a class counts BYTES, not UTF-8
  //     characters. They are capped at csGrammarMaxRepetition.
  //   - rule references (recursion -> the pushdown stack)
  //   - '#' line comments and free whitespace between tokens
  // NOT in v1 (see the unit header / tasklist): regex->DFA, and numeric
  // \xNN / \uNNNN escapes in classes.
  // Repetition/grouping/optional are desugared into anonymous helper rules at
  // compile time, so the run-time machine only ever sees char/charset/ruleref/
  // alt/end elements (exactly the llama.cpp scheme). Coded by Claude (AI).
  TNNetGrammar = class(TObject)
    private
      FSource: string;
      FRuleNames: TStringList;        // index -> rule name
      FRules: array of TNNetGrammarElemArray; // index -> compiled body
      FRanges: array of TNNetGrammarRange;    // pooled char-class ranges
      FCharSets: array of record First, Count: integer; end; // run in FRanges
      // Rule #27: per-class membership and per-rule alternate positions, both
      // fixed once the grammar is compiled. They answer at run time what
      // ElemMatches and PushRuleAlternates used to rescan the ranges and the
      // rule body for, on every candidate character of every decode step.
      FSetTable: array of TNNetGrammarCharSetTable;
      FRuleAlts: array of TNeuralIntegerArray;
      FRootRule: integer;
      // --- parser state (over FSource) ---
      FPos: integer;
      function PeekCh(): char;
      procedure NextCh();
      procedure SkipWS();
      function AtEnd(): boolean;
      function AddRule(const Name: string): integer;
      function FindOrAddRule(const Name: string): integer;
      function NewAnonRule(): integer;
      function AddCharSet(const ARanges: array of TNNetGrammarRange): integer;
      // Parses one rule body (alternation of sequences) into Elems, then
      // applies a possible repetition wrapper. Returns via Elems.
      procedure ParseAlternates(var Elems: TNNetGrammarElemArray);
      procedure ParseSequence(var Elems: TNNetGrammarElemArray);
      // Parses ONE element (literal/class/group/ref) plus its */+/?/{m,n} postfix;
      // appends the resulting element(s) to Elems.
      procedure ParseElement(var Elems: TNNetGrammarElemArray);
      // Parses a '[' ... ']' class; sets Negated for '[^'. Returns charset idx.
      function ParseCharClass(out Negated: boolean): integer;
      procedure ExpectCh(C: char);
      // Desugar helpers: append a single getRuleRef to a freshly built
      // anonymous rule implementing the postfix over AtomRule.
      procedure BuildOptRule(AtomRule: integer;
        var Elems: TNNetGrammarElemArray);
      procedure BuildStarRule(AtomRule: integer;
        var Elems: TNNetGrammarElemArray);
      procedure BuildPlusRule(AtomRule: integer;
        var Elems: TNNetGrammarElemArray);
      // MaxCount < 0 means unbounded.
      procedure BuildBoundedRule(AtomRule, MinCount, MaxCount: integer;
        var Elems: TNNetGrammarElemArray);
      // Current char is '{'. Parses up to and including '}'.
      procedure ParseRepetitionBounds(out MinCount, MaxCount: integer);
      // Records the start element index of every top-level alternate of every
      // rule; run once the last rule body (helper rules included) is in place.
      procedure BuildRuleAlternates();
      procedure Compile();
    public
      // Builds and compiles the grammar from GBNF text. Raises EAssertionFailed
      // on a malformed grammar or a missing 'root' rule.
      constructor Create(const GBNFText: string);
      destructor Destroy(); override;
      property RootRule: integer read FRootRule;
  end;

  { TNNetGrammarMachine }
  // Run-time NFA-of-stacks over a compiled TNNetGrammar (does NOT own it). The
  // active set is a list of STACKS; each stack is a list of element positions
  // (a position = rule index * KStride + element index, packed) with the TOP at
  // the end. FeedChar(C) keeps only the stacks whose top element matches C,
  // advances each past the matched element (descending into rule refs along the
  // way so the new tops are again terminals), and dedups. IsComplete() is true
  // when some active stack is empty (a full parse of 'root' stands). CharAllowed
  // is a non-destructive probe; CopyFrom supports copy-on-fork for beams.
  // An ambiguous recursive grammar can double the stacks per nesting level. With
  // a MaxActiveCount above 0 the machine keeps the first stacks and drops the
  // rest: it then accepts fewer texts, never a wrong one, and since each kept
  // stack can still reach the end of 'root', no reply gets stuck.
  // Coded by Claude (AI).
  TNNetGrammarMachine = class(TObject)
    private
      FGrammar: TNNetGrammar;
      // Active set: FStacks[i] is a stack of packed positions, length in
      // FStackLen[i]; FStackCount stacks are live.
      FStacks: array of array of integer;
      FStackLen: array of integer;
      FStackCount: integer;
      // Scratch for FeedChar/CharAllowed (avoids per-call allocation).
      FScratch: array of array of integer;
      FScratchLen: array of integer;
      FScratchHash: array of cardinal; // StackHash of each scratch stack
      FScratchCount: integer;
      // Persistent per-recursion-depth work buffers (rule #17). Every entry
      // into AddStackExpanded / PushRuleAlternates takes FWorkPool[FWorkDepth]
      // and increments the depth, so a recursive expansion reuses buffers
      // instead of SetLength-ing a fresh dynamic array per frame. Like
      // FScratch, this makes the expansion non-reentrant per machine
      // instance - FMachine and FProbe are separate objects, so a probed token
      // never shares these with the live automaton.
      FWorkPool: array of array of integer;
      FWorkDepth: integer;
      // Bumped by every state change (Reset/CopyFrom/FeedChar); CharAllowed and
      // IsComplete are read-only and leave it alone. It identifies the
      // observable active set, so callers can cache per-state work and rebuild
      // it exactly when the version moves.
      FVersion: int64;
      FMaxActiveCount: integer;     // 0 = no bound
      FAlternateCount: integer;     // alternates forked since BeginExpansion
      // Empties the scratch set and starts a new count of alternates.
      procedure BeginExpansion();
      // True when the bound allows no further stack or alternate.
      function IsExpansionFull(): boolean;
      function PackPos(Rule, Idx: integer): integer; {$IFDEF Release} inline; {$ENDIF}
      procedure UnpackPos(Pos: integer; out Rule, Idx: integer); {$IFDEF Release} inline; {$ENDIF}
      // Copies Src[0..Len-1] into a fresh pooled work frame holding room for
      // Capacity entries; returns the frame depth the caller restores after use.
      function BeginWorkFrame(const Src: array of integer;
        Len, Capacity: integer): integer;
      // Walks the pooled frame's top down to a resting state: getEnd/getAlt pop
      // in place, a rule ref forks into its alternates, a terminal comes to rest.
      procedure ExpandWorkFrame(D, Len: integer);
      // Pushes a stack (copy of Src[0..Len-1] then descends rule refs so the
      // new top is a terminal or the stack is empty) into the scratch set,
      // expanding alternates. Dedups against what's already in scratch.
      procedure AddStackExpanded(const Src: array of integer; Len: integer);
      // AddStackExpanded with the copied stack's top element replaced by NewTop,
      // which is the advance FeedChar needs without a second buffer and copy.
      procedure AddStackAdvanced(const Src: array of integer;
        Len, NewTop: integer);
      // Forks Base into every alternate of RuleIdx (used by Reset and ruleref
      // expansion).
      procedure PushRuleAlternates(const Base: array of integer;
        BaseLen, RuleIdx: integer);
      procedure AddStackRaw(const Src: array of integer; Len: integer);
      function StackHash(const Src: array of integer; Len: integer): cardinal;
      function ScratchHas(const Src: array of integer; Len: integer;
        Hash: cardinal): boolean;
      // Replaces the active set with the freshly built scratch set.
      procedure CommitScratchToActive();
      // Char matches the terminal element at Pos?
      function ElemMatches(Pos: integer; C: char): boolean;
    public
      constructor Create(AGrammar: TNNetGrammar; AMaxActiveCount: integer = 0);
      procedure Reset();
      procedure CopyFrom(Source: TNNetGrammarMachine);
      // Advances by one character; False = no active stack accepts C (the
      // active set is REPLACED by the survivors, which is empty on False - call
      // CharAllowed/use a copy if you must probe non-destructively).
      function FeedChar(C: char): boolean;
      function FeedString(const S: string): boolean;
      function CharAllowed(C: char): boolean;
      // True when a complete parse of the root rule stands (some empty stack).
      function IsComplete(): boolean;
      function ActiveCount(): integer;
      // Monotonic state-change counter (see FVersion): equal versions on the
      // same machine mean the active set is unchanged.
      property Version: int64 read FVersion;
  end;

  { TNNetGrammarConstraint }
  // Grammar-driven constrained-decoding hook: allows exactly the tokens whose
  // decoded surface text is a legal continuation of the grammar from the
  // current parse state. Multi-character tokens are validated transitively by
  // feeding their characters through a forked machine (the same char-by-char
  // token-feasibility walk the JSON constraint uses). The grammar constrains
  // ONLY the generated text - the prompt is plain conditioning and is NOT fed
  // through the machine. Special/EOS ids (< 2) are allowed exactly when the
  // grammar is in a complete (accepting) state; empty-string tokens are never
  // allowed. Create(GBNFText, Dict) snapshots Dict.DeTokenize(id) per id;
  // CreateCharLevel(GBNFText, VocabSize) is the char-level convention (token id
  // = character code, ids < 2 special) and therefore accepts at most 256 ids.
  // Owns its TNNetGrammar.
  // Coded by Claude (AI).
  TNNetGrammarConstraint = class(TNNetTokenConstraint)
    private
      FTokenStr: array of string;
      FGrammar: TNNetGrammar;
      FMachine: TNNetGrammarMachine;
      FProbe: TNNetGrammarMachine;
      // Rule #27: see TNNetJSONConstraint.FFirstOK - the first-character prefilter
      // has 256 possible answers per decode step, not one per vocabulary id.
      FFirstOK: array[0..255] of boolean;
      FFirstOKVersion: int64;
      // Rule #27: see TNNetJSONConstraint.FTokFirstByte - the per-id gates read
      // these flat tables instead of chasing the string table's pointers.
      FTokFirstByte: array of byte;
      FTokTextKind: array of byte;
      procedure BuildFirstOK();
      procedure BuildTokenTables();
      // Decides a token that carries text (2 <= TokenId <= High(FTokenStr));
      // the caller must have refreshed FFirstOK for the machine's version.
      function TextTokenAllowed(TokenId: integer): boolean;
    public
      // MaxActiveCount: see TNNetGrammarMachine.
      constructor Create(const GBNFText: string; Dict: TStringListInt;
        MaxActiveCount: integer = 0); overload;
      constructor CreateCharLevel(const GBNFText: string; VocabSize: integer);
      destructor Destroy(); override;
      procedure Reset(const PromptTokens: array of integer); override;
      function TokenAllowed(TokenId: integer): boolean; override;
      procedure MaskAllowed(Probs: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      // The live machine (after the committed tokens) for inspection.
      property Machine: TNNetGrammarMachine read FMachine;
  end;

  { TNNetLogitsProcessor }
  // Chainable next-token distribution transform - the GenerationMixin-style
  // "logits processor" abstraction. The generation loop calls
  // Reset(PromptTokens) once, then per step ProcessRow(Row) on the next-token
  // distribution BEFORE the sampler/argmax reads it, and Commit(Token) after
  // each emitted token so stateful processors advance.
  // DOMAIN CONVENTION: the causal-LM streamed loop works on POST-SOFTMAX
  // PROBABILITIES (the model ends in a SoftMax), so ProcessRow receives a
  // probability row and must leave it a valid distribution (or untouched).
  // ExpectsProbabilities() (default True) declares the domain explicitly; a
  // future raw-logit processor returns False there and the streamed loop
  // rejects it with EArgumentException instead of misapplying it.
  // Coded by Claude (AI).
  TNNetLogitsProcessor = class(TObject)
    public
      // True (default) = ProcessRow expects a POST-SOFTMAX probability row;
      // False = raw logits (not accepted by the streamed loop).
      function ExpectsProbabilities(): boolean; virtual;
      // Called once at the start of generation with the prompt token ids.
      // Default: no-op.
      procedure Reset(const PromptTokens: array of integer); virtual;
      // Transforms the next-token distribution in place. Element index =
      // token id, as everywhere in the decoder.
      procedure ProcessRow(Row: TNNetVolume); virtual; abstract;
      // Advances processor state after a token was emitted. Default: no-op.
      procedure Commit(TokenId: integer); virtual;
  end;

  { TNNetTemperatureProcessor }
  // TEMPERATURE in the probability domain: the exact image of dividing the
  // logits by T before the softmax is p := p^(1/T) renormalized; computed
  // stably in log space as exp((ln p - ln max_p)/T) / sum. Temperature = 1.0
  // is a bit-for-bit no-op; Temperature is clamped to >=
  // csDecodeMinTemperature, so Temperature -> 0 concentrates all mass on the
  // argmax (greedy degeneration - the DecodeSeq2SeqSampled convention).
  // An all-zero row is left untouched (defensive, mirroring MaskAllowed).
  // Coded by Claude (AI).
  TNNetTemperatureProcessor = class(TNNetLogitsProcessor)
    private
      FTemperature: TNeuralFloat;
    public
      constructor Create(Temperature: TNeuralFloat);
      procedure ProcessRow(Row: TNNetVolume); override;
      property Temperature: TNeuralFloat read FTemperature write FTemperature;
  end;

  { TNNetPenaltyProcessor }
  // Thin adapter exposing an existing TNNetTokenHistoryPenalty as a chain
  // processor: Reset clears the history and registers the prompt tokens (the
  // whole context is penalized - the historical convention of the streamed
  // loop), ProcessRow applies the probability-domain rule
  // (ApplyToProbabilities) and Commit registers the emitted token. The
  // wrapped penalty keeps its public interface; it is freed with the adapter
  // only when OwnsPenalty is True.
  // Coded by Claude (AI).
  TNNetPenaltyProcessor = class(TNNetLogitsProcessor)
    private
      FPenalty: TNNetTokenHistoryPenalty;
      FOwnsPenalty: boolean;
    public
      constructor Create(pPenalty: TNNetTokenHistoryPenalty;
        pOwnsPenalty: boolean = false);
      destructor Destroy(); override;
      procedure Reset(const PromptTokens: array of integer); override;
      procedure ProcessRow(Row: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      property Penalty: TNNetTokenHistoryPenalty read FPenalty;
  end;

  { TNNetConstraintProcessor }
  // Thin adapter exposing an existing TNNetTokenConstraint as a chain
  // processor: Reset/ProcessRow(=MaskAllowed)/Commit forward 1:1 to the
  // constraint's own Reset/MaskAllowed/Commit (including the zero-mass
  // fallback policy). The wrapped constraint keeps its public interface; it
  // is freed with the adapter only when OwnsConstraint is True.
  // Coded by Claude (AI).
  TNNetConstraintProcessor = class(TNNetLogitsProcessor)
    private
      FConstraint: TNNetTokenConstraint;
      FOwnsConstraint: boolean;
    public
      constructor Create(pConstraint: TNNetTokenConstraint;
        pOwnsConstraint: boolean = false);
      destructor Destroy(); override;
      procedure Reset(const PromptTokens: array of integer); override;
      procedure ProcessRow(Row: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      property Constraint: TNNetTokenConstraint read FConstraint;
  end;

  { TNNetNoRepeatNGramProcessor }
  // EXACT n-gram blocking - the port of transformers'
  // NoRepeatNGramLogitsProcessor. DISTINCT from the repetition PENALTY (which
  // SCALES single-token logits): this BANS any next token that would complete
  // an n-gram (length NGramSize) already seen in the running context. State =
  // the full generated id sequence (prompt + emitted), built in Reset and
  // advanced in Commit. Each step it takes the current (NGramSize-1)-token
  // suffix and, for every position in the history where that same suffix
  // occurred, bans the token that FOLLOWED it (so the seen n-gram cannot be
  // re-formed). NGramSize <= 1 is OFF (no n-gram is shorter than its own
  // continuation); with a context shorter than NGramSize-1 nothing is banned.
  // DOMAIN: probability-domain like its siblings - banning sets the prob to 0
  // and renormalizes the surviving mass (HF's logit -> -inf before softmax has
  // exactly this post-softmax image). If banning would zero ALL mass the row
  // is left UNTOUCHED (the MaskAllowed zero-mass fallback).
  // Coded by Claude (AI).
  TNNetNoRepeatNGramProcessor = class(TNNetLogitsProcessor)
    private
      FNGramSize: integer;
      FHistory: TNeuralIntegerArray;
      FLen: integer;
      // Rule #17: persistent vocab-size ban membership, lazily grown. Only the
      // handful of slots listed in FBannedIds is ever set, so each call clears
      // exactly those instead of wiping the whole vocabulary.
      FBanBuf: array of boolean;
      FBannedIds: array of integer;
      FBannedProb: array of TNeuralFloat; // pre-ban values, for the fallback
      FBannedCount: integer;
      // Incremental n-gram index (rule #27): an open-addressed, insert-only
      // table of n-gram START positions in FHistory. A slot holds a position J
      // (-1 = empty) whose key is FHistory[J..J+NGramSize-2] and whose follower
      // is FHistory[J+NGramSize-1]. Linear probing plus insert-only means every
      // entry sharing a home bucket sits between that bucket and the next empty
      // slot, so one probe run finds them all. FIdxLen is the history length
      // already covered; Reset rewinds it, each step extends it by one n-gram.
      FIdxSlot: array of integer;
      FIdxMask: integer;   // Length(FIdxSlot) - 1; the table is a power of two
      FIdxCount: integer;
      FIdxLen: integer;
      procedure AppendToken(TokenId: integer);
      function NGramHash(Pos: integer): cardinal;
      procedure IndexGrow();
      procedure IndexInsert(Pos: integer);
      procedure EnsureIndex();
    public
      constructor Create(pNGramSize: integer);
      procedure Reset(const PromptTokens: array of integer); override;
      procedure ProcessRow(Row: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      property NGramSize: integer read FNGramSize;
  end;

  { TNNetLogitsProcessorChain }
  // Ordered chain of processors; Reset/ProcessRow/Commit forward to every
  // item IN INSERTION ORDER (order matters: e.g. penalty-then-temperature
  // sharpens the penalized distribution, temperature-then-penalty penalizes
  // the sharpened one). The chain is itself a TNNetLogitsProcessor, so chains
  // nest. Add returns the chain for fluent building; items added with
  // OwnsProcessor=True are freed with the chain. ExpectsProbabilities is True
  // only when EVERY item agrees (an empty chain is a no-op and returns True).
  // Coded by Claude (AI).
  TNNetLogitsProcessorChain = class(TNNetLogitsProcessor)
    private
      FItems: array of TNNetLogitsProcessor;
      FOwned: array of boolean;
      function GetCount(): integer;
      function GetItem(Index: integer): TNNetLogitsProcessor;
    public
      destructor Destroy(); override;
      function Add(P: TNNetLogitsProcessor;
        OwnsProcessor: boolean = false): TNNetLogitsProcessorChain;
      function ExpectsProbabilities(): boolean; override;
      procedure Reset(const PromptTokens: array of integer); override;
      procedure ProcessRow(Row: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      property Count: integer read GetCount;
      property Items[Index: integer]: TNNetLogitsProcessor read GetItem; default;
  end;

  { TNNetCFGProcessor }
  // CLASSIFIER-FREE GUIDANCE (CFG) for autoregressive text generation - the
  // port of transformers' UnbatchedClassifierFreeGuidanceLogitsProcessor. Each
  // decode step the model is run TWICE: the CONDITIONAL branch (the real
  // prompt, owned by the calling generation loop) and an UNCONDITIONAL branch
  // (an empty or NEGATIVE prompt, owned by THIS processor's own width-1
  // streaming session). The two distributions are combined in LOGIT space
  // before the sampler reads them:
  //   logits := uncond + GuidanceScale * (cond - uncond)
  // GuidanceScale = 1 reproduces the conditional-only distribution exactly
  // (the term collapses to cond); GuidanceScale = 0 collapses to uncond,
  // ignoring the conditional prompt entirely; GuidanceScale > 1 SHARPENS the
  // contrast (the usual CFG regime).
  //
  // DOMAIN. The chain feeds POST-SOFTMAX PROBABILITIES (the model ends in a
  // SoftMax). CFG is a logit-space rule, so this processor maps each branch's
  // probabilities to LOG-PROBABILITIES (SafeLogProb), combines, and softmaxes
  // back to a probability row. Using log-probs instead of true pre-softmax
  // logits differs only by a per-branch additive constant; that constant is
  // uniform across tokens and cancels in the final softmax, so the combine is
  // exact (and GuidanceScale = 1 is bit-for-bit the untouched cond row).
  //
  // OWNERSHIP / WIRING (mirrors the HF design that wires an unconditional
  // model+inputs into the processor): Create takes the UNCONDITIONAL width-1
  // streaming session (typically the SAME twin net as the conditional loop, or
  // a separate twin sharing weights) and the negative/unconditional prompt
  // token ids. The session is NOT owned unless OwnsSession is True. The
  // processor drives its own session: Reset prefills the negative prompt,
  // ProcessRow steps the unconditional branch forward one token and combines,
  // Commit feeds the just-emitted token into the unconditional branch (so both
  // branches share the generated suffix, differing only in their prompt).
  // The negative prompt may be empty (pure unconditional / "no prompt"): a
  // single BOS-like seed token is then required so the branch has an input -
  // pass at least one token (e.g. the conditional prompt's first token, or a
  // dedicated BOS id) as the unconditional context.
  // Coded by Claude (AI).
  TNNetCFGProcessor = class(TNNetLogitsProcessor)
    private
      FSession: TNNetStreamingDecoder;
      FOwnsSession: boolean;
      FNegPrompt: TNeuralIntegerArray;
      FInV: TNNetVolume;
      FPendingToken: integer; // next token to feed the uncond branch
      FAbsPos: integer;       // absolute position of FPendingToken
      FGuidanceScale: TNeuralFloat;
    public
      // UncondSession: a WIDTH-1 streaming session for the unconditional
      // branch. NegativePrompt: the unconditional/negative prompt token ids
      // (must be non-empty - it seeds the branch's first input). GuidanceScale
      // = 1 is a no-op; = 0 ignores the conditional prompt.
      constructor Create(UncondSession: TNNetStreamingDecoder;
        const NegativePrompt: array of integer; GuidanceScale: TNeuralFloat;
        OwnsSession: boolean = false);
      destructor Destroy(); override;
      procedure Reset(const PromptTokens: array of integer); override;
      procedure ProcessRow(Row: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      property GuidanceScale: TNeuralFloat
        read FGuidanceScale write FGuidanceScale;
  end;

  { TNNetWatermarkLogitsProcessor }
  // LLM OUTPUT WATERMARKING - the green-list scheme of Kirchenbauer et al.
  // 2023 ("A Watermark for Large Language Models"). At every step the
  // PREVIOUS token (set in Reset to the last prompt token, then advanced in
  // Commit) seeds a splitmix64 hash combined with a secret Key; that hash
  // pseudo-randomly partitions the whole vocabulary into a "green" list of
  // fraction Gamma (default 0.25) and the complementary "red" list. A bias
  // Delta (default 2.0, a LOGIT-space additive shift) is then applied to the
  // green tokens, gently steering sampling toward them without forbidding red
  // tokens. Because the chain works in the POST-SOFTMAX probability domain,
  // adding Delta to a green logit is realized as multiplying its probability
  // by exp(Delta) and renormalizing - the exact probability-domain image of
  // logit += Delta. The same deterministic partition (IsGreen) is reused by
  // the standalone DetectWatermark statistical test, so a watermarked text is
  // detectable from Key alone without the model.
  // Coded by Claude (AI).
  TNNetWatermarkLogitsProcessor = class(TNNetLogitsProcessor)
    private
      FKey: UInt64;
      FGamma: TNeuralFloat;
      FDelta: TNeuralFloat;
      // Rule #5/#8: exp(FDelta) is invariant across ProcessRow calls (FDelta is
      // fixed after setup); precompute it once so the per-token path never calls
      // RTL Exp. Kept in sync by SetDelta whenever the Delta property is written.
      FExpDelta: TNeuralFloat;
      FPrevToken: integer;
      procedure SetDelta(pDelta: TNeuralFloat);
    public
      // Key: secret watermark key (any 64-bit value). Gamma: green-list
      // fraction in (0,1). Delta: green-logit bias (>= 0).
      constructor Create(pKey: UInt64; pGamma: TNeuralFloat = 0.25;
        pDelta: TNeuralFloat = 2.0);
      // Seeds FPrevToken from the LAST prompt token (the first generated token
      // is greened relative to it); an empty prompt seeds with -1.
      procedure Reset(const PromptTokens: array of integer); override;
      procedure ProcessRow(Row: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      // Deterministic, bit-reproducible green-list membership: TRUE iff TokenId
      // is in the green list seeded by (Key, PrevToken, Gamma). Shared verbatim
      // with DetectWatermark so detection matches generation exactly.
      class function IsGreen(pKey: UInt64; PrevToken, TokenId: integer;
        Gamma: TNeuralFloat): boolean; static;
      property Key: UInt64 read FKey write FKey;
      property Gamma: TNeuralFloat read FGamma write FGamma;
      property Delta: TNeuralFloat read FDelta write SetDelta;
  end;

  { TNNetSequenceBiasProcessor }
  // SEQUENCE BIAS / bad-words blocking - the port of transformers'
  // SequenceBiasLogitsProcessor (and its NoBadWordsLogitsProcessor special
  // case). Holds a list of (token-sequence, bias) entries. The bias is an
  // additive LOGIT shift applied to the FINAL token of a sequence, but ONLY
  // when the sequence's PRECEDING tokens exactly match the most-recent
  // generated history (its (k-1)-token prefix is a suffix of the running
  // context). A single-token sequence has an empty prefix that trivially
  // matches every step, so it degrades to an UNCONDITIONAL bias on that token
  // (transformers' documented behavior). A multi-token entry only fires once
  // its lead-in has been emitted, biasing the token that would COMPLETE it.
  //
  // HARD BANS. AddBadWord adds an entry with bias = csSequenceBiasBanBias, a
  // large finite negative used as -infinity; in the probability domain that
  // drives the final token's probability to ~0 (renormalized away), so a
  // banned multi-token word can never be completed under greedy/argmax.
  //
  // DOMAIN. The chain feeds POST-SOFTMAX PROBABILITIES. The exact image of
  // "logit += bias" is "prob *= exp(bias)" followed by renormalization (the
  // same realization TNNetWatermarkLogitsProcessor uses for its green bias);
  // exp(csSequenceBiasBanBias) underflows to 0, the hard-ban image. A step
  // that would zero ALL surviving mass leaves the row UNTOUCHED (the
  // MaskAllowed zero-mass fallback shared by the other processors).
  //
  // STATE = the full generated id sequence (prompt + emitted), built in Reset
  // and advanced in Commit, exactly like TNNetNoRepeatNGramProcessor; prefix
  // matching is run against its tail each step.
  // Coded by Claude (AI).
  TNNetSequenceBiasProcessor = class(TNNetLogitsProcessor)
    private
      FSequences: TNNetTokenSequences;
      FBiases: TNeuralFloatDynArr;
      FCount: integer;
      FHistory: TNeuralIntegerArray;
      FLen: integer;
      // Rule #17: persistent vocab-size scale buffer, lazily grown. Its
      // RESTING value is the -1.0 clean sentinel (a scale is exp(bias) or the
      // hard-ban 0, so it is never negative): a call primes only the finals it
      // actually matches and restores them, instead of re-filling the whole
      // vocabulary with 1.0 per token.
      FScaleBuf: TNeuralFloatDynArr;
      // The finals this call scaled, and their pre-scale probabilities (the
      // zero-mass fallback restores the row from these).
      FTouched: TNeuralIntegerArray;
      FTouchedOrig: TNeuralFloatDynArr;
      FTouchedCount: integer;
      procedure AppendToken(TokenId: integer);
    public
      constructor Create();
      // Adds a (sequence, bias) entry. Sequence must be non-empty. A
      // single-token sequence biases that token unconditionally; a multi-token
      // sequence biases its last token only when the leading tokens match the
      // generated tail. Re-adding the same sequence overwrites its bias.
      procedure AddSequenceBias(const Sequence: array of integer;
        Bias: TNeuralFloat);
      // Convenience: hard-ban a (multi-token) word via the -infinity bias.
      procedure AddBadWord(const Sequence: array of integer);
      procedure Reset(const PromptTokens: array of integer); override;
      procedure ProcessRow(Row: TNNetVolume); override;
      procedure Commit(TokenId: integer); override;
      property Count: integer read FCount;
  end;

  { TGenerationConfig }
  // One-record bundle of generation knobs - the GenerationConfig counterpart
  // of the parameter piles on the GenerateTokensStreamed overloads, consumed
  // by GenerateTokensWithConfig / GenerateStringWithConfig. Build it with
  // DefaultGenerationConfig (every knob "off") and set what you need. NONE of
  // the referenced objects are owned by the record - the caller frees them.
  // The implied per-step pipeline is:
  //   Penalty -> Temperature -> Processors (extra, in order) -> Constraint
  //   -> Sampler
  // (the constraint runs LAST so its structural guarantees cannot be broken
  // by a later transform). Every field at its default reproduces the plain
  // GenerateTokensStreamed/GenerateStringStreamed paths bit-for-bit.
  // Coded by Claude (AI).
  TGenerationConfig = record
    // Stopping criteria.
    MaxNewTokens: integer;   // cap on generated tokens
    MaxTotalLen: integer;    // prompt+generated ceiling; 0 = prompt+MaxNewTokens
    // Token ids that terminate generation (the emitted EOS is stored and
    // counted, as everywhere). EMPTY = the codebase default "token < 2" rule.
    EOSTokens: TNeuralIntegerArray;
    StopSequences: TNNetTokenSequences; // matched in the generated region
    StopStrings: array of string;       // string paths only; tokenized + scanned
    // Distribution pipeline (see order above). Temperature 1.0 = off.
    Temperature: TNeuralFloat;
    Penalty: TNNetTokenHistoryPenalty;     // nil = off (not owned)
    Processors: TNNetLogitsProcessorChain; // nil = none (not owned)
    // EXACT n-gram blocking (HF no_repeat_ngram_size). 0 (or <=1) = off; >1
    // wires a TNNetNoRepeatNGramProcessor banning any token that would re-form
    // an already-seen NoRepeatNGramSize-gram. Distinct from Penalty (which
    // only scales single-token logits). It runs in the Processors slot order,
    // BEFORE the Constraint (structural guarantees still run last).
    NoRepeatNGramSize: integer;            // 0 = off
    Constraint: TNNetTokenConstraint;      // nil = off (not owned)
    // Sampler reading the processed probability row; nil = greedy argmax.
    Sampler: TNNetSamplerBase;             // not owned
    // CLASSIFIER-FREE GUIDANCE (CFG). GuidanceScale = 1.0 is OFF (the no-op
    // default): the conditional distribution is used untouched and CFGUncond
    // is ignored, so the path is bit-for-bit the non-CFG path. When
    // GuidanceScale <> 1.0 the config wires a TNNetCFGProcessor at the FRONT
    // of the per-step pipeline (it combines the two model distributions BEFORE
    // penalty/temperature/processors/constraint see the row). CFGUncond is the
    // WIDTH-1 unconditional streaming twin (typically derived with
    // MakeUnconditionalTwin from the same imported net; not owned by the
    // record). NegativePrompt is the unconditional/negative prompt token ids;
    // it must be non-empty when GuidanceScale <> 1.0 (it seeds the
    // unconditional branch - pass a single BOS-like id for "no prompt").
    GuidanceScale: TNeuralFloat;           // 1.0 = off
    CFGUncond: TNNetStreamingDecoder;      // unconditional twin (not owned)
    NegativePrompt: TNeuralIntegerArray;   // negative/unconditional prompt ids
    // Guidance-style TOKEN HEALING (string paths only - the token-level
    // routines have no dict; call PrepareTokenHealing yourself there): drop
    // the last prompt token and constrain the FIRST generated token to
    // vocabulary entries whose text extends the dropped token's text. A
    // no-op when healing is not applicable (1-token prompt, empty/unknown
    // last-token text, or no strict extension exists in the vocabulary).
    TokenHealing: boolean;
  end;

  // TNNetDecoderSessionSnapshot: an opaque, owned, deep copy of a
  // TNNetStreamingDecoder's live per-layer KV-cache / SSM state, captured at one
  // point in a sequence (typically right after prefilling a shared system
  // prompt). It is the prefix-cache-reuse / cache-fork primitive: prefill a
  // prompt P once, Snapshot it, then for each request RestoreSnapshot it into a
  // session and generate the continuation - the system prompt is NOT re-prefilled
  // per request. The same snapshot can be restored any number of times (it is an
  // independent copy, untouched by the session it forked from), so it doubles as
  // the per-hypothesis fork the KV-cache beam / best-of-N tasks want.
  //
  // CONTENTS. One captured (K-cache, V-cache, live length, eviction sinks,
  // eviction window) tuple per collected attention layer, and one (recurrent
  // state h, step count) pair per collected SSM layer - i.e. the FULL live state
  // a StepForward reads, including any eviction policy armed on the source
  // session. RoPE PositionOffset is NOT stored (it is set per-StepForward from
  // the caller's AbsPos, not session state). A layer running the int8 KV cache
  // contributes its quantized code/scale planes in place of the FP32 K/V
  // volumes; the destination session must run the same cache mode.
  //
  // CORRECTNESS. Restoring a snapshot and continuing is BIT-IDENTICAL to a fresh
  // prefill of the whole prefix followed by the same continuation (the cache
  // buffers are byte-copied and the live length is restored, so the next token
  // appends at exactly the same slot it would in the unforked session). That
  // holds for the int8 cache too: the codes are copied verbatim rather than
  // requantized, so the fork adds no error on top of the int8 cache's own
  // lossiness vs FP32. The
  // shape contract is the source and destination sessions wrap the SAME
  // architecture (the natural case: one twin built once, or two twins
  // CopyWeights'd from the same trained net) and the destination's MaxCacheLen
  // holds the captured length. Only the live cache rows are held, so a
  // snapshot's memory follows its longest capture, not MaxCacheLen. Disk
  // persistence of a snapshot (a system-prompt cache on disk) is a documented
  // follow-up; this is the in-memory fork. Coded by Claude (AI).
  TNNetDecoderSessionSnapshot = class(TObject)
  private
    FK: array of TNNetVolume;        // per-attention-layer cached keys (deep copy)
    FV: array of TNNetVolume;        // per-attention-layer cached values
    // int8 KV cache: the live storage is the quantized code/scale planes, so
    // those are captured instead and the FP32 pair above is left nil for that
    // layer. FInt8[i] selects which pair holds layer i's cache.
    FKQ: array of TNNetVolumeQuant8; // per-attention-layer cached keys (int8)
    FVQ: array of TNNetVolumeQuant8; // per-attention-layer cached values (int8)
    FInt8: array of boolean;         // per-attention-layer cache mode at capture
    FLen: array of integer;          // per-attention-layer live cache length
    FSinks: array of integer;        // per-attention-layer eviction sink count
    FWindow: array of integer;       // per-attention-layer eviction window
    // Per attention layer: the index of the layer whose cache it read (a KV
    // alias of the capturing session, whose entries above hold no rows), or
    // -1. A restore takes an alias's rows from that entry.
    FAliasOf: array of integer;
    FH: array of TNNetVolume;        // per-SSM-layer recurrent state h (deep copy)
    FSteps: array of integer;        // per-SSM-layer step count
    function GetSDPACount(): integer;
    function GetSSMCount(): integer;
    function GetCacheLength(): integer;
  public
    destructor Destroy(); override;
    // Releases every captured volume; the next SnapshotInto allocates again.
    procedure Clear();
    // Host bytes held by the captured volumes (K/V rows, int8 scales, states).
    function Bytes(): int64;
    // Number of attention / SSM layers captured (diagnostics / tests).
    property SDPACount: integer read GetSDPACount;
    property SSMCount: integer read GetSSMCount;
    // Live cache rows of the first attention layer at capture; 0 without one.
    property CacheLength: integer read GetCacheLength;
  end;

  // TNNetDecoderStateCheckpoint: the recurrent half of a TNNetStreamingDecoder's
  // state - one copy of the decode state and step count of every recurrent
  // layer, and NO attention K/V. Attention K/V is position-indexed, so
  // TNNetStreamingDecoder.TruncateTo rewinds it in place; the recurrent state
  // is a fixed-size summary with no per-position history, so resuming from a
  // position needs a copy taken there. TruncateTo(Pos) + RestoreStateFrom
  // therefore resumes a hybrid (Qwen3.5 GatedDeltaNet + conv + attention,
  // Mamba) from any checkpointed position without copying the K/V cache.
  //
  // STORAGE. TNNetStreamingDecoder.SizeStateCheckpoint allocates once: per
  // recurrent layer, a buffer in OpenCL memory when the layer keeps its decode
  // state there (a TNNetRecurrentDecodeBase descendant with an OpenCL path),
  // else a host TNNetVolume. CaptureStateInto and RestoreStateFrom allocate
  // nothing, and for an OpenCL slot they are device-to-device copies that
  // leave the layer's state resident. The buffers belong to the checkpoint,
  // not to a net, so a checkpoint captured on one session restores into
  // another session wrapping the same layer roster in the same OpenCL context
  // (the width-N prefill twin and the width-1 session). Coded by Claude (AI).
  TNNetDecoderStateCheckpoint = class(TObject)
  private
    FLayerClasses: array of TClass;  // per recurrent layer, checked on capture/restore
    FH: array of TNNetVolume;        // per-layer host state (nil on the OpenCL route)
    FSteps: array of integer;        // per-layer step count
    FSlotBytes: array of int64;      // per-layer bytes of the OpenCL slot (0 = host route)
    {$IFDEF OpenCL}
    FSlots: array of cl_mem;         // per-layer state in OpenCL memory (nil = host route)
    {$ENDIF}
    FPosition: integer;
    FSized: boolean;
    function GetLayerCount(): integer;
    function GetOpenCLSlotCount(): integer;
  public
    destructor Destroy(); override;
    // Releases every buffer; the checkpoint can be sized again afterwards.
    procedure Clear();
    // Bytes held: OpenCL slots plus host volumes plus the step counts.
    function Bytes(): int64;
    function OpenCLBytes(): int64;
    // Tokens fed when the checkpoint was captured (caller-owned bookkeeping).
    property Position: integer read FPosition write FPosition;
    property LayerCount: integer read GetLayerCount;
    property OpenCLSlotCount: integer read GetOpenCLSlotCount;
    property Sized: boolean read FSized;
  end;

  // TNNetStreamingDecoder: a reusable incremental-decode "streaming session"
  // over a causal next-token net, replacing the hand-rolled step-net plumbing
  // every streaming example repeats (build a short-width twin, CopyWeights,
  // scan layers by class, switch caches/state into incremental mode, set RoPE
  // offsets before every forward).
  //
  // OWNERSHIP. The session does NOT build and does NOT own the net. The
  // caller typically builds the SAME architecture at a short input width
  // (1 for plain token-at-a-time decode, K+1 for a speculative verify
  // window), calls ShortNet.CopyWeights(TrainedNet) - every parameter shape
  // in a streamable model is sequence-length independent, so the layer-by-
  // layer copy is exact - and hands the twin to Create. Destroy switches the
  // collected layers back out of incremental mode but never frees the net.
  //
  // WHAT IS COLLECTED. Create scans pNet.Layers once and collects
  //   - every TNNetScaledDotProductAttention: BeginIncrementalDecode(
  //     pMaxCacheLen) switches it onto the KV-cache path (pMaxCacheLen must
  //     cover the worst transient load: committed context + one whole
  //     window);
  //   - every recurrent FIXED-STATE layer: TNNetRecurrentDecodeBase
  //     descendants (TNNetSelectiveSSM, TNNetWKV, causal
  //     TNNetDepthwiseConv1D, ...) plus TNNetDiagonalSSM and TNNetTokenShift
  //     (same contract, per-class - see TNNetRecurrentDecodeBase's note).
  //     BeginIncrementalDecode() switches each onto the O(1)-per-step
  //     persisted-state path (no preallocation budget - the entire past is a
  //     fixed-size state). This is what lets a whole Mamba block (causal
  //     conv + selective SSM) or an RWKV block (token-shift + WKV) stream;
  //   - every absolute-position layer (TNNetRotaryEmbedding,
  //     TNNetLearnedPositionalEmbedding, TNNetSinusoidalPositionalEmbedding,
  //     TNNetLlama4AttnTemperature): kept so PositionOffset can be advanced
  //     before each forward (below).
  // A net may contain any mix (attention-only, SSM-only, hybrid); the counts
  // are exposed for diagnostics.
  //
  // POSITION EXACTNESS CONTRACT. A streamed window has SizeX = window width, so
  // a position layer would otherwise always see it starting at position 0.
  // StepForward therefore sets PositionOffset := AbsPos on EVERY collected
  // position layer before EVERY pNet.Compute, where AbsPos is the ABSOLUTE
  // position of the FIRST token in the window (the running committed length).
  // This single rule makes width-1 decode steps and width-K speculative
  // verify windows rotate exactly as the full forward would; skip it and the
  // cached path silently diverges from the full forward.
  //
  // WHICH NORM LAYERS ARE STREAMABLE. TNNetDyT is per-element (tanh of a
  // scaled activation, no cross-token statistics), so cached/streamed decode
  // is exact. TNNetLayerNorm and TNNetRMSNorm normalize over the WHOLE sample
  // INCLUDING the sequence axis: a width-1 window sees different statistics
  // than the same token inside a full-width forward, breaking full-vs-
  // incremental exactness. Build streaming models with TNNetDyT (e.g.
  // AddTransformerEncoderBlock(..., NormClass=TNNetDyT)).
  //
  // TYPICAL LOOP (greedy decode):
  //   Session := TNNetStreamingDecoder.Create(ShortNet, ContextLen + Width);
  //   Session.Reset();
  //   for t := 0 to PromptLen - 2 do            // prefill
  //     begin InV.FData[0] := Toks[t]; Session.StepForward(InV, t); end;
  //   while generating do
  //   begin
  //     InV.FData[0] := Toks[Pos - 1];
  //     Session.StepForward(InV, Pos - 1);
  //     Toks[Pos] := Session.Output().GetClassOnPixel(0, 0); Inc(Pos);
  //   end;
  // Speculative decoding additionally calls TruncateTo(CommittedLen) to roll
  // the KV caches back past rejected draft tokens (pad/draft K/V appended by
  // a verify window is discarded the same way). SSM state cannot be rolled
  // back (it is a folded summary, not a list), so TruncateTo only touches the
  // attention caches - speculative decoding is an attention-family feature.
  // Coded by Claude (AI).
  TNNetStreamingDecoder = class(TObject)
  private
    FNet: TNNet;
    FParallel: boolean;              // StepForward via TNNet.ComputeParallel
    FSDPAs: array of TNNetScaledDotProductAttention;
    // Per FSDPAs entry: the index of the entry whose KV cache it reads (a
    // TNNetFusedSDPA KV alias, see NeuralShareKVCaches), or -1.
    FAliasOf: array of integer;
    FMaxCacheLen: integer;
    // Recurrent fixed-state layers: TNNetRecurrentDecodeBase descendants,
    // TNNetDiagonalSSM and TNNetTokenShift (identical incremental-decode
    // contract, three class families - dispatched by the State* helpers).
    FSSMs: array of TNNetLayer;
    FRopes: array of TNNetRotaryEmbedding;
    FLearnedPos: array of TNNetLearnedPositionalEmbedding; // GPT-2-style wpe
    FSinusoidalPos: array of TNNetSinusoidalPositionalEmbedding;
    FAttnTemps: array of TNNetLlama4AttnTemperature;
    FHiddenLayer: TNNetLayer;        // lazily resolved last-hidden-state layer
    // Writes AbsPos to every collected position layer before a forward.
    procedure SetWindowPosition(AbsPos: integer);
    // Sets per-row (T, H, W) positions of a WindowLen-row window on every M-RoPE
    // layer; raises when the net has another position layer or none.
    procedure SetWindowRowPositions(WindowLen: integer;
      const PosT, PosH, PosW: array of integer);
    // Drops the per-row positions: the next window uses PositionOffset alone.
    procedure ClearWindowRowPositions();
    // Gives KV alias i a cache of its own again (empty session only).
    procedure UnbindKVAlias(i: integer);
    // After the owners' caches changed length: the aliases follow.
    procedure SyncKVAliases();
    function GetSDPACount(): integer;
    function GetSSMCount(): integer;
    function GetRopeCount(): integer;
    // Raises unless Chk was sized for this session's recurrent layer roster.
    procedure CheckStateCheckpointFits(Chk: TNNetDecoderStateCheckpoint;
      const Caller: string);
  public
    // Uniform dispatch over the recurrent-state class families (same contract,
    // no common ancestor - see TNNetRecurrentDecodeBase's migration note).
    class function IsRecurrentStateLayer(L: TNNetLayer): boolean;
    class procedure StateBeginDecode(L: TNNetLayer);
    class procedure StateEndDecode(L: TNNetLayer);
    class procedure StateReset(L: TNNetLayer);
    class procedure StateCapture(L: TNNetLayer; Dst: TNNetVolume;
      out Steps: integer);
    class procedure StateRestore(L: TNNetLayer; Src: TNNetVolume;
      Steps: integer);
    {$IFDEF OpenCL}
    // The OpenCL-slot counterparts of StateCapture / StateRestore and the slot
    // size; StateNewSlotOnOpenCL is nil for a layer without an OpenCL path.
    class function StateNewSlotOnOpenCL(L: TNNetLayer): cl_mem;
    class function StateSlotBytes(L: TNNetLayer): int64;
    class procedure StateCaptureToOpenCL(L: TNNetLayer; Slot: cl_mem;
      out Steps: integer);
    class procedure StateRestoreFromOpenCL(L: TNNetLayer; Slot: cl_mem;
      Steps: integer);
    {$ENDIF}
    // True while L keeps its live decode state in OpenCL memory.
    class function StateOnOpenCL(L: TNNetLayer): boolean;
    // pInt8KV = true arms the int8-quantized KV cache at construction: the
    // attention layers allocate the int8 code/scale storage directly and the
    // full-size FP32 K/V buffers are never allocated (the post-Create
    // EnableInt8KVCache route frees them, but a churned allocator arena may
    // never return the already-zero-filled pages to the OS). Same lossy
    // semantics as EnableInt8KVCache below.
    constructor Create(pNet: TNNet; pMaxCacheLen: integer;
      pInt8KV: boolean = false);
    destructor Destroy(); override;
    // Start a fresh sequence: ResetCache on every attention layer, ResetState
    // on every SSM layer. Call before the first prefill token of a sequence.
    procedure Reset();
    // One streamed forward of the window in InV. AbsPos is the absolute
    // position of the FIRST token in the window; it is written to every
    // position layer's PositionOffset before pNet.Compute (see the exactness
    // contract above).
    procedure StepForward(InV: TNNetVolume; AbsPos: integer); overload;
    // StepForward that stops at the LM-head input layer (the one HiddenState
    // reads): no logits, Output() is stale. For prefill steps nobody reads.
    procedure StepForwardToHidden(InV: TNNetVolume; AbsPos: integer); overload;
    // The window steps with per-row (T, H, W) M-RoPE positions (one entry per
    // window row, no offset added); the next AbsPos step is plain 1-D again.
    procedure StepForward(InV: TNNetVolume;
      const PosT, PosH, PosW: array of integer); overload;
    procedure StepForwardToHidden(InV: TNNetVolume;
      const PosT, PosH, PosW: array of integer); overload;
    // The LM-head input layer (LMHeadInputLayer), resolved once: the
    // layer HiddenState reads and StepForwardToHidden stops at.
    function HiddenLayer(): TNNetLayer;
    // Replaces that heuristic: a net built without an LM head passes its last
    // layer (the final norm), so HiddenState reads it.
    procedure SetHiddenLayer(Layer: TNNetLayer);
    // Speculative-decode rollback: TruncateCache(CommittedLen) on every
    // attention layer, discarding the K/V of rejected/pad tokens. No-op when
    // the net has no attention layers.
    procedure TruncateTo(CommittedLen: integer);
    // StreamingLLM unbounded streaming: turn on the attention-sink + rolling-
    // window KV-cache eviction policy on EVERY collected attention layer, so a
    // stream can run forever in constant memory. SinkTokens (the first tokens,
    // always retained - a few initial tokens absorb a disproportionate share of
    // attention mass) plus RecentWindow (the most-recent tokens) are kept and
    // the middle is evicted; total live tokens per layer is pinned at
    // SinkTokens + RecentWindow once the stream passes that length. OFF by
    // default (SinkTokens = 0), leaving the unbounded cache (the current
    // behavior). SinkTokens + RecentWindow must be <= the session's MaxCacheLen.
    //   RoPE is handled by the "keep original positions" rule (retained keys
    // keep their post-RoPE rotation, the query keeps its true absolute rotation
    // via StepForward's PositionOffset := AbsPos), so each surviving query/key
    // pair attends at its exact relative distance - correct for RoPE/ALiBi/
    // absolute/learned encodings alike. See TNNetScaledDotProductAttention.
    // EnableEviction for the full note. No-op when the net has no attention
    // layers (a pure-SSM model already decodes in constant memory).
    //   While the streamed length stays <= SinkTokens + RecentWindow eviction
    // never fires, so output is BIT-IDENTICAL to the unbounded session; only
    // past that length does it diverge (by design - the middle is gone).
    procedure EnableEviction(SinkTokens, RecentWindow: integer);
    procedure DisableEviction();
    // int8 KV-cache quantization for LONG-CONTEXT decode (opt-in, OFF by
    // default). EnableInt8KVCache switches every collected attention layer's KV
    // cache to int8 storage (per-row scale = maxabs/127, round-to-nearest,
    // clamp [-127,127], dequantized on read) so a long context costs ~1/4 the
    // FP32 K/V memory - the win when the KV cache, not the weights, dominates.
    // Quantization is LOSSY: the decoded logits are NOT bit-exact vs the FP32
    // cache, but per-row scaling keeps the drift small (a few e-2 on the logits
    // with argmax stable on a pinned prompt; see TestKVCacheInt8). Call on a
    // FRESH session BEFORE any StepForward (the attention layers require an
    // empty cache to switch storage mode). DisableInt8KVCache reverts to FP32
    // (also on an empty cache). No-op when the net has no attention layers.
    procedure EnableInt8KVCache();
    procedure DisableInt8KVCache();
    // Live cache length of the Index-th collected attention layer (diagnostics /
    // tests: with eviction on this is pinned at SinkTokens + RecentWindow once
    // the stream passes that length).
    function SDPACacheLength(Index: integer): integer;
    // Rows the smallest collected attention cache can hold (its MaxContext);
    // 0 when the net has no attention layers.
    function MaxCacheLen(): integer;
    // Attention layers that read another layer's KV cache (cross-layer KV
    // sharing; see NeuralShareKVCaches) instead of holding their own.
    function KVAliasCount(): integer;
    // PREFIX-CACHE REUSE / cache fork. Snapshot() deep-copies this session's
    // entire live state (every attention layer's KV cache + length + eviction
    // policy, every SSM layer's recurrent state + step count) into a new owned
    // TNNetDecoderSessionSnapshot the caller must Free. Typical use: prefill a
    // shared system prompt once, Snapshot it, then for each request
    // RestoreSnapshot it and generate just the continuation - the prompt is not
    // re-prefilled per request. RestoreSnapshot(Snap) copies the snapshot back
    // into this session (overwriting the live state), so the next StepForward
    // continues EXACTLY where the snapshot was taken; restoring is BIT-IDENTICAL
    // to a fresh prefill of the whole snapshotted prefix. The snapshot is an
    // independent copy, so it can be restored into many sessions (the per-request
    // fork, and the per-hypothesis fork the KV-cache beam task wants). Same
    // architecture only; the destination's MaxCacheLen must hold the captured
    // rows and Sinks+Window, else RestoreSnapshot raises before writing.
    function Snapshot(): TNNetDecoderSessionSnapshot;
    // Same capture into a snapshot the caller owns. K/V volumes hold at least
    // Max(live rows, MinCapacityRows) rows and grow only when too small.
    procedure SnapshotInto(Snap: TNNetDecoderSessionSnapshot;
      MinCapacityRows: integer = 0);
    procedure RestoreSnapshot(Snap: TNNetDecoderSessionSnapshot);
    // CACHE CHECKPOINTS (the recurrent half only; see
    // TNNetDecoderStateCheckpoint). SizeStateCheckpoint allocates Chk's
    // per-layer storage for this session - call it once, outside any decode
    // step; NewStateCheckpoint creates and sizes one. CaptureStateInto copies
    // every recurrent layer's live state and step count into Chk;
    // RestoreStateFrom copies them back. Neither allocates, and both raise on
    // a checkpoint sized for another layer roster. The caller pairs
    // RestoreStateFrom with TruncateTo(Pos), which rewinds the attention K/V
    // caches in place (a cache resident in OpenCL memory stays resident).
    procedure SizeStateCheckpoint(Chk: TNNetDecoderStateCheckpoint);
    function NewStateCheckpoint(): TNNetDecoderStateCheckpoint;
    procedure CaptureStateInto(Chk: TNNetDecoderStateCheckpoint);
    procedure RestoreStateFrom(Chk: TNNetDecoderStateCheckpoint);
    // Convenience: the net's last layer output (e.g. the softmax row(s) of
    // the window just computed).
    function Output(): TNNetVolume;
    // LAST-HIDDEN-STATE accessor: the output of the layer feeding the LM head
    // (the representation a contrastive-search / embedding consumer reads),
    // resolved once with the same heuristic as the cache-less
    // LMHeadInputLayer. After a width-1 StepForward this is exactly the
    // just-stepped token's hidden state - no re-encode, no slicing - so it is
    // the reusable primitive token-level contrastive search (and the KV-cache
    // beam / best-of-N tasks) read instead of running an extra full forward.
    function HiddenState(): TNNetVolume;
    property Net: TNNet read FNet;
    // When True, StepForward runs the forward through the layer-graph
    // parallel scheduler (TNNet.ComputeParallel) instead of the serial layer
    // loop. Default False (serial). Coded by Claude (AI).
    property Parallel: boolean read FParallel write FParallel;
    property SDPACount: integer read GetSDPACount;
    // Number of collected recurrent fixed-state layers (selective/diagonal
    // SSM, WKV, token-shift, causal depthwise-conv state). Non-zero means the
    // session state cannot be truncated by position (no KV-cache reuse).
    property SSMCount: integer read GetSSMCount;
    property RopeCount: integer read GetRopeCount;
  end;

  // FeedPrefillLadder's report after Session fed the ids at FirstPos..FedPos-1;
  // FirstPos = FedPos when the state just reached the width-1 session.
  TNNetPrefillFedEvent = procedure(Session: TNNetStreamingDecoder;
    FirstPos, FedPos: integer) is nested;
  // One prefill forward on Session of Window, which FeedPrefillLadder filled
  // with the ids from FirstPos; replaces Session.StepForwardToHidden.
  TNNetPrefillStepEvent = procedure(Session: TNNetStreamingDecoder;
    Window: TNNetVolume; FirstPos: integer) is nested;
var
  // TNNetStreamingDecoder binds a TNNetFusedSDPA whose K and V sources are
  // those of an earlier one (e.g. Gemma 4's KV-shared layers) to that
  // layer's cache instead of giving it an identical copy. Output is
  // bit-identical either way; false keeps one cache per layer (A/B tests).
  NeuralShareKVCaches: boolean = true;

const
  csDecodeEOSToken = 1; // chr(1), the codebase end-of-sequence marker.
  // Temperature clamp shared by every temperature-taking decode path
  // (DecodeSeq2SeqSampled and TNNetTemperatureProcessor): Temperature -> 0
  // degenerates to greedy argmax instead of dividing by zero.
  csDecodeMinTemperature = 1e-6;
  // The -infinity bias used by TNNetSequenceBiasProcessor hard bans: a large
  // finite negative logit shift whose exp() underflows to 0 (prob -> 0).
  csSequenceBiasBanBias = -1e30;
  // --prefill-window N when the flag is not given, for every program that
  // prefills down a FeedPrefillLadder (the chat engine, Gemma4MultimodalChat).
  csDefaultPrefillWindow = 16;
  // Width of the tail twin when none is given (DefaultPrefillTailWindow).
  // After the width-N windows at most T-1 ids are left for the width-1
  // single steps, and a 16-wide window is still a full launch of every kernel
  // on the device. Not below csDefaultPrefillWindow, so the default window
  // has no tail twin.
  csDefaultPrefillTailWindow = 16;

// Feeds Tokens[FromPos..ToPos-1] down Sessions (widest first, nil skipped, last width 1)
// in whole windows that end by ContextRows, then single steps; ActiveSession holds the state.
procedure FeedPrefillLadder(const Sessions: array of TNNetStreamingDecoder;
  const Windows: array of TNNetVolume; const Tokens: array of integer;
  FromPos, ToPos, ContextRows: integer; Snap: TNNetDecoderSessionSnapshot;
  var ActiveSession: TNNetStreamingDecoder; var WindowsFed: array of integer;
  OnFed: TNNetPrefillFedEvent = nil; StepWindow: TNNetPrefillStepEvent = nil);

// The tail twin width for a window of PrefillWindow ids when none is given:
// csDefaultPrefillTailWindow when below it, else 1 (no tail twin).
function DefaultPrefillTailWindow(PrefillWindow: integer): integer;

// Wu et al. 2016 length-penalty denominator ((5+L)/6)^alpha. With alpha=0 this
// is exactly 1.0 (no penalty -> raw sum-log-prob ranking, short-biased).
function LengthPenaltyDenominator(L: integer; Alpha: TNeuralFloat): TNeuralFloat;

// Numerically-safe natural log of a probability (clamps tiny / zero probs so a
// dead-but-not-impossible token never produces -Inf and poisons the sum).
function SafeLogProb(P: TNeuralFloat): TNeuralFloat;

// WATERMARK DETECTION (Kirchenbauer et al. 2023). Given a candidate token
// sequence and the same (Key, Gamma) the generator used, recomputes the green
// list at every position from its PREDECESSOR token (positions 1..T-1, the
// scored positions T = High(Tokens)) and returns the one-proportion z-score
//   z = (greenObserved - Gamma*T) / sqrt(T*Gamma*(1-Gamma)).
// Under the null hypothesis (text not produced under this watermark) the green
// fraction is ~Gamma and z ~ N(0,1); a watermarked text drives the green
// fraction well above Gamma and z above a threshold (e.g. 4.0 => p ~ 3e-5).
// Sequences shorter than 2 tokens have no scored positions and return 0.
// Coded by Claude (AI).
function DetectWatermark(const Tokens: array of integer; Key: UInt64;
  Gamma: TNeuralFloat = 0.25): TNeuralFloat;

// Deterministic greedy argmax decode, in the same forward-pass / encoding
// convention as DecodeBeamSearch. Returned as a single-element result so its
// SumLogProb is directly comparable to a beam result.
function DecodeGreedy(NN: TNNet; const Prompt: string;
  MaxLen: integer): TNNetDecodeResult; overload;

// DecodeGreedy with STOP STRINGS: generation additionally terminates as soon
// as the generated text ends with any entry of StopStrings; the stop string
// is trimmed from Result.Text and Result.Finished is set True (deliberate
// termination, like EOS). Empty StopStrings reproduces the plain overload
// bit-for-bit (the plain overload delegates here).
function DecodeGreedy(NN: TNNet; const Prompt: string; MaxLen: integer;
  const StopStrings: array of string): TNNetDecodeResult; overload;

// DecodeGreedy with CONSTRAINED DECODING. Constraint (may be nil) restricts
// the per-step argmax to the allowed tokens (DecodeGreedy is char-level:
// token id = character code, so build constraints accordingly, e.g.
// TNNetJSONConstraint.CreateCharLevel). Reset receives the prompt's char
// codes; Commit is called after every emitted token (EOS included). When NO
// token is allowed the step falls back to the plain unconstrained argmax
// (same policy as MaskAllowed). Constraint = nil reproduces the overload
// above bit-for-bit (which delegates here).
function DecodeGreedy(NN: TNNet; const Prompt: string; MaxLen: integer;
  const StopStrings: array of string;
  Constraint: TNNetTokenConstraint): TNNetDecodeResult; overload;

// BATCHED greedy decode for N prompts in lockstep. Generates a continuation for
// every entry of Prompts, advancing the whole batch one step at a time: at each
// step every still-running row gets ONE forward pass and its argmax token, then
// rows that hit EOS / a stop string / MaxLen are frozen while the others keep
// going. Result[i] is exactly what DecodeGreedy(NN, Prompts[i], MaxLen,
// StopStrings) would return -- token-for-token identical, including SumLogProb
// and Score.
//
// Left-padding / masking: the char-level decode forward uses the REVERSED
// one-hot encoding (TNNetVolume.OneHotEncodingReversed), which right-aligns the
// most-recent token at x=0 and leaves the unused (older) positions zero. Each
// prompt is encoded independently into its own fixed-width input volume, so a
// shorter prompt simply leaves more high-x positions zero -- this IS the
// left-pad, and because every row's forward is computed on its own volume there
// is no cross-row attention contamination to mask. Hence the bit-identical
// guarantee holds UNCONDITIONALLY for prompts of arbitrary differing lengths
// (no equal-length restriction).
//
// Note on performance: the underlying char-level engine (NN.Compute) has no
// SIMD batch axis, so "one forward per step" is realized as a per-row inner
// loop. The value here is a correct lockstep batched API with per-row stop
// handling -- an evaluation-sweep convenience and a building block for a
// speculative-decoding verify step -- not a vectorized speedup.
function DecodeBatchGreedy(NN: TNNet; const Prompts: array of string;
  MaxLen: integer): TNNetDecodeResultArray; overload;
function DecodeBatchGreedy(NN: TNNet; const Prompts: array of string;
  MaxLen: integer;
  const StopStrings: array of string): TNNetDecodeResultArray; overload;

// Beam search. Keeps BeamWidth partial sequences ranked by length-penalised
// cumulative log-prob. Returns the single best (highest Score) result.
//   MaxLen        : maximum number of generated tokens (excludes the prompt).
//   BeamWidth     : B; B=1 with LengthPenalty=0 is exactly greedy argmax.
//   LengthPenalty : alpha in the Wu et al. formula.
function DecodeBeamSearch(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer;
  LengthPenalty: TNeuralFloat): TNNetDecodeResult;

// Full beam search returning the entire final ranked beam (finished + best
// surviving), so callers can inspect the runners-up. Sorted best-first.
function DecodeBeamSearchAll(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer;
  LengthPenalty: TNeuralFloat): TNNetDecodeResultArray;

// KV-CACHE (CACHE-FORKING) BEAM SEARCH. Same algorithm and ranking as
// DecodeBeamSearchAll, but driven by a TNNetStreamingDecoder session so the
// shared prefix is NOT re-encoded each step. Each surviving hypothesis keeps
// one cache snapshot (TNNetDecoderSessionSnapshot, forked per beam); a step
// RestoreSnapshots the beam's cache, StepForwards its last token to read the
// next-token distribution, expands, prunes to BeamWidth, then snapshots each
// survivor's cache for the next step. This turns the per-hypothesis cost from
// O(L^2) (re-encode the whole prefix every step) into O(L).
//   Session : a WIDTH-1 twin streaming decoder (input SizeX=1) over the same
//             weights as the cache-less net. Its cache budget (MaxCacheLen at
//             Create) must be >= Length(Prompt) + MaxLen.
// EXACTNESS: produces BIT-FOR-BIT the same ranked beam (finished + surviving,
// best-first) as DecodeBeamSearchAll(NN, Prompt, MaxLen, BeamWidth, ..) on the
// equivalent net (per the TNNetStreamingDecoder exactness contract). Coded by
// Claude (AI).
function DecodeBeamSearchCachedAll(Session: TNNetStreamingDecoder;
  const Prompt: string; MaxLen: integer; BeamWidth: integer;
  LengthPenalty: TNeuralFloat): TNNetDecodeResultArray;

// Single-best cache-forking beam search: the highest-Score result of
// DecodeBeamSearchCachedAll (same relation as DecodeBeamSearch to
// DecodeBeamSearchAll). Coded by Claude (AI).
function DecodeBeamSearchCached(Session: TNNetStreamingDecoder;
  const Prompt: string; MaxLen: integer; BeamWidth: integer;
  LengthPenalty: TNeuralFloat): TNNetDecodeResult;

// DIVERSE beam search (Vijayakumar et al. 2018, "Diverse Beam Search"). The
// BeamWidth beams are partitioned into NumGroups equal groups of size
// BeamWidth div NumGroups; the groups are expanded one after another within a
// step, and when scoring group g (g>0) each candidate token's length-penalised
// score has a HAMMING DIVERSITY PENALTY subtracted:
//     score'(t) = score(t) - Diversity * (count of token t already chosen by
//                                         the earlier groups 0..g-1 this step)
// so later groups are pushed away from tokens the earlier groups already took,
// giving a diverse set of completions instead of B near-duplicates.
// DEGRADE-TO-BEAM invariant: NumGroups=1 (a single group) with Diversity=0 is
// BIT-FOR-BIT the ordinary DecodeBeamSearchAll(NN,Prompt,MaxLen,BeamWidth,..);
// Diversity=0 with any NumGroups removes the penalty (groups then differ only
// through the per-group width split). Returns the whole final ranked beam
// (finished + surviving), sorted best-first, exactly like DecodeBeamSearchAll.
//   NumGroups : G, the number of diversity groups (clamped to [1, BeamWidth]).
//   Diversity : lambda >= 0, the per-collision Hamming penalty (0 = none).
// Coded by Claude (AI).
function DecodeDiverseBeamSearchAll(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer; NumGroups: integer;
  Diversity: TNeuralFloat;
  LengthPenalty: TNeuralFloat): TNNetDecodeResultArray;

// Single-best diverse beam search: the highest-Score result of
// DecodeDiverseBeamSearchAll (same relation as DecodeBeamSearch to
// DecodeBeamSearchAll). Coded by Claude (AI).
function DecodeDiverseBeamSearch(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer; NumGroups: integer;
  Diversity: TNeuralFloat;
  LengthPenalty: TNeuralFloat): TNNetDecodeResult;

// CONSTRAINED beam search with FORCE-WORDS (force_words_ids; Anderson et al.
// 2017 constrained beam search / HF PhrasalConstraint banking). Guarantees
// that EVERY one of the required phrases in ForceTokens APPEARS somewhere in
// the generated output (a phrase is a token sequence; here token id =
// character code, so each phrase is a string). Unlike TNNetTokenConstraint
// (which constrains a PREFIX / per-step allowed set) this forces phrases to
// occur ANYWHERE in the completion, even when an unconstrained beam would
// never emit them.
// V1 GUARANTEE ("force completion before EOS"): each hypothesis tracks its
// progress through every required phrase (how many leading characters of each
// phrase it has emitted as a contiguous run). A beam may only emit EOS / be
// counted finished once ALL phrases have been fully emitted; while phrases
// remain unmet, EOS is blocked and the beam is additionally expanded with the
// next needed phrase character so a satisfying continuation is always present
// in the candidate pool. The standard length-penalised beam ranking then picks
// the best satisfying completion. With ForceTokens empty the routine is
// BIT-FOR-BIT DecodeBeamSearchAll.
//   ForceTokens : the required phrases (strings); empty = ordinary beam search.
// Returns the whole final ranked beam, sorted best-first.
// Coded by Claude (AI).
function DecodeConstrainedBeamSearchAll(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer;
  const ForceTokens: array of string;
  LengthPenalty: TNeuralFloat): TNNetDecodeResultArray;

// Single-best constrained beam search (highest-Score result of
// DecodeConstrainedBeamSearchAll). Coded by Claude (AI).
function DecodeConstrainedBeamSearch(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer;
  const ForceTokens: array of string;
  LengthPenalty: TNeuralFloat): TNNetDecodeResult;

// CONTRASTIVE SEARCH decoding (Su et al. 2022, "A Contrastive Framework for
// Neural Text Generation"; the transformers `penalty_alpha` decoder). Each
// step re-ranks the TopK most probable next-token candidates by
//   score(v) = (1 - PenaltyAlpha) * p(v)
//            - PenaltyAlpha * max_{j<t} cos_sim( h_v , h_j )
// where p(v) is the model probability of candidate v, h_v is the LAST hidden
// state (the input to the final projection / softmax layer) the model produces
// when v is appended, and {h_j} are the hidden states of all previously
// processed tokens (the "degeneration penalty" context). The candidate with
// the highest score is emitted; this favours fluent continuations while
// penalising tokens whose representation collapses onto the existing context
// (the cause of greedy degeneration / repetition).
// NN may end in logits (p is their softmax over the full vocabulary) or in a
// probability layer such as TNNetSoftMax (p is its row divided by the row sum).
//   MaxLen       : maximum number of generated tokens (excludes the prompt).
//   TopK         : candidate-set size (Su et al. use 4..8); TopK<=1 is greedy.
//   PenaltyAlpha : the degeneration penalty in [0,1]. PenaltyAlpha=0 degrades
//                  EXACTLY to greedy argmax over the SAME TopK candidates
//                  (i.e. plain greedy argmax, since the top-prob candidate is
//                  always in the TopK set). PenaltyAlpha=1 ranks purely by the
//                  similarity penalty.
// Char-level, same forward-pass / encoding convention as DecodeGreedy (token
// id = character code). The hidden state is read from the layer feeding the
// final projection via an extra forward of each candidate continuation; no
// KV-cache is used (v1, mirrors the char-level DecodeGreedy re-encode loop).
// Coded by Claude (AI).
function DecodeContrastiveSearch(NN: TNNet; const Prompt: string;
  MaxLen: integer; TopK: integer; PenaltyAlpha: TNeuralFloat;
  const StopStrings: array of string): TNNetDecodeResult;

// TOKEN-LEVEL / KV-CACHE CONTRASTIVE SEARCH (follow-up to the char-level v1
// above), driven by a TNNetStreamingDecoder session instead of re-encoding the
// whole context each step. Identical scoring to v1:
//   score(v) = (1 - PenaltyAlpha) * p(v)
//            - PenaltyAlpha * max_{j<t} cos_sim( h_v , h_j )
// but the per-step cost is paid with the session's KV cache, not a full
// re-encode:
//   * The next-token distribution p(.) is the output row of the LAST COMMITTED
//     streamed step (one width-1 forward over the cached past), so there is NO
//     re-encode of the growing context.
//   * Each top-k candidate's hidden state h_v is read via the fork/rollback
//     primitive: StepForward([v]) appends v's K/V to the cache, HiddenState()
//     reads the resulting last-hidden-state, then TruncateTo(committedLen)
//     rolls the cache back. Candidates are thus evaluated AGAINST the cached
//     state - no full re-encode per candidate. (One width-1 forward per
//     candidate is INHERENT to contrastive search: h_v depends on v as the
//     model input; HF batches the same k forwards. v1 additionally paid a full
//     O(context) re-encode for each, which this variant removes.)
//   * The chosen token is committed with a single StepForward, advancing the
//     cache by one - no separate "commit" re-encode.
// DEGRADE-TO-GREEDY invariant (matches v1): PenaltyAlpha<=0 skips every
// candidate forward and emits the top-probability token, BIT-FOR-BIT the
// streamed greedy argmax (GenerateTokensStreamed with a nil sampler) on the
// same session.
//
// CONTRACT. Session is a WIDTH-1 twin of the trained causal next-token net
// (built and weight-copied by the caller, exactly as for GenerateTokensStreamed
// - see the TNNetStreamingDecoder header). PromptTokens[0..PromptLen-1] is the
// prompt; the function Reset()s the session, prefills the prompt, then decodes
// up to MaxNewTokens tokens (or until an EOS token < 2 / a StopSequences match,
// trimmed like the streamed greedy loop). MaxTotalLen must not exceed the
// session's cache budget. The generated token ids are written into Tokens
// (resized if needed); the return value is the final committed length.
// The net may end in logits or a probability layer, as for v1. On return
// Session.Output() holds no defined row (the routine overwrites it in place).
// Coded by Claude (AI).
function DecodeContrastiveSearchStreamed(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens, MaxTotalLen,
  TopK: integer; PenaltyAlpha: TNeuralFloat;
  const StopSequences: TNNetTokenSequences): integer;

// DoLa DECODING (Decoding by Contrasting Layers, Chuang et al. 2023; the
// transformers `generate(dola_layers=...)` path). Improves FACTUALITY (NOT
// speed - distinct from early-exit, and distinct from contrastive SEARCH which
// contrasts against context tokens: DoLa contrasts LAYERS). At each step the
// FINAL distribution p_final is contrasted against a PREMATURE-layer
// distribution p_premature, both read through the SAME LM head:
//   1. A full forward gives p_final (the mature distribution).
//   2. The "logits at layer k" splice (the frozen-body idiom from
//      TNNet.LogitLensReport) takes each candidate premature layer's activation,
//      copies it into the head-input slot, and recomputes ONLY the head
//      sub-stack -> p_premature for that layer.
//   3. The premature layer is chosen PER STEP as the one whose distribution has
//      the MAXIMUM Jensen-Shannon divergence from p_final, over the fixed
//      candidate-layer bucket (v1: every earlier layer whose Output.Size matches
//      the head-input size; HeadInIdx itself is excluded - contrasting against
//      itself is a no-op).
//   4. The next token is argmax over the ADAPTIVE head-candidate set
//      V_head = { t : p_final[t] >= Alpha * max_j p_final[j] } of the contrast
//      score  log p_final[t] - log p_premature[t]  (tokens outside V_head are
//      masked out, exactly as in the paper's APC step).
// DEGRADE-TO-GREEDY invariant: Alpha <= 0 (or an EMPTY candidate-layer bucket,
// e.g. a net with no lens-compatible earlier layer) disables the contrast and
// reproduces plain greedy argmax BIT-FOR-BIT (the same net's DecodeGreedy).
//   MaxLen        : maximum number of generated tokens (excludes the prompt).
//   Alpha         : head-set fraction in [0,1]; the paper uses ~0.1. Alpha<=0
//                   degrades exactly to greedy. Alpha=1 keeps only the
//                   final-argmax token (also greedy, but via the contrast path).
//   HeadStartIdx  : first layer of the LM head sub-stack; -1 auto-detects it as
//                   the last trainable layer (same heuristic as LogitLensReport).
// Char-level, same forward-pass / encoding convention as DecodeGreedy /
// DecodeContrastiveSearch (token id = character code); no KV-cache (v1).
// Coded by Claude (AI).
function DecodeDoLa(NN: TNNet; const Prompt: string;
  MaxLen: integer; Alpha: TNeuralFloat;
  const StopStrings: array of string;
  HeadStartIdx: integer = -1): TNNetDecodeResult; overload;

// DoLa with explicit DoLa-low / DoLa-high candidate-layer bucket selection
// (the paper's dynamic premature-layer pools). Bucket=dlbFull is identical to
// the call above. dlbLow restricts the per-step max-JS premature-layer search
// to the SHALLOW half of the lens-compatible layers, dlbHigh to the DEEP half;
// an empty resulting bucket degrades to greedy exactly as Alpha<=0 does.
// Coded by Claude (AI).
function DecodeDoLa(NN: TNNet; const Prompt: string;
  MaxLen: integer; Alpha: TNeuralFloat;
  const StopStrings: array of string;
  Bucket: TDoLaLayerBucket;
  HeadStartIdx: integer = -1): TNNetDecodeResult; overload;

// SELF-SPECULATIVE EARLY-EXIT (LayerSkip / CALM) GREEDY decode. The model is
// its OWN draft model - NO second checkpoint, NO separate prediction head:
//   1. A full forward gives the mature distribution p_final.
//   2. The "logits at layer k" splice (the frozen-body LogitLens idiom, the
//      same one DecodeDoLa uses) snapshots the INTERMEDIATE exit layer's
//      activation, copies it into the LM-head input slot, and recomputes ONLY
//      the head sub-stack -> p_exit, the EARLY draft distribution.
//   3. If the early exit is confident (max p_exit >= Confidence) it DRAFTS
//      argmax(p_exit); that draft is VERIFIED against the full-depth argmax
//      (exact-greedy verify, exactly as examples/SpeculativeDecoding does for a
//      separate draft net). The EMITTED token is ALWAYS the full-depth argmax,
//      so on agreement the costly tail layers were "skippable" and on
//      disagreement we fall back to full depth. Either way the output is
//      identical to plain greedy - the early exit only changes the ACCEPT
//      counters (a cached decoder turns accepts into saved tail-layer work).
// CORRECTNESS: the accepted greedy sequence equals DecodeGreedy BIT-FOR-BIT;
// Confidence only steers how often the draft is consulted, never the output.
//   MaxLen     : maximum generated tokens (excludes the prompt).
//   ExitLayer  : the intermediate exit layer index (its Output is spliced into
//                the head input). Must be < the head-input layer. -1 auto-picks
//                the midpoint between the input and the head input.
//   Confidence : early-exit confidence threshold in [0,1]; the draft is
//                proposed only when max p_exit >= Confidence (LayerSkip/CALM
//                static gate). Confidence > 1 disables drafting (pure greedy,
//                still bit-identical). Default 0 = always draft.
//   HeadStartIdx: first layer of the LM-head sub-stack; -1 auto-detects it as
//                 the last trainable layer (same heuristic as DecodeDoLa).
// The out Stats record reports accept/reject counts and acceptance rate.
// Char-level, same forward / encoding convention as DecodeGreedy; no KV-cache
// (v1; the per-token-adaptive exit + cached tail-skip is the open follow-up).
// Coded by Claude (AI).
function DecodeEarlyExitSelfSpeculative(NN: TNNet; const Prompt: string;
  MaxLen: integer; out Stats: TNNetEarlyExitStats;
  const StopStrings: array of string;
  ExitLayer: integer = -1; Confidence: TNeuralFloat = 0.0;
  HeadStartIdx: integer = -1): TNNetDecodeResult; overload;

// Convenience overload without the Stats out-param (counters discarded).
// Coded by Claude (AI).
function DecodeEarlyExitSelfSpeculative(NN: TNNet; const Prompt: string;
  MaxLen: integer;
  ExitLayer: integer = -1; Confidence: TNeuralFloat = 0.0;
  HeadStartIdx: integer = -1): TNNetDecodeResult; overload;

// SAMPLED char-level decode: the stochastic sibling of DecodeGreedy. Each step
// draws the next token from the softmax row via Sampler.GetToken (Sampler = nil
// -> greedy argmax, bit-identical to DecodeGreedy). Stop strings are trimmed as
// in DecodeGreedy. Result.SumLogProb sums the chosen tokens' log-probs so the
// completion is directly rerankable (the Best-of-N building block). The caller
// seeds the RNG (RandSeed) for reproducibility. Coded by Claude (AI).
function DecodeSampled(NN: TNNet; const Prompt: string; MaxLen: integer;
  Sampler: TNNetSamplerBase;
  const StopStrings: array of string): TNNetDecodeResult;

// BEST-OF-N reranking (the canonical test-time-compute baseline). Draws N
// sampled completions (DecodeSampled with the given Sampler; the caller seeds
// RandSeed) and returns the single best.
//   * Default ranking is by LENGTH-NORMALIZED sequence log-prob:
//       Score = SumLogProb / LengthPenaltyDenominator(Length(Text), LengthPenalty)
//     (LengthPenalty=0 -> raw sum-log-prob; >0 lifts longer completions, Wu et
//     al.). Each returned candidate carries this Score.
//   * When Scorer <> nil the EXTERNAL scorer decides instead: the candidate
//     with the maximum Scorer(Prompt, Text) is returned (the Bradley-Terry
//     reward-model consumer). Score is overwritten with the scorer's value.
// N < 1 is clamped to 1; ties keep the FIRST (lowest-index) candidate.
// Coded by Claude (AI).
function DecodeBestOfN(NN: TNNet; const Prompt: string; MaxLen, N: integer;
  Sampler: TNNetSamplerBase; LengthPenalty: TNeuralFloat;
  const StopStrings: array of string;
  Scorer: TNNetSequenceScorer = nil): TNNetDecodeResult;

// Like DecodeBestOfN but returns ALL N candidates (in draw order, unsorted), so
// callers can inspect/rerank them externally. Each carries its length-normalized
// Score (or, when Scorer<>nil, the scorer value). Coded by Claude (AI).
function SampleNCompletions(NN: TNNet; const Prompt: string; MaxLen, N: integer;
  Sampler: TNNetSamplerBase; LengthPenalty: TNeuralFloat;
  const StopStrings: array of string;
  Scorer: TNNetSequenceScorer = nil): TNNetDecodeResultArray;

// SELF-CONSISTENCY (Wang et al. 2022): draw N sampled completions, extract each
// one's ANSWER via Extract, and return the MODAL (majority-vote) answer string.
// Ties are broken toward the answer that FIRST reached the winning count (the
// earliest-drawn modal answer). Candidates whose extracted answer is empty are
// ignored; if none yields an answer the empty string is returned. The caller
// seeds RandSeed. Coded by Claude (AI).
function DecodeSelfConsistency(NN: TNNet; const Prompt: string; MaxLen, N: integer;
  Sampler: TNNetSamplerBase; Extract: TNNetAnswerExtractor;
  const StopStrings: array of string): string;

// PROMPT-LOOKUP / N-GRAM SPECULATIVE DECODING (Saxena 2023, "prompt lookup
// decoding"; the transformers `prompt_lookup_num_tokens` path). A TRAINING-FREE,
// NO-second-model speculative decode: the draft of the next few tokens is
// produced by a pure STRING LOOKUP instead of a draft network.
//   * Each step, the last MatchLen characters of the running context (prompt +
//     text generated so far) are matched against EARLIER occurrences of that
//     same MatchLen-gram in the context. The MOST RECENT earlier occurrence is
//     preferred; the NumDraft characters that FOLLOWED that occurrence become
//     the speculative draft.
//   * The draft is then VERIFIED against the model with the same width-K greedy
//     verify rule used by speculative decoding: walking the draft left-to-right,
//     a drafted character is ACCEPTED iff it equals the model's greedy argmax at
//     that position; the first mismatch (or draft exhaustion) ends the window.
//     The model's own argmax at the first rejected position is then emitted, so
//     EVERY emitted character is exactly the greedy argmax - acceptance is a
//     SPEEDUP, never a quality change.
//   * DEGRADE-TO-GREEDY GUARANTEE: when no MatchLen-gram match is found (or the
//     whole draft is rejected) exactly one token is emitted, identical to plain
//     DecodeGreedy. The full output is therefore BIT-FOR-BIT DecodeGreedy on the
//     same net for any MatchLen / NumDraft (only the number of forward passes
//     differs). This is the standout win for repetition-heavy NLP (RAG,
//     summarization, "quote the passage").
//   MaxLen   : maximum number of generated tokens (excludes the prompt).
//   MatchLen : length of the suffix n-gram matched into the context (>=1).
//   NumDraft : how many following characters to copy as the draft (>=1).
// Char-level, same forward-pass / encoding convention as DecodeGreedy (token id
// = character code); no KV-cache (v1, re-encode loop), so the verify window is
// checked one prefix at a time - the lookup itself is free. Coded by Claude (AI).
function DecodePromptLookup(NN: TNNet; const Prompt: string;
  MaxLen: integer; MatchLen: integer; NumDraft: integer;
  const StopStrings: array of string): TNNetDecodeResult;

// ---------------------------------------------------------------------------
// CTC DECODE: turn a (T,1,vocab) per-frame score volume (logits, log-probs or
// probabilities - argmax/beam ranking is invariant to a monotone transform of
// the score, and the beam search below works in either log- or probability-
// space) into a label sequence, applying the CTC collapse rule (merge adjacent
// repeats, then drop blanks). The blank index defaults to vocab-1 (Blank < 0),
// matching TNNetCTCLoss.
//
// DecodeCTCGreedy: argmax per frame, then collapse repeats and drop blank -
// the O(T*vocab) best-path approximation (exact when one alignment dominates).
//
// DecodeCTCBeamSearch: prefix beam search (Graves & Jaitly 2014 / Hannun 2017)
// that sums the probability mass of all alignments collapsing to the same
// prefix; BeamWidth prefixes are kept per frame. The input is treated as
// LOG-probabilities when LogInput is true, else probabilities. More accurate
// than greedy when several alignments compete; returns the single best prefix.
function DecodeCTCGreedy(Scores: TNNetVolume; Blank: integer = -1): TNeuralIntegerArray;
function DecodeCTCBeamSearch(Scores: TNNetVolume; BeamWidth: integer;
  Blank: integer = -1; LogInput: boolean = true): TNeuralIntegerArray;

// ---------------------------------------------------------------------------
// STREAMED GENERATION: the KV-cache / SSM-state counterpart of neuraldatasets'
// GenerateStringFromCasualNN, driven by a TNNetStreamingDecoder session.
//
// CONTRACT (what the CALLER does, once):
//   1. Build a WIDTH-1 twin of the trained causal next-token net (same Build*
//      function at input width 1 - every parameter shape in a streamable
//      model is sequence-length independent).
//   2. Twin.CopyWeights(TrainedNet) - exact layer-by-layer copy.
//   3. Session := TNNetStreamingDecoder.Create(Twin, MaxTotalLen) (the cache
//      budget must cover the longest sequence ever generated).
// The routines below then NEVER re-encode the prefix: Reset() starts the
// sequence, the prompt is prefilled token-at-a-time (width-1 StepForward,
// each token at its absolute position), and every generated token costs ONE
// width-1 forward - O(cache) per token for attention (one query row over the
// cached K/V), O(1) per token for an SSM - instead of the full O(prefix)
// re-encode GenerateStringFromCasualNN pays per token.
//
// EXACTNESS. Per the TNNetStreamingDecoder header: streamed decode equals the
// full forward exactly when every layer is either per-token (embedding,
// pointwise convs, TNNetDyT) or a collected streamable mixer (SDPA KV cache,
// DiagonalSSM state, RoPE offsets). With that, greedy streamed generation is
// token-for-token identical to a full-re-encode greedy loop.
//
// INPUT ENCODING. The width-1 net must take RAW TOKEN IDS (a (1,1,1) input
// feeding a TNNetEmbedding) - the same csNeuralEncodingMethodInt convention
// GenerateStringFromCasualNN defaults to. One-hot front-ends are not
// supported here (v1).
//
// TOKEN-LEVEL CORE. Tokens[0..PromptLen-1] hold the prompt ids; the array is
// grown as needed and generated ids are appended in place. Per the
// established prefill-then-step idiom, tokens 0..PromptLen-2 are prefilled
// and the LAST prompt token is the first decode step's input (its output row
// predicts the first new token). Greedy argmax when Sampler is nil, otherwise
// Sampler.GetTokenOnPixel over the step's single output row (the model should
// end in a softmax when using stochastic samplers - same caveat as
// GenerateStringFromCasualNN). Generation stops after MaxNewTokens tokens,
// when the total length reaches MaxTotalLen, or when an end-of-sequence token
// is produced (the "NextTokenInt < 2" rule used across the codebase; the EOS
// token IS stored and counted, mirroring GenerateStringFromCasualNN).
// Returns the new TOTAL token count (prompt + generated, EOS included).
// The session must be width-1 (v1); an EArgumentException is raised
// otherwise, and when PromptLen < 1.
// Coded by Claude (AI).
function GenerateTokensStreamed(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens,
  MaxTotalLen: integer; Sampler: TNNetSamplerBase = nil): integer; overload;

// GenerateTokensStreamed with MODERN SAMPLING CONTROLS. Same contract as the
// overload above plus:
//  - Penalty (may be nil): a TNNetTokenHistoryPenalty applied to the step's
//    POST-SOFTMAX probability row via ApplyToProbabilities BEFORE the
//    sampler/argmax reads it. The routine resets the penalty history,
//    registers the prompt tokens (the whole context is penalized, the usual
//    convention), then registers every emitted token.
//  - StopSequences (may be nil/empty): token-id sequences; as soon as the
//    tail of the GENERATED region (never spanning into the prompt) equals an
//    entry, generation stops and the matched tokens are TRIMMED from the
//    returned length. When several entries match, the longest is trimmed.
// Penalty=nil with empty StopSequences is bit-for-bit the plain overload
// (which delegates here).
function GenerateTokensStreamed(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens,
  MaxTotalLen: integer; Sampler: TNNetSamplerBase;
  Penalty: TNNetTokenHistoryPenalty;
  const StopSequences: TNNetTokenSequences): integer; overload;

// GenerateTokensStreamed with CONSTRAINED DECODING. Same contract as the
// overload above plus:
//  - Constraint (may be nil): a TNNetTokenConstraint applied to the step's
//    POST-SOFTMAX probability row via MaskAllowed AFTER the penalty and
//    BEFORE the sampler/argmax reads it. The routine calls
//    Constraint.Reset(prompt tokens) once, then Constraint.Commit(token)
//    after every emitted token (EOS included) so stateful grammars advance.
//    See TNNetTokenConstraint for the all-masked fallback policy.
// Constraint = nil is bit-for-bit the overload above (which delegates here).
function GenerateTokensStreamed(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens,
  MaxTotalLen: integer; Sampler: TNNetSamplerBase;
  Penalty: TNNetTokenHistoryPenalty;
  const StopSequences: TNNetTokenSequences;
  Constraint: TNNetTokenConstraint): integer; overload;

// STRING-LEVEL WRAPPER mirroring GenerateStringFromCasualNN's shape
// (dict/tokenizer + prompt + optional sampler; TNeuralTokenizer is a
// TStringListInt subclass with virtual Tokenize/DeTokenize, so both word-dict
// and BPE-tokenizer callers pass the same parameter type). Tokenizes the
// prompt with Dict.Tokenize, runs GenerateTokensStreamed and detokenizes the
// continuation appended to InputString. For display the continuation stops at
// the first special token (< 2), and words are joined with a space only when
// Dict.TokenizerHasSeparator (word-level dicts) - byte-pair vocabularies
// concatenate directly, matching GenerateStringFromCasualNN.
// Coded by Claude (AI).
function GenerateStringStreamed(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string; MaxNewTokens, MaxTotalLen: integer;
  oSampler: TNNetSamplerBase = nil): string; overload;

// GenerateStringStreamed with MODERN SAMPLING CONTROLS. Same contract as the
// overload above plus:
//  - Penalty (may be nil): forwarded to the token core (probability-domain
//    application; see GenerateTokensStreamed).
//  - StopStrings (may be empty): each entry is tokenized with Dict.Tokenize
//    and passed to the token core for EARLY TERMINATION; additionally the
//    detokenized continuation is scanned for the earliest occurrence of any
//    stop string and truncated there - a safety net for vocabularies where
//    the stop text can be emitted across different token boundaries. The
//    stop text never appears in the returned string.
// Penalty=nil with empty StopStrings is bit-for-bit the plain overload
// (which delegates here).
function GenerateStringStreamed(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string; MaxNewTokens, MaxTotalLen: integer;
  oSampler: TNNetSamplerBase; Penalty: TNNetTokenHistoryPenalty;
  const StopStrings: array of string): string; overload;

// GenerateStringStreamed with CONSTRAINED DECODING: forwards Constraint (may
// be nil) to the token core (see GenerateTokensStreamed). Constraint = nil is
// bit-for-bit the overload above (which delegates here).
function GenerateStringStreamed(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string; MaxNewTokens, MaxTotalLen: integer;
  oSampler: TNNetSamplerBase; Penalty: TNNetTokenHistoryPenalty;
  const StopStrings: array of string;
  Constraint: TNNetTokenConstraint): string; overload;

// GenerateTokensStreamed with a TEMPERATURE knob - the causal-LM counterpart
// of DecodeSeq2SeqSampled's Temperature argument, with the same clamp
// (>= csDecodeMinTemperature) and the same Temperature -> 0 greedy
// degeneration. The streamed row holds POST-SOFTMAX probabilities, so the
// temperature is applied in the probability domain (p^(1/T), renormalized -
// the exact image of dividing the logits by T; see
// TNNetTemperatureProcessor). Pipeline order: Penalty -> Temperature ->
// Constraint -> Sampler. Temperature = 1.0 is bit-for-bit the overload above.
function GenerateTokensStreamed(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens,
  MaxTotalLen: integer; Sampler: TNNetSamplerBase;
  Penalty: TNNetTokenHistoryPenalty;
  const StopSequences: TNNetTokenSequences;
  Constraint: TNNetTokenConstraint;
  Temperature: TNeuralFloat): integer; overload;

// GenerateStringStreamed with a TEMPERATURE knob: forwards Temperature to the
// token core (see the GenerateTokensStreamed temperature overload).
// Temperature = 1.0 is bit-for-bit the overload above.
function GenerateStringStreamed(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string; MaxNewTokens, MaxTotalLen: integer;
  oSampler: TNNetSamplerBase; Penalty: TNNetTokenHistoryPenalty;
  const StopStrings: array of string;
  Constraint: TNNetTokenConstraint;
  Temperature: TNeuralFloat): string; overload;

// THE CHAIN-DRIVEN STREAMED CORE every GenerateTokensStreamed overload above
// delegates to (so a nil/empty chain is bit-for-bit the plain path by
// construction). Processors (may be nil; pass a TNNetLogitsProcessorChain
// for several) transforms each step's POST-SOFTMAX probability row IN ORDER
// before the sampler/argmax reads it; it must declare ExpectsProbabilities
// (EArgumentException otherwise). Reset(prompt) is called once and
// Commit(token) after every emitted token. EOSTokens lists the terminating
// token ids; EMPTY = the codebase default "token < 2" rule (the emitted EOS
// is stored and counted either way). Other arguments as in the overloads
// above.
// Coded by Claude (AI).
function GenerateTokensStreamedWithProcessors(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens,
  MaxTotalLen: integer; Sampler: TNNetSamplerBase;
  Processors: TNNetLogitsProcessor;
  const StopSequences: TNNetTokenSequences;
  const EOSTokens: TNeuralIntegerArray): integer;

// STRING-LEVEL chain-driven core (the GenerateStringStreamed counterpart of
// GenerateTokensStreamedWithProcessors, and the core every string overload
// delegates to). StopStrings are tokenized for early termination plus the
// string-level truncation safety net; ExtraStopSequences (may be nil) are
// token-id stop sequences appended to the tokenized stop strings; EOSTokens
// as in the token core (also bounds the displayed continuation).
// Coded by Claude (AI).
function GenerateStringStreamedWithProcessors(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string; MaxNewTokens, MaxTotalLen: integer;
  oSampler: TNNetSamplerBase; Processors: TNNetLogitsProcessor;
  const StopStrings: array of string;
  const ExtraStopSequences: TNNetTokenSequences;
  const EOSTokens: TNeuralIntegerArray;
  TokenHealing: boolean = false): string;

// TOKEN HEALING SET-UP for the token-level routines: when healing applies,
// returns a one-shot TNNetTokenHealingConstraint allowing exactly the
// vocabulary entries whose text has the LAST prompt token's text as a
// PREFIX (the dropped token itself included), decrements PromptLen (the
// dropped token stays in Tokens and is simply overwritten by the first
// generated token) and reports the dropped id in DroppedToken. Returns nil
// - and leaves PromptLen untouched - when healing is not applicable:
// PromptLen < 2 (healing would empty the prompt), the last id is outside
// the dict, its text is empty, or NO vocabulary entry STRICTLY extends it
// (the healed run would provably equal the unhealed one). Pass the
// constraint to any Constraint-accepting overload (the caller frees it).
// Linear vocab scan (v1) - fine for the dict sizes the streamed paths use.
//
// MULTI-TOKEN ROLLBACK (guidance-style, follow-up b): RollbackTokens backs
// up over the LAST N prompt tokens, not just one. The dropped tokens' texts
// are concatenated (left-to-right) into one boundary FRAGMENT, and the
// first generated token is constrained to vocabulary entries whose text has
// that whole fragment as a prefix. This heals boundary artifacts that SPAN
// merges (e.g. the trailing 2-3 tokens together form a surface a single
// longer vocab token would have produced). RollbackTokens is CLAMPED to
// PromptLen-1 (healing never empties the prompt). DroppedToken reports the
// FIRST dropped id (the one the first generated token overwrites); PromptLen
// is decremented by the effective rollback count. Default RollbackTokens=1
// reproduces the v1 single-token behavior bit-for-bit.
// Coded by Claude (AI).
function PrepareTokenHealing(Dict: TStringListInt;
  const Tokens: TNeuralIntegerArray; var PromptLen: integer;
  out DroppedToken: integer;
  RollbackTokens: integer = 1): TNNetTokenHealingConstraint; overload;

// TOKEN-HEALING SET-UP for a HuggingFace byte-level-BPE / metaspace /
// WordPiece tokenizer (follow-up a). Sibling of the TStringListInt overload:
// backs up over the last RollbackTokens prompt ids, rebuilds their combined
// boundary fragment via Tokenizer.DecodeToken, and constrains the first
// generated token to Tokenizer.PrefixScanVocab(fragment) - every vocab id
// whose STORED SURFACE extends the fragment, matched in the same surface
// space the vocab is stored in (so multi-byte UTF-8 / byte-alphabet
// boundaries scan correctly). Same nil-skip rules as the dict overload
// (PromptLen too short, empty fragment, no STRICT extension). Default
// RollbackTokens=1 = single-token healing. Caller frees the constraint.
// Coded by Claude (AI).
function PrepareTokenHealing(Tokenizer: TNeuralHFTokenizer;
  const Tokens: TNeuralIntegerArray; var PromptLen: integer;
  out DroppedToken: integer;
  RollbackTokens: integer = 1): TNNetTokenHealingConstraint; overload;

// A TGenerationConfig with every knob OFF: greedy (nil sampler),
// Temperature 1.0, no penalties/processors/constraint, no stop
// sequences/strings, default EOS rule, MaxTotalLen 0 (= prompt +
// MaxNewTokens). Driving generation with this config reproduces the plain
// GenerateTokensStreamed/GenerateStringStreamed paths bit-for-bit.
function DefaultGenerationConfig(MaxNewTokens: integer;
  MaxTotalLen: integer = 0): TGenerationConfig;

// CONFIG-DRIVEN GENERATION: assembles the pipeline described in
// TGenerationConfig (Penalty -> Temperature -> Processors -> Constraint ->
// Sampler) and runs the chain-driven streamed core. Equivalent to the
// hand-assembled GenerateTokensStreamed calls; see TGenerationConfig for
// ownership and defaults.
function GenerateTokensWithConfig(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen: integer;
  const Config: TGenerationConfig): integer;

// String-level config-driven generation (uses Config.StopStrings AND
// Config.StopSequences; otherwise as GenerateTokensWithConfig).
function GenerateStringWithConfig(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string;
  const Config: TGenerationConfig): string;

// CFG CONVENIENCE: derive the UNCONDITIONAL streaming twin automatically from
// a single (already WIDTH-1) trained net, so CFG callers do not hand-build a
// second branch. SourceWidth1Net must be the same width-1 net the conditional
// streaming loop drives (e.g. an imported inference model, or the twin built
// for the conditional TNNetStreamingDecoder). The function CLONES it through
// SaveToString -> LoadFromString (architecture AND weights survive the
// round-trip, and the width-1 input shape is preserved exactly), giving the
// CFG branch its OWN net with INDEPENDENT KV-cache / SSM state but the SAME
// trained weights - the conditional and unconditional branches must not share
// one cache. The clone is returned in TwinNet and wrapped in a fresh
// TNNetStreamingDecoder (cache budget MaxTotalLen) returned as the result.
//
// OWNERSHIP: the CALLER owns and frees BOTH the returned session AND TwinNet
// (free the session first). A TNNetCFGProcessor created with this session and
// OwnsSession=false leaves them for the caller; with OwnsSession=true the
// processor frees the session but NOT TwinNet (the session never owns its
// net), so the caller still frees TwinNet.
//
// A direct full-width->width-1 clone is intentionally NOT attempted: a TNNet
// cannot be reshaped to a different input width by a string round-trip (the
// saved structure carries the original width). Build the width-1 net once
// (the established Build*(1)+CopyWeights idiom) and pass it here.
// Coded by Claude (AI).
function MakeUnconditionalTwin(SourceWidth1Net: TNNet;
  MaxTotalLen: integer; out TwinNet: TNNet): TNNetStreamingDecoder;

// ---------------------------------------------------------------------------
// SEQ2SEQ (ENCODER-DECODER) GENERATION: the T5/BART-style counterpart of the
// decoder-only routines above, for the two-net pairs returned by
// BuildT5FromSafeTensors / BuildMarianFromSafeTensors (neuralpretrained):
//   - the ENCODER net maps (EncSeqLen,1,1) source token ids to
//     (EncSeqLen,1,d_model) hidden states;
//   - the DECODER net has TWO TNNetInput layers: Layers[0] takes the
//     (DecSeqLen,1,1) target token ids and a SECOND TNNetInput takes the
//     encoder hidden states, read by every block's cross-attention.
// The loop encodes the source ONCE, copies the hidden states into the
// decoder's second input ONCE (they are constant across decode steps), then
// autoregresses the target from StartTokenId (decoder_start_token_id):
// each step re-runs the FULL decoder forward on the growing prefix (no KV
// cache - the decoder was built at a FIXED DecSeqLen; positions past the
// prefix are padded with StartTokenId, which causal self-attention makes
// invisible to the rows actually read) and reads the LOGITS row at the last
// prefix position. Greedy takes the argmax; the sampled variant softmaxes
// the row at Temperature and draws with the usual TNNetSamplerBase family
// (TopK / TopP / MinP / Greedy).
//
// STOPPING. Generation stops when EOSTokenId is emitted (it IS appended to
// the result, mirroring GenerateTokensStreamed's EOS handling), after
// MaxNewTokens tokens, or when the decoder's build-time capacity DecSeqLen
// is exhausted (the last generated token then used every input slot).
// The returned array holds the GENERATED ids only - StartTokenId excluded.
//
// VALIDATION. Length(SourceTokens) must equal the encoder's build-time
// EncSeqLen, the encoder output must match the decoder's second-input size,
// and the decoder must actually have a second TNNetInput - violations raise
// EArgumentException. BEAM SEARCH: the existing DecodeBeamSearch is
// char-level/string-based and does not compose with the two-net token-id
// convention, so DecodeSeq2SeqBeamSearch / DecodeSeq2SeqBeamSearchAll below
// run their own TOKEN-ID candidate loop over the same encode-once /
// per-step-full-decoder-re-forward harness.
// Coded by Claude (AI).

// Returns the decoder net's SECOND TNNetInput - the encoder-hidden-states
// input of a BuildT5FromSafeTensors / BuildMarianFromSafeTensors decoder
// (same convention as neuralpretrained's T5EncoderStatesInput, duplicated
// here so neuraldecode does not depend on the importer unit). Raises
// EArgumentException when the net has no second TNNetInput.
function Seq2SeqEncoderStatesInput(DecoderNet: TNNet): TNNetLayer;

// Deterministic greedy argmax seq2seq decode (see the section header above).
function DecodeSeq2SeqGreedy(EncoderNet, DecoderNet: TNNet;
  const SourceTokens: array of integer;
  StartTokenId, EOSTokenId, MaxNewTokens: integer): TNeuralIntegerArray;

// KV-CACHE (O(1)-per-step) greedy decode for an AUDIO encoder-decoder whose
// encoder takes a RAW WAVEFORM volume (Moonshine), not token ids - so it
// cannot use DecodeSeq2SeqGreedy (which assumes a token-id encoder). The
// encoder runs ONCE; its hidden states are cached in the decoder's second
// TNNetInput (constant across every decode step, so the per-layer CROSS-
// attention re-reads them unchanged each step - there is nothing to grow). A
// TNNetStreamingDecoder session arms every SELF-attention SDPA's incremental
// KV cache and the partial-RoPE PositionOffset: the start token is prefilled
// at absolute position 0, then each generated token is fed ONE AT A TIME at
// its absolute position, appending only its K/V to the self-attn cache and
// reading the single next-token logit row. This turns the per-step cost from
// O(L) (re-run the whole StartTokenId-padded prefix) into O(1), so a length-L
// transcript is O(L) total instead of O(L^2).
//
// EXACTNESS: per the TNNetStreamingDecoder contract the streamed argmax is
// BIT-IDENTICAL to the full re-encode-the-prefix loop (DecodeSeq2SeqGreedy on
// a token-id encoder, or the manual loop the Moonshine example used to drive).
// Decode stops on EOSTokenId (appended and counted), at MaxNewTokens, or at
// the session's MaxCacheLen capacity. The encoder/decoder state-size match is
// validated (EArgumentException on mismatch). MaxNewTokens < 1 returns empty.
// Coded by Claude (AI).
function DecodeMoonshineGreedyCached(EncoderNet, DecoderNet: TNNet;
  Waveform: TNNetVolume;
  StartTokenId, EOSTokenId, MaxNewTokens: integer): TNeuralIntegerArray;

type
  // One generated token of a seq2seq decode; TokenCount includes this one.
  TNNetSeq2SeqTokenEvent = procedure(TokenId, TokenCount: integer) of object;

// KV-CACHE (O(1)-per-step) greedy decode driven by a PRE-COMPUTED encoder
// states volume and an ARBITRARY FORCED TOKEN PROLOGUE - the Whisper-style
// generalisation of DecodeMoonshineGreedyCached. The caller runs the encoder
// itself (e.g. a mel-spectrogram encoder over a raw audio volume) ONCE and
// passes the resulting hidden states in as EncoderStates; they are copied into
// the decoder's second TNNetInput, constant across every step (the per-layer
// CROSS-attention re-reads them unchanged - nothing to grow). Unlike
// DecodeSeq2SeqGreedy / DecodeMoonshineGreedyCached, which start from a single
// BOS, the decode is seeded by ForcedPrefix: an array of token ids fed verbatim
// (e.g. Whisper's <|startoftranscript|><|en|><|transcribe|><|notimestamps|>).
//
// The forced tokens are PREFILLED one at a time into the self-attention KV cache
// (advancing the absolute position and the partial-RoPE PositionOffset), then
// the model autoregresses greedily from the logits row produced by the LAST
// forced token. ForcedPrefix tokens are NOT included in the result (mirroring
// the StartTokenId-excluded convention of DecodeSeq2SeqGreedy); only the
// GENERATED ids are returned, with EOSTokenId appended and counted when emitted.
//
// EXACTNESS: per the TNNetStreamingDecoder contract the streamed argmax is
// BIT-IDENTICAL to the naive loop that re-runs the FULL decoder over the whole
// growing (ForcedPrefix ++ generated) prefix every step (no cache). The self-
// attention SDPA caches grow one token per step (O(1)), so a length-L transcript
// is O(L) total instead of O(L^2).
//
// DECODER SHAPE: the decoder's first TNNetInput (token ids) must be width 1
// (built with DecSeqLen=1) - the cache, not the input width, carries context.
// ForcedPrefix must be non-empty (it seeds the first logits row). The encoder
// states / decoder-second-input size match is validated; mismatches and an empty
// prefix raise EArgumentException. MaxNewTokens < 1 returns empty.
// A decoder with a learned position table stops at the table's last row; a
// ForcedPrefix longer than the table raises EArgumentException.
//
// SuppressedTokenId (-1 = none) is never generated (the pad token of Marian).
// OnToken runs after every generated token, EOSTokenId included; an exception
// it raises ends the decode and leaves DecoderNet ready for the next one.
// Coded by Claude (AI).
function DecodeSeq2SeqForcedPrefixCached(DecoderNet: TNNet;
  EncoderStates: TNNetVolume;
  const ForcedPrefix: array of integer;
  EOSTokenId, MaxNewTokens: integer; SuppressedTokenId: integer = -1;
  OnToken: TNNetSeq2SeqTokenEvent = nil): TNeuralIntegerArray;

// Stochastic seq2seq decode: the step's logits row is divided by Temperature
// (clamped to >= 1e-6; Temperature -> 0 degenerates to greedy argmax) and
// softmaxed, then Sampler draws from the resulting distribution. Sampler =
// nil is bit-for-bit DecodeSeq2SeqGreedy (which delegates here - argmax over
// logits is Temperature-invariant, so no softmax is computed on that path).
function DecodeSeq2SeqSampled(EncoderNet, DecoderNet: TNNet;
  const SourceTokens: array of integer;
  StartTokenId, EOSTokenId, MaxNewTokens: integer;
  Sampler: TNNetSamplerBase;
  Temperature: TNeuralFloat = 1.0): TNeuralIntegerArray;

// TOKEN-ID seq2seq BEAM SEARCH over the two-net convention above - the
// encoder-decoder counterpart of the char-level DecodeBeamSearch. Keeps
// BeamWidth partial target sequences ranked by length-penalised cumulative
// log-probability (Wu et al. 2016, see LengthPenaltyDenominator; the length
// is Length(Tokens), so an emitted EOS counts). Scoring is in LOG space:
// each step's logits row is converted to log-probs with a numerically-stable
// softmax + SafeLogProb, exactly the per-step distribution the greedy /
// sampled routines act on.
//
// The source is encoded ONCE (cached in the decoder's second TNNetInput,
// constant across all beams and steps); every step then re-runs the FULL
// decoder forward once PER LIVE BEAM on that beam's StartTokenId-padded
// prefix and expands it by every vocabulary token - O(BeamWidth * L) decoder
// forwards for L generated tokens.
//
// FINISHED POOL (same idiom as DecodeBeamSearchAll): a candidate that emits
// EOSTokenId moves to a finished pool (its EOS is INCLUDED in Tokens and its
// log-prob in SumLogProb) and is ranked there against still-growing beams;
// growth stops once BeamWidth finished beams all outscore every live beam,
// when MaxNewTokens tokens were generated, or when the decoder's build-time
// capacity DecSeqLen is exhausted (same caps as DecodeSeq2SeqGreedy). Any
// live beams remaining at the cap join the pool unfinished.
//
// BeamWidth = 1 with LengthPenalty = 0 follows exactly the greedy argmax
// path (log-softmax is monotone in the logits, ties resolve to the lowest
// token id like GetClassOnPixel), so it reproduces DecodeSeq2SeqGreedy
// whenever the greedy path's EOS-terminated beam outranks the shorter
// EOS-truncations collected along the way (raw sum-log-prob ranking is
// short-biased by construction - LengthPenalty exists to counter it).
//
// Validation matches DecodeSeq2SeqSampled (source length, encoder/decoder
// state-size match, second TNNetInput; violations raise EArgumentException).
// MaxNewTokens < 1 returns empty; BeamWidth < 1 is clamped to 1. Pure beam
// search - fully deterministic, no RNG anywhere.
// Coded by Claude (AI).

// Returns the single best (highest Score) beam's generated token ids -
// shaped like DecodeSeq2SeqGreedy's result (EOS included when emitted).
function DecodeSeq2SeqBeamSearch(EncoderNet, DecoderNet: TNNet;
  const SourceTokens: array of integer;
  StartTokenId, EOSTokenId, MaxNewTokens: integer;
  BeamWidth: integer; LengthPenalty: TNeuralFloat): TNeuralIntegerArray;

// Full seq2seq beam search returning the entire final ranked pool (finished
// + surviving live beams), sorted best-first by Score - the token-id
// counterpart of DecodeBeamSearchAll, so callers can inspect runners-up.
function DecodeSeq2SeqBeamSearchAll(EncoderNet, DecoderNet: TNNet;
  const SourceTokens: array of integer;
  StartTokenId, EOSTokenId, MaxNewTokens: integer;
  BeamWidth: integer; LengthPenalty: TNeuralFloat): TNNetTokenDecodeResultArray;

// ---------------------------------------------------------------------------
// NEEDLE-IN-A-HAYSTACK long-context eval harness.
//
// For each (ContextLengths[c], DepthFractions[d]) cell the harness:
//   1. builds Filler(ContextLengths[c]) characters of distractor text;
//   2. splices NeedleFact in at byte position round(DepthFraction*len) snapped
//      to a space boundary (depth 0 = very start, 1 = very end);
//   3. appends Question, yielding the probe Prompt;
//   4. calls Generate(Prompt) and records Hit := the output contains
//      NeedleAnswer (case-insensitive substring match);
// then renders a depth x length pass/fail grid plus an overall accuracy line.
//
// The callbacks carry an opaque Data pointer (e.g. a TNNet, a sampler, or a
// test stand-in's state) so no globals are needed. NeedleFact should embed the
// answer; NeedleAnswer is the token actually looked for in the output;
// Question is the retrieval prompt that triggers recall. Empty axis arrays
// yield an empty grid with Accuracy 0. Returns the full grid; .Report holds
// the rendered string (also the function-style overload's Result).
// Coded by Claude (AI).
function NeedleInHaystackReport(
  const ContextLengths: array of integer;
  const DepthFractions: array of TNeuralFloat;
  const NeedleFact, NeedleAnswer, Question: string;
  Filler: TNeedleFillerCallback;
  Generate: TNeedleGenerateCallback;
  Data: Pointer): TNeedleInHaystackResult; overload;

// Convenience overload that drives a real char-level TNNet through DecodeGreedy
// (MaxLen generated chars) and a built-in repeating-lorem filler. The needle
// answer match is the same case-insensitive substring test. This is the path
// used to evaluate RoPE-scaling / KV-cache-eviction on a TinyStories-scale
// char model the repo can run on CPU.
// Coded by Claude (AI).
function NeedleInHaystackReport(NN: TNNet;
  const ContextLengths: array of integer;
  const DepthFractions: array of TNeuralFloat;
  const NeedleFact, NeedleAnswer, Question: string;
  MaxLen: integer): TNeedleInHaystackResult; overload;

// ---------------------------------------------------------------------------
// JSON-SCHEMA -> GBNF compiler for structured / function-calling output.
//
// CompileJSONSchemaToGBNF turns a JSON Schema into a grammar for TNNetGrammar,
// so a model can write only JSON that the schema allows (see
// CreateJSONSchemaConstraint). JSONSchemaProblem tells whether the grammar
// holds a value to the whole schema: call it first for a schema from outside.
//
// SUPPORTED (JSONSchemaProblem returns ''):
//   - object: "properties" in declared order, "required", and
//     "additionalProperties" true or false. An absent "additionalProperties"
//     counts as false, unlike in JSON Schema. Other members come last.
//   - array: "items", "minItems", "maxItems".
//   - string / number / integer / boolean / null, and a list of types.
//   - "enum" and "const", with or without "type"; anyOf.
//   - "$ref" to "#/$defs/Name" or "#/definitions/Name", recursion included.
//   - "title", "description", "default", "examples", "$schema" and "$id" have
//     no effect. {} is any JSON value.
//
// A schema outside that list still compiles, but the grammar may allow more
// than the schema: oneOf counts as anyOf, "pattern" as the first [...] class of
// the regex, and an unknown keyword as absent. A cycle of "$ref" and "anyOf"
// alone gives a grammar that never ends: do not run it.
// Coded by Claude (AI).

const
  // Bounds of JSONSchemaProblem. Choices: the values of one "enum" or the
  // schemas of one "anyOf".
  csJSONSchemaMaxBytes = 16384;
  csJSONSchemaMaxProperties = 100;
  csJSONSchemaMaxDepth = 10;
  csJSONSchemaMaxItems = 100;
  csJSONSchemaMaxChoices = 100;
  // TNNetGrammarMachine bound for a schema from outside; JSONSchemaProblem lets
  // schemas through whose stacks would double with each nested object.
  csJSONSchemaMaxActiveCount = 1024;

  // GBNF rule "wide": one UTF-8 character above ASCII, C1 controls and
  // surrogates left out.
  csGBNFWideCharacterRules =
    'wide ::= "'#$C2'" ['#$A0'-'#$BF'] | ['#$C3'-'#$DF'] cont' +
    ' | "'#$E0'" ['#$A0'-'#$BF'] cont' +
    ' | ['#$E1'-'#$EC#$EE#$EF'] cont cont | "'#$ED'" ['#$80'-'#$9F'] cont' +
    ' | "'#$F0'" ['#$90'-'#$BF'] cont cont' +
    ' | ['#$F1'-'#$F3'] cont cont cont | "'#$F4'" ['#$80'-'#$8F'] cont cont'#10 +
    'cont ::= ['#$80'-'#$BF']'#10;
  // GBNF rules for RFC 8259 JSON without a root: "any" is a value. White space
  // and numbers are bounded, so neither can go on forever.
  csGBNFJSONRules =
    'any ::= object | array | string | number | boolean | null'#10 +
    'object ::= "{" ws (pair ("," ws pair)*)? "}"'#10 +
    'pair ::= string ws ":" ws any ws'#10 +
    'array ::= "[" ws (any ws ("," ws any ws)*)? "]"'#10 +
    'string ::= "\"" char* "\""'#10 +
    'char ::= [ !#-\[\]-~] | wide | "\\" escape'#10 +
    'escape ::= ["\\/bfnrt] | "u" [0-9a-fA-F]{4}'#10 +
    'number ::= integer ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,2})?'#10 +
    'integer ::= "-"? ("0" | [1-9] [0-9]{0,15})'#10 +
    'boolean ::= "true" | "false"'#10 +
    'null ::= "null"'#10 +
    'ws ::= [ \n]{0,16}'#10 + csGBNFWideCharacterRules;

// The first thing in SchemaJSON that CompileJSONSchemaToGBNF does not hold a
// value to, or a bound above, as a sentence with its path; '' when all is fine.
function JSONSchemaProblem(const SchemaJSON: string): string;

// The GBNF grammar of the compact or spaced JSON texts that SchemaJSON allows.
function CompileJSONSchemaToGBNF(const SchemaJSON: string): string;

// Convenience: compile SchemaJSON to GBNF and wrap it in a
// TNNetGrammarConstraint over Dict (token id -> Dict.DeTokenize(id), ids < 2
// special), matching the constraint's existing Create(GBNFText, Dict) ctor.
// Coded by Claude (AI).
function CreateJSONSchemaConstraint(const SchemaJSON: string;
  Dict: TStringListInt): TNNetGrammarConstraint;

implementation

uses
  Math, fpjson, pascoremath32;

// Forward declarations for helpers used before their definition.
function LMHeadInputLayer(NN: TNNet): TNNetLayer; forward;

function DecodeCTCGreedy(Scores: TNNetVolume; Blank: integer): TNeuralIntegerArray;
var
  NumT, Vocab, ti, ArgMax, Prev, Count, FrameBase: integer;
  NumTM1: integer;
begin
  NumT := Scores.SizeX;
  Vocab := Scores.Depth;
  NumTM1 := NumT - 1;
  if Blank < 0 then Blank := Vocab - 1;
  SetLength(Result, NumT);
  Count := 0;
  Prev := -1;
  // Rule #13/#18: the per-frame argmax is TNNetVolume.MaxPos, whose scalar
  // fallback is this scan element for element (strict >, so the first maximum
  // wins on both paths) and whose AVX2 path reduces the frame in vector steps.
  // The collapse-and-drop-blanks pass folds into the same loop, so no path
  // array is materialised.
  FrameBase := 0;   // #12: GetRawPos(ti, 0, 0) = ti * Vocab, carried by addition
  for ti := 0 to NumTM1 do
  begin
    TNNetVolume.MaxPos(Scores.GetRawPtr(FrameBase), Vocab, ArgMax);
    if (ArgMax <> Prev) and (ArgMax <> Blank) then
    begin
      Result[Count] := ArgMax;
      Inc(Count);
    end;
    Prev := ArgMax;
    Inc(FrameBase, Vocab);
  end;
  SetLength(Result, Count);
end;

// CTC prefix beam search.
//
// SLOT LAYOUT INSTEAD OF A PREFIX SEARCH. Every candidate a frame produces has
// one of exactly two shapes: beam bi's prefix unchanged (the blank and the
// repeat-last-symbol cases), or beam bi's prefix extended by one symbol k. So
// the candidate a contribution belongs to is addressable by arithmetic:
//   slot bi                          -> beam bi's prefix, unchanged
//   slot BeamCount + bi*Vocab + k    -> beam bi's prefix + [k]
// which removes the linear FindNext scan (and with it the O((BeamWidth*Vocab)^2)
// prefix comparisons per frame) from the hot loop entirely.
//
// THE ONE COLLISION. Two extension slots (bi,k) and (bj,k') denote the same
// prefix only if k = k' and prefix(bi) = prefix(bj); beam prefixes are pairwise
// distinct (see below), so that forces bi = bj. The remaining case is a beam bj
// whose prefix IS some beam bi's prefix plus one symbol (e.g. "a" and "ab" both
// alive): then extension slot (bi, lastsym(bj)) and unchanged slot bj denote the
// same prefix. That is resolved ONCE PER FRAME - ExtAlias redirects the
// extension slot onto the unchanged slot - so the unchanged slot is always the
// canonical one and distinct slots always denote distinct prefixes.
//
// Beam prefixes stay pairwise distinct by induction: the initial beam list is a
// single empty prefix, and each frame's beams are drawn from distinct canonical
// slots, which denote distinct prefixes by the argument above.
//
// ORDER IS PRESERVED EXACTLY. A candidate is appended when its canonical slot is
// first touched, and the traversal order over (bi, then k ascending) is the old
// insertion order, so the candidate list is in the same order and each slot
// accumulates its contributions in the same sequence - the pruning sort (whose
// ties are broken by position) therefore sees an identical list.
//
// NO PER-FRAME ALLOCATION (rule #17). The slot arrays, the candidate array and
// the two prefix buffers are sized once per call; prefixes live in a flat
// BeamWidth x (NumT+1) buffer, double-buffered so a frame reads the previous
// frame's prefixes while writing the new ones. Candidates carry only
// (parent beam, symbol), so the <= BeamWidth survivors of the prune are the only
// prefixes ever materialised.
function DecodeCTCBeamSearch(Scores: TNNetVolume; BeamWidth: integer;
  Blank: integer; LogInput: boolean): TNeuralIntegerArray;
const
  // Rolling prefix hash: only a prefilter for the once-per-frame alias search,
  // every hit is confirmed by CompareMem.
  csCTCHashMul = QWord(1000003);
type
  TCTCCand = record
    Parent: integer;  // beam index this candidate derives from
    Sym: integer;     // -1: that beam's prefix unchanged; >= 0: extended by Sym
    PB: double;       // probability prefix ends in blank
    PNB: double;      // probability prefix ends in a non-blank
  end;
var
  NumT, Vocab, ti, k, i, j, bi, bj, LastSym: integer;
  NumTM1, VocabM1, BeamsHi, IP1, ScoreBase: integer;
  SortLimit, NCand, NCandHi, BeamCount, NewCount, NewCountM1: integer;
  Stride, SlotCap, LiveSlots, ExtBase, ExtSlot, CSlot, c: integer;
  LP, LjM1, Sym, BaseI, BaseJ, PosJ: integer;
  Cand: array of TCTCCand;
  TmpCand: TCTCCand;
  SlotCand: array of integer;   // slot -> candidate index (-1: not yet created)
  ExtAlias: array of integer;   // extension slot -> aliased unchanged slot (-1: none)
  CurPref, NxtPref, TmpPref: array of integer;  // flat BeamWidth x Stride prefixes
  BeamLen, NewLen, TmpLen: array of integer;
  BeamPB, BeamPNB: array of double;
  BeamHash, BeamPHash, NewHash, NewPHash, TmpHash: array of QWord;
  // Current frame probabilities. Rule #25: every value stored here comes from
  // Scores.FData (Single) through NeuralExp (Single -> Single), so Single is
  // the exact element type - and it keeps the plain copy a Move. Each use is
  // <double accumulator> * Prob[k], where the Single operand widens exactly,
  // so the beam arithmetic is bit-identical. BeamPB/BeamPNB/Cand.PB/Cand.PNB
  // stay double: those accumulate products of probabilities across frames and
  // need the range.
  Prob: array of TNeuralFloat;
  // Each candidate's total probability, alongside Cand and kept in step with it
  // through the selection swaps: the pruning pass compares it O(NCand *
  // BeamWidth) times, so it is materialised once per frame instead of being
  // re-added out of the 24-byte records on every comparison.
  CandTot: array of double;
  BestIdx: integer;
  BestScore, TmpTot, Sum, AddV: double;
  BeamPBv, BeamPNBv, SumPBNB: double;
  PHashJ: QWord;
begin
  NumT := Scores.SizeX;
  Vocab := Scores.Depth;
  if Blank < 0 then Blank := Vocab - 1;
  if BeamWidth < 1 then BeamWidth := 1;
  NumTM1 := NumT - 1;
  VocabM1 := Vocab - 1;
  // A prefix grows by at most one symbol per frame, so NumT symbols is the
  // worst case; the extra slot keeps Stride >= 1 when NumT = 0.
  Stride := NumT + 1;
  SlotCap := BeamWidth * (Vocab + 1);
  SetLength(Prob, Vocab);
  SetLength(Cand, SlotCap);
  SetLength(CandTot, SlotCap);
  SetLength(SlotCand, SlotCap);
  SetLength(ExtAlias, SlotCap);
  SetLength(CurPref, BeamWidth * Stride);
  SetLength(NxtPref, BeamWidth * Stride);
  SetLength(BeamLen, BeamWidth);
  SetLength(NewLen, BeamWidth);
  SetLength(BeamPB, BeamWidth);
  SetLength(BeamPNB, BeamWidth);
  SetLength(BeamHash, BeamWidth);
  SetLength(BeamPHash, BeamWidth);
  SetLength(NewHash, BeamWidth);
  SetLength(NewPHash, BeamWidth);

  // Initial beam: empty prefix, all mass on "ends in blank".
  BeamCount := 1;
  BeamLen[0] := 0;
  BeamPB[0] := 1.0;
  BeamPNB[0] := 0.0;
  BeamHash[0] := 0;
  BeamPHash[0] := 0;

  for ti := 0 to NumTM1 do
  begin
    // Materialise this frame's probabilities (exp the log-probs if needed).
    // Rule #5: LogInput is invariant across the vocab loop (and the whole call),
    // so branch once outside instead of per element.
    ScoreBase := Scores.GetRawPos(ti, 0, 0);
    if LogInput then
      // Kept scalar on purpose: TNNetVolume.Exp's AVX2 polynomial is not
      // bit-identical to NeuralExp, and the reference-differential stress test
      // compares decoded LABEL SEQUENCES, which a rank flip between two nearly
      // tied beams would change.
      for k := 0 to VocabM1 do Prob[k] := NeuralExp(Scores.FData[ScoreBase + k])
    else
      // Rule #13/App. C: a contiguous same-type copy is a Move. (Guarded so a
      // depth-0 volume does not index an empty Prob, exactly as the loop it
      // replaces ran zero times.)
      if Vocab > 0 then
        Move(Scores.FData[ScoreBase], Prob[0], Vocab * csNeuralFloatSize);

    BeamsHi := BeamCount - 1;
    LiveSlots := BeamCount * (Vocab + 1);
    // Only the unchanged slots of SlotCand are ever read: an extension slot is
    // consulted through ExtAlias, which redirects it to an unchanged slot, and
    // an unaliased extension slot is always a fresh candidate. Conversely
    // ExtAlias is only read at extension slots, which start at BeamCount. So
    // each array is cleared over the range it is read from, not over all
    // BeamCount * (Vocab + 1) slots.
    FillDWord(SlotCand[0], BeamCount, DWord(-1));
    FillDWord(ExtAlias[BeamCount], LiveSlots - BeamCount, DWord(-1));

    // Alias pass, O(BeamCount^2): a beam bj whose prefix is beam bi's prefix
    // plus one symbol makes extension slot (bi, lastsym) an alias of unchanged
    // slot bj. Prefixes are pairwise distinct, so each bj has at most one such
    // bi and each (bi, sym) at most one such bj.
    for bj := 0 to BeamsHi do
    begin
      LjM1 := BeamLen[bj] - 1;
      if LjM1 < 0 then Continue;
      BaseJ := bj * Stride;
      Sym := CurPref[BaseJ + LjM1];
      PHashJ := BeamPHash[bj];   // #11: hash of bj's prefix minus its last symbol
      for bi := 0 to BeamsHi do
      begin
        if (bi <> bj) and (BeamLen[bi] = LjM1) and (BeamHash[bi] = PHashJ) then
        begin
          BaseI := bi * Stride;
          if (LjM1 = 0) or
             CompareMem(@CurPref[BaseI], @CurPref[BaseJ], LjM1 * csIntegerSize) then
          begin
            ExtAlias[BeamCount + bi * Vocab + Sym] := bj;
            Break;
          end;
        end;
      end;
    end;

    NCand := 0;
    for bi := 0 to BeamsHi do
    begin
      BeamPBv := BeamPB[bi];
      BeamPNBv := BeamPNB[bi];
      SumPBNB := BeamPBv + BeamPNBv;
      LP := BeamLen[bi];
      if LP > 0 then
        LastSym := CurPref[bi * Stride + LP - 1]
      else
        LastSym := -1;

      // 1) Add blank: prefix unchanged, accrues to PB. Slot bi is canonical for
      //    this prefix, but an earlier beam's extension may have created it.
      AddV := SumPBNB * Prob[Blank];
      c := SlotCand[bi];
      if c < 0 then
      begin
        c := NCand;
        Inc(NCand);
        SlotCand[bi] := c;
        Cand[c].Parent := bi;
        Cand[c].Sym := -1;
        Cand[c].PB := AddV;
        Cand[c].PNB := 0.0;
      end
      else
        Cand[c].PB := Cand[c].PB + AddV;

      // 2) Repeat the last symbol: prefix unchanged, accrues to PNB (only the
      //    non-blank-ending mass can repeat without inserting a separator).
      //    Slot bi exists by now - step 1 always touches it.
      if LastSym >= 0 then
        Cand[c].PNB := Cand[c].PNB + BeamPNBv * Prob[LastSym];

      // 3) Extend by each non-blank symbol k.
      ExtBase := BeamCount + bi * Vocab;
      for k := 0 to VocabM1 do
      begin
        if k = Blank then Continue;
        if k = LastSym then
          // Same as last: only blank-ending mass may extend (else it merges).
          AddV := BeamPBv * Prob[k]
        else
          AddV := SumPBNB * Prob[k];
        ExtSlot := ExtBase + k;
        CSlot := ExtAlias[ExtSlot];
        if CSlot < 0 then
        begin
          // No alias: this extension slot is its own canonical slot, and no
          // other (bi, k) pair addresses it, so it is always new - and nothing
          // reads SlotCand there, which is why it is not recorded.
          c := NCand;
          Inc(NCand);
          Cand[c].Parent := bi;
          Cand[c].Sym := k;
          Cand[c].PB := 0.0;
          Cand[c].PNB := AddV;
        end
        else
        begin
          c := SlotCand[CSlot];
          if c < 0 then
          begin
            c := NCand;
            Inc(NCand);
            SlotCand[CSlot] := c;
            Cand[c].Parent := CSlot;   // the aliased beam's own prefix
            Cand[c].Sym := -1;
            Cand[c].PB := 0.0;
            Cand[c].PNB := AddV;
          end
          else
            Cand[c].PNB := Cand[c].PNB + AddV;
        end;
      end;
    end;

    // Prune to BeamWidth by total probability. Sort descending by (PB+PNB) with
    // a selection sort (BeamWidth is small). Pass i fixes position i
    // permanently, so when the list is about to be truncated to BeamWidth the
    // passes beyond BeamWidth-1 only order records that are then discarded:
    // bound the outer loop (partial selection sort, O(N*BeamWidth) instead of
    // O(N^2)). When nothing is truncated the tail order is still observable
    // through the next frame's beam iteration, so keep the full sort there.
    NCandHi := NCand - 1;
    SortLimit := NCandHi - 1;
    if (NCand > BeamWidth) and (BeamWidth - 1 < SortLimit) then
      SortLimit := BeamWidth - 1;
    for i := 0 to NCandHi do CandTot[i] := Cand[i].PB + Cand[i].PNB;
    for i := 0 to SortLimit do
    begin
      BestIdx := i;
      BestScore := CandTot[i];
      IP1 := i + 1;
      for j := IP1 to NCandHi do
        if CandTot[j] > BestScore then
        begin
          BestScore := CandTot[j];
          BestIdx := j;
        end;
      if BestIdx <> i then
      begin
        TmpCand := Cand[i];
        Cand[i] := Cand[BestIdx];
        Cand[BestIdx] := TmpCand;
        TmpTot := CandTot[i];
        CandTot[i] := CandTot[BestIdx];
        CandTot[BestIdx] := TmpTot;
      end;
    end;

    // Materialise only the survivors' prefixes, from the previous frame's
    // buffer into the alternate one (so the reads above stay valid).
    NewCount := NCand;
    if NewCount > BeamWidth then NewCount := BeamWidth;
    NewCountM1 := NewCount - 1;
    for i := 0 to NewCountM1 do
    begin
      bi := Cand[i].Parent;
      Sym := Cand[i].Sym;
      LP := BeamLen[bi];
      PosJ := i * Stride;
      if LP > 0 then
        Move(CurPref[bi * Stride], NxtPref[PosJ], LP * csIntegerSize);
      {$PUSH}{$Q-}{$R-}  // rolling hash: wraparound is intended
      if Sym >= 0 then
      begin
        NxtPref[PosJ + LP] := Sym;
        NewLen[i] := LP + 1;
        NewHash[i] := BeamHash[bi] * csCTCHashMul + QWord(Sym + 1);
        NewPHash[i] := BeamHash[bi];
      end
      else
      begin
        NewLen[i] := LP;
        NewHash[i] := BeamHash[bi];
        NewPHash[i] := BeamPHash[bi];
      end;
      {$POP}
      BeamPB[i] := Cand[i].PB;
      BeamPNB[i] := Cand[i].PNB;
    end;
    TmpPref := CurPref; CurPref := NxtPref; NxtPref := TmpPref;
    TmpLen := BeamLen; BeamLen := NewLen; NewLen := TmpLen;
    TmpHash := BeamHash; BeamHash := NewHash; NewHash := TmpHash;
    TmpHash := BeamPHash; BeamPHash := NewPHash; NewPHash := TmpHash;
    BeamCount := NewCount;
  end;

  // Best prefix = highest total probability.
  BestIdx := 0;
  BestScore := -1;
  BeamsHi := BeamCount - 1;
  for i := 0 to BeamsHi do
  begin
    Sum := BeamPB[i] + BeamPNB[i];
    if Sum > BestScore then
    begin
      BestScore := Sum;
      BestIdx := i;
    end;
  end;
  if BeamCount > 0 then
  begin
    LP := BeamLen[BestIdx];
    SetLength(Result, LP);
    if LP > 0 then
      Move(CurPref[BestIdx * Stride], Result[0], LP * csIntegerSize);
  end
  else
    SetLength(Result, 0);
end;

function LengthPenaltyDenominator(L: integer; Alpha: TNeuralFloat): TNeuralFloat;
begin
  if Alpha = 0 then
    Result := 1.0
  else
    Result := Power((5.0 + L) / 6.0, Alpha);
end;

function SafeLogProb(P: TNeuralFloat): TNeuralFloat;
const
  csTinyProb = 1e-30;
begin
  if P < csTinyProb then P := csTinyProb;
  Result := Ln(P);
end;

function DetectWatermark(const Tokens: array of integer; Key: UInt64;
  Gamma: TNeuralFloat = 0.25): TNeuralFloat;
var
  I, T, GreenCount: integer;
  Expected, Variance: TNeuralFloat;
begin
  // Scored positions are 1..High(Tokens): each token is judged against its
  // immediate predecessor, exactly the seed the processor used when it was
  // emitted. T < 1 (a sequence of fewer than 2 tokens) has nothing to score.
  T := Length(Tokens) - 1;
  if T < 1 then exit(0.0);
  GreenCount := 0;
  for I := 1 to T do
    if TNNetWatermarkLogitsProcessor.IsGreen(Key, Tokens[I - 1], Tokens[I],
      Gamma) then
      Inc(GreenCount);
  // One-proportion z-score against the null green rate Gamma.
  Expected := Gamma * T;
  Variance := T * Gamma * (1.0 - Gamma);
  if Variance <= 0 then exit(0.0);
  Result := (GreenCount - Expected) / Sqrt(Variance);
end;

{ TNNetTokenConstraint }

procedure TNNetTokenConstraint.Reset(const PromptTokens: array of integer);
begin
  // Default: stateless constraint, nothing to rewind.
end;

procedure TNNetTokenConstraint.MaskAllowed(Probs: TNNetVolume);
var
  I, SizeM1: integer;
  AllowedMass: TNeuralFloat;
  AnyBlocked, A: boolean;
begin
  // Rule #17: lazily grow the persistent membership buffer, never per call.
  if Length(FAllowedBuf) < Probs.Size then SetLength(FAllowedBuf, Probs.Size);
  SizeM1 := Probs.Size - 1;
  AllowedMass := 0;
  AnyBlocked := false;
  for I := 0 to SizeM1 do
  begin
    A := TokenAllowed(I);           // #4: bind once, avoid re-reading FAllowedBuf[I]
    FAllowedBuf[I] := A;
    if A
    then AllowedMass := AllowedMass + Probs.Raw[I]
    else AnyBlocked := true;
  end;
  ApplyAllowedMask(Probs, AnyBlocked, AllowedMass);
end;

procedure TNNetTokenConstraint.ApplyAllowedMask(Probs: TNNetVolume;
  AnyBlocked: boolean; AllowedMass: TNeuralFloat);
var
  I, SizeM1: integer;
  InvMass: TNeuralFloat;
begin
  // Nothing to mask: every token is allowed.
  if not AnyBlocked then exit;
  // FALLBACK (documented in the class header): zero allowed mass - leave the
  // row untouched so the step degrades to unconstrained sampling instead of
  // an all-zero row whose argmax would degenerate to token 0.
  if AllowedMass <= 0 then exit;
  InvMass := 1.0 / AllowedMass;
  // #13/#18: scale the whole row once (AVX in-place), then zero the disallowed
  // entries. Bit-identical: allowed entries get the same single multiply;
  // disallowed are scaled-then-zeroed = 0.
  Probs.Mul(InvMass);
  SizeM1 := Probs.Size - 1;
  for I := 0 to SizeM1 do
    if not FAllowedBuf[I] then Probs.Raw[I] := 0;
end;

procedure TNNetTokenConstraint.Commit(TokenId: integer);
begin
  // Default: stateless constraint, nothing to advance.
end;

{ TNNetAllowedTokensConstraint }

constructor TNNetAllowedTokensConstraint.Create(
  const AllowedTokens: array of integer);
var
  I, MaxId, ATHi: integer;
begin
  inherited Create();
  MaxId := -1;
  ATHi := High(AllowedTokens);
  for I := 0 to ATHi do
    if AllowedTokens[I] > MaxId then MaxId := AllowedTokens[I];
  SetLength(FAllowed, MaxId + 1);
  for I := 0 to MaxId do FAllowed[I] := false;
  for I := 0 to ATHi do
    if AllowedTokens[I] >= 0 then FAllowed[AllowedTokens[I]] := true;
end;

function TNNetAllowedTokensConstraint.TokenAllowed(TokenId: integer): boolean;
begin
  Result := (TokenId >= 0) and (TokenId <= High(FAllowed)) and
    FAllowed[TokenId];
end;

{ TNNetTokenHealingConstraint }

constructor TNNetTokenHealingConstraint.Create(
  const AllowedTokens: array of integer);
var
  I, MaxId, ATHi: integer;
begin
  inherited Create();
  MaxId := -1;
  ATHi := High(AllowedTokens);
  for I := 0 to ATHi do
    if AllowedTokens[I] > MaxId then MaxId := AllowedTokens[I];
  SetLength(FAllowed, MaxId + 1);
  for I := 0 to MaxId do FAllowed[I] := false;
  for I := 0 to ATHi do
    if AllowedTokens[I] >= 0 then FAllowed[AllowedTokens[I]] := true;
  FDone := false;
end;

procedure TNNetTokenHealingConstraint.Reset(
  const PromptTokens: array of integer);
begin
  FDone := false; // re-arm: a fresh generation heals its first step again
end;

function TNNetTokenHealingConstraint.TokenAllowed(TokenId: integer): boolean;
begin
  // After the first emitted token the constraint is lifted entirely.
  Result := FDone or ((TokenId >= 0) and (TokenId <= High(FAllowed)) and
    FAllowed[TokenId]);
end;

procedure TNNetTokenHealingConstraint.Commit(TokenId: integer);
begin
  FDone := true;
end;

{ TNNetForcedSequenceConstraint }

constructor TNNetForcedSequenceConstraint.Create(
  const Candidates: TNNetTokenSequences);
var
  I, CandHi: integer;
begin
  inherited Create();
  SetLength(FCandidates, 0);
  // Keep non-empty candidates only (an empty candidate would mean "emit
  // nothing", which cannot guide a generation step).
  CandHi := High(Candidates);
  for I := 0 to CandHi do
  begin
    if Length(Candidates[I]) = 0 then continue;
    SetLength(FCandidates, Length(FCandidates) + 1);
    FCandidates[High(FCandidates)] :=
      Copy(Candidates[I], 0, Length(Candidates[I]));
  end;
  SetLength(FActive, Length(FCandidates));
  // One allowed id per candidate at most, plus the two special ids.
  SetLength(FStepIds, Length(FCandidates) + 2);
  SetLength(FStepProbs, Length(FCandidates) + 2);
  Reset([]);
end;

constructor TNNetForcedSequenceConstraint.Create(Dict: TStringListInt;
  const Candidates: array of string);
var
  Seqs: TNNetTokenSequences;
  Toks: TNeuralIntegerArray;
  I, CandHi: integer;
begin
  SetLength(Seqs, 0);
  CandHi := High(Candidates);
  for I := 0 to CandHi do
  begin
    if Candidates[I] = '' then continue;
    Dict.Tokenize(Candidates[I], Toks);
    if Length(Toks) = 0 then continue;
    SetLength(Seqs, Length(Seqs) + 1);
    Seqs[High(Seqs)] := Copy(Toks, 0, Length(Toks));
  end;
  Create(Seqs);
end;

procedure TNNetForcedSequenceConstraint.Reset(
  const PromptTokens: array of integer);
var
  I, Hi: integer;
begin
  // The candidates constrain the GENERATED region only; the prompt is just
  // conditioning context, so it is ignored and the trie rewinds to its root.
  FDepth := 0;
  Hi := High(FActive);
  for I := 0 to Hi do FActive[I] := true;
end;

function TNNetForcedSequenceConstraint.TokenAllowed(TokenId: integer): boolean;
var
  I, Hi: integer;
begin
  // Special/EOS ids become legal once some candidate has been fully emitted.
  if TokenId < 2 then exit(Completed());
  Result := false;
  Hi := High(FCandidates);
  for I := 0 to Hi do
    if FActive[I] and (FDepth < Length(FCandidates[I])) and
      (FCandidates[I][FDepth] = TokenId) then exit(true);
end;

function TNNetForcedSequenceConstraint.CollectAllowedIds(Probs: TNNetVolume;
  out AllowedMass: TNeuralFloat): integer;
var
  I, T, MaxCandPos, SizeM1: integer;

  procedure TakeId(Id: integer);
  begin
    if FAllowedBuf[Id] then exit;   // the same id may head several candidates
    FAllowedBuf[Id] := true;
    FStepIds[Result] := Id;
    FStepProbs[Result] := Probs.Raw[Id];
    AllowedMass := AllowedMass + Probs.Raw[Id];
    Inc(Result);
  end;

begin
  Result := 0;
  AllowedMass := 0;
  SizeM1 := Probs.Size - 1;
  // Special/EOS ids follow the Completed() rule exactly as TokenAllowed does -
  // which is also why a candidate token below 2 is not taken by the trie branch
  // below: TokenAllowed answers those from Completed(), never from the trie.
  if Completed() then
  begin
    if SizeM1 >= 0 then TakeId(0);
    if SizeM1 >= 1 then TakeId(1);
  end;
  MaxCandPos := High(FCandidates);
  for I := 0 to MaxCandPos do
    if FActive[I] and (FDepth < Length(FCandidates[I])) then
    begin
      T := FCandidates[I][FDepth];
      if (T >= 2) and (T <= SizeM1) then TakeId(T);
    end;
  // Leave the shared membership buffer clear for the next call.
  for I := 0 to Result - 1 do FAllowedBuf[FStepIds[I]] := false;
end;

procedure TNNetForcedSequenceConstraint.MaskAllowed(Probs: TNNetVolume);
var
  I, AllowedCount, MaxAllowedPos: integer;
  AllowedMass, InvMass: TNeuralFloat;
begin
  // The trie allows at most one token per candidate, so the row is masked from
  // that handful of ids instead of running TokenAllowed - itself a scan over the
  // candidates - once per vocabulary id.
  if Length(FAllowedBuf) < Probs.Size then SetLength(FAllowedBuf, Probs.Size);
  AllowedCount := CollectAllowedIds(Probs, AllowedMass);
  // The collected ids are distinct and all inside the row, so a count short of
  // the row size is exactly "some token is disallowed". Both fallbacks of the
  // base class hold: nothing blocked, and zero allowed mass, leave the row
  // untouched.
  if AllowedCount >= Probs.Size then exit;
  if AllowedMass <= 0 then exit;
  InvMass := 1.0 / AllowedMass;
  // Same arithmetic as the base class - one multiply per allowed entry, zero
  // everywhere else - written sparsely, so the disallowed entries are cleared in
  // one bulk fill rather than tested one by one.
  Probs.Fill(0);
  MaxAllowedPos := AllowedCount - 1;
  for I := 0 to MaxAllowedPos do
    Probs.Raw[FStepIds[I]] := FStepProbs[I] * InvMass;
end;

procedure TNNetForcedSequenceConstraint.Commit(TokenId: integer);
var
  I, Hi: integer;
begin
  // Special/EOS ids terminate generation without consuming trie depth, so
  // Completed() remains queryable after the final EOS commit.
  if TokenId < 2 then exit;
  Hi := High(FCandidates);
  for I := 0 to Hi do
    if FActive[I] then
      FActive[I] := (FDepth < Length(FCandidates[I])) and
        (FCandidates[I][FDepth] = TokenId);
  Inc(FDepth);
end;

function TNNetForcedSequenceConstraint.Completed(): boolean;
var
  I, Hi: integer;
begin
  Result := false;
  Hi := High(FCandidates);
  for I := 0 to Hi do
    if FActive[I] and (Length(FCandidates[I]) = FDepth) then exit(true);
end;

{ TNNetJSONStateMachine }

// JSON insignificant whitespace (RFC 8259: space, tab, LF, CR).
function JSONIsWS(C: char): boolean;
begin
  Result := (C = ' ') or (C = #9) or (C = #10) or (C = #13);
end;

function JSONIsDigit(C: char): boolean;
begin
  Result := (C >= '0') and (C <= '9');
end;

function JSONIsHexDigit(C: char): boolean;
begin
  Result := JSONIsDigit(C) or ((C >= 'a') and (C <= 'f')) or
    ((C >= 'A') and (C <= 'F'));
end;

constructor TNNetJSONStateMachine.Create();
begin
  inherited Create();
  SetLength(FStack, 8);
  Reset();
end;

procedure TNNetJSONStateMachine.Reset();
begin
  FState := jmsValue;
  FNumState := jnsMinus;
  FHexRemain := 0;
  FLitRemain := '';
  FKeyString := false;
  FStackLen := 0;
  Inc(FVersion);
end;

procedure TNNetJSONStateMachine.CopyFrom(Source: TNNetJSONStateMachine);
begin
  Inc(FVersion);
  FState := Source.FState;
  FNumState := Source.FNumState;
  FHexRemain := Source.FHexRemain;
  FLitRemain := Source.FLitRemain;
  FKeyString := Source.FKeyString;
  if Length(FStack) < Source.FStackLen then
    SetLength(FStack, Source.FStackLen);
  if Source.FStackLen > 0 then
    Move(Source.FStack[0], FStack[0], Source.FStackLen * SizeOf(char));
  FStackLen := Source.FStackLen;
end;

procedure TNNetJSONStateMachine.Push(C: char);
begin
  if FStackLen >= Length(FStack) then SetLength(FStack, FStackLen * 2 + 8);
  FStack[FStackLen] := C;
  Inc(FStackLen);
end;

procedure TNNetJSONStateMachine.Pop();
begin
  Dec(FStackLen);
end;

function TNNetJSONStateMachine.Top(): char;
begin
  if FStackLen > 0
  then Result := FStack[FStackLen - 1]
  else Result := #0;
end;

procedure TNNetJSONStateMachine.CompleteValue();
begin
  if FStackLen = 0
  then FState := jmsDone
  else FState := jmsAfterValue;
end;

function TNNetJSONStateMachine.EndNumberAndRefeed(C: char): boolean;
begin
  // Only called from number states where the number is a complete value.
  CompleteValue();
  Result := FeedChar(C);
end;

function TNNetJSONStateMachine.FeedNumberChar(C: char): boolean;
begin
  Result := true;
  case FNumState of
    jnsMinus: // '-' consumed: an int part MUST follow ('-' alone is invalid)
      if C = '0' then FNumState := jnsZero
      else if (C >= '1') and (C <= '9') then FNumState := jnsInt
      else Result := false;
    jnsZero:  // a leading 0 admits no further int digits (per spec)
      if C = '.' then FNumState := jnsDot
      else if (C = 'e') or (C = 'E') then FNumState := jnsExp
      else Result := EndNumberAndRefeed(C);
    jnsInt:
      if JSONIsDigit(C) then // stay
      else if C = '.' then FNumState := jnsDot
      else if (C = 'e') or (C = 'E') then FNumState := jnsExp
      else Result := EndNumberAndRefeed(C);
    jnsDot:   // '.' consumed: at least one fraction digit required
      if JSONIsDigit(C) then FNumState := jnsFrac
      else Result := false;
    jnsFrac:
      if JSONIsDigit(C) then // stay
      else if (C = 'e') or (C = 'E') then FNumState := jnsExp
      else Result := EndNumberAndRefeed(C);
    jnsExp:   // 'e'/'E' consumed: optional sign, then at least one digit
      if JSONIsDigit(C) then FNumState := jnsExpDigits
      else if (C = '+') or (C = '-') then FNumState := jnsExpSign
      else Result := false;
    jnsExpSign:
      if JSONIsDigit(C) then FNumState := jnsExpDigits
      else Result := false;
    jnsExpDigits:
      if JSONIsDigit(C) then // stay
      else Result := EndNumberAndRefeed(C);
  end;
end;

function TNNetJSONStateMachine.FeedChar(C: char): boolean;
begin
  Inc(FVersion);
  Result := true;
  case FState of
    jmsValue, jmsValueOrArrayClose:
      begin
        if JSONIsWS(C) then exit;
        case C of
          '{': begin Push('{'); FState := jmsObjectKeyOrClose; end;
          '[': begin Push('['); FState := jmsValueOrArrayClose; end;
          '"': begin FKeyString := false; FState := jmsString; end;
          't': begin FLitRemain := 'rue'; FState := jmsLiteral; end;
          'f': begin FLitRemain := 'alse'; FState := jmsLiteral; end;
          'n': begin FLitRemain := 'ull'; FState := jmsLiteral; end;
          '-': begin FNumState := jnsMinus; FState := jmsNumber; end;
          '0': begin FNumState := jnsZero; FState := jmsNumber; end;
          '1'..'9': begin FNumState := jnsInt; FState := jmsNumber; end;
          ']': // legal only right after '[' (empty array; no trailing comma)
            if FState = jmsValueOrArrayClose then
            begin Pop(); CompleteValue(); end
            else Result := false;
          else Result := false;
        end;
      end;
    jmsObjectKeyOrClose:
      begin
        if JSONIsWS(C) then exit;
        if C = '"' then begin FKeyString := true; FState := jmsString; end
        else if C = '}' then begin Pop(); CompleteValue(); end
        else Result := false;
      end;
    jmsObjectKey: // after ',' in an object: a key string is mandatory
      begin
        if JSONIsWS(C) then exit;
        if C = '"' then begin FKeyString := true; FState := jmsString; end
        else Result := false;
      end;
    jmsObjectColon:
      begin
        if JSONIsWS(C) then exit;
        if C = ':' then FState := jmsValue
        else Result := false;
      end;
    jmsString:
      begin
        if C = '"' then
        begin
          if FKeyString
          then FState := jmsObjectColon
          else CompleteValue();
        end
        else if C = '\' then FState := jmsStringEscape
        // Raw control characters are invalid inside JSON strings; any other
        // byte (including >#127 UTF-8 continuation bytes) is string content.
        else if C < #32 then Result := false;
      end;
    jmsStringEscape:
      case C of
        '"', '\', '/', 'b', 'f', 'n', 'r', 't': FState := jmsString;
        'u': begin FHexRemain := 4; FState := jmsStringUnicode; end;
        else Result := false;
      end;
    jmsStringUnicode:
      if JSONIsHexDigit(C) then
      begin
        Dec(FHexRemain);
        if FHexRemain = 0 then FState := jmsString;
      end
      else Result := false;
    jmsNumber:
      Result := FeedNumberChar(C);
    jmsLiteral:
      if (FLitRemain <> '') and (C = FLitRemain[1]) then
      begin
        Delete(FLitRemain, 1, 1);
        if FLitRemain = '' then CompleteValue();
      end
      else Result := false;
    jmsAfterValue: // stack is never empty here (empty stack -> jmsDone)
      begin
        if JSONIsWS(C) then exit;
        if C = ',' then
        begin
          if Top() = '{'
          then FState := jmsObjectKey
          else FState := jmsValue;
        end
        else if (C = '}') and (Top() = '{') then
        begin Pop(); CompleteValue(); end
        else if (C = ']') and (Top() = '[') then
        begin Pop(); CompleteValue(); end
        else Result := false;
      end;
    jmsDone: // trailing whitespace only after the top-level value
      Result := JSONIsWS(C);
  end;
end;

function TNNetJSONStateMachine.FeedString(const S: string): boolean;
var
  I, LenS: integer;
begin
  Result := true;
  LenS := Length(S);
  for I := 1 to LenS do
    if not FeedChar(S[I]) then exit(false);
end;

function TNNetJSONStateMachine.CharAllowed(C: char): boolean;
var
  SavedState: TNNetJSONMainState;
  SavedNumState: TNNetJSONNumberState;
  SavedHexRemain, SavedStackLen: integer;
  SavedLitRemain: string;
  SavedKeyString: boolean;
  SavedVersion: int64;
begin
  // One FeedChar performs at most one push (appended above SavedStackLen,
  // discarded by restoring the length) or one pop (the popped element is
  // left intact below SavedStackLen), so saving the scalar fields plus the
  // stack LENGTH restores the exact state. The version is restored too - a
  // probe leaves no observable change.
  SavedVersion := FVersion;
  SavedState := FState;
  SavedNumState := FNumState;
  SavedHexRemain := FHexRemain;
  SavedLitRemain := FLitRemain;
  SavedKeyString := FKeyString;
  SavedStackLen := FStackLen;
  Result := FeedChar(C);
  FState := SavedState;
  FNumState := SavedNumState;
  FHexRemain := SavedHexRemain;
  FLitRemain := SavedLitRemain;
  FKeyString := SavedKeyString;
  FStackLen := SavedStackLen;
  FVersion := SavedVersion;
end;

function TNNetJSONStateMachine.IsComplete(): boolean;
begin
  Result := (FState = jmsDone) or
    // An unterminated top-level number that is already a complete value
    // (e.g. "42", "-1.5e3"): valid JSON if generation stops here.
    ((FState = jmsNumber) and (FStackLen = 0) and
     (FNumState in [jnsZero, jnsInt, jnsFrac, jnsExpDigits]));
end;

function TNNetJSONStateMachine.StackDepth(): integer;
begin
  Result := FStackLen;
end;

{ TNNetJSONConstraint }

constructor TNNetJSONConstraint.Create(Dict: TStringListInt);
var
  I, Hi: integer;
begin
  inherited Create();
  FMachine := TNNetJSONStateMachine.Create();
  FProbe := TNNetJSONStateMachine.Create();
  FFirstOKVersion := -1; // no table yet; machine versions start above zero
  SetLength(FTokenStr, Dict.GetVocabCount());
  Hi := High(FTokenStr);
  for I := 0 to Hi do
    if I < 2
    then FTokenStr[I] := '' // special ids carry no text
    else FTokenStr[I] := Dict.DeTokenize(I);
  BuildTokenTables();
end;

constructor TNNetJSONConstraint.CreateCharLevel(VocabSize: integer);
const
  csMaxCharLevelVocab = 256; // Chr() alphabet: a token id is one byte
var
  I, Hi: integer;
begin
  inherited Create();
  // The char-level convention maps token id to Chr(id), so the vocabulary
  // cannot be wider than the byte alphabet - a subword vocabulary would alias
  // ids 256..VocabSize-1 onto bytes instead of failing.
  if VocabSize > csMaxCharLevelVocab then
    raise EArgumentException.Create(
      'TNNetJSONConstraint.CreateCharLevel: the char-level convention (token ' +
      'id = character code) requires a vocabulary of at most ' +
      IntToStr(csMaxCharLevelVocab) + ' ids; use Create(Dict) for a subword ' +
      'vocabulary.');
  FMachine := TNNetJSONStateMachine.Create();
  FProbe := TNNetJSONStateMachine.Create();
  FFirstOKVersion := -1; // no table yet; machine versions start above zero
  SetLength(FTokenStr, VocabSize);
  Hi := High(FTokenStr);
  for I := 0 to Hi do
    if I < 2
    then FTokenStr[I] := ''
    else FTokenStr[I] := Chr(I);
  BuildTokenTables();
end;

destructor TNNetJSONConstraint.Destroy();
begin
  FProbe.Free;
  FMachine.Free;
  inherited Destroy();
end;

procedure TNNetJSONConstraint.Reset(const PromptTokens: array of integer);
begin
  // The JSON value starts at the generation boundary; the prompt is plain
  // conditioning text and is NOT fed through the automaton.
  FMachine.Reset();
end;

procedure TNNetJSONConstraint.BuildFirstOK();
var
  C: integer;
begin
  // CharAllowed is the non-destructive save/feed/restore probe, so this leaves
  // FMachine (and its version) exactly where it was.
  for C := 0 to 255 do FFirstOK[C] := FMachine.CharAllowed(Chr(C));
  FFirstOKVersion := FMachine.Version;
end;

procedure TNNetJSONConstraint.BuildTokenTables();
var
  I, Hi: integer;
begin
  Hi := High(FTokenStr);
  SetLength(FTokFirstByte, Hi + 1);
  SetLength(FTokTextKind, Hi + 1);
  for I := 0 to Hi do
    if FTokenStr[I] = '' then
    begin
      FTokFirstByte[I] := 0;
      FTokTextKind[I] := 0;
    end
    else
    begin
      FTokFirstByte[I] := Ord(FTokenStr[I][1]);
      if Length(FTokenStr[I]) = 1
      then FTokTextKind[I] := 1
      else FTokTextKind[I] := 2;
    end;
end;

function TNNetJSONConstraint.TextTokenAllowed(TokenId: integer): boolean;
var
  S: string;
  I, LenS, Kind: integer;
begin
  Kind := FTokTextKind[TokenId];
  if Kind = 0 then exit(false); // empty token: would not advance generation
  // First-character gate: the probe's first FeedChar starts from exactly the
  // state FFirstOK was built from, so a token whose first byte the machine
  // rejects can never be fed - and this skips the CopyFrom deep copy plus the
  // per-character feed for the vast majority of the vocabulary.
  if not FFirstOK[FTokFirstByte[TokenId]] then exit(false);
  // A one-character token is fully decided by that prefilter. FFirstOK[c] is
  // FMachine.CharAllowed(c), CharAllowed is save-state / FeedChar / restore, so
  // its boolean IS FeedChar's; and FProbe is an exact clone of FMachine, so
  // FProbe.FeedChar(S[1]) would return that same boolean. Char-level
  // constraints (CreateCharLevel) make this 100% of the vocabulary, and it
  // skips the CopyFrom state clone plus the feed entirely.
  if Kind = 1 then exit(true);
  // Transitive multi-character validation: clone the live state and feed the
  // token's characters one by one; ALL must be legal continuations.
  S := FTokenStr[TokenId];
  LenS := Length(S);
  FProbe.CopyFrom(FMachine);
  for I := 1 to LenS do
    if not FProbe.FeedChar(S[I]) then exit(false);
  Result := true;
end;

function TNNetJSONConstraint.TokenAllowed(TokenId: integer): boolean;
begin
  if (TokenId < 0) or (TokenId > High(FTokenStr)) then exit(false);
  // Special/EOS ids: legal exactly when a complete top-level value stands.
  if TokenId < 2 then exit(FMachine.IsComplete());
  // The first-character table is per state, hence rebuilt exactly when the
  // machine's version moves.
  if FFirstOKVersion <> FMachine.Version then BuildFirstOK();
  Result := TextTokenAllowed(TokenId);
end;

procedure TNNetJSONConstraint.MaskAllowed(Probs: TNNetVolume);
var
  I, SizeM1, MaxTokenPos: integer;
  AllowedMass: TNeuralFloat;
  AnyBlocked, A, SpecialOK: boolean;
begin
  // Rule #5: nothing in the row scan feeds FMachine, so TokenAllowed's two
  // per-call machine queries - the first-character table's version check and
  // the special-id completion verdict - are invariant across the whole row and
  // are taken once here instead of once per vocabulary id, along with the
  // virtual dispatch itself.
  if Length(FAllowedBuf) < Probs.Size then SetLength(FAllowedBuf, Probs.Size);
  if FFirstOKVersion <> FMachine.Version then BuildFirstOK();
  SpecialOK := FMachine.IsComplete();
  MaxTokenPos := High(FTokenStr);
  SizeM1 := Probs.Size - 1;
  AllowedMass := 0;
  AnyBlocked := false;
  for I := 0 to SizeM1 do
  begin
    if I > MaxTokenPos then A := false
    else if I < 2 then A := SpecialOK
    else A := TextTokenAllowed(I);
    FAllowedBuf[I] := A;
    if A
    then AllowedMass := AllowedMass + Probs.Raw[I]
    else AnyBlocked := true;
  end;
  ApplyAllowedMask(Probs, AnyBlocked, AllowedMass);
end;

procedure TNNetJSONConstraint.Commit(TokenId: integer);
begin
  if (TokenId < 2) or (TokenId > High(FTokenStr)) then exit;
  // Tokens reaching Commit were validated by TokenAllowed, so this never
  // rejects in the generation loop; the result is intentionally ignored so
  // direct/driving callers cannot corrupt the automaton silently either way.
  FMachine.FeedString(FTokenStr[TokenId]);
end;

{ TNNetGrammar }

const
  // Packed position = (Rule shl KGrammarStrideBits) + ElementIndex. A rule body
  // of more than KGrammarStride elements would collide; far beyond any
  // practical GBNF. The stride is a power of two so pack/unpack are shifts and
  // a mask rather than a multiply and two divides (#15).
  // 12 bits leave room for 4096 elements per body and 524288 rules: a '{m,n}'
  // repetition costs one helper rule per repetition. Compile() checks both.
  KGrammarStrideBits = 12;
  KGrammarStride = 1 shl KGrammarStrideBits;
  KGrammarIdxMask = KGrammarStride - 1;
  // Largest bound of a '{m,n}' repetition (the llama.cpp limit).
  csGrammarMaxRepetition = 2000;

constructor TNNetGrammar.Create(const GBNFText: string);
begin
  inherited Create();
  FSource := GBNFText;
  FRuleNames := TStringList.Create();
  FRuleNames.CaseSensitive := true;
  FRootRule := -1;
  Compile();
end;

destructor TNNetGrammar.Destroy();
begin
  FRuleNames.Free;
  inherited Destroy();
end;

function TNNetGrammar.PeekCh(): char;
begin
  if FPos <= Length(FSource) then Result := FSource[FPos] else Result := #0;
end;

procedure TNNetGrammar.NextCh();
begin
  Inc(FPos);
end;

function TNNetGrammar.AtEnd(): boolean;
begin
  Result := FPos > Length(FSource);
end;

procedure TNNetGrammar.SkipWS();
// Whitespace AND '#' line comments between grammar tokens.
begin
  while not AtEnd() do
  begin
    if (PeekCh() = ' ') or (PeekCh() = #9) or (PeekCh() = #13) or
       (PeekCh() = #10) then NextCh()
    else if PeekCh() = '#' then
      while (not AtEnd()) and (PeekCh() <> #10) do NextCh()
    else break;
  end;
end;

procedure TNNetGrammar.ExpectCh(C: char);
begin
  if PeekCh() <> C then
    raise EAssertionFailed.Create('TNNetGrammar: expected ''' + C +
      ''' at offset ' + IntToStr(FPos) + ' in grammar');
  NextCh();
end;

function TNNetGrammar.AddRule(const Name: string): integer;
begin
  Result := FRuleNames.Add(Name);
  SetLength(FRules, Length(FRules) + 1);
end;

function TNNetGrammar.FindOrAddRule(const Name: string): integer;
begin
  Result := FRuleNames.IndexOf(Name);
  if Result < 0 then Result := AddRule(Name);
end;

function TNNetGrammar.NewAnonRule(): integer;
begin
  Result := AddRule('__anon' + IntToStr(Length(FRules)));
end;

function TNNetGrammar.AddCharSet(
  const ARanges: array of TNNetGrammarRange): integer;
var
  I, C, Base, ARangesHi: integer;
begin
  Base := Length(FRanges);
  SetLength(FRanges, Base + Length(ARanges));
  ARangesHi := High(ARanges);
  for I := 0 to ARangesHi do FRanges[Base + I] := ARanges[I];
  Result := Length(FCharSets);
  SetLength(FCharSets, Result + 1);
  FCharSets[Result].First := Base;
  FCharSets[Result].Count := Length(ARanges);
  // Rule #27: expand the ranges into a byte-indexed membership table here, once
  // per class, instead of walking them per candidate character at run time.
  SetLength(FSetTable, Result + 1);
  for C := 0 to 255 do FSetTable[Result][C] := false;
  for I := 0 to ARangesHi do
    for C := Ord(ARanges[I].Lo) to Ord(ARanges[I].Hi) do
      FSetTable[Result][C] := true;
end;

// Appends one element to a growing element array.
procedure GrammarAppendElem(var Elems: TNNetGrammarElemArray;
  AType: TNNetGrammarElemType; AValue: integer);
begin
  SetLength(Elems, Length(Elems) + 1);
  Elems[High(Elems)].ElemType := AType;
  Elems[High(Elems)].Value := AValue;
end;

function TNNetGrammar.ParseCharClass(out Negated: boolean): integer;
// Current char is '['. Parses up to and including ']'. Handles '[^...]'.
var
  Ranges: array of TNNetGrammarRange;
  Lo, Hi: char;

  function ReadClassChar(): char;
  begin
    if PeekCh() = '\' then
    begin
      NextCh();
      case PeekCh() of
        'n': Result := #10;
        'r': Result := #13;
        't': Result := #9;
        else Result := PeekCh(); // \\ \] \^ \- \" and any other: literal
      end;
      NextCh();
    end
    else
    begin
      Result := PeekCh();
      NextCh();
    end;
  end;

begin
  ExpectCh('[');
  Negated := false;
  if PeekCh() = '^' then
  begin
    Negated := true;
    NextCh();
  end;
  SetLength(Ranges, 0);
  while (not AtEnd()) and (PeekCh() <> ']') do
  begin
    Lo := ReadClassChar();
    Hi := Lo;
    if (PeekCh() = '-') and (FPos + 1 <= Length(FSource)) and
       (FSource[FPos + 1] <> ']') then
    begin
      NextCh(); // consume '-'
      Hi := ReadClassChar();
    end;
    SetLength(Ranges, Length(Ranges) + 1);
    Ranges[High(Ranges)].Lo := Lo;
    Ranges[High(Ranges)].Hi := Hi;
  end;
  ExpectCh(']');
  Result := AddCharSet(Ranges);
end;

// opt ::= atom | <empty>
procedure TNNetGrammar.BuildOptRule(AtomRule: integer;
  var Elems: TNNetGrammarElemArray);
var
  Body: TNNetGrammarElemArray;
  R: integer;
begin
  R := NewAnonRule();
  SetLength(Body, 0);
  GrammarAppendElem(Body, getRuleRef, AtomRule);
  GrammarAppendElem(Body, getAlt, 0);
  GrammarAppendElem(Body, getEnd, 0); // empty alternate
  FRules[R] := Body;
  GrammarAppendElem(Elems, getRuleRef, R);
end;

// star ::= atom star | <empty>
procedure TNNetGrammar.BuildStarRule(AtomRule: integer;
  var Elems: TNNetGrammarElemArray);
var
  Body: TNNetGrammarElemArray;
  R: integer;
begin
  R := NewAnonRule();
  SetLength(Body, 0);
  GrammarAppendElem(Body, getRuleRef, AtomRule);
  GrammarAppendElem(Body, getRuleRef, R); // self-reference -> repetition
  GrammarAppendElem(Body, getAlt, 0);
  GrammarAppendElem(Body, getEnd, 0);
  FRules[R] := Body;
  GrammarAppendElem(Elems, getRuleRef, R);
end;

// plus ::= atom plus | atom
procedure TNNetGrammar.BuildPlusRule(AtomRule: integer;
  var Elems: TNNetGrammarElemArray);
var
  Body: TNNetGrammarElemArray;
  R: integer;
begin
  R := NewAnonRule();
  SetLength(Body, 0);
  GrammarAppendElem(Body, getRuleRef, AtomRule);
  GrammarAppendElem(Body, getRuleRef, R);
  GrammarAppendElem(Body, getAlt, 0);
  GrammarAppendElem(Body, getRuleRef, AtomRule);
  GrammarAppendElem(Body, getEnd, 0);
  FRules[R] := Body;
  GrammarAppendElem(Elems, getRuleRef, R);
end;

// Builds a chain of helper rules from the tail up, one rule per repetition:
//   mandatory:  r ::= atom next
//   optional:   r ::= atom next | <empty>
// One small rule per repetition (instead of one body with MinCount references)
// keeps every body within the packed-position stride, and nesting the optional
// part (instead of a row of "atom?") leaves a single way to parse each count, so
// the machine does not carry one equivalent stack per way to skip an atom.
// Coded by Claude (AI).
procedure TNNetGrammar.BuildBoundedRule(AtomRule, MinCount, MaxCount: integer;
  var Elems: TNNetGrammarElemArray);
var
  Body, Tail: TNNetGrammarElemArray;
  R, I, Total, TailHi, J: integer;
begin
  SetLength(Tail, 0);
  if MaxCount < 0 then
  begin
    BuildStarRule(AtomRule, Tail);
    Total := MinCount;
  end
  else Total := MaxCount;
  for I := Total downto 1 do
  begin
    R := NewAnonRule();
    SetLength(Body, 0);
    GrammarAppendElem(Body, getRuleRef, AtomRule);
    TailHi := High(Tail);
    for J := 0 to TailHi do
      GrammarAppendElem(Body, Tail[J].ElemType, Tail[J].Value);
    if I > MinCount then GrammarAppendElem(Body, getAlt, 0); // may stop here
    GrammarAppendElem(Body, getEnd, 0);
    FRules[R] := Copy(Body);
    SetLength(Tail, 0);
    GrammarAppendElem(Tail, getRuleRef, R);
  end;
  TailHi := High(Tail);
  for J := 0 to TailHi do
    GrammarAppendElem(Elems, Tail[J].ElemType, Tail[J].Value);
end;

procedure TNNetGrammar.ParseRepetitionBounds(out MinCount, MaxCount: integer);
var
  StartPos: integer;
  HasMin, HasMax: boolean;

  function ReadCount(out Value: integer): boolean;
  begin
    SkipWS();
    Value := 0;
    Result := PeekCh() in ['0'..'9'];
    while PeekCh() in ['0'..'9'] do
    begin
      // Saturates past the cap, so a huge literal cannot overflow.
      if Value <= csGrammarMaxRepetition then
        Value := Value * 10 + Ord(PeekCh()) - Ord('0');
      NextCh();
    end;
    SkipWS();
  end;

begin
  StartPos := FPos;
  ExpectCh('{');
  HasMin := ReadCount(MinCount);
  if PeekCh() = ',' then
  begin
    NextCh();
    HasMax := ReadCount(MaxCount);
    if not HasMax then MaxCount := -1;
  end
  else
  begin
    HasMax := HasMin;
    MaxCount := MinCount;
  end;
  ExpectCh('}');
  if not (HasMin or HasMax) then
    raise EAssertionFailed.Create('TNNetGrammar: repetition without a count ' +
      'at offset ' + IntToStr(StartPos));
  if (MaxCount >= 0) and (MaxCount < MinCount) then
    raise EAssertionFailed.Create('TNNetGrammar: repetition maximum below its ' +
      'minimum at offset ' + IntToStr(StartPos));
  if Max(MinCount, MaxCount) > csGrammarMaxRepetition then
    raise EAssertionFailed.Create('TNNetGrammar: repetition above ' +
      IntToStr(csGrammarMaxRepetition) + ' at offset ' + IntToStr(StartPos));
end;

procedure TNNetGrammar.ParseElement(var Elems: TNNetGrammarElemArray);
var
  Inner: TNNetGrammarElemArray;
  AnonRule, SetIdx, RefRule: integer;
  Negated: boolean;
  StartLen, I, ElemsHi, MinCount, MaxCount: integer;
  Name: string;
  Postfix: char;
begin
  SkipWS();
  StartLen := Length(Elems);
  case PeekCh() of
    '"':
      begin
        NextCh();
        while (not AtEnd()) and (PeekCh() <> '"') do
        begin
          if PeekCh() = '\' then
          begin
            NextCh();
            case PeekCh() of
              'n': GrammarAppendElem(Elems, getChar, Ord(#10));
              'r': GrammarAppendElem(Elems, getChar, Ord(#13));
              't': GrammarAppendElem(Elems, getChar, Ord(#9));
              else GrammarAppendElem(Elems, getChar, Ord(PeekCh()));
            end;
            NextCh();
          end
          else
          begin
            GrammarAppendElem(Elems, getChar, Ord(PeekCh()));
            NextCh();
          end;
        end;
        ExpectCh('"');
      end;
    '[':
      begin
        SetIdx := ParseCharClass(Negated);
        if Negated
        then GrammarAppendElem(Elems, getCharSetNot, SetIdx)
        else GrammarAppendElem(Elems, getCharSet, SetIdx);
      end;
    '.':
      begin
        NextCh();
        GrammarAppendElem(Elems, getCharAny, 0);
      end;
    '(':
      begin
        NextCh();
        SetLength(Inner, 0);
        ParseAlternates(Inner);
        SkipWS();
        ExpectCh(')');
        AnonRule := NewAnonRule();
        GrammarAppendElem(Inner, getEnd, 0);
        FRules[AnonRule] := Inner;
        GrammarAppendElem(Elems, getRuleRef, AnonRule);
      end;
    'a'..'z', 'A'..'Z', '_':
      begin
        Name := '';
        while (not AtEnd()) and
          (PeekCh() in ['a'..'z', 'A'..'Z', '0'..'9', '_', '-']) do
        begin
          Name := Name + PeekCh();
          NextCh();
        end;
        RefRule := FindOrAddRule(Name);
        GrammarAppendElem(Elems, getRuleRef, RefRule);
      end;
    else
      raise EAssertionFailed.Create('TNNetGrammar: unexpected ''' + PeekCh() +
        ''' at offset ' + IntToStr(FPos));
  end;

  // Postfix repetition wraps the just-parsed atom (elements StartLen..end).
  SkipWS();
  Postfix := PeekCh();
  if Postfix in ['*', '+', '?', '{'] then
  begin
    if Postfix = '{'
    then ParseRepetitionBounds(MinCount, MaxCount)
    else NextCh();
    AnonRule := NewAnonRule();
    SetLength(Inner, 0);
    ElemsHi := High(Elems);
    for I := StartLen to ElemsHi do
      GrammarAppendElem(Inner, Elems[I].ElemType, Elems[I].Value);
    SetLength(Elems, StartLen); // drop the atom; replaced by the wrapper ref
    GrammarAppendElem(Inner, getEnd, 0);
    FRules[AnonRule] := Inner;
    case Postfix of
      '?': BuildOptRule(AnonRule, Elems);
      '*': BuildStarRule(AnonRule, Elems);
      '+': BuildPlusRule(AnonRule, Elems);
      '{': BuildBoundedRule(AnonRule, MinCount, MaxCount, Elems);
    end;
  end;
end;

procedure TNNetGrammar.ParseSequence(var Elems: TNNetGrammarElemArray);
begin
  SkipWS();
  while (not AtEnd()) and (PeekCh() <> '|') and (PeekCh() <> ')') do
  begin
    ParseElement(Elems);
    SkipWS();
  end;
end;

procedure TNNetGrammar.ParseAlternates(var Elems: TNNetGrammarElemArray);
begin
  ParseSequence(Elems);
  SkipWS();
  while PeekCh() = '|' do
  begin
    NextCh();
    GrammarAppendElem(Elems, getAlt, 0);
    ParseSequence(Elems);
    SkipWS();
  end;
end;

procedure TNNetGrammar.BuildRuleAlternates();
// Also rejects a grammar whose positions do not fit the packed encoding.
var
  R, K, AltIdx, AltCount, MaxRulePos, MaxElemPos: integer;
begin
  MaxRulePos := Length(FRules) - 1;
  if MaxRulePos > (MaxInt shr KGrammarStrideBits) then
    raise EAssertionFailed.Create('TNNetGrammar: too many rules');
  SetLength(FRuleAlts, MaxRulePos + 1);
  for R := 0 to MaxRulePos do
  begin
    MaxElemPos := Length(FRules[R]) - 1;
    if MaxElemPos > KGrammarIdxMask then
      raise EAssertionFailed.Create('TNNetGrammar: rule ''' + FRuleNames[R] +
        ''' is too long');
    if MaxElemPos < 0 then
    begin
      // A rule that is referenced but never defined has an empty body. Its
      // single out-of-range alternate keeps the run-time behaviour of the body
      // scan this table replaces.
      SetLength(FRuleAlts[R], 1);
      FRuleAlts[R][0] := 0;
      continue;
    end;
    AltCount := 0;
    AltIdx := 0;
    while true do
    begin
      SetLength(FRuleAlts[R], AltCount + 1);
      FRuleAlts[R][AltCount] := AltIdx;
      Inc(AltCount);
      K := AltIdx;
      while (FRules[R][K].ElemType <> getAlt) and
            (FRules[R][K].ElemType <> getEnd) do Inc(K);
      if FRules[R][K].ElemType = getEnd then break;
      AltIdx := K + 1;
    end;
  end;
end;

procedure TNNetGrammar.Compile();
// Splits the source into 'name ::= body' definitions (continuation lines fold
// into the previous def), pre-registers names so forward refs resolve, parses
// each body, then resolves 'root'.
var
  Lines, Defs: TStringList;
  I, ArrowPos, R, LineCnt, DefCnt, LineCntM1, DefCntM1: integer;
  RawLine, Name, Body, FullBody: string;
  LocalBody: TNNetGrammarElemArray;

  // Line up to its '#' comment; a '#' inside a literal or a class stays.
  function WithoutComment(const Line: string): string;
  var
    CharPos: integer;
    Closer: char; // what ends the literal or class around CharPos, else #0
  begin
    Closer := #0;
    CharPos := 1;
    while CharPos <= Length(Line) do
    begin
      if Closer = #0 then
        case Line[CharPos] of
          '#': exit(Copy(Line, 1, CharPos - 1));
          '"': Closer := '"';
          '[': Closer := ']';
        end
      else if Line[CharPos] = '\' then Inc(CharPos)
      else if Line[CharPos] = Closer then Closer := #0;
      Inc(CharPos);
    end;
    Result := Line;
  end;

  function IsDefLine(const S: string): boolean;
  var
    K: integer;
    T: string;
  begin
    T := TrimLeft(S);
    Result := false;
    if T = '' then exit;
    if not (T[1] in ['a'..'z', 'A'..'Z', '_']) then exit;
    K := 1;
    while (K <= Length(T)) and
      (T[K] in ['a'..'z', 'A'..'Z', '0'..'9', '_', '-']) do Inc(K);
    while (K <= Length(T)) and (T[K] = ' ') do Inc(K);
    Result := (K + 2 <= Length(T)) and (Copy(T, K, 3) = '::=');
  end;

begin
  Defs := TStringList.Create();
  Lines := TStringList.Create();
  try
    Lines.Text := FSource;
    FullBody := '';
    LineCnt := Lines.Count;
    LineCntM1 := LineCnt - 1;
    for I := 0 to LineCntM1 do
    begin
      RawLine := WithoutComment(Lines[I]);
      if IsDefLine(RawLine) then
      begin
        if FullBody <> '' then Defs.Add(FullBody);
        FullBody := RawLine;
      end
      else if Trim(RawLine) <> '' then
        FullBody := FullBody + ' ' + RawLine;
    end;
    if FullBody <> '' then Defs.Add(FullBody);

    DefCnt := Defs.Count;
    DefCntM1 := DefCnt - 1;
    for I := 0 to DefCntM1 do
    begin
      RawLine := TrimLeft(Defs[I]);
      ArrowPos := Pos('::=', RawLine);
      Name := Trim(Copy(RawLine, 1, ArrowPos - 1));
      FindOrAddRule(Name);
    end;

    for I := 0 to DefCntM1 do
    begin
      RawLine := TrimLeft(Defs[I]);
      ArrowPos := Pos('::=', RawLine);
      Name := Trim(Copy(RawLine, 1, ArrowPos - 1));
      Body := Copy(RawLine, ArrowPos + 3, Length(RawLine));
      R := FindOrAddRule(Name);
      FSource := Body;   // parse this body in isolation
      FPos := 1;
      // Parse into a LOCAL array: parsing may create anonymous helper rules,
      // which SetLength(FRules) and would invalidate a var-alias into FRules.
      SetLength(LocalBody, 0);
      ParseAlternates(LocalBody);
      GrammarAppendElem(LocalBody, getEnd, 0);
      FRules[R] := LocalBody;
    end;
  finally
    Lines.Free;
    Defs.Free;
  end;

  // Every rule body, helper rules included, is in place by now.
  BuildRuleAlternates();

  FRootRule := FRuleNames.IndexOf('root');
  if FRootRule < 0 then
    raise EAssertionFailed.Create('TNNetGrammar: no ''root'' rule defined');
end;

{ TNNetGrammarMachine }

constructor TNNetGrammarMachine.Create(AGrammar: TNNetGrammar;
  AMaxActiveCount: integer);
begin
  inherited Create();
  FGrammar := AGrammar;
  FMaxActiveCount := AMaxActiveCount;
  Reset();
end;

procedure TNNetGrammarMachine.BeginExpansion();
begin
  FScratchCount := 0;
  FAlternateCount := 0;
end;

function TNNetGrammarMachine.IsExpansionFull(): boolean;
const
  // Alternates can meet in one stack, so the stacks alone do not bound the work.
  csAlternatesPerStack = 16;
begin
  Result := (FMaxActiveCount > 0) and ((FScratchCount >= FMaxActiveCount) or
    (FAlternateCount >= FMaxActiveCount * csAlternatesPerStack));
end;

function TNNetGrammarMachine.PackPos(Rule, Idx: integer): integer;
begin
  Result := (Rule shl KGrammarStrideBits) + Idx;
end;

procedure TNNetGrammarMachine.UnpackPos(Pos: integer; out Rule, Idx: integer);
begin
  Rule := Pos shr KGrammarStrideBits;
  Idx := Pos and KGrammarIdxMask;
end;

{$PUSH}{$Q-}{$R-}
function TNNetGrammarMachine.StackHash(const Src: array of integer;
  Len: integer): cardinal;
var
  EntryPos: integer;
begin
  Result := cardinal(Len);
  for EntryPos := 0 to Len - 1 do
    Result := (Result xor cardinal(Src[EntryPos])) * 16777619;
end;
{$POP}

function TNNetGrammarMachine.ScratchHas(const Src: array of integer;
  Len: integer; Hash: cardinal): boolean;
var
  I, FScratchCountM1: integer;
begin
  Result := false;
  FScratchCountM1 := FScratchCount - 1;
  for I := 0 to FScratchCountM1 do
  begin
    // Deep stacks of one length differ anywhere: the hash settles nearly all.
    if (FScratchHash[I] <> Hash) or (FScratchLen[I] <> Len) then continue;
    // #13/App C: exact integer equality via CompareMem (mirrors PrefixEqual).
    if (Len = 0) or CompareMem(@FScratch[I][0], @Src[0], Len * csIntegerSize) then
      exit(true);
  end;
end;

procedure TNNetGrammarMachine.AddStackRaw(const Src: array of integer;
  Len: integer);
var
  Hash: cardinal;
begin
  if (FMaxActiveCount > 0) and (FScratchCount >= FMaxActiveCount) then exit;
  Hash := StackHash(Src, Len);
  if ScratchHas(Src, Len, Hash) then exit;
  if FScratchCount >= Length(FScratch) then
  begin
    SetLength(FScratch, FScratchCount * 2 + 8);
    SetLength(FScratchLen, FScratchCount * 2 + 8);
  end;
  // Not swapped with the active set, so its length can differ from FScratch's.
  if FScratchCount >= Length(FScratchHash) then
    SetLength(FScratchHash, FScratchCount * 2 + 8);
  if Length(FScratch[FScratchCount]) < Len then
    SetLength(FScratch[FScratchCount], Len + 8);
  // Contiguous integer copy -> Move (rule #13 / App. C).
  if Len > 0 then
    Move(Src[0], FScratch[FScratchCount][0], Len * csIntegerSize);
  FScratchLen[FScratchCount] := Len;
  FScratchHash[FScratchCount] := Hash;
  Inc(FScratchCount);
end;

function TNNetGrammarMachine.BeginWorkFrame(const Src: array of integer;
  Len, Capacity: integer): integer;
begin
  // Rule #17: this frame's work buffer comes from the persistent pool. Src is
  // always a shallower slot or an external buffer, never FWorkPool[Result].
  Result := FWorkDepth;
  if Result >= Length(FWorkPool) then SetLength(FWorkPool, Result + 8);
  if Length(FWorkPool[Result]) < Capacity then
    SetLength(FWorkPool[Result], Capacity + 8);
  // Contiguous integer copy -> Move (rule #13 / App. C).
  if Len > 0 then Move(Src[0], FWorkPool[Result][0], Len * csIntegerSize);
  Inc(FWorkDepth);
end;

procedure TNNetGrammarMachine.ExpandWorkFrame(D, Len: integer);
// Descends the stack top: rule-refs are expanded (forking on each alternate),
// getEnd/getAlt pop, terminals (or empty stacks) come to rest in the scratch
// set. A pop only shortens the same frame, so it iterates here instead of
// recursing; recursion is left to the rule-ref fork, whose depth is bounded by
// the grammar nesting + recursion depth of the partial parse.
var
  WLen, TopPos, Rule, Idx: integer;
  Elem: TNNetGrammarElem;
begin
  WLen := Len;
  while true do
  begin
    if WLen = 0 then
    begin
      AddStackRaw(FWorkPool[D], 0);
      exit;
    end;
    TopPos := FWorkPool[D][WLen - 1];
    UnpackPos(TopPos, Rule, Idx);
    // Rule #4/#7: bind the ELEMENT record, not the rule body. A
    // TNNetGrammarElemArray local is managed, so it would cost an
    // fpc_dynarray_assign plus the implicit try/finally frame FPC wraps around
    // the whole routine; the record copy is two words.
    Elem := FGrammar.FRules[Rule][Idx];

    case Elem.ElemType of
      getEnd, getAlt:
        // End of an alternate/rule: pop and continue with the parent.
        Dec(WLen);
      getRuleRef:
        begin
          // The continuation replaces the ref on top. PackPos(Rule, Idx + 1) is
          // TopPos + 1: the element index is the low field of the packed
          // position and cannot carry into the rule field for any rule body
          // shorter than KGrammarStride.
          FWorkPool[D][WLen - 1] := TopPos + 1;
          // Tail call: a ref that ends its alternate leaves a continuation that
          // could only pop, so drop it now. Without this a repetition, which is
          // right recursive, deepens the stack by one entry per repetition, and
          // every later character copies the whole stack.
          if FGrammar.FRules[Rule][Idx + 1].ElemType in [getEnd, getAlt] then
            Dec(WLen);
          // Fork into each alternate of the referenced rule.
          PushRuleAlternates(FWorkPool[D], WLen, Elem.Value);
          exit;
        end;
      else
        begin
          // Terminal top: a valid resting state.
          AddStackRaw(FWorkPool[D], WLen);
          exit;
        end;
    end;
  end;
end;

procedure TNNetGrammarMachine.AddStackExpanded(const Src: array of integer;
  Len: integer);
var
  D: integer;
begin
  D := BeginWorkFrame(Src, Len, Len);
  ExpandWorkFrame(D, Len);
  FWorkDepth := D;
end;

procedure TNNetGrammarMachine.AddStackAdvanced(const Src: array of integer;
  Len, NewTop: integer);
var
  D: integer;
begin
  D := BeginWorkFrame(Src, Len, Len);
  FWorkPool[D][Len - 1] := NewTop;
  ExpandWorkFrame(D, Len);
  FWorkDepth := D;
end;

procedure TNNetGrammarMachine.PushRuleAlternates(const Base: array of integer;
  BaseLen, RuleIdx: integer);
// For each top-level alternate of RuleIdx, push its first-element position atop
// Base[0..BaseLen-1] and expand. An empty alternate's first position is its
// getEnd, which AddStackExpanded pops to continue with Base.
var
  D, A, MaxAltPos, BaseLenP1: integer;
begin
  // The base entries never change across alternates, so they are copied once
  // into this frame's pooled buffer; only the top slot is rewritten per
  // alternate.
  BaseLenP1 := BaseLen + 1;
  D := BeginWorkFrame(Base, BaseLen, BaseLenP1);
  // Rule #27: the alternates' start indices come from the table the grammar
  // built at compile time, so the body is not rescanned for its separators on
  // every fork. Indexed in place: binding the row to a managed local would cost
  // an fpc_dynarray_assign plus a try/finally frame per call.
  MaxAltPos := Length(FGrammar.FRuleAlts[RuleIdx]) - 1;
  for A := 0 to MaxAltPos do
  begin
    // The first alternate always runs, so an expansion never ends without one.
    if (A > 0) and IsExpansionFull() then break;
    Inc(FAlternateCount);
    FWorkPool[D][BaseLen] := PackPos(RuleIdx, FGrammar.FRuleAlts[RuleIdx][A]);
    // Expansion pops and rewrites its frame's entries, so it must run on its
    // own copy - this frame still has to serve the remaining alternates.
    AddStackExpanded(FWorkPool[D], BaseLenP1);
  end;
  FWorkDepth := D;
end;

procedure TNNetGrammarMachine.CommitScratchToActive();
var
  TmpStacks: array of array of integer;
  TmpLen: array of integer;
begin
  // Swap the buffer references instead of copying every stack: the retired
  // active buffers become the next call's scratch. Safe because the builder
  // only ever READS the active set (FeedChar walks FStacks while AddStackRaw
  // fills FScratch) and resets FScratchCount to 0 before reusing it, so no live
  // stack is ever aliased. This is the ping-pong DecodeCTCBeamSearch uses for
  // its prefix buffers.
  TmpStacks := FStacks;
  FStacks := FScratch;
  FScratch := TmpStacks;
  TmpLen := FStackLen;
  FStackLen := FScratchLen;
  FScratchLen := TmpLen;
  FStackCount := FScratchCount;
end;

procedure TNNetGrammarMachine.Reset();
var
  Empty: array of integer;
begin
  Inc(FVersion);
  FStackCount := 0;
  BeginExpansion();
  SetLength(Empty, 0);
  // Seed the active set with every alternate of the root rule.
  PushRuleAlternates(Empty, 0, FGrammar.RootRule);
  CommitScratchToActive();
end;

procedure TNNetGrammarMachine.CopyFrom(Source: TNNetGrammarMachine);
var
  I, SrcStackCountM1: integer;
begin
  Inc(FVersion);
  FGrammar := Source.FGrammar;
  FMaxActiveCount := Source.FMaxActiveCount;
  if Length(FStacks) < Source.FStackCount then
  begin
    SetLength(FStacks, Source.FStackCount);
    SetLength(FStackLen, Source.FStackCount);
  end;
  SrcStackCountM1 := Source.FStackCount - 1;
  for I := 0 to SrcStackCountM1 do
  begin
    if Length(FStacks[I]) < Source.FStackLen[I] then
      SetLength(FStacks[I], Source.FStackLen[I] + 8);
    // Contiguous integer copy -> Move (rule #13 / App. C).
    if Source.FStackLen[I] > 0 then
      Move(Source.FStacks[I][0], FStacks[I][0],
        Source.FStackLen[I] * csIntegerSize);
    FStackLen[I] := Source.FStackLen[I];
  end;
  FStackCount := Source.FStackCount;
end;

function TNNetGrammarMachine.ElemMatches(Pos: integer; C: char): boolean;
var
  Rule, Idx: integer;
  Elem: TNNetGrammarElem;
  InSet: boolean;
begin
  UnpackPos(Pos, Rule, Idx);
  // Rule #4/#7: bind the ELEMENT (a plain record, read up to 4x below), never
  // the rule body. A TNNetGrammarElemArray local is a managed dynamic array, so
  // binding one costs an fpc_dynarray_assign plus the implicit try/finally frame
  // (fpc_pushexceptaddr/setjmp/popaddrstack/finalize) that FPC wraps around any
  // routine holding a managed local - on every call, in a function called once
  // per active stack per candidate character.
  Elem := FGrammar.FRules[Rule][Idx];
  case Elem.ElemType of
    getChar: Result := C = Chr(Elem.Value);
    getCharAny: Result := C <> #0;
    getCharSet, getCharSetNot:
      begin
        // Rule #27: one table read instead of a walk over the class's ranges.
        InSet := FGrammar.FSetTable[Elem.Value][Ord(C)];
        if Elem.ElemType = getCharSet
        then Result := InSet
        else Result := (not InSet) and (C <> #0);
      end;
    else Result := false;
  end;
end;

function TNNetGrammarMachine.FeedChar(C: char): boolean;
var
  I, TopPos, FStackCountM1, StkLen: integer;
begin
  Inc(FVersion);
  BeginExpansion();
  FStackCountM1 := FStackCount - 1;
  for I := 0 to FStackCountM1 do
  begin
    StkLen := FStackLen[I];
    if StkLen = 0 then continue; // a completed stack accepts nothing
    TopPos := FStacks[I][StkLen - 1];
    if ElemMatches(TopPos, C) then
      // The matched element is consumed, so the stack advances to the next
      // element of the same rule - the packed position plus one (the element
      // index is the low field and cannot carry into the rule field). The
      // advance lands directly in the expansion's own work frame, so no
      // intermediate buffer and no second copy.
      AddStackAdvanced(FStacks[I], StkLen, TopPos + 1);
  end;
  Result := FScratchCount > 0;
  CommitScratchToActive();
end;

function TNNetGrammarMachine.FeedString(const S: string): boolean;
var
  I, LenS: integer;
begin
  Result := true;
  LenS := Length(S);
  for I := 1 to LenS do
    if not FeedChar(S[I]) then exit(false);
end;

function TNNetGrammarMachine.CharAllowed(C: char): boolean;
var
  I, TopPos, FStackCountM1: integer;
begin
  Result := false;
  FStackCountM1 := FStackCount - 1;
  for I := 0 to FStackCountM1 do
  begin
    if FStackLen[I] = 0 then continue;
    TopPos := FStacks[I][FStackLen[I] - 1];
    if ElemMatches(TopPos, C) then exit(true);
  end;
end;

function TNNetGrammarMachine.IsComplete(): boolean;
var
  I, FStackCountM1: integer;
begin
  Result := false;
  FStackCountM1 := FStackCount - 1;
  for I := 0 to FStackCountM1 do
    if FStackLen[I] = 0 then exit(true);
end;

function TNNetGrammarMachine.ActiveCount(): integer;
begin
  Result := FStackCount;
end;

{ TNNetGrammarConstraint }

constructor TNNetGrammarConstraint.Create(const GBNFText: string;
  Dict: TStringListInt; MaxActiveCount: integer);
var
  I, Hi: integer;
begin
  inherited Create();
  FGrammar := TNNetGrammar.Create(GBNFText);
  FMachine := TNNetGrammarMachine.Create(FGrammar, MaxActiveCount);
  FProbe := TNNetGrammarMachine.Create(FGrammar, MaxActiveCount);
  FFirstOKVersion := -1; // no table yet; machine versions start above zero
  SetLength(FTokenStr, Dict.GetVocabCount());
  Hi := High(FTokenStr);
  for I := 0 to Hi do
    if I < 2
    then FTokenStr[I] := ''
    else FTokenStr[I] := Dict.DeTokenize(I);
  BuildTokenTables();
end;

constructor TNNetGrammarConstraint.CreateCharLevel(const GBNFText: string;
  VocabSize: integer);
const
  csMaxCharLevelVocab = 256; // Chr() alphabet: a token id is one byte
var
  I, Hi: integer;
begin
  inherited Create();
  // The char-level convention maps token id to Chr(id), so the vocabulary
  // cannot be wider than the byte alphabet - a subword vocabulary would alias
  // ids 256..VocabSize-1 onto bytes instead of failing.
  if VocabSize > csMaxCharLevelVocab then
    raise EArgumentException.Create(
      'TNNetGrammarConstraint.CreateCharLevel: the char-level convention ' +
      '(token id = character code) requires a vocabulary of at most ' +
      IntToStr(csMaxCharLevelVocab) + ' ids; use Create(GBNFText, Dict) for a ' +
      'subword vocabulary.');
  FGrammar := TNNetGrammar.Create(GBNFText);
  FMachine := TNNetGrammarMachine.Create(FGrammar);
  FProbe := TNNetGrammarMachine.Create(FGrammar);
  FFirstOKVersion := -1; // no table yet; machine versions start above zero
  SetLength(FTokenStr, VocabSize);
  Hi := High(FTokenStr);
  for I := 0 to Hi do
    if I < 2
    then FTokenStr[I] := ''
    else FTokenStr[I] := Chr(I);
  BuildTokenTables();
end;

destructor TNNetGrammarConstraint.Destroy();
begin
  FProbe.Free;
  FMachine.Free;
  FGrammar.Free;
  inherited Destroy();
end;

procedure TNNetGrammarConstraint.Reset(const PromptTokens: array of integer);
begin
  // The grammar constrains ONLY the generated text; the prompt is plain
  // conditioning and is NOT fed through the machine.
  FMachine.Reset();
end;

procedure TNNetGrammarConstraint.BuildFirstOK();
var
  C: integer;
begin
  // CharAllowed only reads the active set, so this leaves FMachine (and its
  // version) exactly where it was.
  for C := 0 to 255 do FFirstOK[C] := FMachine.CharAllowed(Chr(C));
  FFirstOKVersion := FMachine.Version;
end;

procedure TNNetGrammarConstraint.BuildTokenTables();
var
  I, Hi: integer;
begin
  Hi := High(FTokenStr);
  SetLength(FTokFirstByte, Hi + 1);
  SetLength(FTokTextKind, Hi + 1);
  for I := 0 to Hi do
    if FTokenStr[I] = '' then
    begin
      FTokFirstByte[I] := 0;
      FTokTextKind[I] := 0;
    end
    else
    begin
      FTokFirstByte[I] := Ord(FTokenStr[I][1]);
      if Length(FTokenStr[I]) = 1
      then FTokTextKind[I] := 1
      else FTokTextKind[I] := 2;
    end;
end;

function TNNetGrammarConstraint.TextTokenAllowed(TokenId: integer): boolean;
var
  S: string;
  I, LenS, Kind: integer;
begin
  Kind := FTokTextKind[TokenId];
  if Kind = 0 then exit(false);
  // Rule #14/#17: FeedChar returns FScratchCount > 0, and the scratch is only
  // ever written inside its "if ElemMatches(TopPos, C)" branch - so a char no
  // active stack top matches can NEVER be fed. CharAllowed decides exactly that,
  // read-only and allocation-free, on FMachine (FProbe would be its clone). The
  // vast majority of the vocabulary dies on its first character, so this guard
  // skips the CopyFrom deep copy and the FeedChar expansion work entirely.
  if not FFirstOK[FTokFirstByte[TokenId]] then exit(false);
  // A one-character token is fully decided by that gate: FeedChar reaches
  // AddStackAdvanced exactly on the stacks whose top ElemMatches, and that call
  // always lands at least one entry in an empty scratch set (AddStackRaw's
  // dedupe cannot reject the first one), so FScratchCount > 0 <=> some top
  // matched <=> CharAllowed. Char-level constraints make this 100% of the
  // vocabulary, and it skips the CopyFrom deep copy plus the feed entirely.
  if Kind = 1 then exit(true);
  // Transitive multi-character validation on a forked machine.
  S := FTokenStr[TokenId];
  LenS := Length(S);
  FProbe.CopyFrom(FMachine);
  for I := 1 to LenS do
    if not FProbe.FeedChar(S[I]) then exit(false);
  Result := true;
end;

function TNNetGrammarConstraint.TokenAllowed(TokenId: integer): boolean;
begin
  if (TokenId < 0) or (TokenId > High(FTokenStr)) then exit(false);
  // Special/EOS ids: legal exactly when the grammar is in a complete state.
  if TokenId < 2 then exit(FMachine.IsComplete());
  // Rule #27: the first-character verdict depends only on the machine state, so
  // it is answered from a 256-entry table rebuilt exactly when the machine's
  // version moves - once per decode step instead of once per vocabulary id.
  if FFirstOKVersion <> FMachine.Version then BuildFirstOK();
  Result := TextTokenAllowed(TokenId);
end;

procedure TNNetGrammarConstraint.MaskAllowed(Probs: TNNetVolume);
var
  I, SizeM1, MaxTokenPos: integer;
  AllowedMass: TNeuralFloat;
  AnyBlocked, A, SpecialOK: boolean;
begin
  // Rule #5: nothing in the row scan feeds FMachine, so TokenAllowed's two
  // per-call machine queries - the first-character table's version check and
  // the special-id completion verdict - are invariant across the whole row and
  // are taken once here instead of once per vocabulary id, along with the
  // virtual dispatch itself.
  if Length(FAllowedBuf) < Probs.Size then SetLength(FAllowedBuf, Probs.Size);
  if FFirstOKVersion <> FMachine.Version then BuildFirstOK();
  SpecialOK := FMachine.IsComplete();
  MaxTokenPos := High(FTokenStr);
  SizeM1 := Probs.Size - 1;
  AllowedMass := 0;
  AnyBlocked := false;
  for I := 0 to SizeM1 do
  begin
    if I > MaxTokenPos then A := false
    else if I < 2 then A := SpecialOK
    else A := TextTokenAllowed(I);
    FAllowedBuf[I] := A;
    if A
    then AllowedMass := AllowedMass + Probs.Raw[I]
    else AnyBlocked := true;
  end;
  ApplyAllowedMask(Probs, AnyBlocked, AllowedMass);
end;

procedure TNNetGrammarConstraint.Commit(TokenId: integer);
begin
  if (TokenId < 2) or (TokenId > High(FTokenStr)) then exit;
  FMachine.FeedString(FTokenStr[TokenId]);
end;

{ JSON-Schema -> GBNF compiler }

const
  // Longest literal in one rule body: longer ones go into groups, because a
  // body holds at most KGrammarStride elements.
  csGBNFLiteralChunkBytes = 1000;
  csJSONSchemaTypes: array[0..6] of string = ('object', 'array', 'string',
    'number', 'integer', 'boolean', 'null');
  csJSONSchemaAnnotations: array[0..5] of string = ('title', 'description',
    'default', 'examples', '$schema', '$id');
  csJSONSchemaKeywords: array[0..12] of string = ('type', 'properties',
    'required', 'additionalProperties', 'items', 'minItems', 'maxItems', 'enum',
    'const', 'anyOf', '$ref', '$defs', 'definitions');
  // The keywords that name the instances of a schema by themselves.
  csJSONSchemaWholeKeywords: array[0..3] of string = ('$ref', 'anyOf', 'enum',
    'const');

type
  // Walks a parsed JSON Schema and appends one GBNF rule per node; the shared
  // rules are csGBNFJSONRules. A $ref binds its rule name before it compiles
  // the definition, so recursion ends there. Coded by Claude (AI).
  TJSONSchemaCompiler = class(TObject)
    private
      FRoot: TJSONData;             // the parsed schema (not owned)
      FRules: TStringList;          // emitted "name ::= body" lines (ordered)
      FAnonCount: integer;          // makes every emitted name unique
      FDefRuleNames: TStringList;   // rule names; Objects: definition nodes
      function NewAnonName(const Hint: string): string;
      procedure Emit(const Name, Body: string);
      // The rule that matches one of Alternates, each a rule name or a group.
      function EmitAlternation(Alternates: TStringList;
        const Hint: string): string;
      // What follows the first Depth characters of a member name that is none of
      // Declared, which all share those characters.
      function EmitOtherNameTail(const Declared: TStringArray;
        Depth: integer): string;
      function CompileObject(Obj: TJSONObject; const Hint: string): string;
      function CompileArray(Obj: TJSONObject; const Hint: string): string;
      function CompileStringNode(Obj: TJSONObject; const Hint: string): string;
      function CompileEnum(Arr: TJSONArray; const Hint: string): string;
      function CompileAnyOf(Arr: TJSONArray; const Hint: string): string;
      function CompileRef(const Ref: string): string;
      function CompileType(Obj: TJSONObject; const TypeName,
        Hint: string): string;
    public
      constructor Create(ARoot: TJSONData);
      destructor Destroy(); override;
      // Compiles one schema node to a rule and returns its NAME (a referenceable
      // GBNF symbol). Hint seeds a readable rule name.
      function Compile(Node: TJSONData; const Hint: string): string;
      // The whole grammar text, root first.
      function Grammar(const RootRuleName: string): string;
  end;

// Parses SchemaJSON, raw UTF-8 or escaped. fpjson needs a widestring manager
// for an escape above ASCII, so this decodes those first.
function ParseJSONSchema(const SchemaJSON: string): TJSONData;
var
  Decoded: string;
  CharPos, EscapeLen, HexLen: integer;
  CodePoint: cardinal;
begin
  Decoded := '';
  CharPos := 1;
  while CharPos <= Length(SchemaJSON) do
  begin
    EscapeLen := 1;
    if SchemaJSON[CharPos] = '\' then
    begin
      EscapeLen := 2;
      if (Copy(SchemaJSON, CharPos + 1, 1) = 'u') and
        HFReadUnicodeEscape(SchemaJSON, CharPos + 2, CodePoint, HexLen) and
        (CodePoint >= 128) then
      begin
        Decoded := Decoded + CodePointToUTF8(CodePoint);
        Inc(CharPos, 2 + HexLen);
        continue;
      end;
    end;
    Decoded := Decoded + Copy(SchemaJSON, CharPos, EscapeLen);
    Inc(CharPos, EscapeLen);
  end;
  Result := HFParseJSONRaw(Decoded);
end;

// The node "#/$defs/Name" or "#/definitions/Name" names, nil when there is none.
function JSONSchemaDefinition(Root: TJSONData; const Ref: string): TJSONData;
var
  Block: TJSONData;
  BlockName, DefName: string;
begin
  Result := nil;
  if not (Root is TJSONObject) then exit;
  for BlockName in TStringArray.Create('$defs', 'definitions') do
    if Copy(Ref, 1, Length(BlockName) + 3) = '#/' + BlockName + '/' then
    begin
      Block := TJSONObject(Root).Find(BlockName);
      DefName := Copy(Ref, Length(BlockName) + 4, Length(Ref));
      DefName := StringReplace(DefName, '~1', '/', [rfReplaceAll]);
      DefName := StringReplace(DefName, '~0', '~', [rfReplaceAll]);
      if Block is TJSONObject then Result := TJSONObject(Block).Find(DefName);
      exit;
    end;
end;

function QuotedJSONString(const S: string): string;
begin
  Result := '"' + StringToJSONString(S) + '"';
end;

// Node as compact JSON. fpjson writes a float with 17 digits and an exponent;
// this writes the short form when it reads back as the same number.
function CompactJSONLiteral(Node: TJSONData): string;
var
  ItemPos: integer;
  PointFormat: TFormatSettings;
  ReadBack: double; // StrToFloatDef gives an extended, which never compares equal
begin
  case Node.JSONType of
    jtString: Result := QuotedJSONString(Node.AsString);
    jtBoolean: if Node.AsBoolean then Result := 'true' else Result := 'false';
    jtNull: Result := 'null';
    jtArray, jtObject:
      begin
        Result := '';
        for ItemPos := 0 to Node.Count - 1 do
        begin
          if ItemPos > 0 then Result := Result + ',';
          if Node.JSONType = jtObject then
            Result := Result +
              QuotedJSONString(TJSONObject(Node).Names[ItemPos]) + ':';
          Result := Result + CompactJSONLiteral(Node.Items[ItemPos]);
        end;
        if Node.JSONType = jtArray then Result := '[' + Result + ']'
        else Result := '{' + Result + '}';
      end;
  else
    Result := Node.AsJSON;
    if Node is TJSONFloatNumber then
    begin
      PointFormat := DefaultFormatSettings;
      PointFormat.DecimalSeparator := '.';
      Result := FloatToStrF(Node.AsFloat, ffGeneral, 15, 0, PointFormat);
      ReadBack := StrToFloatDef(Result, 0, PointFormat);
      if ReadBack <> Node.AsFloat then Result := Node.AsJSON;
    end;
  end;
end;

// S as GBNF "..." literals; S holds no control characters.
function GBNFLiteral(const S: string): string;
var
  ChunkStart: integer;

  function Quoted(const Chunk: string): string;
  begin
    Result := '"' + StringReplace(StringReplace(Chunk, '\', '\\',
      [rfReplaceAll]), '"', '\"', [rfReplaceAll]) + '"';
  end;

begin
  if Length(S) <= csGBNFLiteralChunkBytes then exit(Quoted(S));
  Result := '';
  ChunkStart := 1;
  while ChunkStart <= Length(S) do
  begin
    Result := Result + '(' +
      Quoted(Copy(S, ChunkStart, csGBNFLiteralChunkBytes)) + ') ';
    Inc(ChunkStart, csGBNFLiteralChunkBytes);
  end;
end;

// The names in a "type" node: a text or a list of texts.
function JSONSchemaTypeNames(TypeNode: TJSONData): TStringArray;
var
  ItemPos: integer;
begin
  Result := nil;
  if TypeNode is TJSONString then Result := [TypeNode.AsString]
  else if TypeNode is TJSONArray then
    for ItemPos := 0 to TypeNode.Count - 1 do
      if TypeNode.Items[ItemPos] is TJSONString then
        Result := Concat(Result, [TypeNode.Items[ItemPos].AsString]);
end;

function IsNameInList(const Name: string; const List: array of string): boolean;
var
  ListPos: integer;
begin
  Result := true;
  for ListPos := 0 to High(List) do
    if List[ListPos] = Name then exit;
  Result := false;
end;

constructor TJSONSchemaCompiler.Create(ARoot: TJSONData);
begin
  inherited Create();
  FRoot := ARoot;
  FRules := TStringList.Create();
  FDefRuleNames := TStringList.Create();
end;

destructor TJSONSchemaCompiler.Destroy();
begin
  FDefRuleNames.Free;
  FRules.Free;
  inherited Destroy();
end;

function TJSONSchemaCompiler.NewAnonName(const Hint: string): string;
const
  csMaxHintBytes = 40;
var
  CharPos: integer;
begin
  // The number keeps the name apart from the rules of csGBNFJSONRules.
  Result := '';
  for CharPos := 1 to Min(Length(Hint), csMaxHintBytes) do
    if Hint[CharPos] in ['A'..'Z', 'a'..'z', '0'..'9', '_'] then
      Result := Result + Hint[CharPos];
  if (Result = '') or (Result[1] in ['0'..'9']) then Result := 'r' + Result;
  Inc(FAnonCount);
  Result := Result + '_' + IntToStr(FAnonCount);
end;

procedure TJSONSchemaCompiler.Emit(const Name, Body: string);
begin
  FRules.Add(Name + ' ::= ' + Body);
end;

function TJSONSchemaCompiler.EmitAlternation(Alternates: TStringList;
  const Hint: string): string;
var
  AlternatePos: integer;
  Body: string;
begin
  Body := '';
  for AlternatePos := 0 to Alternates.Count - 1 do
  begin
    if AlternatePos > 0 then Body := Body + ' | ';
    Body := Body + Alternates[AlternatePos];
  end;
  Result := NewAnonName(Hint);
  Emit(Result, Body);
end;

function TJSONSchemaCompiler.EmitOtherNameTail(const Declared: TStringArray;
  Depth: integer): string;
const
  csAnyTail = ' char* "\""';
var
  NextChars, FreeChars: set of char;
  IsDeclared, HasWideNext: boolean;
  Name, Body, CharClass: string;
  Sharing: TStringArray;
  C, RunEnd: char;
begin
  NextChars := [];
  IsDeclared := false;
  HasWideNext := false;
  for Name in Declared do
    if Length(Name) = Depth then IsDeclared := true
    else if Name[Depth + 1] >= #128 then HasWideNext := true
    else Include(NextChars, Name[Depth + 1]);
  // An escape could spell a declared name, so none stands before the first
  // difference; nor does a wide character where a declared name has one.
  FreeChars := [' '..'~'] - ['"', '\'] - NextChars;
  CharClass := '';
  C := ' ';
  while C <= '~' do
  begin
    if C in FreeChars then
    begin
      RunEnd := C;
      while Succ(RunEnd) in FreeChars do RunEnd := Succ(RunEnd);
      if C in ['a'..'z', 'A'..'Z', '0'..'9'] then CharClass := CharClass + C
      else CharClass := CharClass + '\' + C;
      if RunEnd > C then
        if RunEnd in ['a'..'z', 'A'..'Z', '0'..'9'] then
          CharClass := CharClass + '-' + RunEnd
        else CharClass := CharClass + '-\' + RunEnd;
      C := RunEnd;
    end;
    C := Succ(C);
  end;
  Body := '[' + CharClass + ']' + csAnyTail;
  if not HasWideNext then Body := Body + ' | wide' + csAnyTail;
  if not IsDeclared then Body := Body + ' | "\""';
  for C in NextChars - ['"', '\', #0..#31, #127] do
  begin
    Sharing := nil;
    for Name in Declared do
      if (Length(Name) > Depth) and (Name[Depth + 1] = C) then
        Sharing := Concat(Sharing, [Name]);
    Body := Body + ' | "' + C + '" ' + EmitOtherNameTail(Sharing, Depth + 1);
  end;
  Result := NewAnonName('other_name');
  Emit(Result, Body);
end;

function TJSONSchemaCompiler.CompileRef(const Ref: string): string;
var
  DefPos: integer;
  Definition: TJSONData;
begin
  Definition := JSONSchemaDefinition(FRoot, Ref);
  // Unknown $ref -> permissive value (keeps the grammar well-formed).
  if Definition = nil then exit('any');
  DefPos := FDefRuleNames.IndexOfObject(Definition);
  if DefPos >= 0 then exit(FDefRuleNames[DefPos]);
  Result := NewAnonName('def_' + Copy(Ref, LastDelimiter('/', Ref) + 1, 40));
  FDefRuleNames.AddObject(Result, Definition);
  Emit(Result, Compile(Definition, Result));
end;

function TJSONSchemaCompiler.CompileEnum(Arr: TJSONArray;
  const Hint: string): string;
var
  ValuePos: integer;
  Alternate: string;
  Alternates: TStringList;
begin
  // Each value is a group, so a long list still fits in one rule body.
  Alternates := TStringList.Create();
  try
    Alternates.CaseSensitive := true;
    for ValuePos := 0 to Arr.Count - 1 do
    begin
      Alternate := '(' + GBNFLiteral(CompactJSONLiteral(Arr.Items[ValuePos])) +
        ')';
      if Alternates.IndexOf(Alternate) < 0 then Alternates.Add(Alternate);
    end;
    if Alternates.Count = 0 then exit('any');
    Result := EmitAlternation(Alternates, Hint + '_enum');
  finally
    Alternates.Free;
  end;
end;

function TJSONSchemaCompiler.CompileAnyOf(Arr: TJSONArray;
  const Hint: string): string;
var
  BranchPos: integer;
  Alternate: string;
  Alternates: TStringList;
begin
  // oneOf comes here too: nothing keeps a value from matching two branches.
  Alternates := TStringList.Create();
  try
    Alternates.CaseSensitive := true;
    for BranchPos := 0 to Arr.Count - 1 do
    begin
      Alternate := Compile(Arr.Items[BranchPos],
        Hint + '_alt' + IntToStr(BranchPos));
      if Alternates.IndexOf(Alternate) < 0 then Alternates.Add(Alternate);
    end;
    if Alternates.Count = 0 then exit('any');
    Result := EmitAlternation(Alternates, Hint + '_anyof');
  finally
    Alternates.Free;
  end;
end;

function TJSONSchemaCompiler.CompileStringNode(Obj: TJSONObject;
  const Hint: string): string;
var
  Pat, Cls: string;
  P, Q: integer;
begin
  // "pattern" -> a char-class rule built from the FIRST [...] of the regex
  // (full regex is out of scope); otherwise a generic JSON string.
  if Obj.IndexOfName('pattern') >= 0 then
  begin
    Pat := Obj.Get('pattern', '');
    P := Pos('[', Pat);
    if P > 0 then
    begin
      Q := P;
      while (Q <= Length(Pat)) and (Pat[Q] <> ']') do Inc(Q);
      if Q <= Length(Pat) then
      begin
        Cls := Copy(Pat, P, Q - P + 1); // e.g. "[A-Za-z0-9_]"
        // Wrap in quotes: pattern strings are still emitted as JSON strings,
        // so a quote frames one-or-more pattern chars.
        Result := NewAnonName(Hint + '_pat');
        Emit(Result, '"\"" ' + Cls + '+ "\""');
        exit;
      end;
    end;
  end;
  Result := 'string';
end;

function TJSONSchemaCompiler.CompileArray(Obj: TJSONObject;
  const Hint: string): string;
var
  ItemRule, Bounds, Items: string;
  MinItems, MaxItems: integer;
begin
  ItemRule := Compile(Obj.Find('items'), Hint + '_item');
  MinItems := Obj.Get('minItems', 0);
  MaxItems := Obj.Get('maxItems', -1); // -1 = unbounded
  Result := NewAnonName(Hint + '_arr');
  if MaxItems = 0 then
  begin
    Emit(Result, '"[" ws "]"');
    exit;
  end;
  // The first item stands outside the repetition: it has no comma.
  Bounds := IntToStr(Max(MinItems - 1, 0)) + ',';
  if MaxItems > 0 then Bounds := Bounds + IntToStr(MaxItems - 1);
  Items := ItemRule + ' ws ("," ws ' + ItemRule + ' ws){' + Bounds + '}';
  if MinItems <= 0 then Items := '(' + Items + ')?';
  Emit(Result, '"[" ws ' + Items + ' "]"');
end;

function TJSONSchemaCompiler.CompileObject(Obj: TJSONObject;
  const Hint: string): string;
var
  Props: TJSONObject;
  Extra: TJSONData;
  PropPos, PropCount: integer;
  // Members: the rule of a non-empty member list of the properties from PropPos
  // on; '' when there are none left.
  Members, LaterMembers, Rest, Body, ExtraMember, OtherNameTail: string;
  PropNames, RequiredNames: TStringArray;
  IsRequired, IsAnyLaterRequired: boolean;
begin
  Props := nil;
  PropCount := 0;
  if Obj.Find('properties') is TJSONObject then
  begin
    Props := TJSONObject(Obj.Find('properties'));
    PropCount := Props.Count;
  end;
  // Same shape as a "type" list: the texts of an array.
  RequiredNames := JSONSchemaTypeNames(Obj.Find('required'));
  Extra := Obj.Find('additionalProperties');
  Members := '';
  if (Extra is TJSONObject) or
    ((Extra is TJSONBoolean) and Extra.AsBoolean) then
  begin
    if PropCount = 0 then exit('object');
    SetLength(PropNames, PropCount);
    for PropPos := 0 to PropCount - 1 do
      PropNames[PropPos] := Props.Names[PropPos];
    OtherNameTail := EmitOtherNameTail(PropNames, 0);
    ExtraMember := NewAnonName(Hint + '_extra');
    Emit(ExtraMember, '"\"" ' + OtherNameTail + ' ws ":" ws any ws');
    Members := NewAnonName(Hint + '_extras');
    Emit(Members, ExtraMember + ' ("," ws ' + ExtraMember + ')*');
  end;

  IsAnyLaterRequired := false;
  for PropPos := PropCount - 1 downto 0 do
  begin
    IsRequired := IsNameInList(Props.Names[PropPos], RequiredNames);
    LaterMembers := Members;
    Rest := '';
    if LaterMembers <> '' then
    begin
      Rest := ' "," ws ' + LaterMembers;
      if not IsAnyLaterRequired then Rest := ' (' + Rest + ')?';
    end;
    Body := GBNFLiteral(QuotedJSONString(Props.Names[PropPos])) +
      ' ws ":" ws ' + Compile(Props.Items[PropPos],
      Hint + '_' + Props.Names[PropPos]) + ' ws' + Rest;
    // Without this property the list starts at a later one.
    if (LaterMembers <> '') and not IsRequired then
      Body := Body + ' | ' + LaterMembers;
    Members := NewAnonName(Hint + '_from_' + Props.Names[PropPos]);
    Emit(Members, Body);
    IsAnyLaterRequired := IsAnyLaterRequired or IsRequired;
  end;
  if (Members <> '') and not IsAnyLaterRequired then Members := Members + '?';
  Result := NewAnonName(Hint + '_obj');
  Emit(Result, '"{" ws ' + Members + ' "}"');
end;

function TJSONSchemaCompiler.CompileType(Obj: TJSONObject; const TypeName,
  Hint: string): string;
begin
  case TypeName of
    'object': Result := CompileObject(Obj, Hint);
    'array': Result := CompileArray(Obj, Hint);
    'string': Result := CompileStringNode(Obj, Hint);
    'number', 'integer', 'boolean', 'null': Result := TypeName;
  else Result := 'any';
  end;
end;

function TJSONSchemaCompiler.Compile(Node: TJSONData;
  const Hint: string): string;
var
  Obj: TJSONObject;
  TypeNames: TStringArray;
  TypePos: integer;
  Alternate: string;
  Alternates: TStringList;

  function HasOneOf(const Keywords: array of string): boolean;
  var
    Keyword: string;
  begin
    Result := true;
    for Keyword in Keywords do
      if Obj.IndexOfName(Keyword) >= 0 then exit;
    Result := false;
  end;

begin
  if not (Node is TJSONObject) then exit('any');
  Obj := TJSONObject(Node);
  if Obj.IndexOfName('$ref') >= 0 then
    exit(CompileRef(Obj.Get('$ref', '')));
  if Obj.Find('anyOf') is TJSONArray then
    exit(CompileAnyOf(TJSONArray(Obj.Find('anyOf')), Hint));
  if Obj.Find('oneOf') is TJSONArray then
    exit(CompileAnyOf(TJSONArray(Obj.Find('oneOf')), Hint));
  if Obj.Find('enum') is TJSONArray then
    exit(CompileEnum(TJSONArray(Obj.Find('enum')), Hint));
  if Obj.Find('const') <> nil then
  begin
    Result := NewAnonName(Hint + '_const');
    Emit(Result, GBNFLiteral(CompactJSONLiteral(Obj.Find('const'))));
    exit;
  end;

  TypeNames := JSONSchemaTypeNames(Obj.Find('type'));
  // Without a "type", the keywords tell which one is meant.
  if Length(TypeNames) = 0 then
    if HasOneOf(['properties', 'required', 'additionalProperties']) then
      TypeNames := ['object']
    else if HasOneOf(['items', 'minItems', 'maxItems']) then
      TypeNames := ['array']
    else exit('any');
  if Length(TypeNames) = 1 then exit(CompileType(Obj, TypeNames[0], Hint));

  Alternates := TStringList.Create();
  try
    Alternates.CaseSensitive := true;
    for TypePos := 0 to High(TypeNames) do
    begin
      if IsNameInList(TypeNames[TypePos], Copy(TypeNames, 0, TypePos)) then
        continue;
      // A number may be an integer, so the second rule would only repeat it.
      if (TypeNames[TypePos] = 'integer') and
        IsNameInList('number', TypeNames) then continue;
      Alternate := CompileType(Obj, TypeNames[TypePos], Hint);
      if Alternates.IndexOf(Alternate) < 0 then Alternates.Add(Alternate);
    end;
    Result := EmitAlternation(Alternates, Hint + '_types');
  finally
    Alternates.Free;
  end;
end;

function TJSONSchemaCompiler.Grammar(const RootRuleName: string): string;
begin
  Result := 'root ::= ' + RootRuleName + LineEnding + FRules.Text +
    csGBNFJSONRules;
end;

function CompileJSONSchemaToGBNF(const SchemaJSON: string): string;
var
  Root: TJSONData;
  Compiler: TJSONSchemaCompiler;
begin
  Root := ParseJSONSchema(SchemaJSON);
  Compiler := TJSONSchemaCompiler.Create(Root);
  try
    Result := Compiler.Grammar(Compiler.Compile(Root, 'schema'));
  finally
    Compiler.Free;
    Root.Free;
  end;
end;

type
  // Finds what CompileJSONSchemaToGBNF would not hold a value to. Each function
  // returns the problem as one sentence, '' for none. Coded by Claude (AI).
  TJSONSchemaChecker = class(TObject)
    private
      FRoot: TJSONObject;           // the parsed schema (not owned)
      FPropertyCount: integer;      // in all objects so far
      // Definitions on the way to the current one, and those without a cycle.
      FOpenDefinitions, FDoneDefinitions: TFPList;
      function Problem(const Path, Text: string): string;
      function CheckKeywords(Obj: TJSONObject; const Path: string): string;
      function CheckTypes(Obj: TJSONObject; const Path: string): string;
      function CheckObject(Obj: TJSONObject; const Path: string;
        Depth: integer): string;
      function CheckArray(Obj: TJSONObject; const Path: string;
        Depth: integer): string;
      // The nodes of the object that Keyword names, each a schema of Depth.
      function CheckNamedNodes(Obj: TJSONObject; const Keyword, Path: string;
        Depth: integer): string;
      function CheckNode(Node: TJSONData; const Path: string;
        Depth: integer): string;
      // True when "$ref" and "anyOf" alone lead from Node back to Node.
      function IsRefCycle(Node: TJSONData): boolean;
    public
      constructor Create(ARoot: TJSONObject);
      destructor Destroy(); override;
      function Check(): string;
  end;

constructor TJSONSchemaChecker.Create(ARoot: TJSONObject);
begin
  inherited Create();
  FRoot := ARoot;
  FOpenDefinitions := TFPList.Create();
  FDoneDefinitions := TFPList.Create();
end;

destructor TJSONSchemaChecker.Destroy();
begin
  FDoneDefinitions.Free;
  FOpenDefinitions.Free;
  inherited Destroy();
end;

function TJSONSchemaChecker.Problem(const Path, Text: string): string;
begin
  Result := Format('JSON Schema at %s: %s.', [Path, Text]);
end;

function TJSONSchemaChecker.CheckKeywords(Obj: TJSONObject;
  const Path: string): string;
var
  KeywordPos: integer;
  Keyword, WholeKeyword: string;
begin
  Result := '';
  WholeKeyword := '';
  for Keyword in csJSONSchemaWholeKeywords do
    if (WholeKeyword = '') and (Obj.IndexOfName(Keyword) >= 0) then
      WholeKeyword := Keyword;
  for KeywordPos := 0 to Obj.Count - 1 do
  begin
    Keyword := Obj.Names[KeywordPos];
    if IsNameInList(Keyword, csJSONSchemaAnnotations) then continue;
    if not IsNameInList(Keyword, csJSONSchemaKeywords) then
      exit(Problem(Path, Format('"%s" is not supported', [Keyword])));
    if (Keyword = '$defs') or (Keyword = 'definitions') then
    begin
      if Obj <> FRoot then
        exit(Problem(Path, Format('"%s" is supported only at the root',
          [Keyword])));
    end
    else if (WholeKeyword <> '') and (Keyword <> WholeKeyword) and
      not ((Keyword = 'type') and
      ((WholeKeyword = 'enum') or (WholeKeyword = 'const'))) then
      exit(Problem(Path, Format('"%s" together with "%s" is not supported',
        [Keyword, WholeKeyword])));
  end;
end;

function TJSONSchemaChecker.CheckTypes(Obj: TJSONObject;
  const Path: string): string;
var
  TypeNode, Values: TJSONData;
  TypeNames: TStringArray;
  TypeName: string;
  ValuePos: integer;

  function HasType(Value: TJSONData): boolean;
  begin
    case Value.JSONType of
      jtObject: Result := IsNameInList('object', TypeNames);
      jtArray: Result := IsNameInList('array', TypeNames);
      jtString: Result := IsNameInList('string', TypeNames);
      jtBoolean: Result := IsNameInList('boolean', TypeNames);
      jtNull: Result := IsNameInList('null', TypeNames);
    else
      Result := IsNameInList('number', TypeNames) or
        (IsNameInList('integer', TypeNames) and
        (not (Value is TJSONFloatNumber) or (Frac(Value.AsFloat) = 0)));
    end;
  end;

begin
  Result := '';
  TypeNode := Obj.Find('type');
  TypeNames := JSONSchemaTypeNames(TypeNode);
  if TypeNode <> nil then
  begin
    if (Length(TypeNames) = 0) or
      ((TypeNode is TJSONArray) and (TypeNode.Count <> Length(TypeNames))) then
      exit(Problem(Path, '"type" must be the name of a type or a list of them'));
    for TypeName in TypeNames do
      if not IsNameInList(TypeName, csJSONSchemaTypes) then
        exit(Problem(Path, Format('the type "%s" is not supported', [TypeName])));
  end;
  Values := Obj.Find('enum');
  if Values <> nil then
  begin
    if not (Values is TJSONArray) or (Values.Count = 0) or
      (Values.Count > csJSONSchemaMaxChoices) then
      exit(Problem(Path, Format('"enum" must be a list of 1 to %d values',
        [csJSONSchemaMaxChoices])));
    if TypeNode <> nil then
      for ValuePos := 0 to Values.Count - 1 do
        if not HasType(Values.Items[ValuePos]) then
          exit(Problem(Path, Format('value %d of "enum" is not of the "type"',
            [ValuePos + 1])));
  end;
  Values := Obj.Find('const');
  if (Values <> nil) and (TypeNode <> nil) and not HasType(Values) then
    exit(Problem(Path, '"const" is not of the "type"'));
end;

function TJSONSchemaChecker.CheckNamedNodes(Obj: TJSONObject; const Keyword,
  Path: string; Depth: integer): string;
var
  Nodes: TJSONData;
  NodePos: integer;
  NodeName: string;
begin
  Result := '';
  Nodes := Obj.Find(Keyword);
  if Nodes = nil then exit;
  if not (Nodes is TJSONObject) then
    exit(Problem(Path, Format('"%s" must be an object', [Keyword])));
  for NodePos := 0 to Nodes.Count - 1 do
  begin
    NodeName := TJSONObject(Nodes).Names[NodePos];
    // fpjson cuts a longer name at 255 bytes without a word.
    if Length(NodeName) >= 255 then
      exit(Problem(Path, Format('a name in "%s" is longer than 254 bytes',
        [Keyword])));
    Result := CheckNode(Nodes.Items[NodePos], Path + '/' + Keyword + '/' +
      NodeName, Depth);
    if Result <> '' then exit;
  end;
end;

function TJSONSchemaChecker.CheckObject(Obj: TJSONObject; const Path: string;
  Depth: integer): string;
var
  Props, Required, Extra: TJSONData;
  NamePos: integer;
begin
  Extra := Obj.Find('additionalProperties');
  if (Extra <> nil) and not (Extra is TJSONBoolean) then
    exit(Problem(Path, '"additionalProperties" must be true or false'));
  Props := Obj.Find('properties');
  if Props is TJSONObject then Inc(FPropertyCount, Props.Count);
  if FPropertyCount > csJSONSchemaMaxProperties then
    exit(Problem(Path, Format('the schema has more than %d properties',
      [csJSONSchemaMaxProperties])));
  Result := CheckNamedNodes(Obj, 'properties', Path, Depth + 1);
  Required := Obj.Find('required');
  if (Result <> '') or (Required = nil) then exit;
  if not (Required is TJSONArray) then
    exit(Problem(Path, '"required" must be a list of names'));
  for NamePos := 0 to Required.Count - 1 do
  begin
    if not (Required.Items[NamePos] is TJSONString) then
      exit(Problem(Path, '"required" must be a list of names'));
    if not (Props is TJSONObject) or
      (TJSONObject(Props).IndexOfName(Required.Items[NamePos].AsString) < 0) then
      exit(Problem(Path, Format('"required" names "%s", which is not in' +
        ' "properties"', [Required.Items[NamePos].AsString])));
  end;
end;

function TJSONSchemaChecker.CheckArray(Obj: TJSONObject; const Path: string;
  Depth: integer): string;
var
  Bounds: array[0..1] of int64;
  BoundPos: integer;
  Node: TJSONData;
const
  csBoundNames: array[0..1] of string = ('minItems', 'maxItems');
begin
  Bounds[0] := 0;
  Bounds[1] := csJSONSchemaMaxItems;
  for BoundPos := 0 to 1 do
  begin
    Node := Obj.Find(csBoundNames[BoundPos]);
    if Node = nil then continue;
    Bounds[BoundPos] := -1;
    if (Node is TJSONIntegerNumber) or (Node is TJSONInt64Number) then
      Bounds[BoundPos] := Node.AsInt64;
    if (Bounds[BoundPos] < 0) or (Bounds[BoundPos] > csJSONSchemaMaxItems) then
      exit(Problem(Path, Format('"%s" must be a whole number from 0 to %d',
        [csBoundNames[BoundPos], csJSONSchemaMaxItems])));
  end;
  if Bounds[0] > Bounds[1] then
    exit(Problem(Path, '"minItems" is above "maxItems"'));
  Result := '';
  Node := Obj.Find('items');
  if Node <> nil then Result := CheckNode(Node, Path + '/items', Depth + 1);
end;

function TJSONSchemaChecker.CheckNode(Node: TJSONData; const Path: string;
  Depth: integer): string;
var
  Obj: TJSONObject;
  Ref, Branches: TJSONData;
  BranchPos: integer;
begin
  if not (Node is TJSONObject) then
    exit(Problem(Path, 'a schema must be an object'));
  if Depth > csJSONSchemaMaxDepth then
    exit(Problem(Path, Format('the schema is nested deeper than %d levels',
      [csJSONSchemaMaxDepth])));
  Obj := TJSONObject(Node);
  Result := CheckKeywords(Obj, Path);
  if Result = '' then Result := CheckTypes(Obj, Path);
  if Result = '' then Result := CheckObject(Obj, Path, Depth);
  if Result = '' then Result := CheckArray(Obj, Path, Depth);
  if Result <> '' then exit;
  Ref := Obj.Find('$ref');
  if (Ref <> nil) and (not (Ref is TJSONString) or
    (JSONSchemaDefinition(FRoot, Ref.AsString) = nil)) then
    exit(Problem(Path, '"$ref" must name an entry of "$defs" or "definitions",' +
      ' as in "#/$defs/name"'));
  Branches := Obj.Find('anyOf');
  if Branches = nil then exit;
  if not (Branches is TJSONArray) or (Branches.Count = 0) or
    (Branches.Count > csJSONSchemaMaxChoices) then
    exit(Problem(Path, Format('"anyOf" must be a list of 1 to %d schemas',
      [csJSONSchemaMaxChoices])));
  for BranchPos := 0 to Branches.Count - 1 do
  begin
    Result := CheckNode(Branches.Items[BranchPos],
      Path + '/anyOf/' + IntToStr(BranchPos), Depth + 1);
    if Result <> '' then exit;
  end;
end;

function TJSONSchemaChecker.IsRefCycle(Node: TJSONData): boolean;
var
  Next: TJSONData;
  BranchPos: integer;
begin
  if FOpenDefinitions.IndexOf(Node) >= 0 then exit(true);
  if FDoneDefinitions.IndexOf(Node) >= 0 then exit(false);
  Result := false;
  FOpenDefinitions.Add(Node);
  Next := TJSONObject(Node).Find('$ref');
  if Next <> nil then
    Result := IsRefCycle(JSONSchemaDefinition(FRoot, Next.AsString));
  Next := TJSONObject(Node).Find('anyOf');
  if Next <> nil then
    for BranchPos := 0 to Next.Count - 1 do
      Result := Result or IsRefCycle(Next.Items[BranchPos]);
  FOpenDefinitions.Remove(Node);
  FDoneDefinitions.Add(Node);
end;

function TJSONSchemaChecker.Check(): string;
var
  Definitions: TJSONData;
  BlockName: string;
  DefPos: integer;
begin
  Result := CheckNode(FRoot, '#', 1);
  for BlockName in TStringArray.Create('$defs', 'definitions') do
    if Result = '' then
      Result := CheckNamedNodes(FRoot, BlockName, '#', 1);
  if Result <> '' then exit;
  for BlockName in TStringArray.Create('$defs', 'definitions') do
  begin
    Definitions := FRoot.Find(BlockName);
    if Definitions = nil then continue;
    for DefPos := 0 to Definitions.Count - 1 do
      if IsRefCycle(Definitions.Items[DefPos]) then
        exit(Problem('#/' + BlockName + '/' +
          TJSONObject(Definitions).Names[DefPos],
          '"$ref" leads back to itself'));
  end;
end;

function JSONSchemaProblem(const SchemaJSON: string): string;
var
  Root: TJSONData;
  Checker: TJSONSchemaChecker;
begin
  if Length(SchemaJSON) > csJSONSchemaMaxBytes then
    exit(Format('The JSON Schema is longer than %d bytes.',
      [csJSONSchemaMaxBytes]));
  if UTF8Encode(UTF8Decode(SchemaJSON)) <> SchemaJSON then
    exit('The JSON Schema is not UTF-8 text.');
  Root := nil;
  Checker := nil;
  try
    try
      Root := ParseJSONSchema(SchemaJSON);
    except
      on E: Exception do exit('The JSON Schema is not valid JSON.');
    end;
    if not (Root is TJSONObject) then
      exit('The JSON Schema must be an object.');
    Checker := TJSONSchemaChecker.Create(TJSONObject(Root));
    Result := Checker.Check();
  finally
    Checker.Free;
    Root.Free;
  end;
end;

function CreateJSONSchemaConstraint(const SchemaJSON: string;
  Dict: TStringListInt): TNNetGrammarConstraint;
begin
  Result := TNNetGrammarConstraint.Create(
    CompileJSONSchemaToGBNF(SchemaJSON), Dict, csJSONSchemaMaxActiveCount);
end;

{ TNNetLogitsProcessor }

function TNNetLogitsProcessor.ExpectsProbabilities(): boolean;
begin
  Result := true;
end;

procedure TNNetLogitsProcessor.Reset(const PromptTokens: array of integer);
begin
  // Default: stateless processor, nothing to rewind.
end;

procedure TNNetLogitsProcessor.Commit(TokenId: integer);
begin
  // Default: stateless processor, nothing to advance.
end;

{ TNNetTemperatureProcessor }

constructor TNNetTemperatureProcessor.Create(Temperature: TNeuralFloat);
begin
  inherited Create();
  FTemperature := Temperature;
end;

procedure TNNetTemperatureProcessor.ProcessRow(Row: TNNetVolume);
var
  I, SizeM1: integer;
  T, MaxP, LogMaxP, Sum, InvT: TNeuralFloat;
  RowPtr: TNeuralFloatArrPtr;
  RowSize: integer;
begin
  T := FTemperature;
  // Temperature 1.0 is a bit-for-bit no-op (p^(1/1) renormalized would
  // already be the identity, but skipping avoids float round-trips).
  if T = 1.0 then exit;
  if T < csDecodeMinTemperature then T := csDecodeMinTemperature;
  RowSize := Row.Size;
  SizeM1 := RowSize - 1;
  RowPtr := TNeuralFloatArrPtr(Row.GetRawPtr(0));
  // Rule #13/#18: the max scan is MaxValue - MaxPos without the index, whose
  // scalar fallback is this loop element for element (strict >, so the first
  // occurrence wins on both paths) and whose AVX2/64-bit path reduces sixteen
  // elements per iteration over the whole vocabulary row.
  MaxP := TNNetVolume.MaxValue(RowPtr, RowSize);
  // Defensive: an all-zero (or negative-degenerate) row is left untouched,
  // mirroring MaskAllowed's zero-mass fallback.
  if MaxP <= 0 then exit;
  // Stable log-space exponentiation: exp((ln p - ln max_p)/T). The argument
  // is always <= 0 (SafeLogProb is monotone and clamps zeros), so the max
  // element maps to (approximately) 1 and nothing overflows; with T at the
  // clamp the row degenerates to one-hot argmax (greedy).
  // Rule #13/App D: the whole body is a uniform in-place op sequence. Reproduce
  // SafeLogProb's 1e-30 floor before Ln (zeros/negatives would hit the Cephes
  // logf domain edge), then Ln / Mul / ExpShiftSum in place. Distributing InvT
  // over the shift - exp(ln p * InvT - LogMaxP * InvT) instead of
  // exp((ln p - LogMaxP) * InvT) - is the same quantity re-associated, so that
  // the subtract, the exponential and the renormalizing sum collapse into
  // ExpShiftSum's single fused pass instead of an Add, an Exp and a GetSum.
  // There is no clamp primitive, so the 1e-30 floor stays scalar.
  LogMaxP := SafeLogProb(MaxP);
  InvT := 1.0 / T;
  for I := 0 to SizeM1 do
    if RowPtr^[I] < 1e-30 then RowPtr^[I] := 1e-30;
  TNNetVolume.Ln(RowPtr, RowPtr, RowSize);
  Row.Mul(InvT);
  Sum := TNNetVolume.ExpShiftSum(RowPtr, RowPtr, LogMaxP * InvT, RowSize);
  if Sum <= 0 then Sum := 1.0;
  Row.Mul(1.0 / Sum);
end;

{ TNNetPenaltyProcessor }

constructor TNNetPenaltyProcessor.Create(pPenalty: TNNetTokenHistoryPenalty;
  pOwnsPenalty: boolean = false);
begin
  inherited Create();
  FPenalty := pPenalty;
  FOwnsPenalty := pOwnsPenalty;
end;

destructor TNNetPenaltyProcessor.Destroy();
begin
  if FOwnsPenalty then FPenalty.Free;
  inherited Destroy();
end;

procedure TNNetPenaltyProcessor.Reset(const PromptTokens: array of integer);
var
  I, Hi: integer;
begin
  // Fresh sequence: clear the history and register the prompt tokens so the
  // penalties see the WHOLE context (the streamed loop's convention).
  FPenalty.ResetHistory();
  Hi := High(PromptTokens);
  for I := 0 to Hi do FPenalty.RegisterToken(PromptTokens[I]);
end;

procedure TNNetPenaltyProcessor.ProcessRow(Row: TNNetVolume);
begin
  // Probability-domain rule (p^r, exp() factors, renormalize) - the row is
  // post-softmax per the chain's domain convention.
  FPenalty.ApplyToProbabilities(Row);
end;

procedure TNNetPenaltyProcessor.Commit(TokenId: integer);
begin
  FPenalty.RegisterToken(TokenId);
end;

{ TNNetConstraintProcessor }

constructor TNNetConstraintProcessor.Create(pConstraint: TNNetTokenConstraint;
  pOwnsConstraint: boolean = false);
begin
  inherited Create();
  FConstraint := pConstraint;
  FOwnsConstraint := pOwnsConstraint;
end;

destructor TNNetConstraintProcessor.Destroy();
begin
  if FOwnsConstraint then FConstraint.Free;
  inherited Destroy();
end;

procedure TNNetConstraintProcessor.Reset(const PromptTokens: array of integer);
begin
  FConstraint.Reset(PromptTokens);
end;

procedure TNNetConstraintProcessor.ProcessRow(Row: TNNetVolume);
begin
  FConstraint.MaskAllowed(Row);
end;

procedure TNNetConstraintProcessor.Commit(TokenId: integer);
begin
  FConstraint.Commit(TokenId);
end;

{ TNNetNoRepeatNGramProcessor }

constructor TNNetNoRepeatNGramProcessor.Create(pNGramSize: integer);
begin
  inherited Create();
  FNGramSize := pNGramSize;
  SetLength(FHistory, 0);
  FLen := 0;
end;

procedure TNNetNoRepeatNGramProcessor.AppendToken(TokenId: integer);
begin
  // Amortized growth: the history grows by emitted tokens only.
  if FLen >= Length(FHistory) then
    SetLength(FHistory, (FLen + 1) * 2);
  FHistory[FLen] := TokenId;
  Inc(FLen);
end;

procedure TNNetNoRepeatNGramProcessor.Reset(
  const PromptTokens: array of integer);
var
  I, Hi, SlotHi: integer;
begin
  // Fresh sequence: the history is the WHOLE context (prompt tokens), so the
  // first generated step already sees prompt n-grams (HF semantics).
  FLen := 0;
  Hi := High(PromptTokens);
  for I := 0 to Hi do AppendToken(PromptTokens[I]);
  // Rewind the index; the table capacity is kept for the next run.
  FIdxLen := 0;
  FIdxCount := 0;
  SlotHi := High(FIdxSlot);
  for I := 0 to SlotHi do FIdxSlot[I] := -1;
end;

// FNV-1a over the (NGramSize-1)-token key at Pos. The multiply/xor mixing
// wraps around cardinal on purpose: checks stay off here even in debug builds,
// where -Co would turn the wrap into EIntOverflow.
{$PUSH}
{$Q-}{$R-}
function TNNetNoRepeatNGramProcessor.NGramHash(Pos: integer): cardinal;
var
  K, KeyHi: integer;
  H: cardinal;
begin
  H := 2166136261;
  KeyHi := FNGramSize - 2; // NGramSize-1 key tokens
  for K := 0 to KeyHi do
    H := (H xor cardinal(FHistory[Pos + K])) * 16777619;
  Result := H;
end;
{$POP}

procedure TNNetNoRepeatNGramProcessor.IndexGrow();
var
  Old: array of integer;
  I, OldHi, NewLen, Pos, Slot: integer;
begin
  // Amortized doubling of a persistent field (rule #17): O(log n) times per
  // generation, never per token.
  NewLen := Length(FIdxSlot) * 2;
  if NewLen < 64 then NewLen := 64;
  Old := FIdxSlot;
  OldHi := High(Old);
  FIdxSlot := nil;
  SetLength(FIdxSlot, NewLen);
  FIdxMask := NewLen - 1;
  for I := 0 to NewLen - 1 do FIdxSlot[I] := -1;
  for I := 0 to OldHi do
  begin
    Pos := Old[I];
    if Pos < 0 then continue;
    Slot := NGramHash(Pos) and FIdxMask;
    while FIdxSlot[Slot] >= 0 do Slot := (Slot + 1) and FIdxMask;
    FIdxSlot[Slot] := Pos;
  end;
end;

procedure TNNetNoRepeatNGramProcessor.IndexInsert(Pos: integer);
var
  Slot: integer;
begin
  // Keep the load factor at or below 3/4 so a probe run always ends on an
  // empty slot.
  if (FIdxCount + 1) * 4 > Length(FIdxSlot) * 3 then IndexGrow();
  Slot := NGramHash(Pos) and FIdxMask;
  while FIdxSlot[Slot] >= 0 do Slot := (Slot + 1) and FIdxMask;
  FIdxSlot[Slot] := Pos;
  Inc(FIdxCount);
end;

procedure TNNetNoRepeatNGramProcessor.EnsureIndex();
var
  NM1, J, StartJ, EndJ: integer;
begin
  // Index every n-gram start position that fits in the history: J is valid
  // while J+NGramSize-1 <= FLen-1. FIdxLen records how much history is already
  // covered, so a step normally inserts exactly one new position.
  NM1 := FNGramSize - 1;
  StartJ := FIdxLen - NM1;
  if StartJ < 0 then StartJ := 0;
  EndJ := FLen - NM1 - 1;
  for J := StartJ to EndJ do IndexInsert(J);
  FIdxLen := FLen;
end;

procedure TNNetNoRepeatNGramProcessor.ProcessRow(Row: TNNetVolume);
var
  I, Size, SuffixStart, Slot, Pos, Last, NM1, KeyBytes, Id: integer;
  BannedCountM1: integer;
  KeptMass, InvKept: TNeuralFloat;
begin
  // OFF: an n-gram of size <= 1 has no (n-1)-suffix to key on.
  if FNGramSize <= 1 then exit;
  NM1 := FNGramSize - 1;
  // Need at least NM1 history tokens to form the suffix AND one preceding
  // n-gram (a position p with the same suffix and a follower): the earliest
  // such follower sits at index FNGramSize-1, so we need FLen >= FNGramSize.
  if FLen < FNGramSize then exit;
  Size := Row.Size;
  // Clear ONLY what the previous call set (rule #13 would still be a whole
  // vocabulary pass; the ban set is a handful of ids).
  BannedCountM1 := FBannedCount - 1;
  for I := 0 to BannedCountM1 do FBanBuf[FBannedIds[I]] := false;
  FBannedCount := 0;
  if Length(FBanBuf) < Size then SetLength(FBanBuf, Size);
  EnsureIndex();
  // Current (n-1)-token suffix is the LAST NM1 tokens of the history. The
  // banned continuations are the followers of every earlier occurrence of that
  // same suffix - exactly the index entries whose key equals it. The index
  // covers J in [0, FLen-NM1-1] = [0, SuffixStart-1], the range the linear
  // history rescan used to walk per token.
  SuffixStart := FLen - NM1;
  KeyBytes := NM1 * csIntegerSize;
  Slot := NGramHash(SuffixStart) and FIdxMask;
  while FIdxSlot[Slot] >= 0 do
  begin
    Pos := FIdxSlot[Slot];
    // Exact integer key equality via CompareMem (mirrors ScratchHas).
    if CompareMem(@FHistory[Pos], @FHistory[SuffixStart], KeyBytes) then
    begin
      Last := FHistory[Pos + NM1];
      if (Last >= 0) and (Last < Size) and (not FBanBuf[Last]) then
      begin
        FBanBuf[Last] := true;
        if FBannedCount >= Length(FBannedIds) then
        begin
          SetLength(FBannedIds, (FBannedCount + 1) * 2);
          SetLength(FBannedProb, (FBannedCount + 1) * 2);
        end;
        FBannedIds[FBannedCount] := Last;
        Inc(FBannedCount);
      end;
    end;
    Slot := (Slot + 1) and FIdxMask;
  end;
  if FBannedCount = 0 then exit;
  // Probability-domain ban: zero the banned tokens and renormalize the
  // surviving mass (image of logit -> -inf before softmax). Zeroing FIRST lets
  // GetSum (one AVX pass) produce the kept mass, replacing two branchy
  // vocabulary loops. The row is a probability distribution (no negative
  // entries), so the sum of the kept values is zero exactly when every one of
  // them is zero - the zero-mass fallback (leave the row UNTOUCHED, mirroring
  // MaskAllowed) therefore fires on exactly the same inputs as the masked
  // accumulation it replaces.
  BannedCountM1 := FBannedCount - 1;
  for I := 0 to BannedCountM1 do
  begin
    Id := FBannedIds[I];
    FBannedProb[I] := Row.Raw[Id];
    Row.Raw[Id] := 0;
  end;
  KeptMass := Row.GetSum();
  if KeptMass <= 0 then
  begin
    for I := 0 to BannedCountM1 do Row.Raw[FBannedIds[I]] := FBannedProb[I];
    exit;
  end;
  InvKept := 1.0 / KeptMass;
  // #13/#18: scale the whole row once (AVX in-place); the banned entries are
  // already zero and stay zero.
  Row.Mul(InvKept);
end;

procedure TNNetNoRepeatNGramProcessor.Commit(TokenId: integer);
begin
  AppendToken(TokenId);
end;

{ TNNetSequenceBiasProcessor }

constructor TNNetSequenceBiasProcessor.Create();
begin
  inherited Create();
  SetLength(FSequences, 0);
  SetLength(FBiases, 0);
  FCount := 0;
  SetLength(FHistory, 0);
  FLen := 0;
end;

procedure TNNetSequenceBiasProcessor.AddSequenceBias(
  const Sequence: array of integer; Bias: TNeuralFloat);
var
  I, J, Len, FCountM1, LenM1: integer;
  Same: boolean;
begin
  Len := Length(Sequence);
  if Len = 0 then
    raise EArgumentException.Create(
      'TNNetSequenceBiasProcessor.AddSequenceBias: empty sequence.');
  LenM1 := Len - 1;
  FCountM1 := FCount - 1;
  // Re-adding the same sequence OVERWRITES its bias (HF dict semantics).
  for I := 0 to FCountM1 do
    if Length(FSequences[I]) = Len then
    begin
      Same := true;
      for J := 0 to LenM1 do
        if FSequences[I][J] <> Sequence[J] then
        begin
          Same := false;
          break;
        end;
      if Same then
      begin
        FBiases[I] := Bias;
        exit;
      end;
    end;
  if FCount >= Length(FSequences) then
  begin
    SetLength(FSequences, (FCount + 1) * 2);
    SetLength(FBiases, (FCount + 1) * 2);
  end;
  SetLength(FSequences[FCount], Len);
  // Contiguous integer copy -> Move (rule #13 / App. C).
  if Len > 0 then
    Move(Sequence[0], FSequences[FCount][0], Len * csIntegerSize);
  FBiases[FCount] := Bias;
  Inc(FCount);
end;

procedure TNNetSequenceBiasProcessor.AddBadWord(
  const Sequence: array of integer);
begin
  AddSequenceBias(Sequence, csSequenceBiasBanBias);
end;

procedure TNNetSequenceBiasProcessor.AppendToken(TokenId: integer);
begin
  if FLen >= Length(FHistory) then
    SetLength(FHistory, (FLen + 1) * 2);
  FHistory[FLen] := TokenId;
  Inc(FLen);
end;

procedure TNNetSequenceBiasProcessor.Reset(
  const PromptTokens: array of integer);
var
  I, Hi: integer;
begin
  // Fresh sequence: the history is the WHOLE context (prompt tokens), so a
  // multi-token bias whose lead-in sits in the prompt fires on step one.
  FLen := 0;
  Hi := High(PromptTokens);
  for I := 0 to Hi do AppendToken(PromptTokens[I]);
end;

procedure TNNetSequenceBiasProcessor.ProcessRow(Row: TNNetVolume);
var
  I, K, Len, PrefLen, HistStart, Final, Size, OldLen: integer;
  FCountM1, PrefLenM1, TouchedM1: integer;
  Match: boolean;
  KeptMass, InvKept: TNeuralFloat;
  Seq: TNeuralIntegerArray; // #7: bind this sequence once (reference copy)
begin
  if FCount = 0 then exit;
  Size := Row.Size;
  FCountM1 := FCount - 1;
  // Per-token multiplicative factor (exp of the accumulated additive logit
  // bias), 1.0 = untouched. Biases on the SAME final token ADD in logit space
  // = multiply in probability space, matching HF (which sums into the logit).
  // Only matched finals are primed here - the rest of the buffer rests at the
  // -1.0 clean sentinel, so nothing walks the vocabulary to set up.
  if Length(FScaleBuf) < Size then
  begin
    OldLen := Length(FScaleBuf);
    SetLength(FScaleBuf, Size);
    for I := OldLen to Size - 1 do FScaleBuf[I] := -1.0;
  end;
  FTouchedCount := 0;
  for I := 0 to FCountM1 do
  begin
    Seq := FSequences[I];        // #7: bind once per I, then index the local
    Len := Length(Seq);
    Final := Seq[Len - 1];
    if (Final < 0) or (Final >= Size) then continue;
    // The (Len-1)-token prefix must be a SUFFIX of the generated history. A
    // single-token sequence has an empty prefix -> always matches (an
    // unconditional bias).
    PrefLen := Len - 1;
    if PrefLen > FLen then continue; // not enough history for the lead-in
    Match := true;
    HistStart := FLen - PrefLen;
    PrefLenM1 := PrefLen - 1;
    for K := 0 to PrefLenM1 do
      if FHistory[HistStart + K] <> Seq[K] then
      begin
        Match := false;
        break;
      end;
    if not Match then continue;
    if FScaleBuf[Final] < 0 then // first match on this final in this call
    begin
      if FTouchedCount >= Length(FTouched) then
      begin
        SetLength(FTouched, (FTouchedCount + 1) * 2);
        SetLength(FTouchedOrig, (FTouchedCount + 1) * 2);
      end;
      FScaleBuf[Final] := 1.0;
      FTouched[FTouchedCount] := Final;
      Inc(FTouchedCount);
    end;
    // exp(csSequenceBiasBanBias) underflows to exactly 0 (the hard-ban image);
    // a finite bias scales the probability by exp(bias). A ban therefore wins
    // over any later finite bias on the same final: 0 * exp(bias) = 0.
    if FBiases[I] <= csSequenceBiasBanBias then
      FScaleBuf[Final] := 0
    else
      // Rule #16: fast trap-free exp on the per-token processor path.
      FScaleBuf[Final] := FScaleBuf[Final] * NeuralExp(FBiases[I]);
  end;
  // Probability-domain realization of "logit += bias": p *= exp(bias), then
  // renormalize. Only the matched finals change, so they are scaled in place
  // (saving the originals) and the scaled mass is one AVX GetSum over the row
  // - two vocabulary passes instead of a fill, a dot product, an elementwise
  // multiply and a scale. Every entry still ends up as p * scale * InvKept.
  TouchedM1 := FTouchedCount - 1;
  for I := 0 to TouchedM1 do
  begin
    Final := FTouched[I];
    FTouchedOrig[I] := Row.Raw[Final];
    Row.Raw[Final] := FTouchedOrig[I] * FScaleBuf[Final];
    FScaleBuf[Final] := -1.0; // back to the clean sentinel
  end;
  KeptMass := Row.GetSum();
  // Zero-mass fallback: leave the row UNTOUCHED (the MaskAllowed convention)
  // instead of emitting a degenerate all-zero distribution. The row is a
  // probability distribution and every scale is non-negative, so the scaled
  // mass is zero exactly when every scaled entry is zero - the same inputs the
  // dot-product form fell back on.
  if KeptMass <= 0 then
  begin
    for I := 0 to TouchedM1 do Row.Raw[FTouched[I]] := FTouchedOrig[I];
    exit;
  end;
  InvKept := 1.0 / KeptMass;
  Row.Mul(InvKept);
end;

procedure TNNetSequenceBiasProcessor.Commit(TokenId: integer);
begin
  AppendToken(TokenId);
end;

{ TNNetWatermarkLogitsProcessor }

// Green-list membership for a token given the ALREADY-COMPUTED per-step seed
// (= SplitMix64(UInt32(PrevToken) xor Key)). Factored out so a caller
// scanning the whole vocab for one (PrevToken, Key) can hoist that first mix
// out of the loop instead of repeating it per token. The Seed+TokenId sum
// wraps around UInt64 by design; checks stay off (debug -Co safe).
{$PUSH}
{$Q-}{$R-}
// Threshold form: compares the top-53-bit integer draw directly against
// GammaThresh (= Gamma * 2^53), letting a per-vocab caller hoist the Gamma*2^53
// scale once instead of dividing every draw by 2^53. Bit-exact vs the Frac<Gamma
// form: H shr 11 is <= 53 bits (converts to double exactly) and both scalings
// are exact power-of-2 exponent shifts.
function WatermarkGreenFromSeedThresh(Seed: UInt64; TokenId: integer;
  GammaThresh: double): boolean;
begin
  Result := (SplitMix64(Seed + UInt64(UInt32(TokenId))) shr 11) < GammaThresh;
end;

function WatermarkGreenFromSeed(Seed: UInt64; TokenId: integer;
  Gamma: TNeuralFloat): boolean;
begin
  // Delegate to the threshold form so IsGreen / DetectWatermark parity is
  // preserved (same bit-exact test, one scaling site).
  Result := WatermarkGreenFromSeedThresh(Seed, TokenId,
    Gamma * 9007199254740992.0); // 2^53
end;
{$POP}

constructor TNNetWatermarkLogitsProcessor.Create(pKey: UInt64;
  pGamma: TNeuralFloat = 0.25; pDelta: TNeuralFloat = 2.0);
begin
  inherited Create();
  FKey := pKey;
  FGamma := pGamma;
  // Sets FDelta and precomputes FExpDelta (setup path; RTL Exp is fine here).
  SetDelta(pDelta);
  FPrevToken := -1;
end;

procedure TNNetWatermarkLogitsProcessor.SetDelta(pDelta: TNeuralFloat);
begin
  FDelta := pDelta;
  // RTL Exp on the setup/config path per #16; ProcessRow reads FExpDelta only.
  if pDelta > 0 then FExpDelta := Exp(pDelta) else FExpDelta := 1.0;
end;

// The XOR-fold and Seed+TokenId sum below wrap around UInt64 by design;
// checks stay off so debug builds (-Co) do not raise EIntOverflow on them.
{$PUSH}
{$Q-}{$R-}
class function TNNetWatermarkLogitsProcessor.IsGreen(pKey: UInt64;
  PrevToken, TokenId: integer; Gamma: TNeuralFloat): boolean;
var
  Seed: UInt64;
begin
  // Seed the per-step PRNG from the previous token XOR the key (the h=1
  // "left-hash" rule of Kirchenbauer et al.); mixing once decorrelates
  // adjacent seeds. The token id is folded in and finalized so each token's
  // membership is an independent uniform draw in [0,1); green iff below Gamma.
  Seed := SplitMix64(UInt64(UInt32(PrevToken)) xor pKey);
  Result := WatermarkGreenFromSeed(Seed, TokenId, Gamma);
end;
{$POP}

procedure TNNetWatermarkLogitsProcessor.Reset(
  const PromptTokens: array of integer);
begin
  if Length(PromptTokens) > 0 then
    FPrevToken := PromptTokens[High(PromptTokens)]
  else
    FPrevToken := -1;
end;

procedure TNNetWatermarkLogitsProcessor.ProcessRow(Row: TNNetVolume);
var
  I, SizeM1: integer;
  ExpDelta, Sum, v: TNeuralFloat;
  Seed: UInt64;
  GammaThresh: double;
begin
  // Delta = 0 (or a degenerate non-positive bias) is a no-op.
  if FDelta <= 0 then exit;
  // Probability-domain image of "logit += Delta on green tokens": multiply
  // every green probability by exp(Delta), then renormalize. (Adding Delta to
  // a logit scales its softmax numerator by exp(Delta); the partition cancels
  // in the ratio, so renormalizing the post-softmax row reproduces it exactly.)
  // #5/#8: exp(FDelta) precomputed in SetDelta, not per emitted token.
  ExpDelta := FExpDelta;
  // The per-step PRNG seed depends only on (FPrevToken, FKey) - invariant
  // across the vocab - so mix it once here instead of inside IsGreen per token.
  Seed := SplitMix64(UInt64(UInt32(FPrevToken)) xor FKey);
  // #5: Gamma*2^53 threshold is invariant across the vocab - hoist once so the
  // per-token green test is an integer compare with no divide.
  GammaThresh := FGamma * 9007199254740992.0; // 2^53
  Sum := 0;
  SizeM1 := Row.Size - 1;
  for I := 0 to SizeM1 do
  begin
    // #4: touch FData[I] once (read), scale in place only on green, accumulate.
    v := Row.FData[I];
    if WatermarkGreenFromSeedThresh(Seed, I, GammaThresh) then
    begin
      v := v * ExpDelta;
      Row.FData[I] := v;
    end;
    Sum := Sum + v;
  end;
  // Defensive: an all-zero row (no probability mass) is left untouched,
  // mirroring the temperature/constraint zero-mass fallback.
  if Sum <= 0 then exit;
  Row.Mul(1.0 / Sum);
end;

procedure TNNetWatermarkLogitsProcessor.Commit(TokenId: integer);
begin
  // The token just emitted becomes the predecessor that seeds the next step.
  FPrevToken := TokenId;
end;

{ TNNetLogitsProcessorChain }

destructor TNNetLogitsProcessorChain.Destroy();
var
  I, Hi: integer;
begin
  Hi := High(FItems);
  for I := 0 to Hi do
    if FOwned[I] then FItems[I].Free;
  SetLength(FItems, 0);
  SetLength(FOwned, 0);
  inherited Destroy();
end;

function TNNetLogitsProcessorChain.GetCount(): integer;
begin
  Result := Length(FItems);
end;

function TNNetLogitsProcessorChain.GetItem(
  Index: integer): TNNetLogitsProcessor;
begin
  Result := FItems[Index];
end;

function TNNetLogitsProcessorChain.Add(P: TNNetLogitsProcessor;
  OwnsProcessor: boolean = false): TNNetLogitsProcessorChain;
var
  N: integer;
begin
  N := Length(FItems);
  SetLength(FItems, N + 1);
  SetLength(FOwned, N + 1);
  FItems[N] := P;
  FOwned[N] := OwnsProcessor;
  Result := Self;
end;

function TNNetLogitsProcessorChain.ExpectsProbabilities(): boolean;
var
  I, Hi: integer;
begin
  Result := true;
  Hi := High(FItems);
  for I := 0 to Hi do
    if not FItems[I].ExpectsProbabilities() then exit(false);
end;

procedure TNNetLogitsProcessorChain.Reset(
  const PromptTokens: array of integer);
var
  I, Hi: integer;
begin
  Hi := High(FItems);
  for I := 0 to Hi do FItems[I].Reset(PromptTokens);
end;

procedure TNNetLogitsProcessorChain.ProcessRow(Row: TNNetVolume);
var
  I, Hi: integer;
begin
  Hi := High(FItems);
  for I := 0 to Hi do FItems[I].ProcessRow(Row);
end;

procedure TNNetLogitsProcessorChain.Commit(TokenId: integer);
var
  I, Hi: integer;
begin
  Hi := High(FItems);
  for I := 0 to Hi do FItems[I].Commit(TokenId);
end;

{ TNNetCFGProcessor }

constructor TNNetCFGProcessor.Create(UncondSession: TNNetStreamingDecoder;
  const NegativePrompt: array of integer; GuidanceScale: TNeuralFloat;
  OwnsSession: boolean = false);
var
  I, Hi: integer;
begin
  inherited Create();
  if not Assigned(UncondSession) then
    raise EArgumentException.Create(
      'TNNetCFGProcessor: the unconditional session must be assigned.');
  if Length(NegativePrompt) < 1 then
    raise EArgumentException.Create(
      'TNNetCFGProcessor: the negative/unconditional prompt must be ' +
      'non-empty (it seeds the unconditional branch''s first input).');
  if UncondSession.Net.GetFirstLayer().Output.SizeX <> 1 then
    raise EArgumentException.Create(
      'TNNetCFGProcessor: the unconditional session net must be a WIDTH-1 ' +
      'twin (input SizeX=1).');
  FSession := UncondSession;
  FOwnsSession := OwnsSession;
  FGuidanceScale := GuidanceScale;
  SetLength(FNegPrompt, Length(NegativePrompt));
  Hi := High(NegativePrompt);
  for I := 0 to Hi do FNegPrompt[I] := NegativePrompt[I];
  FInV := TNNetVolume.Create(FSession.Net.GetFirstLayer().Output);
  FInV.Fill(0);
end;

destructor TNNetCFGProcessor.Destroy();
begin
  FInV.Free;
  if FOwnsSession then FSession.Free;
  inherited Destroy();
end;

procedure TNNetCFGProcessor.Reset(const PromptTokens: array of integer);
var
  Pos, NegM2: integer;
begin
  // Fresh sequence: prefill the unconditional branch with the negative prompt
  // (tokens 0..len-2), leaving its LAST token as the first decode step's
  // input - exactly the prefill-then-step idiom the conditional loop uses on
  // its own prompt. The conditional PromptTokens are intentionally ignored:
  // the whole point of CFG is that the two branches differ in their prompt.
  FSession.Reset();
  NegM2 := Length(FNegPrompt) - 2;
  for Pos := 0 to NegM2 do
  begin
    FInV.FData[0] := FNegPrompt[Pos];
    FSession.StepForward(FInV, Pos);
  end;
  FPendingToken := FNegPrompt[High(FNegPrompt)];
  FAbsPos := Length(FNegPrompt) - 1;
end;

procedure TNNetCFGProcessor.ProcessRow(Row: TNNetVolume);
var
  UncondRow: TNNetVolume;
  I, SizeM1, Size: integer;
  MaxL, Sum: TNeuralFloat;
  RowPtr, UncPtr: TNeuralFloatArrPtr;
begin
  // GuidanceScale = 1 collapses to the conditional row exactly (uncond + 1 *
  // (cond - uncond) = cond); skip the second forward to keep it bit-for-bit
  // identical to plain decoding AND to avoid the cost.
  if FGuidanceScale = 1.0 then exit;
  Size := Row.Size;
  SizeM1 := Size - 1;
  // Step the unconditional branch forward one token at its absolute position
  // (the negative prompt's running length + tokens generated so far).
  FInV.FData[0] := FPendingToken;
  FSession.StepForward(FInV, FAbsPos);
  UncondRow := FSession.Output();
  // Combine in LOG space: logits := uncond + scale * (cond - uncond) =
  // uncond + scale*cond - scale*uncond, with log-probs standing in for the
  // pre-softmax logits (the per-branch softmax constant cancels below).
  // Rule #13/App D: both rows are ln'd in place (UncondRow is the twin net's
  // output - mutable, the next StepForward recomputes it), combined with the
  // bulk primitives, then softmaxed back. SafeLogProb's 1e-30 floor is
  // reproduced before Ln on BOTH rows (Cephes logf domain edge).
  RowPtr := TNeuralFloatArrPtr(Row.GetRawPtr(0));
  UncPtr := TNeuralFloatArrPtr(UncondRow.GetRawPtr(0));
  for I := 0 to SizeM1 do
  begin
    if RowPtr^[I] < 1e-30 then RowPtr^[I] := 1e-30;
    if UncPtr^[I] < 1e-30 then UncPtr^[I] := 1e-30;
  end;
  TNNetVolume.Ln(RowPtr, RowPtr, Size);   // Row   := ln(cond)
  TNNetVolume.Ln(UncPtr, UncPtr, Size);   // Uncond := ln(uncond)
  // #13/App D: scale*cond + (1-scale)*uncond in ONE fused pass (two vmulps +
  // one vaddps). These are pre-softmax log-space logits with no parity
  // contract at scale<>1 (the scale=1 early exit above carries the only
  // bit-for-bit guarantee), and scale=0 stays exact: 0*cond + 1*uncond has no
  // rounding, so the uncond-only invariant is preserved.
  Row.MulMulAdd(FGuidanceScale, 1.0 - FGuidanceScale, UncondRow);
  // Softmax the combined logits back into a probability row (the chain's
  // documented domain). #13/#19: one fused exp-and-sum pass over the row.
  MaxL := Row.GetMax();
  Sum := TNNetVolume.ExpShiftSum(RowPtr, RowPtr, MaxL, Size);
  if Sum > 0 then
    Row.Mul(1.0 / Sum);
end;

procedure TNNetCFGProcessor.Commit(TokenId: integer);
begin
  // The emitted token becomes the next input of BOTH branches; the
  // unconditional branch advances one absolute position. (When GuidanceScale
  // = 1 ProcessRow never stepped the branch, but keeping the bookkeeping in
  // sync is harmless and lets the scale be changed mid-run.)
  FPendingToken := TokenId;
  Inc(FAbsPos);
end;

{ TNNetDecoderSessionSnapshot }

destructor TNNetDecoderSessionSnapshot.Destroy();
begin
  Clear();
  inherited Destroy();
end;

procedure TNNetDecoderSessionSnapshot.Clear();
var
  i, MaxLayerPos: integer;
begin
  // Only one of the FP32 / int8 pairs is populated per layer; the other holds
  // nil, and Free on nil is a no-op.
  MaxLayerPos := High(FK);
  for i := 0 to MaxLayerPos do
  begin
    FK[i].Free;
    FV[i].Free;
    FKQ[i].Free;
    FVQ[i].Free;
  end;
  MaxLayerPos := High(FH);
  for i := 0 to MaxLayerPos do FH[i].Free;
  SetLength(FK, 0);
  SetLength(FV, 0);
  SetLength(FKQ, 0);
  SetLength(FVQ, 0);
  SetLength(FInt8, 0);
  SetLength(FLen, 0);
  SetLength(FSinks, 0);
  SetLength(FWindow, 0);
  SetLength(FAliasOf, 0);
  SetLength(FH, 0);
  SetLength(FSteps, 0);
end;

function TNNetDecoderSessionSnapshot.Bytes(): int64;
var
  i, MaxLayerPos: integer;
begin
  Result := 0;
  MaxLayerPos := High(FK);
  for i := 0 to MaxLayerPos do
  begin
    if Assigned(FK[i]) then Inc(Result, FK[i].GetMemSize() + FV[i].GetMemSize());
    if Assigned(FKQ[i]) then Inc(Result, FKQ[i].GetMemSize() + FVQ[i].GetMemSize());
  end;
  MaxLayerPos := High(FH);
  for i := 0 to MaxLayerPos do
    if Assigned(FH[i]) then Inc(Result, FH[i].GetMemSize());
end;

function TNNetDecoderSessionSnapshot.GetCacheLength(): integer;
begin
  if Length(FLen) > 0 then Result := FLen[0] else Result := 0;
end;

function TNNetDecoderSessionSnapshot.GetSDPACount(): integer;
begin
  Result := Length(FK);
end;

function TNNetDecoderSessionSnapshot.GetSSMCount(): integer;
begin
  Result := Length(FH);
end;

{ TNNetDecoderStateCheckpoint }

destructor TNNetDecoderStateCheckpoint.Destroy();
begin
  Clear();
  inherited Destroy();
end;

procedure TNNetDecoderStateCheckpoint.Clear();
var
  i, MaxLayerPos: integer;
begin
  MaxLayerPos := High(FH);
  for i := 0 to MaxLayerPos do FH[i].Free;
  {$IFDEF OpenCL}
  MaxLayerPos := High(FSlots);
  for i := 0 to MaxLayerPos do
    if Assigned(FSlots[i]) then clReleaseMemObject(FSlots[i]);
  SetLength(FSlots, 0);
  {$ENDIF}
  SetLength(FH, 0);
  SetLength(FSteps, 0);
  SetLength(FSlotBytes, 0);
  SetLength(FLayerClasses, 0);
  FPosition := 0;
  FSized := false;
end;

function TNNetDecoderStateCheckpoint.Bytes(): int64;
var
  i, MaxLayerPos: integer;
begin
  Result := 0;
  MaxLayerPos := High(FSteps);
  for i := 0 to MaxLayerPos do
  begin
    Result := Result + FSlotBytes[i] + SizeOf(integer);
    if Assigned(FH[i]) then Result := Result + FH[i].GetMemSize();
  end;
end;

function TNNetDecoderStateCheckpoint.OpenCLBytes(): int64;
var
  i, MaxLayerPos: integer;
begin
  Result := 0;
  MaxLayerPos := High(FSlotBytes);
  for i := 0 to MaxLayerPos do Result := Result + FSlotBytes[i];
end;

function TNNetDecoderStateCheckpoint.GetLayerCount(): integer;
begin
  Result := Length(FSteps);
end;

function TNNetDecoderStateCheckpoint.GetOpenCLSlotCount(): integer;
var
  i, MaxLayerPos: integer;
begin
  Result := 0;
  MaxLayerPos := High(FSlotBytes);
  for i := 0 to MaxLayerPos do
    if FSlotBytes[i] > 0 then Inc(Result);
end;

{ TNNetStreamingDecoder }

// The three recurrent-state class families share the incremental-decode
// contract (Begin/End/ResetState/CaptureState/RestoreState) but not a common
// ancestor: TNNetRecurrentDecodeBase descendants carry it via the base,
// TNNetDiagonalSSM / TNNetTokenShift per-class (they live under
// TNNetChannelTransformBase - see the base class note in neuralnetwork.pas).
// These helpers give the session ONE dispatch point per operation.
// Coded by Claude (AI).
class function TNNetStreamingDecoder.IsRecurrentStateLayer(L: TNNetLayer): boolean;
begin
  Result := (L is TNNetRecurrentDecodeBase) or (L is TNNetDiagonalSSM) or
    (L is TNNetTokenShift);
end;

class procedure TNNetStreamingDecoder.StateBeginDecode(L: TNNetLayer);
begin
  if L is TNNetRecurrentDecodeBase then
    TNNetRecurrentDecodeBase(L).BeginIncrementalDecode()
  else if L is TNNetDiagonalSSM then
    TNNetDiagonalSSM(L).BeginIncrementalDecode()
  else TNNetTokenShift(L).BeginIncrementalDecode();
end;

class procedure TNNetStreamingDecoder.StateEndDecode(L: TNNetLayer);
begin
  if L is TNNetRecurrentDecodeBase then
    TNNetRecurrentDecodeBase(L).EndIncrementalDecode()
  else if L is TNNetDiagonalSSM then
    TNNetDiagonalSSM(L).EndIncrementalDecode()
  else TNNetTokenShift(L).EndIncrementalDecode();
end;

class procedure TNNetStreamingDecoder.StateReset(L: TNNetLayer);
begin
  if L is TNNetRecurrentDecodeBase then
    TNNetRecurrentDecodeBase(L).ResetState()
  else if L is TNNetDiagonalSSM then
    TNNetDiagonalSSM(L).ResetState()
  else TNNetTokenShift(L).ResetState();
end;

class procedure TNNetStreamingDecoder.StateCapture(L: TNNetLayer;
  Dst: TNNetVolume; out Steps: integer);
begin
  if L is TNNetRecurrentDecodeBase then
    TNNetRecurrentDecodeBase(L).CaptureState(Dst, Steps)
  else if L is TNNetDiagonalSSM then
    TNNetDiagonalSSM(L).CaptureState(Dst, Steps)
  else TNNetTokenShift(L).CaptureState(Dst, Steps);
end;

class procedure TNNetStreamingDecoder.StateRestore(L: TNNetLayer;
  Src: TNNetVolume; Steps: integer);
begin
  if L is TNNetRecurrentDecodeBase then
    TNNetRecurrentDecodeBase(L).RestoreState(Src, Steps)
  else if L is TNNetDiagonalSSM then
    TNNetDiagonalSSM(L).RestoreState(Src, Steps)
  else TNNetTokenShift(L).RestoreState(Src, Steps);
end;

class function TNNetStreamingDecoder.StateOnOpenCL(L: TNNetLayer): boolean;
begin
  if L is TNNetRecurrentDecodeBase then
    Result := TNNetRecurrentDecodeBase(L).StateOnOpenCL()
  else if L is TNNetDiagonalSSM then
    Result := TNNetDiagonalSSM(L).StateOnOpenCL()
  else if L is TNNetTokenShift then
    Result := TNNetTokenShift(L).StateOnOpenCL()
  else Result := false;
end;

{$IFDEF OpenCL}
class function TNNetStreamingDecoder.StateNewSlotOnOpenCL(L: TNNetLayer): cl_mem;
begin
  if L is TNNetRecurrentDecodeBase then
    Result := TNNetRecurrentDecodeBase(L).NewStateSlotOnOpenCL()
  else if L is TNNetDiagonalSSM then
    Result := TNNetDiagonalSSM(L).NewStateSlotOnOpenCL()
  else if L is TNNetTokenShift then
    Result := TNNetTokenShift(L).NewStateSlotOnOpenCL()
  else Result := nil;
end;

class function TNNetStreamingDecoder.StateSlotBytes(L: TNNetLayer): int64;
begin
  if L is TNNetRecurrentDecodeBase then
    Result := TNNetRecurrentDecodeBase(L).StateBytes()
  else if L is TNNetDiagonalSSM then
    Result := TNNetDiagonalSSM(L).StateBytes()
  else Result := TNNetTokenShift(L).StateBytes();
end;

class procedure TNNetStreamingDecoder.StateCaptureToOpenCL(L: TNNetLayer;
  Slot: cl_mem; out Steps: integer);
begin
  if L is TNNetRecurrentDecodeBase then
    TNNetRecurrentDecodeBase(L).CaptureStateToOpenCL(Slot, Steps)
  else if L is TNNetDiagonalSSM then
    TNNetDiagonalSSM(L).CaptureStateToOpenCL(Slot, Steps)
  else TNNetTokenShift(L).CaptureStateToOpenCL(Slot, Steps);
end;

class procedure TNNetStreamingDecoder.StateRestoreFromOpenCL(L: TNNetLayer;
  Slot: cl_mem; Steps: integer);
begin
  if L is TNNetRecurrentDecodeBase then
    TNNetRecurrentDecodeBase(L).RestoreStateFromOpenCL(Slot, Steps)
  else if L is TNNetDiagonalSSM then
    TNNetDiagonalSSM(L).RestoreStateFromOpenCL(Slot, Steps)
  else TNNetTokenShift(L).RestoreStateFromOpenCL(Slot, Steps);
end;
{$ENDIF}

constructor TNNetStreamingDecoder.Create(pNet: TNNet; pMaxCacheLen: integer;
  pInt8KV: boolean);
var
  i, n, LayerCnt, LayerCntM1: integer;
  Layer: TNNetLayer;
begin
  inherited Create();
  FNet := pNet;
  FParallel := false;
  SetLength(FSDPAs, 0);
  SetLength(FSSMs, 0);
  SetLength(FRopes, 0);
  SetLength(FLearnedPos, 0);
  SetLength(FSinusoidalPos, 0);
  SetLength(FAttnTemps, 0);
  // One class-based scan collects every streamable state holder; the scan is
  // builder-agnostic, so any mix of attention/SSM/hybrid models works.
  LayerCnt := FNet.Layers.Count;
  LayerCntM1 := LayerCnt - 1;
  for i := 0 to LayerCntM1 do
  begin
    Layer := FNet.Layers[i];
    if Layer is TNNetScaledDotProductAttention then
    begin
      // A head that ignores the cache would stream wrong tokens; refuse it.
      if not TNNetScaledDotProductAttention(Layer).SupportsIncrementalDecode() then
        raise EArgumentException.Create('TNNetStreamingDecoder.Create: layer ' +
          IntToStr(i) + ' (' + Layer.ClassName + ') has no KV-cache path.');
      n := Length(FSDPAs);
      SetLength(FSDPAs, n + 1);
      FSDPAs[n] := TNNetScaledDotProductAttention(Layer);
    end;
    if IsRecurrentStateLayer(Layer) then
    begin
      n := Length(FSSMs);
      SetLength(FSSMs, n + 1);
      FSSMs[n] := Layer;
      StateBeginDecode(Layer);
    end;
    if Layer is TNNetRotaryEmbedding then
    begin
      n := Length(FRopes);
      SetLength(FRopes, n + 1);
      FRopes[n] := TNNetRotaryEmbedding(Layer);
    end;
    if Layer is TNNetLearnedPositionalEmbedding then
    begin
      // GPT-2-style learned absolute positions: like RoPE, the offset is set
      // per-StepForward to the window's absolute start (no cache to hold).
      n := Length(FLearnedPos);
      SetLength(FLearnedPos, n + 1);
      FLearnedPos[n] := TNNetLearnedPositionalEmbedding(Layer);
    end;
    if Layer is TNNetSinusoidalPositionalEmbedding then
    begin
      n := Length(FSinusoidalPos);
      SetLength(FSinusoidalPos, n + 1);
      FSinusoidalPos[n] := TNNetSinusoidalPositionalEmbedding(Layer);
    end;
    if Layer is TNNetLlama4AttnTemperature then
    begin
      n := Length(FAttnTemps);
      SetLength(FAttnTemps, n + 1);
      FAttnTemps[n] := TNNetLlama4AttnTemperature(Layer);
    end;
  end;
  // Arm the caches in layer order. A TNNetFusedSDPA whose K and V come from
  // the same layers as an earlier one's (cross-layer KV sharing, e.g. Gemma
  // 4's num_kv_shared_layers) reads that layer's cache instead of holding an
  // identical copy: same output, no second cache.
  FMaxCacheLen := pMaxCacheLen;
  SetLength(FAliasOf, Length(FSDPAs));
  // Bindings left by an earlier session on this net go first: an owner is
  // re-armed only without aliases.
  for i := 0 to High(FSDPAs) do
    if FSDPAs[i] is TNNetFusedSDPA then
      TNNetFusedSDPA(FSDPAs[i]).UnbindKVCacheOwner();
  for i := 0 to High(FSDPAs) do
  begin
    FAliasOf[i] := -1;
    if NeuralShareKVCaches and (FSDPAs[i] is TNNetFusedSDPA) then
      for n := 0 to i - 1 do
        if (FAliasOf[n] < 0) and (FSDPAs[n] is TNNetFusedSDPA) and
           TNNetFusedSDPA(FSDPAs[i]).CanShareKVCacheOf(
             TNNetFusedSDPA(FSDPAs[n])) then
        begin
          FAliasOf[i] := n;
          break;
        end;
    if FAliasOf[i] >= 0 then
      TNNetFusedSDPA(FSDPAs[i]).BeginIncrementalDecodeSharing(
        TNNetFusedSDPA(FSDPAs[FAliasOf[i]]))
    else
      FSDPAs[i].BeginIncrementalDecode(pMaxCacheLen, pInt8KV);
  end;
end;

procedure TNNetStreamingDecoder.UnbindKVAlias(i: integer);
begin
  if FAliasOf[i] < 0 then exit;
  FSDPAs[i].BeginIncrementalDecode(FMaxCacheLen,
    FSDPAs[FAliasOf[i]].Int8KVCache);
  FAliasOf[i] := -1;
end;

procedure TNNetStreamingDecoder.SyncKVAliases();
var
  i: integer;
begin
  for i := 0 to High(FSDPAs) do
    if FAliasOf[i] >= 0 then TNNetFusedSDPA(FSDPAs[i]).SyncKVCacheLength();
end;

function TNNetStreamingDecoder.KVAliasCount(): integer;
var
  i: integer;
begin
  Result := 0;
  for i := 0 to High(FAliasOf) do
    if FAliasOf[i] >= 0 then Inc(Result);
end;

destructor TNNetStreamingDecoder.Destroy();
var
  i, HiSDPA, HiSSM, HiRope, HiLearned, HiSinusoidal, HiAttnTemp: integer;
begin
  // Switch the collected layers back onto the normal full-sequence path and
  // restore the default position offsets; the net itself is NOT owned/freed.
  HiSDPA := High(FSDPAs);
  HiSSM := High(FSSMs);
  HiRope := High(FRopes);
  HiLearned := High(FLearnedPos);
  HiSinusoidal := High(FSinusoidalPos);
  HiAttnTemp := High(FAttnTemps);
  for i := 0 to HiSDPA do FSDPAs[i].EndIncrementalDecode();
  for i := 0 to HiSSM do StateEndDecode(FSSMs[i]);
  for i := 0 to HiRope do FRopes[i].PositionOffset := 0;
  for i := 0 to HiLearned do FLearnedPos[i].PositionOffset := 0;
  for i := 0 to HiSinusoidal do FSinusoidalPos[i].PositionOffset := 0;
  for i := 0 to HiAttnTemp do FAttnTemps[i].PositionOffset := 0;
  SetLength(FSDPAs, 0);
  SetLength(FSSMs, 0);
  SetLength(FRopes, 0);
  SetLength(FLearnedPos, 0);
  SetLength(FSinusoidalPos, 0);
  SetLength(FAttnTemps, 0);
  inherited Destroy();
end;

procedure TNNetStreamingDecoder.Reset();
var
  i, HiSDPA, HiSSM: integer;
begin
  HiSDPA := High(FSDPAs);
  HiSSM := High(FSSMs);
  for i := 0 to HiSDPA do FSDPAs[i].ResetCache();
  for i := 0 to HiSSM do StateReset(FSSMs[i]);
end;

procedure TNNetStreamingDecoder.SetWindowPosition(AbsPos: integer);
var
  i, HiRope, HiLearned, HiSinusoidal, HiAttnTemp: integer;
begin
  // Every position layer starts at the window's ABSOLUTE position, so a width-1
  // step and a width-K verify window see the positions of the full forward.
  HiRope := High(FRopes);
  HiLearned := High(FLearnedPos);
  HiSinusoidal := High(FSinusoidalPos);
  HiAttnTemp := High(FAttnTemps);
  for i := 0 to HiRope do FRopes[i].PositionOffset := AbsPos;
  for i := 0 to HiLearned do FLearnedPos[i].PositionOffset := AbsPos;
  for i := 0 to HiSinusoidal do FSinusoidalPos[i].PositionOffset := AbsPos;
  for i := 0 to HiAttnTemp do FAttnTemps[i].PositionOffset := AbsPos;
end;

procedure TNNetStreamingDecoder.StepForward(InV: TNNetVolume; AbsPos: integer);
begin
  SetWindowPosition(AbsPos);
  FNet.Compute(InV, {FromLayerIdx=}0, FParallel);
end;

procedure TNNetStreamingDecoder.StepForwardToHidden(InV: TNNetVolume;
  AbsPos: integer);
begin
  SetWindowPosition(AbsPos);
  // Every stateful layer (KV cache, recurrent state, conv history) sits
  // before the LM-head input, so the skipped layers hold no state.
  FNet.Compute(InV, {FromLayerIdx=}0, FParallel,
    {EndLayerIdx=}HiddenLayer().LayerIdx);
end;

procedure TNNetStreamingDecoder.SetWindowRowPositions(WindowLen: integer;
  const PosT, PosH, PosW: array of integer);
var
  i, HiRope: integer;
begin
  if (Length(FRopes) = 0) or (Length(FLearnedPos) > 0) or
    (Length(FSinusoidalPos) > 0) or (Length(FAttnTemps) > 0) then
    raise EArgumentException.Create('TNNetStreamingDecoder: per-row (T, H, W) ' +
      'positions need a net whose only position layers are M-RoPE layers.');
  if (Length(PosT) <> WindowLen) or (Length(PosH) <> WindowLen) or
    (Length(PosW) <> WindowLen) then
    raise EArgumentException.Create('TNNetStreamingDecoder: per-row positions ' +
      'need ' + IntToStr(WindowLen) + ' entries per axis, one per window row.');
  HiRope := High(FRopes);
  for i := 0 to HiRope do
    if not (FRopes[i] is TNNetMRotaryEmbedding) then
      raise EArgumentException.Create('TNNetStreamingDecoder: per-row ' +
        'positions need M-RoPE; layer ' + IntToStr(FRopes[i].LayerIdx) +
        ' is a ' + FRopes[i].ClassName + '.');
  for i := 0 to HiRope do
    TNNetMRotaryEmbedding(FRopes[i]).SetPositions(PosT, PosH, PosW);
end;

procedure TNNetStreamingDecoder.ClearWindowRowPositions();
var
  i, HiRope: integer;
begin
  HiRope := High(FRopes);
  for i := 0 to HiRope do
    if FRopes[i] is TNNetMRotaryEmbedding then
      TNNetMRotaryEmbedding(FRopes[i]).ClearPositions();
end;

procedure TNNetStreamingDecoder.StepForward(InV: TNNetVolume;
  const PosT, PosH, PosW: array of integer);
begin
  SetWindowRowPositions(InV.SizeX, PosT, PosH, PosW);
  try
    StepForward(InV, {AbsPos=}0);
  finally
    ClearWindowRowPositions();
  end;
end;

procedure TNNetStreamingDecoder.StepForwardToHidden(InV: TNNetVolume;
  const PosT, PosH, PosW: array of integer);
begin
  SetWindowRowPositions(InV.SizeX, PosT, PosH, PosW);
  try
    StepForwardToHidden(InV, {AbsPos=}0);
  finally
    ClearWindowRowPositions();
  end;
end;

procedure TNNetStreamingDecoder.TruncateTo(CommittedLen: integer);
var
  i, HiSDPA: integer;
begin
  HiSDPA := High(FSDPAs);
  try
    for i := 0 to HiSDPA do
      if FAliasOf[i] < 0 then FSDPAs[i].TruncateCache(CommittedLen);
  finally
    SyncKVAliases();
  end;
end;

procedure TNNetStreamingDecoder.EnableEviction(SinkTokens, RecentWindow: integer);
var
  i, HiSDPA: integer;
begin
  HiSDPA := High(FSDPAs);
  // An alias cannot replay its owner's evictions: on an empty session the
  // aliases get caches of their own again; past that, eviction is refused.
  // Gemma 4's sliding layers, the models that share KV caches, refuse
  // eviction anyway: checked first, so a refusal leaves the sharing on.
  if (SinkTokens > 0) and (KVAliasCount() > 0) then
  begin
    for i := 0 to HiSDPA do
      if (RecentWindow < 1) or (FSDPAs[i].Window > 0) then
        raise Exception.Create('TNNetStreamingDecoder.EnableEviction: this ' +
          'session shares KV caches between layers and has sliding-window ' +
          'attention (or RecentWindow < 1): no eviction.');
    for i := 0 to HiSDPA do
      if FSDPAs[i].CacheLength <> 0 then
        raise Exception.Create('TNNetStreamingDecoder.EnableEviction: this ' +
          'session shares KV caches between layers; enable eviction before ' +
          'the first token.');
    for i := 0 to HiSDPA do UnbindKVAlias(i);
  end;
  for i := 0 to HiSDPA do
    if FAliasOf[i] < 0 then FSDPAs[i].EnableEviction(SinkTokens, RecentWindow);
end;

procedure TNNetStreamingDecoder.DisableEviction();
var
  i, HiSDPA: integer;
begin
  HiSDPA := High(FSDPAs);
  for i := 0 to HiSDPA do FSDPAs[i].DisableEviction();
end;

procedure TNNetStreamingDecoder.EnableInt8KVCache();
var
  i, HiSDPA: integer;
begin
  HiSDPA := High(FSDPAs);
  for i := 0 to HiSDPA do FSDPAs[i].EnableInt8KV();
end;

procedure TNNetStreamingDecoder.DisableInt8KVCache();
var
  i, HiSDPA: integer;
begin
  HiSDPA := High(FSDPAs);
  for i := 0 to HiSDPA do FSDPAs[i].DisableInt8KV();
end;

function TNNetStreamingDecoder.SDPACacheLength(Index: integer): integer;
begin
  Result := FSDPAs[Index].CacheLength;
end;

function TNNetStreamingDecoder.MaxCacheLen(): integer;
var
  i, HiSDPA: integer;
begin
  Result := 0;
  HiSDPA := High(FSDPAs);
  for i := 0 to HiSDPA do
    if (i = 0) or (FSDPAs[i].MaxContext < Result) then
      Result := FSDPAs[i].MaxContext;
end;

function TNNetStreamingDecoder.Snapshot(): TNNetDecoderSessionSnapshot;
begin
  Result := TNNetDecoderSessionSnapshot.Create();
  SnapshotInto(Result);
end;

procedure TNNetStreamingDecoder.SnapshotInto(Snap: TNNetDecoderSessionSnapshot;
  MinCapacityRows: integer);
var
  i, HiSDPA, HiSSM: integer;
begin
  // The per-layer arrays and their volumes stay in place across captures: a
  // shorter array is grown (new entries nil), an entry is created on first
  // use only, and a K/V volume is resized only when the live rows outgrow it.
  if Length(Snap.FK) <> Length(FSDPAs) then
  begin
    for i := 0 to High(Snap.FK) do FreeAndNil(Snap.FK[i]);
    for i := 0 to High(Snap.FV) do FreeAndNil(Snap.FV[i]);
    for i := 0 to High(Snap.FKQ) do FreeAndNil(Snap.FKQ[i]);
    for i := 0 to High(Snap.FVQ) do FreeAndNil(Snap.FVQ[i]);
    SetLength(Snap.FK, 0);
    SetLength(Snap.FV, 0);
    SetLength(Snap.FKQ, 0);
    SetLength(Snap.FVQ, 0);
    SetLength(Snap.FK, Length(FSDPAs));
    SetLength(Snap.FV, Length(FSDPAs));
    SetLength(Snap.FKQ, Length(FSDPAs));
    SetLength(Snap.FVQ, Length(FSDPAs));
    SetLength(Snap.FInt8, Length(FSDPAs));
    SetLength(Snap.FLen, Length(FSDPAs));
    SetLength(Snap.FSinks, Length(FSDPAs));
    SetLength(Snap.FWindow, Length(FSDPAs));
  end;
  SetLength(Snap.FAliasOf, Length(FSDPAs));
  HiSDPA := High(FSDPAs);
  for i := 0 to HiSDPA do
  begin
    Snap.FAliasOf[i] := FAliasOf[i];
    if FAliasOf[i] >= 0 then
    begin
      // A KV alias holds no rows: its owner's entry has them.
      FreeAndNil(Snap.FK[i]);
      FreeAndNil(Snap.FV[i]);
      FreeAndNil(Snap.FKQ[i]);
      FreeAndNil(Snap.FVQ[i]);
      Snap.FInt8[i] := FSDPAs[i].Int8KVCache;
      Snap.FLen[i] := FSDPAs[i].CacheLength;
      Snap.FSinks[i] := 0;
      Snap.FWindow[i] := 0;
      continue;
    end;
    // Capture whichever storage is live: the int8 cache keeps its codes and
    // per-row scales, the FP32 cache its volumes. Only the live pair is
    // allocated on first use; the other stays nil.
    // The pair of the other cache mode is freed, so Bytes() counts only what
    // a restore can use.
    Snap.FInt8[i] := FSDPAs[i].Int8KVCache;
    if Snap.FInt8[i] then
    begin
      FreeAndNil(Snap.FK[i]);
      FreeAndNil(Snap.FV[i]);
      if Snap.FKQ[i] = nil then Snap.FKQ[i] := TNNetVolumeQuant8.Create();
      if Snap.FVQ[i] = nil then Snap.FVQ[i] := TNNetVolumeQuant8.Create();
      FSDPAs[i].CaptureCacheStateInt8(Snap.FKQ[i], Snap.FVQ[i],
        Snap.FLen[i], Snap.FSinks[i], Snap.FWindow[i], MinCapacityRows);
    end
    else
    begin
      FreeAndNil(Snap.FKQ[i]);
      FreeAndNil(Snap.FVQ[i]);
      if Snap.FK[i] = nil then Snap.FK[i] := TNNetVolume.Create();
      if Snap.FV[i] = nil then Snap.FV[i] := TNNetVolume.Create();
      FSDPAs[i].CaptureCacheState(Snap.FK[i], Snap.FV[i],
        Snap.FLen[i], Snap.FSinks[i], Snap.FWindow[i], MinCapacityRows);
    end;
  end;
  if Length(Snap.FH) <> Length(FSSMs) then
  begin
    for i := 0 to High(Snap.FH) do FreeAndNil(Snap.FH[i]);
    SetLength(Snap.FH, 0);
    SetLength(Snap.FH, Length(FSSMs));
    SetLength(Snap.FSteps, Length(FSSMs));
  end;
  HiSSM := High(FSSMs);
  for i := 0 to HiSSM do
  begin
    if Snap.FH[i] = nil then Snap.FH[i] := TNNetVolume.Create();
    StateCapture(FSSMs[i], Snap.FH[i], Snap.FSteps[i]);
  end;
end;

procedure TNNetStreamingDecoder.RestoreSnapshot(Snap: TNNetDecoderSessionSnapshot);
var
  i, s, HiSDPA, HiSSM: integer;
  Src: array of integer;
  Fits: boolean;
  Reason: string;
begin
  if Length(Snap.FK) <> Length(FSDPAs) then
  begin
    raise Exception.Create('TNNetStreamingDecoder.RestoreSnapshot: snapshot has ' +
      IntToStr(Length(Snap.FK)) + ' attention layers but this session has ' +
      IntToStr(Length(FSDPAs)) + ' (mismatched architecture).');
  end;
  if Length(Snap.FH) <> Length(FSSMs) then
  begin
    raise Exception.Create('TNNetStreamingDecoder.RestoreSnapshot: snapshot has ' +
      IntToStr(Length(Snap.FH)) + ' SSM layers but this session has ' +
      IntToStr(Length(FSSMs)) + ' (mismatched architecture).');
  end;
  HiSDPA := High(FSDPAs);
  HiSSM := High(FSSMs);
  // Where each layer's rows are in the snapshot: its own entry, or, for a
  // layer that was a KV alias at capture, its owner's.
  SetLength(Src, Length(FSDPAs));
  for i := 0 to HiSDPA do
  begin
    Src[i] := i;
    if (i < Length(Snap.FAliasOf)) and (Snap.FAliasOf[i] >= 0) and
       (Snap.FAliasOf[i] < i) then
      Src[i] := Snap.FAliasOf[i];
  end;
  // An alias cannot follow an evicting owner: a snapshot taken with
  // eviction on (in a session without shared caches) is refused here.
  if KVAliasCount() > 0 then
    for i := 0 to HiSDPA do
      if Snap.FSinks[Src[i]] > 0 then
        raise Exception.Create('TNNetStreamingDecoder.RestoreSnapshot: the ' +
          'snapshot was taken with KV eviction on, and this session shares ' +
          'KV caches between layers (see NeuralShareKVCaches).');
  // The snapshot holds whichever storage was live when it was taken, so the
  // destination layer must be in the SAME cache mode - restoring int8 codes
  // into an FP32 cache (or the reverse) would install the wrong storage while
  // leaving the other stale. The mode is fixed when the session is built, so
  // a mismatch means the snapshot came from a differently-configured session.
  for i := 0 to HiSDPA do
  begin
    // A KV alias of this session takes its length from its owner.
    if FAliasOf[i] >= 0 then continue;
    s := Src[i];
    if Snap.FInt8[s] <> FSDPAs[i].Int8KVCache then
      raise Exception.Create('TNNetStreamingDecoder.RestoreSnapshot: attention ' +
        'layer ' + IntToStr(i) + ' was captured with the ' +
        BoolToStr(Snap.FInt8[s], 'int8', 'FP32') + ' KV cache but this session ' +
        'runs the ' + BoolToStr(FSDPAs[i].Int8KVCache, 'int8', 'FP32') +
        ' cache (mismatched session configuration).');
    // Every layer is checked before any is written, so a refused snapshot
    // leaves the session untouched instead of half restored.
    if Snap.FInt8[s]
      then Fits := FSDPAs[i].CanRestoreCacheState(Snap.FKQ[s].SizeX,
        Snap.FKQ[s].SizeY, Snap.FKQ[s].Depth, Snap.FLen[s], Snap.FSinks[s],
        Snap.FWindow[s], Reason)
      else Fits := FSDPAs[i].CanRestoreCacheState(Snap.FK[s].SizeX,
        Snap.FK[s].SizeY, Snap.FK[s].Depth, Snap.FLen[s], Snap.FSinks[s],
        Snap.FWindow[s], Reason);
    if not Fits then
      raise Exception.Create('TNNetStreamingDecoder.RestoreSnapshot: attention ' +
        'layer ' + IntToStr(i) + ': ' + Reason + '.');
  end;
  for i := 0 to HiSDPA do
  begin
    if FAliasOf[i] >= 0 then continue;
    s := Src[i];
    if Snap.FInt8[s] then
      FSDPAs[i].RestoreCacheStateInt8(Snap.FKQ[s], Snap.FVQ[s],
        Snap.FLen[s], Snap.FSinks[s], Snap.FWindow[s])
    else
      FSDPAs[i].RestoreCacheState(Snap.FK[s], Snap.FV[s],
        Snap.FLen[s], Snap.FSinks[s], Snap.FWindow[s]);
  end;
  SyncKVAliases();
  for i := 0 to HiSSM do
    StateRestore(FSSMs[i], Snap.FH[i], Snap.FSteps[i]);
end;

procedure TNNetStreamingDecoder.SizeStateCheckpoint(
  Chk: TNNetDecoderStateCheckpoint);
var
  i, MaxLayerPos, StepsAtSizing: integer;
  Layer: TNNetLayer;
begin
  Chk.Clear();
  SetLength(Chk.FLayerClasses, Length(FSSMs));
  SetLength(Chk.FH, Length(FSSMs));
  SetLength(Chk.FSteps, Length(FSSMs));
  SetLength(Chk.FSlotBytes, Length(FSSMs));
  {$IFDEF OpenCL} SetLength(Chk.FSlots, Length(FSSMs)); {$ENDIF}
  MaxLayerPos := High(FSSMs);
  for i := 0 to MaxLayerPos do
  begin
    Layer := FSSMs[i];
    Chk.FLayerClasses[i] := Layer.ClassType;
    Chk.FH[i] := nil;
    Chk.FSteps[i] := 0;
    Chk.FSlotBytes[i] := 0;
    {$IFDEF OpenCL}
    Chk.FSlots[i] := StateNewSlotOnOpenCL(Layer);
    if Assigned(Chk.FSlots[i]) then
    begin
      Chk.FSlotBytes[i] := StateSlotBytes(Layer);
      continue;
    end;
    {$ENDIF}
    // Host route: the volume takes the state's shape now, so no later capture
    // resizes it (the contents are replaced by the first capture).
    Chk.FH[i] := TNNetVolume.Create();
    StateCapture(Layer, Chk.FH[i], StepsAtSizing);
  end;
  Chk.FSized := true;
end;

function TNNetStreamingDecoder.NewStateCheckpoint(): TNNetDecoderStateCheckpoint;
begin
  Result := TNNetDecoderStateCheckpoint.Create();
  SizeStateCheckpoint(Result);
end;

procedure TNNetStreamingDecoder.CheckStateCheckpointFits(
  Chk: TNNetDecoderStateCheckpoint; const Caller: string);
var
  i, MaxLayerPos: integer;
  Layer: TNNetLayer;
  LayerBytes, HeldBytes: int64;
begin
  if (not Chk.FSized) or (Length(Chk.FSteps) <> Length(FSSMs)) then
    raise Exception.Create('TNNetStreamingDecoder.' + Caller +
      ': the checkpoint holds ' + IntToStr(Length(Chk.FSteps)) +
      ' recurrent layers but this session has ' + IntToStr(Length(FSSMs)) +
      ' (size it with SizeStateCheckpoint for this session).');
  MaxLayerPos := High(FSSMs);
  for i := 0 to MaxLayerPos do
  begin
    Layer := FSSMs[i];
    if Chk.FLayerClasses[i] <> Layer.ClassType then
      raise Exception.Create('TNNetStreamingDecoder.' + Caller +
        ': recurrent layer ' + IntToStr(i) + ' is a ' + Layer.ClassName +
        ' but the checkpoint was sized for a ' +
        Chk.FLayerClasses[i].ClassName + ' (mismatched architecture).');
    if not (Layer is TNNetRecurrentDecodeBase) then continue;
    LayerBytes := TNNetRecurrentDecodeBase(Layer).StateBytes();
    if Chk.FSlotBytes[i] > 0
      then HeldBytes := Chk.FSlotBytes[i]
      else HeldBytes := Chk.FH[i].GetMemSize();
    if HeldBytes <> LayerBytes then
      raise Exception.Create('TNNetStreamingDecoder.' + Caller +
        ': recurrent layer ' + IntToStr(i) + ' holds ' +
        IntToStr(LayerBytes) + ' state bytes but the checkpoint holds ' +
        IntToStr(HeldBytes) + ' (mismatched architecture).');
  end;
end;

procedure TNNetStreamingDecoder.CaptureStateInto(
  Chk: TNNetDecoderStateCheckpoint);
var
  i, MaxLayerPos: integer;
begin
  CheckStateCheckpointFits(Chk, 'CaptureStateInto');
  MaxLayerPos := High(FSSMs);
  for i := 0 to MaxLayerPos do
  begin
    {$IFDEF OpenCL}
    if Assigned(Chk.FSlots[i]) then
    begin
      StateCaptureToOpenCL(FSSMs[i], Chk.FSlots[i], Chk.FSteps[i]);
      continue;
    end;
    {$ENDIF}
    StateCapture(FSSMs[i], Chk.FH[i], Chk.FSteps[i]);
  end;
end;

procedure TNNetStreamingDecoder.RestoreStateFrom(
  Chk: TNNetDecoderStateCheckpoint);
var
  i, MaxLayerPos: integer;
begin
  CheckStateCheckpointFits(Chk, 'RestoreStateFrom');
  MaxLayerPos := High(FSSMs);
  for i := 0 to MaxLayerPos do
  begin
    {$IFDEF OpenCL}
    if Assigned(Chk.FSlots[i]) then
    begin
      StateRestoreFromOpenCL(FSSMs[i], Chk.FSlots[i], Chk.FSteps[i]);
      continue;
    end;
    {$ENDIF}
    StateRestore(FSSMs[i], Chk.FH[i], Chk.FSteps[i]);
  end;
end;

function TNNetStreamingDecoder.Output(): TNNetVolume;
begin
  Result := FNet.GetLastLayer().Output;
end;

function TNNetStreamingDecoder.HiddenLayer(): TNNetLayer;
begin
  // The same heuristic as the cache-less path (LMHeadInputLayer).
  if FHiddenLayer = nil then FHiddenLayer := LMHeadInputLayer(FNet);
  Result := FHiddenLayer;
end;

procedure TNNetStreamingDecoder.SetHiddenLayer(Layer: TNNetLayer);
begin
  FHiddenLayer := Layer;
end;

function TNNetStreamingDecoder.HiddenState(): TNNetVolume;
begin
  // The hidden state of the token in the window just stepped.
  Result := HiddenLayer().Output;
end;

function TNNetStreamingDecoder.GetSDPACount(): integer;
begin
  Result := Length(FSDPAs);
end;

function TNNetStreamingDecoder.GetSSMCount(): integer;
begin
  Result := Length(FSSMs);
end;

function TNNetStreamingDecoder.GetRopeCount(): integer;
begin
  Result := Length(FRopes);
end;

procedure FeedPrefillLadder(const Sessions: array of TNNetStreamingDecoder;
  const Windows: array of TNNetVolume; const Tokens: array of integer;
  FromPos, ToPos, ContextRows: integer; Snap: TNNetDecoderSessionSnapshot;
  var ActiveSession: TNNetStreamingDecoder; var WindowsFed: array of integer;
  OnFed: TNNetPrefillFedEvent; StepWindow: TNNetPrefillStepEvent);
var
  LastRung, Rung, Width, WindowCount, WindowPos, FedPos: integer;

  // Carries the state of ids 0..FedPos-1 from ActiveSession to Target.
  procedure MoveTo(Target: TNNetStreamingDecoder);
  begin
    if Target = ActiveSession then exit;
    if FedPos = 0 then Target.Reset()
    else
    begin
      ActiveSession.SnapshotInto(Snap, ContextRows);
      Target.RestoreSnapshot(Snap);
    end;
    ActiveSession := Target;
  end;

  // One window of Sessions[RungPos] (the active session) from FedPos on.
  procedure FeedWindow(RungPos: integer);
  var
    Session: TNNetStreamingDecoder;
    Window: TNNetVolume;
    WindowLen, WindowRow, MaxRowPos: integer;
  begin
    Session := Sessions[RungPos];
    Window := Windows[RungPos];
    WindowLen := Window.SizeX;
    {$IFDEF Debug}
    Assert(WindowLen = Session.Net.GetFirstLayer().Output.SizeX,
      'FeedPrefillLadder: window volume width differs from the net input width');
    {$ENDIF}
    MaxRowPos := WindowLen - 1;
    for WindowRow := 0 to MaxRowPos do
      Window.FData[WindowRow] := Tokens[FedPos + WindowRow];
    if Assigned(StepWindow) then StepWindow(Session, Window, FedPos)
    else Session.StepForwardToHidden(Window, FedPos);
    Inc(FedPos, WindowLen);
    Inc(WindowsFed[RungPos]);
    if Assigned(OnFed) then OnFed(Session, FedPos - WindowLen, FedPos);
  end;

begin
  LastRung := High(Sessions);
  if (LastRung < 0) or (High(Windows) <> LastRung) or
    (High(WindowsFed) <> LastRung) then
    raise Exception.Create('FeedPrefillLadder: Sessions, Windows and ' +
      'WindowsFed must have one entry per rung');
  if (Sessions[LastRung] = nil) or (Windows[LastRung].SizeX <> 1) then
    raise Exception.Create('FeedPrefillLadder: the last rung must be a ' +
      'width-1 session');
  for Rung := 0 to LastRung do WindowsFed[Rung] := 0;
  FedPos := FromPos;
  for Rung := 0 to LastRung - 1 do
  begin
    if Sessions[Rung] = nil then continue;
    Width := Windows[Rung].SizeX;
    WindowCount := (ToPos - FedPos) div Width;
    for WindowPos := 1 to WindowCount do
    begin
      // The fused attention layer only prints on a cache overflow and then
      // scores past its buffers; what is left goes to the narrower rungs.
      if FedPos + Width > ContextRows then break;
      MoveTo(Sessions[Rung]);
      FeedWindow(Rung);
    end;
  end;
  MoveTo(Sessions[LastRung]);
  if Assigned(OnFed) then OnFed(Sessions[LastRung], FedPos, FedPos);
  while FedPos < ToPos do FeedWindow(LastRung);
end;

function DefaultPrefillTailWindow(PrefillWindow: integer): integer;
begin
  if csDefaultPrefillTailWindow < PrefillWindow then
    Result := csDefaultPrefillTailWindow
  else Result := 1;
end;

{ Streamed generation }

function GenerateTokensStreamed(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens,
  MaxTotalLen: integer; Sampler: TNNetSamplerBase): integer;
begin
  // Bit-for-bit the original behavior: no penalty, no stop sequences.
  Result := GenerateTokensStreamed(Session, Tokens, PromptLen, MaxNewTokens,
    MaxTotalLen, Sampler, nil, nil);
end;

// Returns the length of the LONGEST StopSequences entry matching the tail
// Tokens[Pos-L..Pos-1], with the whole match inside the generated region
// (start index >= PromptLen, never spanning into the prompt); 0 if none.
function MatchStopSuffix(const Tokens: TNeuralIntegerArray;
  Pos, PromptLen: integer; const StopSequences: TNNetTokenSequences): integer;
var
  S, I, L, StopHi, LM1: integer;
  Match: boolean;
begin
  Result := 0;
  StopHi := High(StopSequences);
  for S := 0 to StopHi do
  begin
    L := Length(StopSequences[S]);
    if (L > Result) and (L >= 1) and (Pos - L >= PromptLen) then
    begin
      Match := true;
      LM1 := L - 1;
      for I := 0 to LM1 do
        if Tokens[Pos - L + I] <> StopSequences[S][I] then
        begin
          Match := false;
          Break;
        end;
      if Match then Result := L;
    end;
  end;
end;

function GenerateTokensStreamed(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens,
  MaxTotalLen: integer; Sampler: TNNetSamplerBase;
  Penalty: TNNetTokenHistoryPenalty;
  const StopSequences: TNNetTokenSequences): integer;
begin
  // Bit-for-bit the unconstrained behavior.
  Result := GenerateTokensStreamed(Session, Tokens, PromptLen, MaxNewTokens,
    MaxTotalLen, Sampler, Penalty, StopSequences, nil);
end;

// True when Token terminates generation: membership in EOSTokens when the
// list is non-empty, otherwise the codebase-wide "token < 2" rule.
function TokenIsEOS(Token: integer;
  const EOSTokens: TNeuralIntegerArray): boolean;
var
  I, Hi: integer;
begin
  if Length(EOSTokens) = 0 then exit(Token < 2);
  Result := false;
  Hi := High(EOSTokens);
  for I := 0 to Hi do
    if EOSTokens[I] = Token then exit(true);
end;

// Assembles the standard pipeline Penalty -> Temperature -> UserProcessors ->
// Constraint as an adapter chain (only the non-nil / non-default stages are
// added; UserProcessors is appended NOT owned). Returns nil when every stage
// is off, so the caller can take the zero-overhead plain path.
function BuildProcessorPipeline(Penalty: TNNetTokenHistoryPenalty;
  Temperature: TNeuralFloat; UserProcessors: TNNetLogitsProcessorChain;
  Constraint: TNNetTokenConstraint;
  NoRepeatNGramSize: integer = 0): TNNetLogitsProcessorChain;
begin
  if (Penalty = nil) and (Temperature = 1.0) and
    ((UserProcessors = nil) or (UserProcessors.Count = 0)) and
    (NoRepeatNGramSize <= 1) and
    (Constraint = nil) then exit(nil);
  Result := TNNetLogitsProcessorChain.Create();
  if Assigned(Penalty) then
    Result.Add(TNNetPenaltyProcessor.Create(Penalty), true);
  if Temperature <> 1.0 then
    Result.Add(TNNetTemperatureProcessor.Create(Temperature), true);
  if Assigned(UserProcessors) and (UserProcessors.Count > 0) then
    Result.Add(UserProcessors, false);
  // EXACT n-gram blocking runs in the Processors slot, BEFORE the Constraint.
  if NoRepeatNGramSize > 1 then
    Result.Add(TNNetNoRepeatNGramProcessor.Create(NoRepeatNGramSize), true);
  if Assigned(Constraint) then
    Result.Add(TNNetConstraintProcessor.Create(Constraint), true);
end;

function GenerateTokensStreamed(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens,
  MaxTotalLen: integer; Sampler: TNNetSamplerBase;
  Penalty: TNNetTokenHistoryPenalty;
  const StopSequences: TNNetTokenSequences;
  Constraint: TNNetTokenConstraint): integer;
begin
  // Delegate through the adapter chain in the historical order (penalty,
  // then constraint) - bit-for-bit the pre-chain behavior.
  Result := GenerateTokensStreamed(Session, Tokens, PromptLen, MaxNewTokens,
    MaxTotalLen, Sampler, Penalty, StopSequences, Constraint, 1.0);
end;

function GenerateTokensStreamed(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens,
  MaxTotalLen: integer; Sampler: TNNetSamplerBase;
  Penalty: TNNetTokenHistoryPenalty;
  const StopSequences: TNNetTokenSequences;
  Constraint: TNNetTokenConstraint;
  Temperature: TNeuralFloat): integer;
var
  Chain: TNNetLogitsProcessorChain;
begin
  Chain := BuildProcessorPipeline(Penalty, Temperature, nil, Constraint);
  try
    Result := GenerateTokensStreamedWithProcessors(Session, Tokens,
      PromptLen, MaxNewTokens, MaxTotalLen, Sampler, Chain, StopSequences,
      nil);
  finally
    Chain.Free;
  end;
end;

function GenerateTokensStreamedWithProcessors(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens,
  MaxTotalLen: integer; Sampler: TNNetSamplerBase;
  Processors: TNNetLogitsProcessor;
  const StopSequences: TNNetTokenSequences;
  const EOSTokens: TNeuralIntegerArray): integer;
var
  InV, Row: TNNetVolume;
  Pos, CapLen, NextTokenInt, StopLen, PromptLenM2: integer;
begin
  // The chain's explicit domain contract: the streamed row is POST-SOFTMAX
  // probabilities, so a raw-logit processor cannot be applied here.
  if Assigned(Processors) and (not Processors.ExpectsProbabilities()) then
    raise EArgumentException.Create(
      'GenerateTokensStreamedWithProcessors: the streamed loop feeds ' +
      'POST-SOFTMAX probabilities, but a processor in the chain declares ' +
      'a raw-logit domain (ExpectsProbabilities=False).');
  if Session.Net.GetFirstLayer().Output.SizeX <> 1 then
    raise EArgumentException.Create(
      'GenerateTokensStreamed: the session net must be a WIDTH-1 twin ' +
      '(input SizeX=1); got SizeX=' +
      IntToStr(Session.Net.GetFirstLayer().Output.SizeX) + '.');
  if PromptLen < 1 then
    raise EArgumentException.Create(
      'GenerateTokensStreamed: PromptLen must be >= 1 (the last prompt ' +
      'token is the first decode step''s input); got ' +
      IntToStr(PromptLen) + '.');
  // The hard length ceiling: prompt + MaxNewTokens, clipped by MaxTotalLen
  // (which should not exceed the session's cache budget).
  CapLen := Min(PromptLen + MaxNewTokens, MaxTotalLen);
  if Length(Tokens) < CapLen then SetLength(Tokens, CapLen);
  InV := TNNetVolume.Create(Session.Net.GetFirstLayer().Output);
  try
    InV.Fill(0);
    Session.Reset();
    // A fresh sequence for the whole pipeline: penalties clear their history
    // and register the prompt, stateful grammars rewind (see the adapters), and
    // STATEFUL samplers (e.g. TNNetSamplerMirostat) re-arm their running state.
    if Assigned(Sampler) then Sampler.Reset();
    if Assigned(Processors) then
      Processors.Reset(Copy(Tokens, 0, PromptLen));
    // Prefill tokens 0..PromptLen-2 one at a time; the LAST prompt token is
    // the first decode step's input (its output row predicts the first new
    // token) - the established prefill-then-step idiom.
    PromptLenM2 := PromptLen - 2;
    for Pos := 0 to PromptLenM2 do
    begin
      InV.FData[0] := Tokens[Pos];
      Session.StepForward(InV, Pos);
    end;
    Pos := PromptLen;
    // Rule #8: the last-layer output volume identity is invariant across
    // StepForward (each step recomputes it in place), so bind it once.
    Row := Session.Output();
    while Pos < CapLen do
    begin
      InV.FData[0] := Tokens[Pos - 1];
      Session.StepForward(InV, Pos - 1);
      // The streamed step ends in a SoftMax, so the output row holds
      // PROBABILITIES (the chain's documented domain). Processors transform
      // the row IN ORDER before the sampler/argmax reads it. Mutating the
      // net's output volume in place is safe: the next StepForward
      // recomputes it.
      if Assigned(Processors) then Processors.ProcessRow(Row);
      // The step net is width-1, so the (only) output row is pixel (0,0).
      if Assigned(Sampler)
      then NextTokenInt := Sampler.GetTokenOnPixel(Row, 0, 0)
      else NextTokenInt := Row.GetClassOnPixel(0, 0);
      Tokens[Pos] := NextTokenInt;
      if Assigned(Processors) then Processors.Commit(NextTokenInt);
      Inc(Pos);
      // Stop sequences: if the GENERATED tail now equals one of the entries,
      // terminate and TRIM the matched tokens from the returned length.
      if Length(StopSequences) > 0 then
      begin
        StopLen := MatchStopSuffix(Tokens, Pos, PromptLen, StopSequences);
        if StopLen > 0 then
        begin
          Pos := Pos - StopLen;
          Break;
        end;
      end;
      // End-of-sequence: membership in EOSTokens when provided, else the
      // codebase-wide "NextTokenInt < 2" rule (the EOS token is stored and
      // counted, like GenerateStringFromCasualNN).
      if TokenIsEOS(NextTokenInt, EOSTokens) then Break;
    end;
    Result := Pos;
  finally
    InV.Free;
  end;
end;

function GenerateStringStreamed(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string; MaxNewTokens, MaxTotalLen: integer;
  oSampler: TNNetSamplerBase): string;
begin
  // Bit-for-bit the original behavior: no penalty, no stop strings.
  Result := GenerateStringStreamed(Session, Dict, InputString, MaxNewTokens,
    MaxTotalLen, oSampler, nil, []);
end;

function GenerateStringStreamed(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string; MaxNewTokens, MaxTotalLen: integer;
  oSampler: TNNetSamplerBase; Penalty: TNNetTokenHistoryPenalty;
  const StopStrings: array of string): string;
begin
  // Bit-for-bit the unconstrained behavior.
  Result := GenerateStringStreamed(Session, Dict, InputString, MaxNewTokens,
    MaxTotalLen, oSampler, Penalty, StopStrings, nil);
end;

function GenerateStringStreamed(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string; MaxNewTokens, MaxTotalLen: integer;
  oSampler: TNNetSamplerBase; Penalty: TNNetTokenHistoryPenalty;
  const StopStrings: array of string;
  Constraint: TNNetTokenConstraint): string;
begin
  // Delegate through the adapter chain in the historical order (penalty,
  // then constraint) - bit-for-bit the pre-chain behavior.
  Result := GenerateStringStreamed(Session, Dict, InputString, MaxNewTokens,
    MaxTotalLen, oSampler, Penalty, StopStrings, Constraint, 1.0);
end;

function GenerateStringStreamed(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string; MaxNewTokens, MaxTotalLen: integer;
  oSampler: TNNetSamplerBase; Penalty: TNNetTokenHistoryPenalty;
  const StopStrings: array of string;
  Constraint: TNNetTokenConstraint;
  Temperature: TNeuralFloat): string;
var
  Chain: TNNetLogitsProcessorChain;
begin
  Chain := BuildProcessorPipeline(Penalty, Temperature, nil, Constraint);
  try
    Result := GenerateStringStreamedWithProcessors(Session, Dict,
      InputString, MaxNewTokens, MaxTotalLen, oSampler, Chain, StopStrings,
      nil, nil);
  finally
    Chain.Free;
  end;
end;

function PrepareTokenHealing(Dict: TStringListInt;
  const Tokens: TNeuralIntegerArray; var PromptLen: integer;
  out DroppedToken: integer;
  RollbackTokens: integer = 1): TNNetTokenHealingConstraint;
var
  LastText, CandText: string;
  Allowed: TNeuralIntegerArray;
  TokenCnt, AllowedCount, VocabCount, LastLen, Roll, RollIdx, Tok: integer;
  PromptLenM1, VocabCountM1, RollStart, CandLen: integer;
  HasStrictExtension: boolean;
begin
  Result := nil;
  DroppedToken := -1;
  if PromptLen < 2 then exit; // healing would empty the prompt
  VocabCount := Dict.GetVocabCount();
  // Effective rollback: at least 1, never enough to empty the prompt.
  Roll := RollbackTokens;
  if Roll < 1 then Roll := 1;
  if Roll > PromptLen - 1 then Roll := PromptLen - 1;
  // Rebuild the combined boundary fragment from the last Roll tokens.
  LastText := '';
  PromptLenM1 := PromptLen - 1;
  RollStart := PromptLen - Roll;
  for RollIdx := RollStart to PromptLenM1 do
  begin
    Tok := Tokens[RollIdx];
    if (Tok < 0) or (Tok >= VocabCount) then exit; // out-of-dict id: skip
    LastText := LastText + Dict.DeTokenize(Tok);
  end;
  LastLen := Length(LastText);
  if LastLen = 0 then exit; // byte-level/special oddity: no-op fallback
  SetLength(Allowed, VocabCount);
  AllowedCount := 0;
  HasStrictExtension := false;
  VocabCountM1 := VocabCount - 1;
  for TokenCnt := 0 to VocabCountM1 do
  begin
    CandText := Dict.DeTokenize(TokenCnt);
    CandLen := Length(CandText);
    // #23/App C: exact prefix compare via CompareMem - no Copy heap-string
    // allocation per vocabulary id (guarded by CandLen >= LastLen >= 1).
    if (CandLen >= LastLen) and
       CompareMem(@CandText[1], @LastText[1], LastLen) then
    begin
      Allowed[AllowedCount] := TokenCnt;
      Inc(AllowedCount);
      if CandLen > LastLen then HasStrictExtension := true;
    end;
  end;
  // Without a strict extension the only allowed continuation re-emits the
  // dropped fragment - the healed run provably equals the unhealed one, so
  // healing is skipped (PromptLen untouched).
  if not HasStrictExtension then exit;
  SetLength(Allowed, AllowedCount);
  DroppedToken := Tokens[PromptLen - Roll];
  Dec(PromptLen, Roll);
  Result := TNNetTokenHealingConstraint.Create(Allowed);
end;

function PrepareTokenHealing(Tokenizer: TNeuralHFTokenizer;
  const Tokens: TNeuralIntegerArray; var PromptLen: integer;
  out DroppedToken: integer;
  RollbackTokens: integer = 1): TNNetTokenHealingConstraint;
var
  Fragment, CandSurface, FragSurface: string;
  Allowed: TNeuralIntegerArray;
  Roll, RollIdx, FragLen, Cnt: integer;
  PromptLenM1, AllowedHi, RollStart: integer;
  HasStrictExtension: boolean;
begin
  Result := nil;
  DroppedToken := -1;
  if PromptLen < 2 then exit; // healing would empty the prompt
  Roll := RollbackTokens;
  if Roll < 1 then Roll := 1;
  if Roll > PromptLen - 1 then Roll := PromptLen - 1;
  // Rebuild the combined boundary fragment (raw text) from the last Roll ids.
  Fragment := '';
  PromptLenM1 := PromptLen - 1;
  RollStart := PromptLen - Roll;
  for RollIdx := RollStart to PromptLenM1 do
    Fragment := Fragment + Tokenizer.DecodeToken(Tokens[RollIdx]);
  if Fragment = '' then exit; // special/empty surface: no-op fallback
  // Surface-space prefix scan over the byte-level/metaspace vocabulary.
  Allowed := Tokenizer.PrefixScanVocab(Fragment);
  if Length(Allowed) = 0 then exit;
  // Require a STRICT extension - else the only allowed continuation re-emits
  // the dropped fragment and the healed run equals the unhealed one.
  FragSurface := Tokenizer.FragmentToSurface(Fragment);
  FragLen := Length(FragSurface);
  HasStrictExtension := false;
  AllowedHi := High(Allowed);
  for Cnt := 0 to AllowedHi do
  begin
    CandSurface := Tokenizer.IdToToken(Allowed[Cnt]);
    if Length(CandSurface) > FragLen then
    begin
      HasStrictExtension := true;
      break;
    end;
  end;
  if not HasStrictExtension then exit;
  DroppedToken := Tokens[PromptLen - Roll];
  Dec(PromptLen, Roll);
  Result := TNNetTokenHealingConstraint.Create(Allowed);
end;

function GenerateStringStreamedWithProcessors(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string; MaxNewTokens, MaxTotalLen: integer;
  oSampler: TNNetSamplerBase; Processors: TNNetLogitsProcessor;
  const StopStrings: array of string;
  const ExtraStopSequences: TNNetTokenSequences;
  const EOSTokens: TNeuralIntegerArray;
  TokenHealing: boolean = false): string;
var
  Tokens, StopToks: TNeuralIntegerArray;
  TokenStops: TNNetTokenSequences;
  PromptLen, TotalLen, Pos, VocabCount, S, CutAt: integer;
  StopStringsHi, ExtraStopHi, TotalLenM1: integer;
  Continuation, Prefix, DroppedText: string;
  HealConstraint: TNNetTokenHealingConstraint;
  HealChain: TNNetLogitsProcessorChain;
  EffProcessors: TNNetLogitsProcessor;
  DroppedToken: integer;
  ContLen, ContCap: integer;
  HasSeparator: boolean;

  // #23: the continuation is built in one geometrically-grown buffer with a
  // carried write index. `Continuation := Continuation + piece` per token is
  // quadratic - {$CODEPAGE UTF8} defeats FPC's in-place append, so every
  // concat copies the whole accumulated reply.
  procedure AppendContinuation(const S: string);
  var
    L, NewCap: integer;
  begin
    L := Length(S);
    if L = 0 then exit;
    if ContLen + L > ContCap then
    begin
      NewCap := ContCap * 2;
      if NewCap < ContLen + L then NewCap := ContLen + L;
      if NewCap < 64 then NewCap := 64;
      ContCap := NewCap;
      SetLength(Continuation, ContCap);
    end;
    Move(S[1], Continuation[ContLen + 1], L);
    Inc(ContLen, L);
  end;

begin
  Result := InputString;
  VocabCount := Dict.GetVocabCount();
  Dict.Tokenize(InputString, Tokens);
  PromptLen := Length(Tokens);
  if PromptLen < 1 then Exit; // nothing to condition on
  // Token healing: drop the last prompt token, constrain step 1 to its
  // extensions, and strip its text (plus the display separator for word
  // dicts) from the prompt prefix - the healed first token re-emits the
  // text, possibly extended.
  Prefix := InputString;
  HealConstraint := nil;
  HealChain := nil;
  EffProcessors := Processors;
  if TokenHealing then
  begin
    HealConstraint := PrepareTokenHealing(Dict, Tokens, PromptLen,
      DroppedToken);
    if HealConstraint <> nil then
    begin
      DroppedText := Dict.DeTokenize(DroppedToken);
      if (Length(DroppedText) <= Length(Prefix)) and
         (Copy(Prefix, Length(Prefix) - Length(DroppedText) + 1,
           Length(DroppedText)) = DroppedText) then
      begin
        SetLength(Prefix, Length(Prefix) - Length(DroppedText));
        if Dict.TokenizerHasSeparator and (Prefix <> '') and
           (Prefix[Length(Prefix)] = ' ') then
          SetLength(Prefix, Length(Prefix) - 1);
      end;
      // The healing constraint runs LAST (after any caller pipeline), the
      // TGenerationConfig convention for structural constraints.
      HealChain := TNNetLogitsProcessorChain.Create();
      if Processors <> nil then HealChain.Add(Processors, false);
      HealChain.Add(TNNetConstraintProcessor.Create(HealConstraint,
        {OwnsConstraint=}true), {OwnsProcessor=}true);
      EffProcessors := HealChain;
    end;
  end;
  // Tokenize each stop string into a token-id stop sequence so the token
  // core terminates early; entries that tokenize to nothing are skipped.
  SetLength(TokenStops, 0);
  StopStringsHi := High(StopStrings);
  for S := 0 to StopStringsHi do
  begin
    if StopStrings[S] = '' then continue;
    Dict.Tokenize(StopStrings[S], StopToks);
    if Length(StopToks) > 0 then
    begin
      SetLength(TokenStops, Length(TokenStops) + 1);
      TokenStops[High(TokenStops)] := Copy(StopToks, 0, Length(StopToks));
    end;
  end;
  // Token-id stop sequences passed directly (config path) are appended after
  // the tokenized stop strings.
  ExtraStopHi := High(ExtraStopSequences);
  for S := 0 to ExtraStopHi do
    if Length(ExtraStopSequences[S]) > 0 then
    begin
      SetLength(TokenStops, Length(TokenStops) + 1);
      TokenStops[High(TokenStops)] :=
        Copy(ExtraStopSequences[S], 0, Length(ExtraStopSequences[S]));
    end;
  TotalLen := GenerateTokensStreamedWithProcessors(Session, Tokens, PromptLen,
    MaxNewTokens, MaxTotalLen, oSampler, EffProcessors, TokenStops, EOSTokens);
  HealChain.Free; // frees the healing adapter+constraint; never Processors
  // Detokenize the continuation; stop at the first terminating token (the
  // EOSTokens list, or the "< 2" rule when it is empty) for display (the
  // TokensToText convention) and join with a space only for separator
  // vocabularies (word dicts; BPE vocabularies concatenate).
  Continuation := '';
  ContLen := 0;
  ContCap := 0;
  TotalLenM1 := TotalLen - 1;
  HasSeparator := Dict.TokenizerHasSeparator; // #20: loop-invariant
  for Pos := PromptLen to TotalLenM1 do
  begin
    if TokenIsEOS(Tokens[Pos], EOSTokens) then Break;
    if Tokens[Pos] < VocabCount then
    begin
      if HasSeparator then AppendContinuation(' ');
      AppendContinuation(Dict.DeTokenize(Tokens[Pos]));
    end;
  end;
  SetLength(Continuation, ContLen);
  // String-level safety net: even when the stop text was emitted across
  // token boundaries the token core could not match, truncate the
  // continuation at the EARLIEST occurrence of any stop string.
  CutAt := 0;
  for S := 0 to StopStringsHi do
  begin
    if StopStrings[S] = '' then continue;
    Pos := system.Pos(StopStrings[S], Continuation);
    if (Pos > 0) and ((CutAt = 0) or (Pos < CutAt)) then CutAt := Pos;
  end;
  if CutAt > 0 then Continuation := Copy(Continuation, 1, CutAt - 1);
  // Healed runs rebuild from the trimmed prefix (the healed first token
  // re-emits the dropped text). If nothing was generated after all
  // (MaxNewTokens=0, or an immediate EOS through the zero-mass fallback),
  // fall back to the untouched prompt instead of losing the dropped text.
  if (HealConstraint <> nil) and (Continuation = '') then
    Result := InputString
  else
    Result := Prefix + Continuation;
  SetLength(Tokens, 0);
end;

{ Config-driven generation }

function MakeUnconditionalTwin(SourceWidth1Net: TNNet;
  MaxTotalLen: integer; out TwinNet: TNNet): TNNetStreamingDecoder;
begin
  if not Assigned(SourceWidth1Net) then
    raise EArgumentException.Create(
      'MakeUnconditionalTwin: SourceWidth1Net must be assigned.');
  if SourceWidth1Net.GetFirstLayer().Output.SizeX <> 1 then
    raise EArgumentException.Create(
      'MakeUnconditionalTwin: SourceWidth1Net must be a WIDTH-1 net ' +
      '(input SizeX=1); build the width-1 twin first (Build*(1) + ' +
      'CopyWeights). Got SizeX=' +
      IntToStr(SourceWidth1Net.GetFirstLayer().Output.SizeX) + '.');
  // Clone architecture AND weights; the round-trip preserves the width-1
  // input shape, so the clone is a valid streaming twin with its own state.
  TwinNet := TNNet.Create();
  TwinNet.LoadFromString(SourceWidth1Net.SaveToString());
  Result := TNNetStreamingDecoder.Create(TwinNet, MaxTotalLen);
end;

function DefaultGenerationConfig(MaxNewTokens: integer;
  MaxTotalLen: integer = 0): TGenerationConfig;
begin
  Result.MaxNewTokens := MaxNewTokens;
  Result.MaxTotalLen := MaxTotalLen;
  SetLength(Result.EOSTokens, 0);
  SetLength(Result.StopSequences, 0);
  SetLength(Result.StopStrings, 0);
  Result.Temperature := 1.0;
  Result.Penalty := nil;
  Result.Processors := nil;
  Result.NoRepeatNGramSize := 0; // no-repeat n-gram blocking off
  Result.Constraint := nil;
  Result.Sampler := nil;
  Result.GuidanceScale := 1.0; // CFG off
  Result.CFGUncond := nil;
  SetLength(Result.NegativePrompt, 0);
  Result.TokenHealing := false;
end;

// Assemble the per-step pipeline implied by a TGenerationConfig. CFG (when
// GuidanceScale <> 1.0) runs FIRST - it combines the conditional and
// unconditional model distributions before any penalty/temperature/processor/
// constraint transform sees the row - then the standard
// Penalty -> Temperature -> Processors -> Constraint pipeline. Returns nil
// when every knob is off (the plain path). The returned chain owns only the
// adapters it created (the CFG processor included); Config's own objects are
// not owned.
function BuildConfigPipeline(
  const Config: TGenerationConfig): TNNetLogitsProcessorChain;
var
  StdChain: TNNetLogitsProcessorChain;
begin
  StdChain := BuildProcessorPipeline(Config.Penalty, Config.Temperature,
    Config.Processors, Config.Constraint, Config.NoRepeatNGramSize);
  if Config.GuidanceScale = 1.0 then exit(StdChain); // CFG off: as before
  if not Assigned(Config.CFGUncond) then
    raise EArgumentException.Create(
      'BuildConfigPipeline: GuidanceScale <> 1 requires Config.CFGUncond ' +
      '(the unconditional width-1 twin) to be assigned.');
  Result := TNNetLogitsProcessorChain.Create();
  // CFG owns its run but NOT the session/twin (OwnsSession=false): the config
  // does not own CFGUncond, so neither does the chain it spawns.
  Result.Add(TNNetCFGProcessor.Create(Config.CFGUncond, Config.NegativePrompt,
    Config.GuidanceScale, {OwnsSession=}false), {OwnsProcessor=}true);
  if Assigned(StdChain) then Result.Add(StdChain, {OwnsProcessor=}true);
end;

function GenerateTokensWithConfig(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen: integer;
  const Config: TGenerationConfig): integer;
var
  Chain: TNNetLogitsProcessorChain;
  MaxTotal: integer;
begin
  MaxTotal := Config.MaxTotalLen;
  if MaxTotal <= 0 then MaxTotal := PromptLen + Config.MaxNewTokens;
  Chain := BuildConfigPipeline(Config);
  try
    Result := GenerateTokensStreamedWithProcessors(Session, Tokens,
      PromptLen, Config.MaxNewTokens, MaxTotal, Config.Sampler, Chain,
      Config.StopSequences, Config.EOSTokens);
  finally
    Chain.Free; // frees the adapters only; Config's objects are NOT owned
  end;
end;

function GenerateStringWithConfig(Session: TNNetStreamingDecoder;
  Dict: TStringListInt; InputString: string;
  const Config: TGenerationConfig): string;
var
  Chain: TNNetLogitsProcessorChain;
  MaxTotal, PromptLen: integer;
  Tokens: TNeuralIntegerArray;
begin
  // MaxTotalLen = 0 resolves against the PROMPT's token count, mirroring
  // GenerateTokensWithConfig (one extra tokenize; the wrapper re-tokenizes).
  MaxTotal := Config.MaxTotalLen;
  if MaxTotal <= 0 then
  begin
    Dict.Tokenize(InputString, Tokens);
    PromptLen := Length(Tokens);
    MaxTotal := PromptLen + Config.MaxNewTokens;
    SetLength(Tokens, 0);
  end;
  Chain := BuildConfigPipeline(Config);
  try
    Result := GenerateStringStreamedWithProcessors(Session, Dict,
      InputString, Config.MaxNewTokens, MaxTotal, Config.Sampler, Chain,
      Config.StopStrings, Config.StopSequences, Config.EOSTokens,
      Config.TokenHealing);
  finally
    Chain.Free; // frees the adapters only; Config's objects are NOT owned
  end;
end;

// Forward pass: encode (Prompt + Generated) and return the next-token
// distribution as log-probabilities in LogProbs (length = vocab size).
// The output volume is treated as a probability distribution (SoftMax head);
// if it does not sum to ~1 it is re-normalised defensively before the log.
// Forward pass only: encode (Prompt + Generated), leave the next-token
// distribution in OutputVolume (raw, as emitted by the SoftMax head) and return
// its mass Total (clamped to 1.0 defensively). Argmax-only decoders rank on the
// raw distribution directly (see NextLogProbs' Rule #14 note) and derive a single
// SafeLogProb for the chosen token from (Raw[Best] / Total).
function NextTokenForward(NN: TNNet; const Context: string;
  InputVolume, OutputVolume: TNNetVolume): TNeuralFloat;
begin
  InputVolume.OneHotEncodingReversed(Context);
  NN.Compute(InputVolume, OutputVolume);
  Result := OutputVolume.GetSum();
  if (Result <= 0) then Result := 1.0;
end;

procedure NextLogProbs(NN: TNNet; const Context: string;
  InputVolume, OutputVolume: TNNetVolume; var LogProbs: array of TNeuralFloat);
var
  I: integer;
  OutSizeM1: integer;
  Total, InvTotal: TNeuralFloat;
begin
  Total := NextTokenForward(NN, Context, InputVolume, OutputVolume);
  OutSizeM1 := OutputVolume.Size - 1;
  // #5: hoist the reciprocal out of the vocab loop. Use the SAME Raw[I]*InvTotal
  // form as the cached sibling (DecodeBeamSearchCachedAll ~7581) so the uncached
  // and cached beam paths stay bit-for-bit identical (the parity the file header
  // and TestBeamSearchCachedMatchesReEncode* assert): a/Total and a*(1/Total) can
  // differ by one rounding, so both paths must divide the same way. SafeLogProb
  // keeps its own 1e-30 clamp; kept scalar (not Ln) precisely because the
  // sibling uses scalar SafeLogProb - an approximate Ln here would REINTRODUCE
  // a divergence.
  InvTotal := 1.0 / Total;
  for I := 0 to OutSizeM1 do
    LogProbs[I] := SafeLogProb(OutputVolume.Raw[I] * InvTotal);
end;

function DecodeGreedy(NN: TNNet; const Prompt: string;
  MaxLen: integer): TNNetDecodeResult;
begin
  // Bit-for-bit the original behavior: no stop strings.
  Result := DecodeGreedy(NN, Prompt, MaxLen, []);
end;

// Returns the length of the longest StopStrings entry that is a suffix of
// Text; 0 when none matches.
function MatchStopStringSuffix(const Text: string;
  const StopStrings: array of string): integer;
var
  S, L, TextLen: integer;
  StopStringsHi: integer;
begin
  Result := 0;
  TextLen := Length(Text); // #5: invariant across the probes
  if TextLen = 0 then exit; // no suffix can match
  StopStringsHi := High(StopStrings);
  for S := 0 to StopStringsHi do
  begin
    L := Length(StopStrings[S]);
    // #13/App C: exact single-byte suffix compare via CompareMem - no Copy
    // heap-string alloc per probe (guarded by L >= 1 and L <= TextLen).
    if (L > Result) and (L >= 1) and (L <= TextLen) and
      CompareMem(@Text[TextLen - L + 1], @StopStrings[S][1], L) then
      Result := L;
  end;
end;

function DecodeGreedy(NN: TNNet; const Prompt: string; MaxLen: integer;
  const StopStrings: array of string): TNNetDecodeResult;
begin
  // Bit-for-bit the unconstrained behavior.
  Result := DecodeGreedy(NN, Prompt, MaxLen, StopStrings, nil);
end;

function DecodeGreedy(NN: TNNet; const Prompt: string; MaxLen: integer;
  const StopStrings: array of string;
  Constraint: TNNetTokenConstraint): TNNetDecodeResult;
var
  InputVolume, OutputVolume: TNNetVolume;
  PromptIds: TNeuralIntegerArray;
  VocabSize, Step, Best, I, StopLen: integer;
  PromptLength, VocabSizeM1: integer;
  Total, BestVal: TNeuralFloat;
  Context: string;
begin
  InputVolume := TNNetVolume.Create(NN.GetFirstLayer.Output);
  OutputVolume := TNNetVolume.Create(NN.GetLastLayer().Output);
  VocabSize := OutputVolume.Size;
  VocabSizeM1 := VocabSize - 1;
  Result.Text := '';
  Result.SumLogProb := 0;
  Result.Finished := False;
  Context := Prompt;
  if Assigned(Constraint) then
  begin
    // DecodeGreedy is char-level: token id = character code.
    SetLength(PromptIds, Length(Prompt));
    PromptLength := Length(Prompt);
    for I := 1 to PromptLength do PromptIds[I - 1] := Ord(Prompt[I]);
    Constraint.Reset(PromptIds);
  end;
  try
    for Step := 1 to MaxLen do
    begin
      Total := NextTokenForward(NN, Context, InputVolume, OutputVolume);
      // Rule #14: SafeLogProb (= Ln, clamped at csTinyProb) is monotonic and
      // /Total is one shared positive constant, so argmax over the log-probs is
      // argmax over the raw distribution. Rank on OutputVolume.Raw directly and
      // pay a single SafeLogProb for the winner instead of one per vocab token.
      // (The clamp floor only reorders sub-1e-30 mass; the argmax always lands
      // on the dominant >=1/VocabSize entry, so the chosen token is unchanged.)
      // Constrained step: argmax over the ALLOWED tokens only; when no token
      // is allowed fall back to the plain argmax (same policy as
      // TNNetTokenConstraint.MaskAllowed). Original > tie-break preserved.
      // #4: carry the running best value in a local instead of reloading
      // Raw[Best] every iteration. #20: the cheap score test runs first, so
      // the TokenAllowed call is paid only by a token that beats the running
      // max - the conjunction picks the same tokens either way.
      Best := -1;
      BestVal := 0;
      if Assigned(Constraint) then
        for I := 0 to VocabSizeM1 do
          if ((Best < 0) or (OutputVolume.Raw[I] > BestVal)) and
            Constraint.TokenAllowed(I) then
          begin
            Best := I;
            BestVal := OutputVolume.Raw[I];
          end;
      // #18: the unconstrained argmax is one vectorized MaxPos pass (ties go to
      // the lower index, exactly as the scalar > loop did).
      if Best < 0 then
        BestVal := TNNetVolume.MaxPos(OutputVolume.DataPtr, VocabSize, Best);
      Result.SumLogProb := Result.SumLogProb + SafeLogProb(OutputVolume.Raw[Best] / Total);
      if Assigned(Constraint) then Constraint.Commit(Best);
      if Best = csDecodeEOSToken then
      begin
        Result.Finished := True;
        Break;
      end;
      Result.Text := Result.Text + Chr(Best);
      Context := Context + Chr(Best);
      // Stop strings: terminate when the generated text ends with one and
      // TRIM it from the output (deliberate termination, like EOS).
      if Length(StopStrings) > 0 then
      begin
        StopLen := MatchStopStringSuffix(Result.Text, StopStrings);
        if StopLen > 0 then
        begin
          SetLength(Result.Text, Length(Result.Text) - StopLen);
          Result.Finished := True;
          Break;
        end;
      end;
    end;
  finally
    InputVolume.Free;
    OutputVolume.Free;
  end;
  Result.Score := Result.SumLogProb /
    LengthPenaltyDenominator(Length(Result.Text), 0);
end;

function DecodeBatchGreedy(NN: TNNet; const Prompts: array of string;
  MaxLen: integer): TNNetDecodeResultArray;
begin
  Result := DecodeBatchGreedy(NN, Prompts, MaxLen, []);
end;

// Batched greedy decode: N prompts advanced in lockstep. Per row, every step is
// byte-for-byte the same computation DecodeGreedy(NN, Prompt, MaxLen,
// StopStrings) performs (same NextLogProbs forward, same argmax tie-break, same
// SumLogProb accumulation, same EOS / stop-string termination and trimming), so
// Result[i] is token-for-token identical to the single-sample call. Finished
// rows are frozen; the loop runs until every row is done or MaxLen is reached.
// Each row keeps its OWN input/output volumes -- the reversed one-hot encoding
// right-aligns the latest token at x=0, so differing prompt lengths are handled
// purely by per-row left-zero-padding with no cross-row interaction to mask.
function DecodeBatchGreedy(NN: TNNet; const Prompts: array of string;
  MaxLen: integer;
  const StopStrings: array of string): TNNetDecodeResultArray;
var
  N, R, Step, VocabSize, Best, StopLen: integer;
  NM1: integer;
  InVols, OutVols: array of TNNetVolume;
  Contexts: array of string;
  Done: array of boolean;
  Total, BestVal: TNeuralFloat;
  AnyRunning: boolean;
  RowV: TNNetVolume;
begin
  N := Length(Prompts);
  SetLength(Result, N);
  if N = 0 then Exit;
  NM1 := N - 1;
  VocabSize := NN.GetLastLayer().Output.Size;
  SetLength(InVols, N);
  SetLength(OutVols, N);
  SetLength(Contexts, N);
  SetLength(Done, N);
  for R := 0 to NM1 do
  begin
    InVols[R] := TNNetVolume.Create(NN.GetFirstLayer.Output);
    OutVols[R] := TNNetVolume.Create(NN.GetLastLayer().Output);
    Contexts[R] := Prompts[R];
    Done[R] := False;
    Result[R].Text := '';
    Result[R].SumLogProb := 0;
    Result[R].Score := 0;
    Result[R].Finished := False;
  end;
  try
    for Step := 1 to MaxLen do
    begin
      AnyRunning := False;
      for R := 0 to NM1 do
      begin
        if Done[R] then Continue;
        AnyRunning := True;
        // One forward pass for this row (per-row left-padding is implicit in
        // the reversed one-hot encoding inside NextLogProbs).
        // Rule #14: rank on the raw distribution (SafeLogProb is monotonic,
        // /Total a shared positive constant), one SafeLogProb for the winner.
        Total := NextTokenForward(NN, Contexts[R], InVols[R], OutVols[R]);
        // #7/#18: bind the row volume once, then one vectorized MaxPos pass
        // (ties go to the lower index, exactly as the scalar > loop did).
        RowV := OutVols[R];
        BestVal := TNNetVolume.MaxPos(RowV.DataPtr, VocabSize, Best);
        Result[R].SumLogProb := Result[R].SumLogProb + SafeLogProb(BestVal / Total);
        if Best = csDecodeEOSToken then
        begin
          Result[R].Finished := True;
          Done[R] := True;
          Continue;
        end;
        Result[R].Text := Result[R].Text + Chr(Best);
        Contexts[R] := Contexts[R] + Chr(Best);
        if Length(StopStrings) > 0 then
        begin
          StopLen := MatchStopStringSuffix(Result[R].Text, StopStrings);
          if StopLen > 0 then
          begin
            SetLength(Result[R].Text, Length(Result[R].Text) - StopLen);
            Result[R].Finished := True;
            Done[R] := True;
          end;
        end;
      end;
      if not AnyRunning then Break;
    end;
  finally
    for R := 0 to NM1 do
    begin
      InVols[R].Free;
      OutVols[R].Free;
    end;
  end;
  for R := 0 to NM1 do
    Result[R].Score := Result[R].SumLogProb /
      LengthPenaltyDenominator(Length(Result[R].Text), 0);
end;

// True when Layer's class turns its input into probabilities: the
// TNNetPointwiseSoftMax family, TNNetSparsemax and TNNetGumbelSoftmax.
function IsProbabilityLayerClass(Layer: TNNetLayer): boolean;
begin
  Result := (Layer is TNNetPointwiseSoftMax) or (Layer is TNNetSparsemax) or
    (Layer is TNNetGumbelSoftmax);
end;

// PrevLayer of the last layer that is not a probability, TNNetLogSoftMax or
// TNNetSoftCapping layer: the LM head's input if the net ends in one. Coded by Claude (AI).
function LMHeadInputLayer(NN: TNNet): TNNetLayer;
var
  Head: TNNetLayer;
begin
  Head := NN.GetLastLayer();
  // Gemma 2 / Gemma 4 / RecurrentGemma end in LM head -> TNNetSoftCapping.
  while (IsProbabilityLayerClass(Head) or (Head is TNNetLogSoftMax) or
    (Head is TNNetSoftCapping)) and Assigned(Head.PrevLayer) do
    Head := Head.PrevLayer;
  // Hidden state = the LM head's input representation.
  if Assigned(Head.PrevLayer) then
    Result := Head.PrevLayer
  else
    Result := Head;
end;

// True when NN's output row is probabilities up to one positive factor
// (TNNetSoftMaxOne sums below 1); False for logits and log-probabilities.
function OutputIsProbabilities(NN: TNNet): boolean;
var
  Last: TNNetLayer;
begin
  Last := NN.GetLastLayer();
  // TNNetPointwiseSoftMax normalizes over depth: at depth 1 it copies its input.
  if Last.ClassType = TNNetPointwiseSoftMax then
    Result := Last.Output.Depth > 1
  else
    Result := IsProbabilityLayerClass(Last);
end;

function DecodeContrastiveSearch(NN: TNNet; const Prompt: string;
  MaxLen: integer; TopK: integer; PenaltyAlpha: TNeuralFloat;
  const StopStrings: array of string): TNNetDecodeResult;
var
  InputVolume, OutputVolume: TNNetVolume;
  HiddenLayer: TNNetLayer;
  PRaw: TNeuralFloatArrPtr;        // the step's raw next-token row
  CandP: array of TNeuralFloat;    // normalised probability of each candidate
  Cand: array of integer;          // current top-k candidate token ids
  Past: array of TNNetVolume;      // hidden states of already-processed tokens
  PastMag: array of TNeuralFloat;  // their magnitudes, cached at capture
  CandHidden: TNNetVolume;         // snapshot of a candidate's hidden state
  VocabSize, Step, I, J, NumCand, Best, BestCand, StopLen, PastLen: integer;
  VocabSizeM1, NumCandM1, PastLenM1: integer;
  Total, InvTotal, MaxSim, Sim, ScoreV, BestScore, BestP, PJ: TNeuralFloat;
  WeakestP, CandMag, Denom: TNeuralFloat;
  Context, CandStr: string;
  TmpI: integer;
  RowHoldsProbabilities: boolean;
begin
  InputVolume := TNNetVolume.Create(NN.GetFirstLayer.Output);
  OutputVolume := TNNetVolume.Create(NN.GetLastLayer().Output);
  HiddenLayer := LMHeadInputLayer(NN);
  RowHoldsProbabilities := OutputIsProbabilities(NN);
  VocabSize := OutputVolume.Size;
  VocabSizeM1 := VocabSize - 1;
  if TopK < 1 then TopK := 1;
  if TopK > VocabSize then TopK := VocabSize;
  SetLength(CandP, TopK);
  Result.Text := '';
  Result.SumLogProb := 0;
  Result.Finished := False;
  Context := Prompt;
  Past := nil;
  PastMag := nil;
  PastLen := 0;
  CandHidden := nil;
  // Rule #17: the top-k candidate index scratch is vocab-sized every step; size
  // it ONCE here (function scope) and carry NumCand separately, instead of the
  // per-token SetLength(VocabSize)+SetLength(NumCand) grow/shrink churn.
  SetLength(Cand, VocabSize);
  try
    for Step := 1 to MaxLen do
    begin
      // The one committed forward of the step: its output row is the next-token
      // distribution AND its hidden state is the last context token's, which is
      // exactly what the past-context set needs. On step 1 the context is the
      // bare prompt, so the prompt's hidden state seeds the set.
      InputVolume.OneHotEncodingReversed(Context);
      NN.Compute(InputVolume, OutputVolume);
      if PenaltyAlpha > 0 then
      begin
        // #17: amortized doubling - Past is addressed by PastLen (never Length),
        // and the cleanup frees [0..PastLen-1], so over-allocated slots are safe.
        if PastLen >= Length(Past) then SetLength(Past, (PastLen + 1) * 2);
        if PastLen >= Length(PastMag) then
          SetLength(PastMag, (PastLen + 1) * 2);
        Past[PastLen] := TNNetVolume.Create();
        {$IFDEF OpenCL}
        // Not the last layer: its output may be resident on OpenCL only.
        HiddenLayer.ForceOutputOnRAM();
        {$ENDIF}
        Past[PastLen].Copy(HiddenLayer.Output);
        // #5/#27: past states are immutable once captured, so the magnitude is
        // computed here ONCE instead of once per candidate in the scan below.
        PastMag[PastLen] := Past[PastLen].GetMagnitude();
        Inc(PastLen);
      end;
      if RowHoldsProbabilities then
      begin
        Total := OutputVolume.GetSum();
        if Total <= 0 then Total := 1.0;
        // #14: /Total is one shared POSITIVE constant, so the raw row ranks
        // the tokens exactly as the normalised row does. Select on the raw row
        // and normalise only the TopK survivors.
        InvTotal := 1.0 / Total;
      end
      else
      begin
        // Su et al. 2022 Eq. 5: p(v) is the softmax over the FULL vocabulary
        // of the logits row. OutputVolume is this routine's own copy.
        RowSoftMax(OutputVolume);
        InvTotal := 1.0;
      end;
      PRaw := OutputVolume.DataPtr;
      // Top-k candidates by probability (partial selection sort; k is tiny).
      // Cand is pre-sized to VocabSize once (see above); NumCand bounds the
      // meaningful prefix, no per-step realloc.
      NumCand := TopK;
      NumCandM1 := NumCand - 1;
      // Rule #22: a bounded insertion keeps the top-TopK ids ordered in one
      // pass over the vocabulary, so only the ids that beat the weakest kept
      // probability are ever moved - no full index array to seed and no
      // TopK sweeps over the whole row. Every shift stops at the first
      // probability that is not strictly smaller, so ties keep the lower id
      // and Cand[0] is the FIRST global argmax, as the selection sort gave.
      for I := 0 to NumCandM1 do Cand[I] := I;
      for I := 1 to NumCandM1 do
      begin
        TmpI := Cand[I];
        BestP := PRaw^[TmpI];
        J := I - 1;
        while (J >= 0) and (PRaw^[Cand[J]] < BestP) do
        begin
          Cand[J + 1] := Cand[J];
          Dec(J);
        end;
        Cand[J + 1] := TmpI;
      end;
      // #4/#11: the weakest kept probability is a two-level dependent load that
      // only the insertion branch can change - keep it in a local and refresh
      // it there, instead of re-reading it for every vocabulary token.
      WeakestP := PRaw^[Cand[NumCandM1]];
      for I := NumCand to VocabSizeM1 do
      begin
        PJ := PRaw^[I];
        if PJ > WeakestP then
        begin
          J := NumCandM1 - 1;
          while (J >= 0) and (PRaw^[Cand[J]] < PJ) do
          begin
            Cand[J + 1] := Cand[J];
            Dec(J);
          end;
          Cand[J + 1] := I;
          WeakestP := PRaw^[Cand[NumCandM1]];
        end;
      end;
      // Normalise the survivors now: the per-candidate forwards below overwrite
      // OutputVolume, so the raw row is gone by the time the scores are formed.
      for I := 0 to NumCandM1 do CandP[I] := PRaw^[Cand[I]] * InvTotal;
      // Re-rank candidates by the contrastive objective. PenaltyAlpha=0 keeps
      // (1-alpha)*p(v) only, so the highest-probability candidate (Cand[0])
      // wins by construction -> exactly greedy argmax over the top-k (= plain
      // greedy argmax, since the global argmax is always in the top-k set).
      Best := Cand[0];
      BestCand := 0;
      BestScore := -1e30;
      for I := 0 to NumCandM1 do
      begin
        MaxSim := 0;
        if PenaltyAlpha > 0 then
        begin
          // Hidden state the model produces when candidate Cand[I] is appended.
          CandStr := Context + Chr(Cand[I]);
          InputVolume.OneHotEncodingReversed(CandStr);
          NN.Compute(InputVolume, OutputVolume);
          if CandHidden = nil then CandHidden := TNNetVolume.Create();
          {$IFDEF OpenCL}
          HiddenLayer.ForceOutputOnRAM();
          {$ENDIF}
          CandHidden.Copy(HiddenLayer.Output);
          // #5: the candidate's magnitude is invariant across the past loop;
          // past magnitudes were cached at capture, so each pair costs one
          // DotProduct. Zero magnitude on either side yields Sim = 0 (no
          // penalty), keeping the score finite for a dead representation.
          CandMag := CandHidden.GetMagnitude();
          MaxSim := -1e30;
          PastLenM1 := PastLen - 1;
          for J := 0 to PastLenM1 do
          begin
            Denom := CandMag * PastMag[J];
            if Denom <= 0 then
              Sim := 0
            else
              Sim := CandHidden.DotProduct(Past[J]) / Denom;
            if Sim > MaxSim then MaxSim := Sim;
          end;
        end;
        ScoreV := (1 - PenaltyAlpha) * CandP[I] - PenaltyAlpha * MaxSim;
        if ScoreV > BestScore then
        begin
          BestScore := ScoreV;
          Best := Cand[I];
          BestCand := I;
        end;
      end;
      Result.SumLogProb := Result.SumLogProb + SafeLogProb(CandP[BestCand]);
      if Best = csDecodeEOSToken then
      begin
        Result.Finished := True;
        Break;
      end;
      // Commit: append the token. The chosen continuation's hidden state is
      // harvested by the next step's own forward over this very context, so no
      // commit forward is needed here.
      Result.Text := Result.Text + Chr(Best);
      Context := Context + Chr(Best);
      // Stop strings: terminate and trim, exactly like DecodeGreedy.
      if Length(StopStrings) > 0 then
      begin
        StopLen := MatchStopStringSuffix(Result.Text, StopStrings);
        if StopLen > 0 then
        begin
          SetLength(Result.Text, Length(Result.Text) - StopLen);
          Result.Finished := True;
          Break;
        end;
      end;
    end;
  finally
    InputVolume.Free;
    OutputVolume.Free;
    if Assigned(CandHidden) then CandHidden.Free;
    PastLenM1 := PastLen - 1;
    for I := 0 to PastLenM1 do Past[I].Free;
  end;
  Result.Score := Result.SumLogProb /
    LengthPenaltyDenominator(Length(Result.Text), 0);
end;

function DecodeContrastiveSearchStreamed(Session: TNNetStreamingDecoder;
  var Tokens: TNeuralIntegerArray; PromptLen, MaxNewTokens, MaxTotalLen,
  TopK: integer; PenaltyAlpha: TNeuralFloat;
  const StopSequences: TNNetTokenSequences): integer;
var
  InV, Row: TNNetVolume;
  PRaw: TNeuralFloatArrPtr;
  CandP: array of TNeuralFloat;
  Cand: array of integer;
  Past: array of TNNetVolume;
  PastMag: array of TNeuralFloat;  // magnitudes, cached at capture
  CandHidden: TNNetVolume;
  VocabSize, Pos, CapLen, I, J, NumCand, Best, PastLen, StopLen: integer;
  VocabSizeM1, NumCandM1, PastLenM1, PromptLenM2: integer;
  Total, InvTotal, MaxSim, Sim, ScoreV, BestScore, BestP, PJ: TNeuralFloat;
  WeakestP, CandMag, Denom: TNeuralFloat;
  TmpI: integer;
  RowHoldsProbabilities: boolean;
  {$IFDEF OpenCL}
  OutputLayer, HiddenLayer: TNNetLayer;
  {$ENDIF}
begin
  if Session.Net.GetFirstLayer().Output.SizeX <> 1 then
    raise EArgumentException.Create(
      'DecodeContrastiveSearchStreamed: the session net must be a WIDTH-1 ' +
      'twin (input SizeX=1); got SizeX=' +
      IntToStr(Session.Net.GetFirstLayer().Output.SizeX) + '.');
  if PromptLen < 1 then
    raise EArgumentException.Create(
      'DecodeContrastiveSearchStreamed: PromptLen must be >= 1.');
  Row := Session.Output();
  RowHoldsProbabilities := OutputIsProbabilities(Session.Net);
  {$IFDEF OpenCL}
  OutputLayer := Session.Net.GetLastLayer();
  HiddenLayer := Session.HiddenLayer();
  {$ENDIF}
  VocabSize := Row.Size;
  VocabSizeM1 := VocabSize - 1;
  if TopK < 1 then TopK := 1;
  if TopK > VocabSize then TopK := VocabSize;
  SetLength(CandP, TopK);
  CapLen := Min(PromptLen + MaxNewTokens, MaxTotalLen);
  if Length(Tokens) < CapLen then SetLength(Tokens, CapLen);
  InV := TNNetVolume.Create(Session.Net.GetFirstLayer().Output);
  Past := nil;
  PastMag := nil;
  PastLen := 0;
  CandHidden := nil;
  // Rule #17: size the top-k candidate scratch ONCE (function scope); carry
  // NumCand separately instead of per-step grow/shrink SetLength.
  SetLength(Cand, VocabSize);
  try
    InV.Fill(0);
    Session.Reset();
    // Prefill tokens 0..PromptLen-2 one at a time; the LAST prompt token is the
    // first decode step's input. Record the prompt's running hidden states as
    // the past-context set so step 1 already has something to penalise against
    // (mirrors v1 seeding the prompt's hidden state).
    PromptLenM2 := PromptLen - 2;
    for Pos := 0 to PromptLenM2 do
    begin
      InV.FData[0] := Tokens[Pos];
      Session.StepForward(InV, Pos);
      if PenaltyAlpha > 0 then
      begin
        // #17: amortized doubling - Past is addressed by PastLen (never Length),
        // and cleanup frees [0..PastLen-1], so over-allocated slots are safe.
        if PastLen >= Length(Past) then SetLength(Past, (PastLen + 1) * 2);
        if PastLen >= Length(PastMag) then
          SetLength(PastMag, (PastLen + 1) * 2);
        Past[PastLen] := TNNetVolume.Create();
        {$IFDEF OpenCL}
        // Not the last layer: its output may be resident on OpenCL only.
        HiddenLayer.ForceOutputOnRAM();
        {$ENDIF}
        Past[PastLen].Copy(Session.HiddenState());
        // #5/#27: past states are immutable once captured - magnitude cached
        // ONCE here instead of once per candidate in the scan below.
        PastMag[PastLen] := Past[PastLen].GetMagnitude();
        Inc(PastLen);
      end;
    end;
    Pos := PromptLen;
    while Pos < CapLen do
    begin
      // The committed forward of the previous token: its output row is the
      // next-token distribution, its hidden state is the last context token's.
      InV.FData[0] := Tokens[Pos - 1];
      Session.StepForward(InV, Pos - 1);
      if PenaltyAlpha > 0 then
      begin
        // #17: amortized doubling (see the prefill note above).
        if PastLen >= Length(Past) then SetLength(Past, (PastLen + 1) * 2);
        if PastLen >= Length(PastMag) then
          SetLength(PastMag, (PastLen + 1) * 2);
        Past[PastLen] := TNNetVolume.Create();
        {$IFDEF OpenCL}
        HiddenLayer.ForceOutputOnRAM();
        {$ENDIF}
        Past[PastLen].Copy(Session.HiddenState());
        PastMag[PastLen] := Past[PastLen].GetMagnitude();
        Inc(PastLen);
      end;
      Row := Session.Output();
      {$IFDEF OpenCL}
      OutputLayer.ForceOutputOnRAM();
      {$ENDIF}
      if RowHoldsProbabilities then
      begin
        Total := Row.GetSum();
        if Total <= 0 then Total := 1.0;
        // #14: /Total is one shared POSITIVE constant, so the raw row ranks
        // the tokens exactly as the normalised row does. Select on the raw row
        // and normalise only the TopK survivors.
        InvTotal := 1.0 / Total;
      end
      else
      begin
        // Su et al. 2022 Eq. 5: p(v) is the softmax over the FULL vocabulary
        // of the logits row. In place is safe: nothing reads the row again
        // before the next StepForward recomputes it.
        RowSoftMax(Row);
        InvTotal := 1.0;
      end;
      PRaw := Row.DataPtr;
      // Top-k candidates by probability (partial selection sort; k is tiny).
      // Cand pre-sized to VocabSize once; NumCand bounds the meaningful prefix.
      NumCand := TopK;
      NumCandM1 := NumCand - 1;
      // Rule #22: a bounded insertion keeps the top-TopK ids ordered in one
      // pass over the vocabulary, so only the ids that beat the weakest kept
      // probability are ever moved - no full index array to seed and no
      // TopK sweeps over the whole row. Every shift stops at the first
      // probability that is not strictly smaller, so ties keep the lower id
      // and Cand[0] is the FIRST global argmax, as the selection sort gave.
      for I := 0 to NumCandM1 do Cand[I] := I;
      for I := 1 to NumCandM1 do
      begin
        TmpI := Cand[I];
        BestP := PRaw^[TmpI];
        J := I - 1;
        while (J >= 0) and (PRaw^[Cand[J]] < BestP) do
        begin
          Cand[J + 1] := Cand[J];
          Dec(J);
        end;
        Cand[J + 1] := TmpI;
      end;
      // #4/#11: the weakest kept probability is a two-level dependent load that
      // only the insertion branch can change - keep it in a local and refresh
      // it there, instead of re-reading it for every vocabulary token.
      WeakestP := PRaw^[Cand[NumCandM1]];
      for I := NumCand to VocabSizeM1 do
      begin
        PJ := PRaw^[I];
        if PJ > WeakestP then
        begin
          J := NumCandM1 - 1;
          while (J >= 0) and (PRaw^[Cand[J]] < PJ) do
          begin
            Cand[J + 1] := Cand[J];
            Dec(J);
          end;
          Cand[J + 1] := I;
          WeakestP := PRaw^[Cand[NumCandM1]];
        end;
      end;
      // Normalise the survivors now: the per-candidate StepForward calls below
      // overwrite the session output row.
      for I := 0 to NumCandM1 do CandP[I] := PRaw^[Cand[I]] * InvTotal;
      // Re-rank by the contrastive objective. PenaltyAlpha=0 keeps
      // (1-alpha)*p(v) only, so Cand[0] (the global argmax) wins by
      // construction -> bit-for-bit the streamed greedy argmax.
      Best := Cand[0];
      BestScore := -1e30;
      for I := 0 to NumCandM1 do
      begin
        MaxSim := 0;
        if PenaltyAlpha > 0 then
        begin
          // Fork/rollback: append the candidate's K/V (StepForward), read the
          // resulting last-hidden-state, then truncate the cache back to the
          // committed length. No re-encode, no extra commit forward.
          InV.FData[0] := Cand[I];
          Session.StepForward(InV, Pos);
          if CandHidden = nil then CandHidden := TNNetVolume.Create();
          {$IFDEF OpenCL}
          HiddenLayer.ForceOutputOnRAM();
          {$ENDIF}
          CandHidden.Copy(Session.HiddenState());
          Session.TruncateTo(Pos);
          // #5: candidate magnitude invariant across the past loop; past
          // magnitudes cached at capture, so each pair costs one DotProduct.
          // Zero magnitude on either side yields Sim = 0 (no penalty).
          CandMag := CandHidden.GetMagnitude();
          MaxSim := -1e30;
          PastLenM1 := PastLen - 1;
          for J := 0 to PastLenM1 do
          begin
            Denom := CandMag * PastMag[J];
            if Denom <= 0 then
              Sim := 0
            else
              Sim := CandHidden.DotProduct(Past[J]) / Denom;
            if Sim > MaxSim then MaxSim := Sim;
          end;
        end;
        ScoreV := (1 - PenaltyAlpha) * CandP[I] - PenaltyAlpha * MaxSim;
        if ScoreV > BestScore then
        begin
          BestScore := ScoreV;
          Best := Cand[I];
        end;
      end;
      Tokens[Pos] := Best;
      Inc(Pos);
      // Stop sequences: trim the matched generated tail (like the streamed
      // greedy loop).
      if Length(StopSequences) > 0 then
      begin
        StopLen := MatchStopSuffix(Tokens, Pos, PromptLen, StopSequences);
        if StopLen > 0 then
        begin
          Pos := Pos - StopLen;
          Break;
        end;
      end;
      if TokenIsEOS(Best, nil) then Break;
    end;
    Result := Pos;
  finally
    InV.Free;
    if Assigned(CandHidden) then CandHidden.Free;
    PastLenM1 := PastLen - 1;
    for I := 0 to PastLenM1 do Past[I].Free;
  end;
end;

// Resolves the LM-head start index for the DoLa / logit-lens splice: when
// HeadStartIdx < 0 it is the LAST trainable layer (Neurons.Count > 0), the same
// heuristic TNNet.LogitLensReport uses; clamped to [1, LastLayer] so there is
// always an input slot below the head. Coded by Claude (AI).
function ResolveHeadStartIdx(NN: TNNet; HeadStartIdx: integer): integer;
var
  LayerIdx, LastLayer, LastTrainable: integer;
begin
  LastLayer := NN.GetLastLayerIdx();
  if HeadStartIdx < 0 then
  begin
    LastTrainable := -1;
    for LayerIdx := 0 to LastLayer do
      if NN.Layers[LayerIdx].Neurons.Count > 0 then
        LastTrainable := LayerIdx;
    if LastTrainable <= 0 then
      Result := LastLayer
    else
      Result := LastTrainable;
  end
  else
    Result := HeadStartIdx;
  if Result < 1 then Result := 1;
  if Result > LastLayer then Result := LastLayer;
end;

function DecodeEarlyExitSelfSpeculative(NN: TNNet; const Prompt: string;
  MaxLen: integer; out Stats: TNNetEarlyExitStats;
  const StopStrings: array of string;
  ExitLayer: integer; Confidence: TNeuralFloat;
  HeadStartIdx: integer): TNNetDecodeResult;
var
  InputVolume, OutputVolume, ExitSnap, ExitOut: TNNetVolume;
  VocabSize, Step, I, HeadIdx, HeadInIdx, LastLayer, ResolvedExit: integer;
  FullBest, ExitBest, StopLen: integer;
  Total, MaxFinal, MaxExit, Pf: TNeuralFloat;
  Context: string;
  Confident: boolean;
begin
  InputVolume := TNNetVolume.Create(NN.GetFirstLayer.Output);
  OutputVolume := TNNetVolume.Create(NN.GetLastLayer().Output);
  ExitSnap := TNNetVolume.Create();
  VocabSize := OutputVolume.Size;
  LastLayer := NN.GetLastLayerIdx();
  HeadIdx := ResolveHeadStartIdx(NN, HeadStartIdx);
  HeadInIdx := HeadIdx - 1;
  // Resolve the intermediate exit layer. It must sit BELOW the head input so
  // its activation can be spliced through the LM head. Auto = midpoint.
  if ExitLayer < 0 then
    ResolvedExit := HeadInIdx shr 1  // div 2; HeadInIdx is a non-negative index
  else
    ResolvedExit := ExitLayer;
  if ResolvedExit < 1 then ResolvedExit := 1;
  if ResolvedExit > HeadInIdx then ResolvedExit := HeadInIdx;
  // The splice only works when the exit layer's activation is shape-compatible
  // with the head-input slot. If not, drafting is impossible -> pure greedy.
  if NN.Layers[ResolvedExit].Output.Size <> NN.Layers[HeadInIdx].Output.Size then
    Confidence := 2.0;  // disables the draft path; output stays bit-identical.

  Stats.Steps := 0;
  Stats.DraftProposals := 0;
  Stats.Accepted := 0;
  Stats.Rejected := 0;
  Stats.AcceptanceRate := 0;

  Result.Text := '';
  Result.SumLogProb := 0;
  Result.Finished := False;
  Context := Prompt;
  try
    for Step := 1 to MaxLen do
    begin
      // (1) Full-depth forward -> p_final and its argmax (the verifier).
      InputVolume.OneHotEncodingReversed(Context);
      NN.Compute(InputVolume, OutputVolume);
      Total := OutputVolume.GetSum();
      if Total <= 0 then Total := 1.0;
      // #18: one vectorized MaxPos pass; ties go to the lower index, exactly as
      // the scalar > loop did.
      MaxFinal := TNNetVolume.MaxPos(OutputVolume.DataPtr, VocabSize, FullBest);
      MaxFinal := MaxFinal / Total;
      if MaxFinal < 0 then MaxFinal := 0;

      // (2) Early-exit DRAFT via the frozen-body splice: copy the intermediate
      //     layer's activation (already computed by the full forward above) into
      //     the head-input slot and recompute ONLY the head sub-stack -> p_exit.
      //     Only consulted when ExitLayer is strictly below the head input.
      if (Confidence <= 1.0) and (ResolvedExit < HeadInIdx) then
      begin
        // Both sides of the splice must be host-resident: the source before it
        // is read, the destination before it is overwritten (otherwise the
        // head's own sync pulls the device copy back over the splice).
        {$IFDEF OpenCL}
        NN.Layers[ResolvedExit].ForceOutputOnRAM();
        NN.Layers[HeadInIdx].ForceOutputOnRAM();
        {$ENDIF}
        ExitSnap.Copy(NN.Layers[ResolvedExit].Output);
        NN.Layers[HeadInIdx].Output.CopyNoChecks(ExitSnap);
        for I := HeadIdx to LastLayer do NN.Layers[I].Compute();
        {$IFDEF OpenCL}
        NN.GetLastLayer().ForceOutputOnRAM();
        NN.DrainOpenCLQueue();
        {$ENDIF}
        ExitOut := NN.GetLastLayer().Output;  // invariant across the scan (#8)
        Total := ExitOut.GetSum();
        if Total <= 0 then Total := 1.0;
        MaxExit := TNNetVolume.MaxPos(ExitOut.DataPtr, VocabSize, ExitBest);
        MaxExit := MaxExit / Total;
        if MaxExit < 0 then MaxExit := 0;

        // (3) Static-gate accept/verify (LayerSkip/CALM): the draft is PROPOSED
        //     only when the early exit is confident; it is ACCEPTED iff it
        //     matches the full-depth argmax (exact-greedy verify).
        Confident := MaxExit >= Confidence;
        if Confident then
        begin
          Inc(Stats.DraftProposals);
          if ExitBest = FullBest then Inc(Stats.Accepted)
          else Inc(Stats.Rejected);
        end;
      end;

      // The EMITTED token is ALWAYS the full-depth argmax -> bit-identical to
      // DecodeGreedy. The draft above only moved the accept/reject counters.
      Pf := MaxFinal;
      Result.SumLogProb := Result.SumLogProb + SafeLogProb(Pf);
      Inc(Stats.Steps);

      if FullBest = csDecodeEOSToken then
      begin
        Result.Finished := True;
        Break;
      end;
      Result.Text := Result.Text + Chr(FullBest);
      Context := Context + Chr(FullBest);
      if Length(StopStrings) > 0 then
      begin
        StopLen := MatchStopStringSuffix(Result.Text, StopStrings);
        if StopLen > 0 then
        begin
          SetLength(Result.Text, Length(Result.Text) - StopLen);
          Result.Finished := True;
          Break;
        end;
      end;
    end;
  finally
    InputVolume.Free;
    OutputVolume.Free;
    ExitSnap.Free;
  end;
  if Stats.DraftProposals > 0 then
    Stats.AcceptanceRate := Stats.Accepted / Stats.DraftProposals;
  Result.Score := Result.SumLogProb /
    LengthPenaltyDenominator(Length(Result.Text), 0);
end;

function DecodeEarlyExitSelfSpeculative(NN: TNNet; const Prompt: string;
  MaxLen: integer;
  ExitLayer: integer; Confidence: TNeuralFloat;
  HeadStartIdx: integer): TNNetDecodeResult;
var
  Stats: TNNetEarlyExitStats;
  NoStops: array of string;
begin
  SetLength(NoStops, 0);
  Result := DecodeEarlyExitSelfSpeculative(NN, Prompt, MaxLen, Stats, NoStops,
    ExitLayer, Confidence, HeadStartIdx);
end;

// Builds the DoLa candidate-layer bucket: every layer 0..HeadInIdx-1 whose
// Output.Size equals the head-input size (so its activation can be spliced into
// the head-input slot and pushed through the SAME LM head). HeadInIdx itself is
// EXCLUDED - contrasting a layer against its own forward is a no-op.
// Mode selects the paper's dynamic premature-layer pool over those (already
// depth-ordered) candidates: dlbFull keeps all, dlbLow the shallow half
// (index < count div 2), dlbHigh the deep half (index >= count div 2).
// Coded by Claude (AI).
procedure BuildDoLaCandidateBucket(NN: TNNet; HeadInIdx: integer;
  Mode: TDoLaLayerBucket; var Bucket: TNeuralIntegerArray);
var
  LayerIdx, HeadInSize, N, Total, Half, Lo, Hi, W: integer;
  HeadInIdxM1: integer;
begin
  HeadInSize := NN.Layers[HeadInIdx].Output.Size;
  N := 0;
  SetLength(Bucket, HeadInIdx);
  HeadInIdxM1 := HeadInIdx - 1;
  for LayerIdx := 0 to HeadInIdxM1 do
    if NN.Layers[LayerIdx].Output.Size = HeadInSize then
    begin
      Bucket[N] := LayerIdx;
      Inc(N);
    end;
  SetLength(Bucket, N);
  if Mode = dlbFull then Exit;
  // Split the depth-ordered candidates at the midpoint and keep one half.
  Total := N;
  Half := Total shr 1;  // div 2; Total = N is a non-negative count
  case Mode of
    dlbLow:  begin Lo := 0;    Hi := Half - 1; end;
    dlbHigh: begin Lo := Half; Hi := Total - 1; end;
  else
    begin Lo := 0; Hi := Total - 1; end;
  end;
  W := 0;
  for LayerIdx := Lo to Hi do
  begin
    Bucket[W] := Bucket[LayerIdx];
    Inc(W);
  end;
  SetLength(Bucket, W);
end;

function DecodeDoLa(NN: TNNet; const Prompt: string;
  MaxLen: integer; Alpha: TNeuralFloat;
  const StopStrings: array of string;
  HeadStartIdx: integer): TNNetDecodeResult;
begin
  Result := DecodeDoLa(NN, Prompt, MaxLen, Alpha, StopStrings, dlbFull,
    HeadStartIdx);
end;

function DecodeDoLa(NN: TNNet; const Prompt: string;
  MaxLen: integer; Alpha: TNeuralFloat;
  const StopStrings: array of string;
  Bucket: TDoLaLayerBucket;
  HeadStartIdx: integer): TNNetDecodeResult;
var
  InputVolume, OutputVolume: TNNetVolume;
  CandSnap, LensOut: TNNetVolume;
  // Final distribution, the candidate lens row being scored, and the winning
  // candidate's row kept from the scoring pass.
  PFinal, PLens, PBestLens, SwapLens: array of TNeuralFloat;
  // Scratch rows for the bulk JS evaluation: the mixture m = 0.5(Pf+Pl) (ln'd
  // in place) and a clamped-log row (lnPf per step, then lnPl per candidate).
  MRow, LnRow: array of TNeuralFloat;
  Cands: TNeuralIntegerArray;
  VocabSize, Step, I, C, L, HeadIdx, HeadInIdx, LastLayer: integer;
  NumCand, Best, StopLen, VocabSizeM1, NumCandM1: integer;
  Total, MaxFinal, Threshold, JS, BestJS, Pf, Pl, ScoreV, BestScore: TNeuralFloat;
  InvTotal, DotPfLnPf: TNeuralFloat;
  Context: string;
  HaveContrast: boolean;
const
  cEps = 1e-12;
  // ReluL high limit for the floor clamp: far above any probability, so only
  // the cEps floor ever fires.
  cLnHi = 1e30;
begin
  InputVolume := TNNetVolume.Create(NN.GetFirstLayer.Output);
  OutputVolume := TNNetVolume.Create(NN.GetLastLayer().Output);
  CandSnap := TNNetVolume.Create();
  VocabSize := OutputVolume.Size;
  VocabSizeM1 := VocabSize - 1;
  SetLength(PFinal, VocabSize);
  SetLength(PLens, VocabSize);
  SetLength(PBestLens, VocabSize);
  SetLength(MRow, VocabSize);
  SetLength(LnRow, VocabSize);
  LastLayer := NN.GetLastLayerIdx();
  HeadIdx := ResolveHeadStartIdx(NN, HeadStartIdx);
  HeadInIdx := HeadIdx - 1;
  BuildDoLaCandidateBucket(NN, HeadInIdx, Bucket, Cands);
  NumCand := Length(Cands);
  NumCandM1 := NumCand - 1;
  // The contrast path is active only when Alpha > 0 AND the bucket is non-empty.
  // Otherwise this MUST reproduce plain greedy argmax bit-for-bit, so we take
  // EXACTLY the DecodeGreedy step (argmax over the raw softmax row).
  HaveContrast := (Alpha > 0) and (NumCand > 0);
  Result.Text := '';
  Result.SumLogProb := 0;
  Result.Finished := False;
  Context := Prompt;
  try
    for Step := 1 to MaxLen do
    begin
      // (1) Full forward -> the mature distribution p_final (re-normalised
      //     defensively, same convention as NextLogProbs / contrastive search).
      InputVolume.OneHotEncodingReversed(Context);
      NN.Compute(InputVolume, OutputVolume);
      Total := OutputVolume.GetSum();
      if Total <= 0 then Total := 1.0;
      InvTotal := 1.0 / Total; // #5: invariant across the vocab loop (cf. 6826/6858)
      // #13/#18: InvTotal is positive, so clamping before the scale is the same
      // as clamping after it - the whole per-element loop is a Relu copy plus a
      // uniform scale, and MaxPos then returns the maximum AND its first index
      // in one vectorized pass (ties to the lower index, as the scalar loop).
      TNNetVolume.Relu(TNeuralFloatArrPtr(@PFinal[0]), OutputVolume.DataPtr,
        VocabSize);
      TNNetVolume.Mul(TNeuralFloatArrPtr(@PFinal[0]), InvTotal, VocabSize);
      MaxFinal := TNNetVolume.MaxPos(TNeuralFloatArrPtr(@PFinal[0]), VocabSize,
        Best);

      if not HaveContrast then
        // Greedy argmax over p_final == DecodeGreedy's step (the raw softmax row
        // is monotone in p_final, so this is bit-identical); Best and MaxFinal
        // are already the argmax pair from the pass above.
        Result.SumLogProb := Result.SumLogProb + SafeLogProb(MaxFinal)
      else
      begin
        // (2)+(3) Pick the premature layer with MAX Jensen-Shannon divergence
        //         from p_final. The candidate activation already lives in the
        //         net after the full forward above (no extra forward needed);
        //         snapshot it, splice into the head-input slot, recompute the
        //         head sub-stack, read p_premature.
        // JS(p||q) = 0.5 KL(p||m) + 0.5 KL(q||m), m = 0.5(p+q), expanded to
        // dot products so the logs run through the 8-wide Ln kernel instead of
        // 2 scalar pcr_logf per vocab element (#13/#19):
        //   JS = 0.5*[dot(Pf,lnPf) - dot(Pf,lnM) + dot(Pl,lnPl) - dot(Pl,lnM)]
        // dot(Pf,lnPf) is invariant across the candidate loop (#5): once here.
        // Each Ln INPUT is floor-clamped to cEps first (ReluL with Slope=0 is
        // exactly that clamp); the dot-product WEIGHTS stay unclamped, so a
        // zero probability contributes exactly 0*ln(cEps) = 0 and only terms
        // with a sub-cEps nonzero probability are perturbed (the scalar form
        // skipped those via its cEps guards). JS only RANKS candidate layers,
        // so an O(cEps*|ln cEps|) ranking-only perturbation is safe.
        BestJS := -1.0;
        TNNetVolume.ReluL(TNeuralFloatArrPtr(@LnRow[0]),
          TNeuralFloatArrPtr(@PFinal[0]), cEps, cLnHi, 0, VocabSize);
        TNNetVolume.Ln(TNeuralFloatArrPtr(@LnRow[0]),
          TNeuralFloatArrPtr(@LnRow[0]), VocabSize);
        DotPfLnPf := TNNetVolume.DotProduct(TNeuralFloatArrPtr(@PFinal[0]),
          TNeuralFloatArrPtr(@LnRow[0]), VocabSize);
        for C := 0 to NumCandM1 do
        begin
          L := Cands[C];
          {$IFDEF OpenCL}
          NN.Layers[L].ForceOutputOnRAM();
          NN.Layers[HeadInIdx].ForceOutputOnRAM();
          {$ENDIF}
          CandSnap.Copy(NN.Layers[L].Output);
          NN.Layers[HeadInIdx].Output.CopyNoChecks(CandSnap);
          for I := HeadIdx to LastLayer do NN.Layers[I].Compute();
          {$IFDEF OpenCL}
          NN.GetLastLayer().ForceOutputOnRAM();
          NN.DrainOpenCLQueue();
          {$ENDIF}
          LensOut := NN.GetLastLayer().Output;  // invariant across the loop (#8)
          Total := LensOut.GetSum();
          if Total <= 0 then Total := 1.0;
          InvTotal := 1.0 / Total;
          // The lens row is materialised in full, because the winning
          // candidate's row is the one the contrast step below consumes.
          // #13/#18: same clamp/scale identity as p_final above.
          TNNetVolume.Relu(TNeuralFloatArrPtr(@PLens[0]), LensOut.DataPtr,
            VocabSize);
          TNNetVolume.Mul(TNeuralFloatArrPtr(@PLens[0]), InvTotal, VocabSize);
          // m = 0.5*Pf + 0.5*Pl into the scratch row, then two bulk Ln passes
          // and three DotProducts form the JS terms (see the expansion above).
          Move(PLens[0], MRow[0], VocabSize * csNeuralFloatSize);
          TNNetVolume.MulMulAdd(TNeuralFloatArrPtr(@MRow[0]),
            TNeuralFloatArrPtr(@PFinal[0]), 0.5, 0.5, VocabSize);
          TNNetVolume.ReluL(TNeuralFloatArrPtr(@MRow[0]),
            TNeuralFloatArrPtr(@MRow[0]), cEps, cLnHi, 0, VocabSize);
          TNNetVolume.Ln(TNeuralFloatArrPtr(@MRow[0]),
            TNeuralFloatArrPtr(@MRow[0]), VocabSize);
          TNNetVolume.ReluL(TNeuralFloatArrPtr(@LnRow[0]),
            TNeuralFloatArrPtr(@PLens[0]), cEps, cLnHi, 0, VocabSize);
          TNNetVolume.Ln(TNeuralFloatArrPtr(@LnRow[0]),
            TNeuralFloatArrPtr(@LnRow[0]), VocabSize);
          JS := 0.5 * (DotPfLnPf
            - TNNetVolume.DotProduct(TNeuralFloatArrPtr(@PFinal[0]),
                TNeuralFloatArrPtr(@MRow[0]), VocabSize)
            + TNNetVolume.DotProduct(TNeuralFloatArrPtr(@PLens[0]),
                TNeuralFloatArrPtr(@LnRow[0]), VocabSize)
            - TNNetVolume.DotProduct(TNeuralFloatArrPtr(@PLens[0]),
                TNeuralFloatArrPtr(@MRow[0]), VocabSize));
          // #27: the winner's distribution is already in hand, so keep it here
          // instead of re-splicing and re-running the head sub-stack for it
          // below. The head recompute cannot touch a candidate layer's own
          // output (candidates all sit below HeadInIdx), so the kept row is
          // exactly what that recompute would have produced. C = 0 pairs with
          // BestJS's -1.0 seed, so the first candidate's row is kept even when
          // no candidate ever clears that seed.
          if (C = 0) or (JS > BestJS) then
          begin
            // Keeping the row is a buffer swap, not a vocab-sized copy: the
            // buffer handed back becomes the next candidate's scratch and is
            // fully rewritten by its bulk fill above.
            SwapLens := PLens;
            PLens := PBestLens;
            PBestLens := SwapLens;
          end;
          if JS > BestJS then BestJS := JS;
        end;
        // (4) Adaptive plausibility constraint: keep only tokens at/above
        //     Alpha * max(p_final); argmax the contrast score over that set.
        Threshold := Alpha * MaxFinal;
        Best := -1;
        BestScore := -1e30;
        for I := 0 to VocabSizeM1 do
          if PFinal[I] >= Threshold then
          begin
            // #14: argmax of ln(pf')-ln(pl') == argmax of pf'/pl' (ln strictly monotone);
            // same 1e-30 clamps as SafeLogProb, so ranking is order-identical.
            Pf := PFinal[I];    if Pf < 1e-30 then Pf := 1e-30;
            Pl := PBestLens[I]; if Pl < 1e-30 then Pl := 1e-30;
            ScoreV := Pf / Pl;
            if (Best < 0) or (ScoreV > BestScore) then
            begin
              BestScore := ScoreV;
              Best := I;
            end;
          end;
        if Best < 0 then  // degenerate empty head set: fall back to final argmax
          TNNetVolume.MaxPos(TNeuralFloatArrPtr(@PFinal[0]), VocabSize, Best);
        Result.SumLogProb := Result.SumLogProb + SafeLogProb(PFinal[Best]);
      end;

      if Best = csDecodeEOSToken then
      begin
        Result.Finished := True;
        Break;
      end;
      Result.Text := Result.Text + Chr(Best);
      Context := Context + Chr(Best);
      if Length(StopStrings) > 0 then
      begin
        StopLen := MatchStopStringSuffix(Result.Text, StopStrings);
        if StopLen > 0 then
        begin
          SetLength(Result.Text, Length(Result.Text) - StopLen);
          Result.Finished := True;
          Break;
        end;
      end;
    end;
  finally
    InputVolume.Free;
    OutputVolume.Free;
    CandSnap.Free;
  end;
  Result.Score := Result.SumLogProb /
    LengthPenaltyDenominator(Length(Result.Text), 0);
end;

function DecodeSampled(NN: TNNet; const Prompt: string; MaxLen: integer;
  Sampler: TNNetSamplerBase;
  const StopStrings: array of string): TNNetDecodeResult;
var
  InputVolume, OutputVolume: TNNetVolume;
  VocabSize, Step, Best, StopLen: integer;
  Total, Pf, BestVal: TNeuralFloat;
  Context: string;
begin
  InputVolume := TNNetVolume.Create(NN.GetFirstLayer.Output);
  OutputVolume := TNNetVolume.Create(NN.GetLastLayer().Output);
  VocabSize := OutputVolume.Size;
  Result.Text := '';
  Result.SumLogProb := 0;
  Result.Finished := False;
  Context := Prompt;
  try
    for Step := 1 to MaxLen do
    begin
      InputVolume.OneHotEncodingReversed(Context);
      NN.Compute(InputVolume, OutputVolume);
      if Assigned(Sampler) then
        Best := Sampler.GetToken(OutputVolume)
      else
      begin
        // #18: one vectorized MaxPos pass; ties go to the lower index, exactly
        // as the scalar > loop did.
        BestVal := TNNetVolume.MaxPos(OutputVolume.DataPtr, VocabSize, Best);
      end;
      if (Best < 0) or (Best >= VocabSize) then Best := 0;
      // Log-prob of the chosen token (re-normalised row, same convention as
      // NextLogProbs) so completions are directly rerankable.
      Total := OutputVolume.GetSum();
      if Total <= 0 then Total := 1.0;
      Pf := OutputVolume.Raw[Best] / Total;
      Result.SumLogProb := Result.SumLogProb + SafeLogProb(Pf);
      if Best = csDecodeEOSToken then
      begin
        Result.Finished := True;
        Break;
      end;
      Result.Text := Result.Text + Chr(Best);
      Context := Context + Chr(Best);
      if Length(StopStrings) > 0 then
      begin
        StopLen := MatchStopStringSuffix(Result.Text, StopStrings);
        if StopLen > 0 then
        begin
          SetLength(Result.Text, Length(Result.Text) - StopLen);
          Result.Finished := True;
          Break;
        end;
      end;
    end;
  finally
    InputVolume.Free;
    OutputVolume.Free;
  end;
  Result.Score := Result.SumLogProb /
    LengthPenaltyDenominator(Length(Result.Text), 0);
end;

function SampleNCompletions(NN: TNNet; const Prompt: string; MaxLen, N: integer;
  Sampler: TNNetSamplerBase; LengthPenalty: TNeuralFloat;
  const StopStrings: array of string;
  Scorer: TNNetSequenceScorer): TNNetDecodeResultArray;
var
  I, NM1: integer;
begin
  if N < 1 then N := 1;
  SetLength(Result, N);
  NM1 := N - 1;
  for I := 0 to NM1 do
  begin
    Result[I] := DecodeSampled(NN, Prompt, MaxLen, Sampler, StopStrings);
    if Assigned(Scorer) then
      Result[I].Score := Scorer(Prompt, Result[I].Text)
    else
      Result[I].Score := Result[I].SumLogProb /
        LengthPenaltyDenominator(Length(Result[I].Text), LengthPenalty);
  end;
end;

function DecodeBestOfN(NN: TNNet; const Prompt: string; MaxLen, N: integer;
  Sampler: TNNetSamplerBase; LengthPenalty: TNeuralFloat;
  const StopStrings: array of string;
  Scorer: TNNetSequenceScorer): TNNetDecodeResult;
var
  Cands: TNNetDecodeResultArray;
  I, Best, CandsHi: integer;
begin
  Cands := SampleNCompletions(NN, Prompt, MaxLen, N, Sampler, LengthPenalty,
    StopStrings, Scorer);
  Best := 0;
  CandsHi := High(Cands);
  for I := 1 to CandsHi do
    if Cands[I].Score > Cands[Best].Score then Best := I; // ties keep first
  Result := Cands[Best];
end;

function DecodeSelfConsistency(NN: TNNet; const Prompt: string; MaxLen, N: integer;
  Sampler: TNNetSamplerBase; Extract: TNNetAnswerExtractor;
  const StopStrings: array of string): string;
var
  Cands: TNNetDecodeResultArray;
  Answers: array of string;
  Counts: array of integer;
  I, J, NumDistinct, Best: integer;
  CandsHi, NumDistinctM1: integer;
  Ans: string;
  Found: boolean;
begin
  if N < 1 then N := 1;
  Cands := SampleNCompletions(NN, Prompt, MaxLen, N, Sampler, 0.0,
    StopStrings, nil);
  // Tally extracted answers in FIRST-SEEN order so ties resolve toward the
  // earliest-drawn modal answer.
  SetLength(Answers, 0);
  SetLength(Counts, 0);
  NumDistinct := 0;
  CandsHi := High(Cands);
  for I := 0 to CandsHi do
  begin
    if Assigned(Extract) then Ans := Extract(Cands[I].Text)
    else Ans := Cands[I].Text;
    if Ans = '' then Continue;          // unparseable: ignore in the vote
    Found := False;
    NumDistinctM1 := NumDistinct - 1;
    for J := 0 to NumDistinctM1 do
      if Answers[J] = Ans then
      begin
        Inc(Counts[J]);
        Found := True;
        Break;
      end;
    if not Found then
    begin
      SetLength(Answers, NumDistinct + 1);
      SetLength(Counts, NumDistinct + 1);
      Answers[NumDistinct] := Ans;
      Counts[NumDistinct] := 1;
      Inc(NumDistinct);
    end;
  end;
  if NumDistinct = 0 then
  begin
    Result := '';
    Exit;
  end;
  Best := 0;
  NumDistinctM1 := NumDistinct - 1;
  for J := 1 to NumDistinctM1 do
    if Counts[J] > Counts[Best] then Best := J; // strict > keeps first-seen tie
  Result := Answers[Best];
end;

// Prompt-lookup draft: find the NumDraft characters that follow the MOST RECENT
// EARLIER occurrence of the last MatchLen characters of Context. Returns '' when
// there is no such earlier occurrence (degrade-to-greedy). The suffix itself
// (the final MatchLen characters) is excluded as a match site so the draft is
// always copied from STRICTLY earlier in the string.
function PromptLookupDraft(const Context: string;
  MatchLen, NumDraft: integer): string;
var
  CtxLen, P, FollowLen, PStart: integer;
  Suffix: string;
  FirstChar: char;
begin
  Result := '';
  CtxLen := Length(Context);
  if (MatchLen < 1) or (NumDraft < 1) or (CtxLen < MatchLen + 1) then Exit;
  Suffix := Copy(Context, CtxLen - MatchLen + 1, MatchLen);
  // Scan candidate start positions from the most recent earlier one backwards;
  // a match at start position P occupies Context[P .. P+MatchLen-1]. The most
  // recent earlier occurrence has the largest P with P+MatchLen-1 < CtxLen, i.e.
  // P <= CtxLen - MatchLen, EXCLUDING P = CtxLen - MatchLen + 1 (the suffix).
  PStart := CtxLen - MatchLen;
  FirstChar := Suffix[1];
  for P := PStart downto 1 do
    // #23/App C: exact single-byte compare via CompareMem - no Copy
    // heap-string allocation per probed start position, and the first-char
    // test rejects nearly every start position before the call.
    if (Context[P] = FirstChar) and
       CompareMem(@Context[P], @Suffix[1], MatchLen) then
    begin
      FollowLen := CtxLen - (P + MatchLen) + 1; // chars available after match
      if FollowLen > NumDraft then FollowLen := NumDraft;
      if FollowLen >= 1 then
        Result := Copy(Context, P + MatchLen, FollowLen);
      Exit; // most-recent occurrence wins
    end;
end;

function DecodePromptLookup(NN: TNNet; const Prompt: string;
  MaxLen: integer; MatchLen: integer; NumDraft: integer;
  const StopStrings: array of string): TNNetDecodeResult;
var
  InputVolume, OutputVolume: TNNetVolume;
  VocabSize, Step, Best, StopLen, D: integer;
  Total, BestVal: TNeuralFloat;
  Context, Draft: string;
begin
  InputVolume := TNNetVolume.Create(NN.GetFirstLayer.Output);
  OutputVolume := TNNetVolume.Create(NN.GetLastLayer().Output);
  VocabSize := OutputVolume.Size;
  Result.Text := '';
  Result.SumLogProb := 0;
  Result.Finished := False;
  Context := Prompt;
  if MatchLen < 1 then MatchLen := 1;
  if NumDraft < 1 then NumDraft := 1;
  try
    Step := 0;
    while Step < MaxLen do
    begin
      // One forward pass over the current context -> next-token greedy argmax.
      // Rule #14: rank on the raw distribution (SafeLogProb monotonic, /Total a
      // shared positive constant); one SafeLogProb for the winner.
      Total := NextTokenForward(NN, Context, InputVolume, OutputVolume);
      // #18: one vectorized MaxPos pass; ties go to the lower index, exactly
      // as the scalar > loop did.
      BestVal := TNNetVolume.MaxPos(OutputVolume.DataPtr, VocabSize, Best);
      Result.SumLogProb := Result.SumLogProb + SafeLogProb(BestVal / Total);
      Inc(Step);
      if Best = csDecodeEOSToken then
      begin
        Result.Finished := True;
        Break;
      end;
      Result.Text := Result.Text + Chr(Best);
      Context := Context + Chr(Best);
      // Stop-string check on the freshly emitted greedy token (identical policy
      // to DecodeGreedy: trim and finish).
      if Length(StopStrings) > 0 then
      begin
        StopLen := MatchStopStringSuffix(Result.Text, StopStrings);
        if StopLen > 0 then
        begin
          SetLength(Result.Text, Length(Result.Text) - StopLen);
          Result.Finished := True;
          Break;
        end;
      end;

      // SPECULATIVE VERIFY of a prompt-lookup draft. The draft characters that
      // follow the most-recent earlier occurrence of the current suffix are
      // verified one prefix at a time; each is accepted only if it equals the
      // model's greedy argmax at that position (bit-identical to greedy).
      Draft := PromptLookupDraft(Context, MatchLen, NumDraft);
      D := 1;
      while (D <= Length(Draft)) and (Step < MaxLen) and
        (not Result.Finished) do
      begin
        Total := NextTokenForward(NN, Context, InputVolume, OutputVolume);
        // #18: one vectorized MaxPos pass; ties go to the lower index, exactly
        // as the scalar > loop did.
        BestVal := TNNetVolume.MaxPos(OutputVolume.DataPtr, VocabSize, Best);
        // Reject as soon as the model disagrees with the draft (or EOS).
        if (Best = csDecodeEOSToken) or (Best <> Ord(Draft[D])) then
        begin
          // The model's argmax here is the next emitted token; fall back to the
          // outer greedy loop, which will recompute exactly this same argmax on
          // its next iteration over the unchanged Context.
          Break;
        end;
        // Accept: identical to the greedy argmax, so emit it.
        Result.SumLogProb := Result.SumLogProb + SafeLogProb(BestVal / Total);
        Inc(Step);
        Result.Text := Result.Text + Chr(Best);
        Context := Context + Chr(Best);
        if Length(StopStrings) > 0 then
        begin
          StopLen := MatchStopStringSuffix(Result.Text, StopStrings);
          if StopLen > 0 then
          begin
            SetLength(Result.Text, Length(Result.Text) - StopLen);
            Result.Finished := True;
            Break;
          end;
        end;
        Inc(D);
      end;
      if Result.Finished then Break;
    end;
  finally
    InputVolume.Free;
    OutputVolume.Free;
  end;
  Result.Score := Result.SumLogProb /
    LengthPenaltyDenominator(Length(Result.Text), 0);
end;

type
  TBeam = record
    Text: string;
    SumLogProb: TNeuralFloat;
    Score: TNeuralFloat;
    Finished: boolean;
  end;
  TBeamArray = array of TBeam;

  // One expansion candidate: its parent beam plus the single token it appends.
  // Deliberately free of managed fields, so the per-step pool is one plain
  // block that can be allocated ONCE outside the step loop (rule #17) and that
  // the top-BeamWidth selection below reorders with cheap record moves. The
  // parent's text/token prefix is only materialised for the survivors.
  TBeamCandidate = record
    SumLogProb: TNeuralFloat;
    Score: TNeuralFloat;
    ParentIdx: integer;  // index into the CURRENT live frontier
    LastToken: integer;  // the token this candidate appends
    Progress: integer;   // forced-phrase progress (constrained search only)
  end;
  PBeamCandidate = ^TBeamCandidate;
  TBeamCandidateArray = array of TBeamCandidate;

// Rule #22: only the top KeepCount candidates survive a prune, so order just
// those and leave the rest of Cand[0..Count-1] unordered. A bounded insertion
// keeps the ordered prefix while ONE pass runs over the pool, so the cost is
// O(Count) compares plus the rare insertion shift, not O(Count*KeepCount).
// Both the seed sort and the insertion shift stop at the first score that is
// not strictly smaller, so equal-scoring records keep fill order and the kept
// prefix is element-for-element what a stable descending sort would produce.
procedure SelectTopBeamCandidates(var Cand: TBeamCandidateArray;
  Count, KeepCount: integer);
var
  I, J, MaxKeepIdx, MaxCandIdx: integer;
  IncomingScore, WeakestScore: TNeuralFloat;
  Tmp: TBeamCandidate;
begin
  if KeepCount > Count then KeepCount := Count;
  if KeepCount < 1 then exit;
  MaxKeepIdx := KeepCount - 1;
  MaxCandIdx := Count - 1;
  // Seed: order the first KeepCount records descending by score.
  for I := 1 to MaxKeepIdx do
  begin
    Tmp := Cand[I];
    IncomingScore := Tmp.Score;
    J := I - 1;
    while (J >= 0) and (Cand[J].Score < IncomingScore) do
    begin
      Cand[J + 1] := Cand[J];
      Dec(J);
    end;
    Cand[J + 1] := Tmp;
  end;
  // One pass over the rest: a record enters the prefix only when it beats the
  // weakest kept score, and that weakest record is evicted into the slot the
  // incoming record just left (the tail order is unspecified either way).
  // #5: the weakest kept score only changes when the prefix does, so hold it
  // in a register instead of re-reading the record for every pool entry.
  WeakestScore := Cand[MaxKeepIdx].Score;
  for I := KeepCount to MaxCandIdx do
  begin
    IncomingScore := Cand[I].Score;
    if IncomingScore > WeakestScore then
    begin
      Tmp := Cand[I];
      Cand[I] := Cand[MaxKeepIdx];
      J := MaxKeepIdx - 1;
      while (J >= 0) and (Cand[J].Score < IncomingScore) do
      begin
        Cand[J + 1] := Cand[J];
        Dec(J);
      end;
      Cand[J + 1] := Tmp;
      WeakestScore := Cand[MaxKeepIdx].Score;
    end;
  end;
end;

// Insertion sort beams in DESCENDING Score. Used for the FINISHED pool, whose
// full order is observable in the returned result; the far larger per-step
// candidate pool goes through SelectTopBeamCandidates instead.
procedure SortBeamsByScore(var Beams: TBeamArray);
var
  I, J: integer;
  BeamsHi: integer;
  Tmp: TBeam;
begin
  BeamsHi := High(Beams);
  for I := 1 to BeamsHi do
  begin
    Tmp := Beams[I];
    J := I - 1;
    while (J >= 0) and (Beams[J].Score < Tmp.Score) do
    begin
      Beams[J + 1] := Beams[J];
      Dec(J);
    end;
    Beams[J + 1] := Tmp;
  end;
end;

function DecodeBeamSearchAll(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer;
  LengthPenalty: TNeuralFloat): TNNetDecodeResultArray;
var
  InputVolume, OutputVolume: TNNetVolume;
  LogProbs: array of TNeuralFloat;
  VocabSize, Step, I, T, B, LenB, CandCount: integer;
  VocabSizeM1, LiveHi, FinishedHi, KeepCount, MaxKeepIdx: integer;
  Live: TBeamArray;      // still-growing beams
  Finished: TBeamArray;  // beams that emitted EOS
  NewLive: TBeamArray;   // next frontier, materialised from the survivors
  Cand: TBeamCandidateArray; // expansion candidates for this step
  PCand: PBeamCandidate;
  FinB: TBeam;
  CutScore, InvDenFin, InvDenExt, NewSumLP: TNeuralFloat;
  AllDominated: boolean;
  BSumLP: TNeuralFloat;
  BText: string;
begin
  if BeamWidth < 1 then BeamWidth := 1;
  InputVolume := TNNetVolume.Create(NN.GetFirstLayer.Output);
  OutputVolume := TNNetVolume.Create(NN.GetLastLayer().Output);
  VocabSize := OutputVolume.Size;
  VocabSizeM1 := VocabSize - 1;
  SetLength(LogProbs, VocabSize);
  try
    SetLength(Live, 1);
    Live[0].Text := '';
    Live[0].SumLogProb := 0;
    Live[0].Score := 0;
    Live[0].Finished := False;
    SetLength(Finished, 0);
    // #17: the live frontier never exceeds BeamWidth beams and each yields at
    // most VocabSize candidates, so this is the pool's capacity for EVERY step.
    // Allocate it once here and carry a fill count; never resize inside a step.
    SetLength(Cand, BeamWidth * VocabSize);

    for Step := 1 to MaxLen do
    begin
      if Length(Live) = 0 then Break;

      // (d) Early stop: if we already have BeamWidth finished beams and the
      // best live beam cannot beat the worst kept finished one, stop growing.
      if Length(Finished) >= BeamWidth then
      begin
        SortBeamsByScore(Finished);
        CutScore := Finished[BeamWidth - 1].Score;
        AllDominated := True;
        LiveHi := High(Live);
        for I := 0 to LiveHi do
          // A growing beam's sum-log-prob only decreases; its best possible
          // future score is bounded above by its current score (adding more
          // negative log-probs and a >=1 penalty denominator can only lower
          // it once alpha>=0 and tokens are < prob 1). Use current score as
          // an admissible upper bound for the prune decision.
          if Live[I].Score > CutScore then AllDominated := False;
        if AllDominated then Break;
      end;

      // Expand every live beam by every vocabulary token.
      CandCount := 0;
      PCand := @Cand[0];
      LiveHi := High(Live);
      for B := 0 to LiveHi do
      begin
        // #11: Live[B] fields are invariant across the vocab (T) loop - hoist.
        BSumLP := Live[B].SumLogProb;
        BText := Live[B].Text;
        NextLogProbs(NN, Prompt + BText,
          InputVolume, OutputVolume, LogProbs);
        // The penalty denominator depends only on the beam text length, which is
        // fixed across the vocab loop: LenB for the EOS branch (text unchanged),
        // LenB+1 for the extend branch (Chr(T) is always exactly one char). Hoist
        // both Power() reciprocals out of the T loop (#5).
        LenB := Length(BText);
        InvDenFin := 1.0 / LengthPenaltyDenominator(LenB, LengthPenalty);
        InvDenExt := 1.0 / LengthPenaltyDenominator(LenB + 1, LengthPenalty);
        for T := 0 to VocabSizeM1 do
        begin
          NewSumLP := BSumLP + LogProbs[T];
          if T = csDecodeEOSToken then
          begin
            FinB.SumLogProb := NewSumLP;
            FinB.Text := BText;
            FinB.Finished := True;
            FinB.Score := NewSumLP * InvDenFin;
            SetLength(Finished, Length(Finished) + 1);
            Finished[High(Finished)] := FinB;
          end
          else
          begin
            // #17: no per-candidate string here - the appended char is recorded
            // as a token id and the text is built below, for survivors only.
            PCand^.SumLogProb := NewSumLP;
            PCand^.Score := NewSumLP * InvDenExt;
            PCand^.ParentIdx := B;
            PCand^.LastToken := T;
            Inc(PCand);
            Inc(CandCount);
          end;
        end;
      end;

      // Re-prune the survivors to the top BeamWidth by length-penalised score.
      KeepCount := BeamWidth;
      if KeepCount > CandCount then KeepCount := CandCount;
      SelectTopBeamCandidates(Cand, CandCount, KeepCount);
      SetLength(NewLive, KeepCount);
      MaxKeepIdx := KeepCount - 1;
      for I := 0 to MaxKeepIdx do
      begin
        NewLive[I].Text := Live[Cand[I].ParentIdx].Text + Chr(Cand[I].LastToken);
        NewLive[I].SumLogProb := Cand[I].SumLogProb;
        NewLive[I].Score := Cand[I].Score;
        NewLive[I].Finished := False;
      end;
      Live := NewLive;
      NewLive := nil;
    end;

    // Merge any remaining live beams into the finished pool (MaxLen reached).
    LiveHi := High(Live);
    for B := 0 to LiveHi do
    begin
      SetLength(Finished, Length(Finished) + 1);
      Finished[High(Finished)] := Live[B];
    end;

    SortBeamsByScore(Finished);
    SetLength(Result, Length(Finished));
    FinishedHi := High(Finished);
    for I := 0 to FinishedHi do
    begin
      Result[I].Text := Finished[I].Text;
      Result[I].SumLogProb := Finished[I].SumLogProb;
      Result[I].Score := Finished[I].Score;
      Result[I].Finished := Finished[I].Finished;
    end;
  finally
    InputVolume.Free;
    OutputVolume.Free;
  end;
end;

function DecodeBeamSearch(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer;
  LengthPenalty: TNeuralFloat): TNNetDecodeResult;
var
  All: TNNetDecodeResultArray;
begin
  All := DecodeBeamSearchAll(NN, Prompt, MaxLen, BeamWidth, LengthPenalty);
  if Length(All) > 0 then
    Result := All[0]
  else
  begin
    Result.Text := '';
    Result.SumLogProb := 0;
    Result.Score := 0;
    Result.Finished := False;
  end;
end;

type
  // Cache-forking beam. Snap holds the KV-cache state JUST BEFORE LastToken is
  // stepped (i.e. through absolute position LastPos-1); a step Restores Snap,
  // StepForwards LastToken at LastPos and reads the next-token distribution.
  TCachedBeam = record
    Text: string;
    SumLogProb: TNeuralFloat;
    Score: TNeuralFloat;
    Finished: boolean;
    Snap: TNNetDecoderSessionSnapshot; // owned (nil for finished beams)
    LastToken: integer;                // char code stepped to read this beam's dist
    LastPos: integer;                  // absolute position of LastToken
  end;
  TCachedBeamArray = array of TCachedBeam;

function DecodeBeamSearchCachedAll(Session: TNNetStreamingDecoder;
  const Prompt: string; MaxLen: integer; BeamWidth: integer;
  LengthPenalty: TNeuralFloat): TNNetDecodeResultArray;
var
  InV, Row: TNNetVolume;
  LogProbs: array of TNeuralFloat;
  VocabSize, PromptLen, Step, I, J, T, B, Pos, LenB, CandCount: integer;
  VocabSizeM1, LiveHi, FinishedHi, FinSurvivorsHi, PromptLenM2: integer;
  KeepCount, MaxKeepIdx, ParentIdx: integer;
  Live: TCachedBeamArray;      // still-growing beams (each owns a Snap)
  Finished: TBeamArray;        // finished beams (Score-ranked, cache-free)
  Cand: TBeamCandidateArray;   // expansion candidates for this step
  PCand: PBeamCandidate;
  BaseAfter: array of TNNetDecoderSessionSnapshot; // per-live-beam cache through LastPos
  FinB: TBeam;
  NewLive: TCachedBeamArray;
  CutScore, Total, InvTotal, InvDenFin, InvDenExt: TNeuralFloat;
  AllDominated: boolean;
  FinSurvivors: TBeamArray;
  BSumLP: TNeuralFloat;
  BText: string;

  procedure FreeLiveSnaps;
  var k, LiveHi: integer;
  begin
    LiveHi := High(Live);
    for k := 0 to LiveHi do
      if Live[k].Snap <> nil then
      begin
        Live[k].Snap.Free;
        Live[k].Snap := nil;
      end;
  end;

  procedure FreeBaseAfter;
  var k, BaseAfterHi: integer;
  begin
    BaseAfterHi := High(BaseAfter);
    for k := 0 to BaseAfterHi do
      if BaseAfter[k] <> nil then
      begin
        BaseAfter[k].Free;
        BaseAfter[k] := nil;
      end;
    SetLength(BaseAfter, 0);
  end;

begin
  if BeamWidth < 1 then BeamWidth := 1;
  if Session.Net.GetFirstLayer().Output.SizeX <> 1 then
    raise EArgumentException.Create(
      'DecodeBeamSearchCachedAll: the session net must be a WIDTH-1 twin ' +
      '(input SizeX=1); got SizeX=' +
      IntToStr(Session.Net.GetFirstLayer().Output.SizeX) + '.');
  PromptLen := Length(Prompt);
  if PromptLen < 1 then
    raise EArgumentException.Create(
      'DecodeBeamSearchCachedAll: Prompt must be non-empty (>= 1 char).');

  Row := Session.Output();
  VocabSize := Row.Size;
  VocabSizeM1 := VocabSize - 1;
  SetLength(LogProbs, VocabSize);
  InV := TNNetVolume.Create(Session.Net.GetFirstLayer().Output);
  BaseAfter := nil;
  try
    InV.Fill(0);
    Session.Reset();
    // Prefill the prompt EXCEPT its last char (positions 0..PromptLen-2). The
    // last prompt char is the first decode step's input; its Output row is the
    // first-token distribution - exactly NextLogProbs(NN, Prompt, ..).
    PromptLenM2 := PromptLen - 2;
    for Pos := 0 to PromptLenM2 do
    begin
      InV.FData[0] := Ord(Prompt[Pos + 1]); // Pascal strings are 1-based
      Session.StepForward(InV, Pos);
    end;
    // The single initial live beam: its cache is "through PromptLen-2" (the
    // current session state), its first step is the last prompt char.
    SetLength(Live, 1);
    Live[0].Text := '';
    Live[0].SumLogProb := 0;
    Live[0].Score := 0;
    Live[0].Finished := False;
    Live[0].Snap := Session.Snapshot();
    Live[0].LastToken := Ord(Prompt[PromptLen]);
    Live[0].LastPos := PromptLen - 1;
    SetLength(Finished, 0);
    // #17: the live frontier never exceeds BeamWidth beams and each yields at
    // most VocabSize candidates, so this is the pool's capacity for EVERY step.
    // Allocate it once here and carry a fill count; never resize inside a step.
    SetLength(Cand, BeamWidth * VocabSize);

    for Step := 1 to MaxLen do
    begin
      if Length(Live) = 0 then Break;

      // (d) Early stop: identical admissible-bound prune to DecodeBeamSearchAll.
      if Length(Finished) >= BeamWidth then
      begin
        SortBeamsByScore(Finished);
        CutScore := Finished[BeamWidth - 1].Score;
        AllDominated := True;
        LiveHi := High(Live);
        for I := 0 to LiveHi do
          if Live[I].Score > CutScore then AllDominated := False;
        if AllDominated then
        begin
          FreeLiveSnaps;
          Break;
        end;
      end;

      // Expand every live beam by every vocabulary token, using its forked
      // cache instead of re-encoding the prefix.
      CandCount := 0;
      PCand := @Cand[0];
      SetLength(BaseAfter, Length(Live));
      LiveHi := High(Live);
      for B := 0 to LiveHi do BaseAfter[B] := nil;
      for B := 0 to LiveHi do
      begin
        // Restore this beam's cache, step its last token, read the next-token
        // distribution. The cache now holds through LastPos.
        Session.RestoreSnapshot(Live[B].Snap);
        InV.FData[0] := Live[B].LastToken;
        Session.StepForward(InV, Live[B].LastPos);
        Row := Session.Output();
        Total := Row.GetSum();
        if Total <= 0 then Total := 1.0;
        InvTotal := 1.0 / Total;
        for I := 0 to VocabSizeM1 do
          LogProbs[I] := SafeLogProb(Row.Raw[I] * InvTotal);
        // Snapshot the cache-through-LastPos once: it is the shared base for
        // every child of this beam (whose next input sits at LastPos+1).
        BaseAfter[B] := Session.Snapshot();
        // Penalty denominator is fixed across the vocab loop: LenB for the EOS
        // branch, LenB+1 for the extend branch (Chr(T) is one char). Hoist (#5).
        // #11: Live[B] fields are invariant across the vocab (T) loop - hoist.
        BSumLP := Live[B].SumLogProb;
        BText := Live[B].Text;
        LenB := Length(BText);
        InvDenFin := 1.0 / LengthPenaltyDenominator(LenB, LengthPenalty);
        InvDenExt := 1.0 / LengthPenaltyDenominator(LenB + 1, LengthPenalty);
        for T := 0 to VocabSizeM1 do
        begin
          if T = csDecodeEOSToken then
          begin
            FinB.SumLogProb := BSumLP + LogProbs[T];
            FinB.Text := BText;
            FinB.Finished := True;
            FinB.Score := FinB.SumLogProb * InvDenFin;
            SetLength(Finished, Length(Finished) + 1);
            Finished[High(Finished)] := FinB;
          end
          else
          begin
            // A1: candidate text is materialized only for survivors, below.
            PCand^.SumLogProb := BSumLP + LogProbs[T];
            PCand^.Score := PCand^.SumLogProb * InvDenExt;
            PCand^.ParentIdx := B;
            PCand^.LastToken := T;           // future input char
            Inc(PCand);
            Inc(CandCount);
          end;
        end;
      end;

      // Re-prune survivors to the top BeamWidth by length-penalised score
      // (same ordering as DecodeBeamSearchAll).
      KeepCount := BeamWidth;
      if KeepCount > CandCount then KeepCount := CandCount;
      SelectTopBeamCandidates(Cand, CandCount, KeepCount);

      // Build the next live set. Each survivor gets an INDEPENDENT clone of its
      // parent's BaseAfter cache (Restore then Snapshot makes a fresh deep
      // copy), so per-beam forks never alias.
      SetLength(NewLive, KeepCount);
      MaxKeepIdx := KeepCount - 1;
      for I := 0 to MaxKeepIdx do
      begin
        ParentIdx := Cand[I].ParentIdx;
        // A1: materialize survivor text here from parent + appended char.
        NewLive[I].Text := Live[ParentIdx].Text + Chr(Cand[I].LastToken);
        NewLive[I].SumLogProb := Cand[I].SumLogProb;
        NewLive[I].Score := Cand[I].Score;
        NewLive[I].Finished := False;
        NewLive[I].LastToken := Cand[I].LastToken;
        // The child's input sits one position after its parent's last token.
        NewLive[I].LastPos := Live[ParentIdx].LastPos + 1;
        NewLive[I].Snap := nil;
      end;
      // #5: siblings share one base cache, so restore each DISTINCT parent once
      // and take a fresh independent clone (Snapshot is a pure read of the
      // restored state) for every survivor of it; slot order is untouched, so
      // the beams are element-for-element what a per-survivor restore gave.
      for I := 0 to MaxKeepIdx do
        if NewLive[I].Snap = nil then
        begin
          ParentIdx := Cand[I].ParentIdx;
          Session.RestoreSnapshot(BaseAfter[ParentIdx]);
          for J := I to MaxKeepIdx do
            if Cand[J].ParentIdx = ParentIdx then
              NewLive[J].Snap := Session.Snapshot();
        end;
      FreeLiveSnaps;   // release the parents' caches
      FreeBaseAfter;   // release the per-parent base caches
      Live := NewLive;
      NewLive := nil;
    end;

    // Merge any remaining live beams into the finished pool (MaxLen reached),
    // dropping their (now unneeded) caches.
    SetLength(FinSurvivors, Length(Live));
    LiveHi := High(Live);
    for B := 0 to LiveHi do
    begin
      FinSurvivors[B].Text := Live[B].Text;
      FinSurvivors[B].SumLogProb := Live[B].SumLogProb;
      FinSurvivors[B].Score := Live[B].Score;
      FinSurvivors[B].Finished := Live[B].Finished;
    end;
    FreeLiveSnaps;
    FinSurvivorsHi := High(FinSurvivors);
    for B := 0 to FinSurvivorsHi do
    begin
      SetLength(Finished, Length(Finished) + 1);
      Finished[High(Finished)] := FinSurvivors[B];
    end;

    SortBeamsByScore(Finished);
    SetLength(Result, Length(Finished));
    FinishedHi := High(Finished);
    for I := 0 to FinishedHi do
    begin
      Result[I].Text := Finished[I].Text;
      Result[I].SumLogProb := Finished[I].SumLogProb;
      Result[I].Score := Finished[I].Score;
      Result[I].Finished := Finished[I].Finished;
    end;
  finally
    FreeLiveSnaps;
    FreeBaseAfter;
    InV.Free;
  end;
end;

function DecodeBeamSearchCached(Session: TNNetStreamingDecoder;
  const Prompt: string; MaxLen: integer; BeamWidth: integer;
  LengthPenalty: TNeuralFloat): TNNetDecodeResult;
var
  All: TNNetDecodeResultArray;
begin
  All := DecodeBeamSearchCachedAll(Session, Prompt, MaxLen, BeamWidth,
    LengthPenalty);
  if Length(All) > 0 then
    Result := All[0]
  else
  begin
    Result.Text := '';
    Result.SumLogProb := 0;
    Result.Score := 0;
    Result.Finished := False;
  end;
end;

function DecodeDiverseBeamSearchAll(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer; NumGroups: integer;
  Diversity: TNeuralFloat;
  LengthPenalty: TNeuralFloat): TNNetDecodeResultArray;
var
  InputVolume, OutputVolume: TNNetVolume;
  LogProbs: array of TNeuralFloat;
  TokenTaken: array of integer;   // per-token collision count, this step
  VocabSize, Step, I, T, B, GroupSize, G, GroupLo, GroupHi, LenB: integer;
  VocabSizeM1, NumGroupsM1, LiveHi, FinishedHi, CandCount: integer;
  KeepCount, MaxKeepIdx, NewLiveCount: integer;
  Live: TBeamArray;      // still-growing beams, contiguous by group
  NewLive: TBeamArray;   // frontier being assembled this step
  Finished: TBeamArray;  // beams that emitted EOS
  Cand: TBeamCandidateArray; // expansion candidates for the CURRENT group
  PCand: PBeamCandidate;
  FinB: TBeam;
  NewSumLP, Pen, InvDenFin, InvDenExt: TNeuralFloat;
  BSumLP: TNeuralFloat;
  BText: string;
begin
  if BeamWidth < 1 then BeamWidth := 1;
  if NumGroups < 1 then NumGroups := 1;
  if NumGroups > BeamWidth then NumGroups := BeamWidth;
  // Single group with no diversity penalty is ordinary beam search; delegate so
  // the degenerate case is BIT-FOR-BIT DecodeBeamSearchAll (incl. early-stop).
  if (NumGroups = 1) and (Diversity = 0) then
  begin
    Result := DecodeBeamSearchAll(NN, Prompt, MaxLen, BeamWidth, LengthPenalty);
    Exit;
  end;
  GroupSize := BeamWidth div NumGroups;
  if GroupSize < 1 then GroupSize := 1;
  NumGroupsM1 := NumGroups - 1;
  InputVolume := TNNetVolume.Create(NN.GetFirstLayer.Output);
  OutputVolume := TNNetVolume.Create(NN.GetLastLayer().Output);
  VocabSize := OutputVolume.Size;
  VocabSizeM1 := VocabSize - 1;
  SetLength(LogProbs, VocabSize);
  SetLength(TokenTaken, VocabSize);
  try
    SetLength(Live, 1);
    Live[0].Text := '';
    Live[0].SumLogProb := 0;
    Live[0].Score := 0;
    Live[0].Finished := False;
    SetLength(Finished, 0);
    // #17: a group draws from at most the whole frontier (<= BeamWidth beams),
    // each yielding at most VocabSize candidates - the pool's capacity for
    // EVERY group of EVERY step. The frontier itself gathers NumGroups groups
    // of GroupSize survivors, which is <= BeamWidth. Allocate both once here
    // and carry fill counts; never resize inside the step loop.
    SetLength(Cand, BeamWidth * VocabSize);
    SetLength(NewLive, BeamWidth);

    for Step := 1 to MaxLen do
    begin
      if Length(Live) = 0 then Break;
      // #13/App C: bulk zero-fill the per-token collision counters (Integer array).
      FillChar(TokenTaken[0], VocabSize * csIntegerSize, 0);
      NewLiveCount := 0;

      // Expand group-by-group; each group contributes up to GroupSize survivors
      // and its chosen first tokens raise TokenTaken so LATER groups are pushed
      // away from them (Hamming diversity penalty).
      for G := 0 to NumGroupsM1 do
      begin
        GroupLo := G * GroupSize;
        GroupHi := GroupLo + GroupSize - 1;
        if GroupLo > High(Live) then
        begin
          // No dedicated parents yet (early steps where the live frontier is
          // smaller than the full beam, e.g. the single seed at step 1): the
          // group still explores from the WHOLE current frontier so the
          // diversity penalty can steer it off the earlier groups' tokens.
          GroupLo := 0;
          GroupHi := High(Live);
        end
        else if GroupHi > High(Live) then
          GroupHi := High(Live);

        CandCount := 0;
        PCand := @Cand[0];
        for B := GroupLo to GroupHi do
        begin
          // #11: Live[B] fields are invariant across the vocab (T) loop - hoist.
          BSumLP := Live[B].SumLogProb;
          BText := Live[B].Text;
          NextLogProbs(NN, Prompt + BText,
            InputVolume, OutputVolume, LogProbs);
          // Denominator fixed across the vocab loop: LenB (EOS) / LenB+1 (extend,
          // Chr(T) is one char). Hoist both Power() reciprocals out (#5).
          LenB := Length(BText);
          InvDenFin := 1.0 / LengthPenaltyDenominator(LenB, LengthPenalty);
          InvDenExt := 1.0 / LengthPenaltyDenominator(LenB + 1, LengthPenalty);
          for T := 0 to VocabSizeM1 do
          begin
            NewSumLP := BSumLP + LogProbs[T];
            if T = csDecodeEOSToken then
            begin
              FinB.SumLogProb := NewSumLP;
              FinB.Text := BText;
              FinB.Finished := True;
              FinB.Score := NewSumLP * InvDenFin;
              SetLength(Finished, Length(Finished) + 1);
              Finished[High(Finished)] := FinB;
            end
            else
            begin
              // Length-penalised base score, minus the diversity penalty for
              // collisions with earlier groups at THIS step (g=0: no penalty).
              Pen := Diversity * TokenTaken[T];
              // #17: no per-candidate string - the text is built below, for
              // this group's survivors only.
              PCand^.SumLogProb := NewSumLP;
              PCand^.Score := NewSumLP * InvDenExt - Pen;
              PCand^.ParentIdx := B;
              PCand^.LastToken := T;
              Inc(PCand);
              Inc(CandCount);
            end;
          end;
        end;

        KeepCount := GroupSize;
        if KeepCount > CandCount then KeepCount := CandCount;
        SelectTopBeamCandidates(Cand, CandCount, KeepCount);
        // Register this group's chosen first tokens for the diversity penalty
        // and append the survivors to the next frontier.
        MaxKeepIdx := KeepCount - 1;
        for I := 0 to MaxKeepIdx do
        begin
          Inc(TokenTaken[Cand[I].LastToken]);
          NewLive[NewLiveCount].Text :=
            Live[Cand[I].ParentIdx].Text + Chr(Cand[I].LastToken);
          NewLive[NewLiveCount].SumLogProb := Cand[I].SumLogProb;
          NewLive[NewLiveCount].Score := Cand[I].Score;
          NewLive[NewLiveCount].Finished := False;
          Inc(NewLiveCount);
        end;
      end;

      // Pruning is per-group (each group keeps GroupSize); the new frontier is
      // the concatenation. No global re-prune so groups stay independent.
      Live := Copy(NewLive, 0, NewLiveCount);
    end;

    LiveHi := High(Live);
    for B := 0 to LiveHi do
    begin
      SetLength(Finished, Length(Finished) + 1);
      Finished[High(Finished)] := Live[B];
    end;

    SortBeamsByScore(Finished);
    SetLength(Result, Length(Finished));
    FinishedHi := High(Finished);
    for I := 0 to FinishedHi do
    begin
      Result[I].Text := Finished[I].Text;
      Result[I].SumLogProb := Finished[I].SumLogProb;
      Result[I].Score := Finished[I].Score;
      Result[I].Finished := Finished[I].Finished;
    end;
  finally
    InputVolume.Free;
    OutputVolume.Free;
  end;
end;

function DecodeDiverseBeamSearch(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer; NumGroups: integer;
  Diversity: TNeuralFloat;
  LengthPenalty: TNeuralFloat): TNNetDecodeResult;
var
  All: TNNetDecodeResultArray;
begin
  All := DecodeDiverseBeamSearchAll(NN, Prompt, MaxLen, BeamWidth,
    NumGroups, Diversity, LengthPenalty);
  if Length(All) > 0 then
    Result := All[0]
  else
  begin
    Result.Text := '';
    Result.SumLogProb := 0;
    Result.Score := 0;
    Result.Finished := False;
  end;
end;

// True when every required phrase in ForceTokens occurs as a substring of Text.
function AllForcedPhrasesPresent(const Text: string;
  const ForceTokens: array of string): boolean;
var
  K: integer;
  ForceTokensHi: integer;
begin
  Result := True;
  ForceTokensHi := High(ForceTokens);
  for K := 0 to ForceTokensHi do
    if (Length(ForceTokens[K]) > 0) and (Pos(ForceTokens[K], Text) = 0) then
    begin
      Result := False;
      Exit;
    end;
end;

// Of the still-unmet phrases, returns the set of characters that can MAKE
// PROGRESS when appended to Text (the next char of any phrase given Text's
// current longest matching prefix-of-a-phrase suffix). Used to inject
// guaranteed-satisfying continuations into the candidate pool. Returns the
// distinct next-chars as a string (each char at most once). Only chars the
// model can actually emit (Ord < VocabSize) are returned, so the result doubles
// as a set of valid logits indices and can never be longer than VocabSize.
function NeededNextChars(const Text: string;
  const ForceTokens: array of string; VocabSize: integer): string;
var
  K, P, MatchLen, PhraseLenM1, TextLen: integer;
  ForceTokensHi: integer;
  Phrase: string;
  C: char;
begin
  Result := '';
  ForceTokensHi := High(ForceTokens);
  TextLen := Length(Text);  // #5: invariant across both loops
  for K := 0 to ForceTokensHi do
  begin
    Phrase := ForceTokens[K];
    if (Length(Phrase) = 0) or (Pos(Phrase, Text) > 0) then Continue; // met
    // Longest prefix of Phrase that is a suffix of Text (how far an in-progress
    // emission of this phrase has got); 0 means "start the phrase fresh".
    MatchLen := 0;
    PhraseLenM1 := Length(Phrase) - 1;
    for P := PhraseLenM1 downto 1 do
      // #13/App C: exact single-byte suffix compare via CompareMem - no Copy
      // heap-string allocations per probe (guarded by TextLen >= P, P >= 1).
      if (TextLen >= P) and
         CompareMem(@Text[TextLen - P + 1], @Phrase[1], P) then
      begin
        MatchLen := P;
        Break;
      end;
    C := Phrase[MatchLen + 1];
    // A phrase byte outside the model's alphabet has no logit to score and can
    // never be emitted by the vocab pass either, so the phrase is unsatisfiable:
    // drop the char rather than index LogProbs past its end. The search then
    // blocks EOS forever for this phrase and the caller gets the best-effort
    // frontier from the unsatisfied-constraint fallback.
    if Ord(C) >= VocabSize then Continue;
    if Pos(C, Result) = 0 then Result := Result + C;
  end;
end;

// A monotone PROGRESS metric toward satisfying all forced phrases: for each
// phrase, its full length once it is present as a substring, otherwise the
// length of the longest phrase-prefix that is a suffix of Text (an in-progress
// emission). Summed over phrases. Increases as phrases get emitted and reaches
// Sum(Length(phrase)) exactly when all are satisfied.
function ForcedProgress(const Text: string;
  const ForceTokens: array of string): integer;
var
  K, P, PhraseLenM1, TextLen: integer;
  ForceTokensHi: integer;
  Phrase: string;
begin
  Result := 0;
  ForceTokensHi := High(ForceTokens);
  TextLen := Length(Text);  // #5: invariant across both loops
  for K := 0 to ForceTokensHi do
  begin
    Phrase := ForceTokens[K];
    if Length(Phrase) = 0 then Continue;
    if Pos(Phrase, Text) > 0 then
      Inc(Result, Length(Phrase))
    else
    begin
      PhraseLenM1 := Length(Phrase) - 1;
      for P := PhraseLenM1 downto 1 do
        // #13/App C: exact single-byte suffix compare via CompareMem - no Copy
        // heap-string allocations per probe (guarded by TextLen >= P).
        if (TextLen >= P) and
           CompareMem(@Text[TextLen - P + 1], @Phrase[1], P) then
        begin
          Inc(Result, P);
          Break;
        end;
    end;
  end;
end;

const
  csByteAlphabetSize = 256;   // Chr() alphabet: every appended char is a byte
  csByteAlphabetSizeM1 = csByteAlphabetSize - 1;

type
  TByteProgressTable = array[0 .. csByteAlphabetSizeM1] of integer;

// ForcedProgress for EVERY possible one-char extension of ParentText, built in
// one pass over the phrases: ChildProg[c] plus the returned base is exactly
// ForcedProgress(ParentText + Chr(c), ForceTokens). Progress decomposes because
// a phrase already present in ParentText contributes its full length to every
// child (the base), while a phrase that is NOT present can only reach
// Phrase[1..p] as a suffix of ParentText + Chr(c) when Phrase[p] = c and
// Phrase[1..p-1] is a suffix of ParentText - p = Length(Phrase) being the
// "phrase completes on this char" case. That turns a per-candidate rescan of a
// growing text into one per-parent table build plus a lookup per candidate.
// AllPresent reports the same verdict as AllForcedPhrasesPresent(ParentText),
// which this pass already decides per phrase.
function BuildChildProgress(const ParentText: string;
  const ForceTokens: array of string;
  out ChildProg: TByteProgressTable; out AllPresent: boolean): integer;
var
  K, P, C, PhraseLen, ParentLen, ForceTokensHi: integer;
  Phrase: string;
  PhraseVal: TByteProgressTable;
begin
  Result := 0;
  AllPresent := True;
  FillChar(ChildProg[0], csByteAlphabetSize * csIntegerSize, 0);
  ParentLen := Length(ParentText);
  ForceTokensHi := High(ForceTokens);
  for K := 0 to ForceTokensHi do
  begin
    Phrase := ForceTokens[K];
    PhraseLen := Length(Phrase);
    if PhraseLen = 0 then Continue;
    if Pos(Phrase, ParentText) > 0 then
    begin
      Inc(Result, PhraseLen);
      Continue;
    end;
    AllPresent := False;
    FillChar(PhraseVal[0], csByteAlphabetSize * csIntegerSize, 0);
    // Ascending p, so a longer admissible prefix overwrites a shorter one and
    // each byte ends up holding the maximum - the same value the downto scan
    // in ForcedProgress stops at.
    for P := 1 to PhraseLen do
      if (P = 1) or
         ((ParentLen >= P - 1) and
          CompareMem(@ParentText[ParentLen - P + 2], @Phrase[1], P - 1)) then
        PhraseVal[Ord(Phrase[P])] := P;
    for C := 0 to csByteAlphabetSizeM1 do
      Inc(ChildProg[C], PhraseVal[C]);
  end;
end;

function DecodeConstrainedBeamSearchAll(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer;
  const ForceTokens: array of string;
  LengthPenalty: TNeuralFloat): TNNetDecodeResultArray;
var
  InputVolume, OutputVolume: TNNetVolume;
  LogProbs: array of TNeuralFloat;
  VocabSize, Step, I, T, B, RealForced, BestProg, KeptProg, LenB: integer;
  VocabSizeM1, ForceTokensHi, LiveHi, FinishedHi, NeededLen,
    BeamWidthM1, CandCount: integer;
  KeepCount, MaxKeepIdx, MaxCandIdx, BestIdx, BaseProg, MaxByteTok: integer;
  Live: TBeamArray;
  Finished: TBeamArray;
  NewLive: TBeamArray;
  Cand: TBeamCandidateArray;
  PCand: PBeamCandidate;
  FinB: TBeam;
  Needed: string;
  NeededSet: set of char;   // #5/#8: value-type set, no heap alloc
  ChildProg: TByteProgressTable;
  InvDenFin, InvDenExt, NewSumLP: TNeuralFloat;
  BSumLP: TNeuralFloat;
  BeamAllPresent: boolean;
  BText: string;
begin
  if BeamWidth < 1 then BeamWidth := 1;
  BeamWidthM1 := BeamWidth - 1;
  // Count real (non-empty) phrases; none -> ordinary beam search, bit-identical.
  RealForced := 0;
  ForceTokensHi := High(ForceTokens);
  for I := 0 to ForceTokensHi do
    if Length(ForceTokens[I]) > 0 then Inc(RealForced);
  if RealForced = 0 then
  begin
    Result := DecodeBeamSearchAll(NN, Prompt, MaxLen, BeamWidth, LengthPenalty);
    Exit;
  end;

  InputVolume := TNNetVolume.Create(NN.GetFirstLayer.Output);
  OutputVolume := TNNetVolume.Create(NN.GetLastLayer().Output);
  VocabSize := OutputVolume.Size;
  VocabSizeM1 := VocabSize - 1;
  SetLength(LogProbs, VocabSize);
  try
    SetLength(Live, 1);
    Live[0].Text := '';
    Live[0].SumLogProb := 0;
    Live[0].Score := 0;
    Live[0].Finished := False;
    SetLength(Finished, 0);
    // #17: the live frontier never exceeds BeamWidth beams and each contributes
    // at most NeededLen (<= VocabSize) force-injected plus VocabSize vocab
    // candidates, i.e. <= 2*VocabSize - the pool's capacity for EVERY step.
    // Allocate it once here and carry a fill count; never resize inside a step.
    SetLength(Cand, BeamWidth * 2 * VocabSize);
    // Highest token id that is also a byte, i.e. that a forced phrase can name.
    // Above it the byte-indexed progress table has no entry and the token
    // cannot advance any phrase.
    MaxByteTok := VocabSizeM1;
    if MaxByteTok > csByteAlphabetSizeM1 then MaxByteTok := csByteAlphabetSizeM1;

    for Step := 1 to MaxLen do
    begin
      if Length(Live) = 0 then Break;

      CandCount := 0;
      PCand := @Cand[0];
      LiveHi := High(Live);
      for B := 0 to LiveHi do
      begin
        // #11: Live[B] fields are invariant across both vocab passes - hoist.
        BSumLP := Live[B].SumLogProb;
        BText := Live[B].Text;
        NextLogProbs(NN, Prompt + BText,
          InputVolume, OutputVolume, LogProbs);
        // Characters that advance an unmet phrase: each is FORCE-INJECTED as a
        // candidate (even if the model assigns it ~0 probability) so a path that
        // makes progress toward every phrase always exists in the pool.
        Needed := NeededNextChars(BText, ForceTokens, VocabSize);
        NeededLen := Length(Needed);
        // #5/#8: Needed is invariant across the vocab T loop below; build the
        // membership set once per beam so the dup check is O(1) set-in instead
        // of an O(NeededLen) Pos scan (which also allocated no heap, but Pos
        // rescans the string each T). Sets are value types - no heap alloc.
        NeededSet := [];
        for I := 1 to NeededLen do Include(NeededSet, Needed[I]);
        // Denominator fixed across both vocab passes for this beam: LenB (EOS,
        // text unchanged) / LenB+1 (extend, one appended char). Hoist (#5).
        LenB := Length(BText);
        InvDenFin := 1.0 / LengthPenaltyDenominator(LenB, LengthPenalty);
        InvDenExt := 1.0 / LengthPenaltyDenominator(LenB + 1, LengthPenalty);
        // #5/#27: every candidate below extends THIS beam by one char, so the
        // whole forced-phrase progress table is a per-beam invariant. Build it
        // once and read each candidate's progress out of it, instead of
        // rescanning each candidate's text at prune time.
        BaseProg := BuildChildProgress(BText, ForceTokens, ChildProg,
          BeamAllPresent);
        for I := 1 to NeededLen do
        begin
          T := Ord(Needed[I]);
          NewSumLP := BSumLP + LogProbs[T];
          PCand^.SumLogProb := NewSumLP;
          PCand^.Score := NewSumLP * InvDenExt;
          PCand^.ParentIdx := B;
          PCand^.LastToken := T;
          PCand^.Progress := BaseProg + ChildProg[T];
          Inc(PCand);
          Inc(CandCount);
        end;
        for T := 0 to VocabSizeM1 do
        begin
          NewSumLP := BSumLP + LogProbs[T];
          if T = csDecodeEOSToken then
          begin
            // EOS only allowed once ALL phrases are present; otherwise the
            // hypothesis must keep generating to satisfy the constraint.
            if not BeamAllPresent then Continue;
            FinB.SumLogProb := NewSumLP;
            FinB.Text := BText;
            FinB.Finished := True;
            FinB.Score := NewSumLP * InvDenFin;
            SetLength(Finished, Length(Finished) + 1);
            Finished[High(Finished)] := FinB;
          end
          else
          begin
            // Skip a token already added through the force-injection pass above
            // (it is a needed next-char) to avoid a duplicate candidate. Only a
            // byte-range token can be one: Chr wraps above the byte alphabet.
            if (T <= MaxByteTok) and (Chr(T) in NeededSet) then Continue;
            // #17: no per-candidate string - the text is built for survivors
            // only, below.
            PCand^.SumLogProb := NewSumLP;
            PCand^.Score := NewSumLP * InvDenExt;
            PCand^.ParentIdx := B;
            PCand^.LastToken := T;
            if T <= MaxByteTok then
              PCand^.Progress := BaseProg + ChildProg[T]
            else
              PCand^.Progress := BaseProg;
            Inc(PCand);
            Inc(CandCount);
          end;
        end;
      end;

      // Bank-aware prune. Keep the global top-BeamWidth by score, BUT GUARANTEE
      // MONOTONE PROGRESS toward the forced phrases: compute the maximum
      // ForcedProgress reachable this step (over ALL candidates, including the
      // force-injected needed-char ones) and ensure at least one survivor
      // attains it. If the plain top-B prune drops every max-progress
      // candidate, force-keep the best-scoring one in the last slot. Because a
      // strictly-more-advanced hypothesis thus survives every step (and EOS is
      // blocked until all phrases are present), the progress is non-decreasing
      // and reaches Sum(Length(phrase)) - i.e. full satisfaction - within
      // MaxLen (given MaxLen >= total phrase length).
      KeepCount := BeamWidth;
      if KeepCount > CandCount then KeepCount := CandCount;
      SelectTopBeamCandidates(Cand, CandCount, KeepCount);
      MaxCandIdx := CandCount - 1;
      if CandCount > BeamWidth then
      begin
        BestProg := 0;
        for I := 0 to MaxCandIdx do
          if Cand[I].Progress > BestProg then BestProg := Cand[I].Progress;
        KeptProg := 0;
        for I := 0 to BeamWidthM1 do
          if Cand[I].Progress > KeptProg then KeptProg := Cand[I].Progress;
        if KeptProg < BestProg then
        begin
          // Best-scoring dropped candidate that attains the max progress takes
          // the final slot. The unselected tail is left unordered by the
          // partial selection, so scan it for the maximum; the strict > keeps
          // the earliest-filled candidate on a score tie, which is exactly
          // where a full descending sort would have put it.
          BestIdx := -1;
          for I := BeamWidth to MaxCandIdx do
            if (Cand[I].Progress = BestProg) and
               ((BestIdx < 0) or (Cand[I].Score > Cand[BestIdx].Score)) then
              BestIdx := I;
          if BestIdx >= 0 then Cand[BeamWidthM1] := Cand[BestIdx];
        end;
      end;
      // Materialize the surviving frontier: one string per survivor, not one
      // per candidate.
      SetLength(NewLive, KeepCount);
      MaxKeepIdx := KeepCount - 1;
      for I := 0 to MaxKeepIdx do
      begin
        NewLive[I].Text := Live[Cand[I].ParentIdx].Text + Chr(Cand[I].LastToken);
        NewLive[I].SumLogProb := Cand[I].SumLogProb;
        NewLive[I].Score := Cand[I].Score;
        NewLive[I].Finished := False;
      end;
      Live := NewLive;
      NewLive := nil;
    end;

    // Merge surviving live beams that SATISFY the constraint into the pool; an
    // unsatisfied live beam is dropped (it never met the forced phrases within
    // MaxLen). If nothing satisfied, fall back to keeping the surviving beams so
    // the caller still gets a (best-effort) result rather than empty.
    LiveHi := High(Live);
    for B := 0 to LiveHi do
      if AllForcedPhrasesPresent(Live[B].Text, ForceTokens) then
      begin
        SetLength(Finished, Length(Finished) + 1);
        Finished[High(Finished)] := Live[B];
      end;
    if Length(Finished) = 0 then
      for B := 0 to LiveHi do
      begin
        SetLength(Finished, Length(Finished) + 1);
        Finished[High(Finished)] := Live[B];
      end;

    SortBeamsByScore(Finished);
    SetLength(Result, Length(Finished));
    FinishedHi := High(Finished);
    for I := 0 to FinishedHi do
    begin
      Result[I].Text := Finished[I].Text;
      Result[I].SumLogProb := Finished[I].SumLogProb;
      Result[I].Score := Finished[I].Score;
      Result[I].Finished := Finished[I].Finished;
    end;
  finally
    InputVolume.Free;
    OutputVolume.Free;
  end;
end;

function DecodeConstrainedBeamSearch(NN: TNNet; const Prompt: string;
  MaxLen: integer; BeamWidth: integer;
  const ForceTokens: array of string;
  LengthPenalty: TNeuralFloat): TNNetDecodeResult;
var
  All: TNNetDecodeResultArray;
begin
  All := DecodeConstrainedBeamSearchAll(NN, Prompt, MaxLen, BeamWidth,
    ForceTokens, LengthPenalty);
  if Length(All) > 0 then
    Result := All[0]
  else
  begin
    Result.Text := '';
    Result.SumLogProb := 0;
    Result.Score := 0;
    Result.Finished := False;
  end;
end;

{ Seq2seq (encoder-decoder) generation }

function Seq2SeqEncoderStatesInput(DecoderNet: TNNet): TNNetLayer;
var
  LayerCnt, InputCnt, LayerTotal: integer;
  LayerTotalM1: integer;
begin
  Result := nil;
  InputCnt := 0;
  LayerTotal := DecoderNet.Layers.Count;
  LayerTotalM1 := LayerTotal - 1;
  for LayerCnt := 0 to LayerTotalM1 do
    if DecoderNet.Layers[LayerCnt] is TNNetInput then
    begin
      Inc(InputCnt);
      if InputCnt = 2 then
      begin
        Result := DecoderNet.Layers[LayerCnt];
        exit;
      end;
    end;
  raise EArgumentException.Create('Seq2SeqEncoderStatesInput: the net has ' +
    'no second TNNetInput - not an encoder-decoder pair''s decoder?');
end;

function DecodeSeq2SeqGreedy(EncoderNet, DecoderNet: TNNet;
  const SourceTokens: array of integer;
  StartTokenId, EOSTokenId, MaxNewTokens: integer): TNeuralIntegerArray;
begin
  // Bit-for-bit the Sampler = nil sampled path (pure argmax over logits, so
  // the Temperature argument is irrelevant there).
  Result := DecodeSeq2SeqSampled(EncoderNet, DecoderNet, SourceTokens,
    StartTokenId, EOSTokenId, MaxNewTokens, nil);
end;

function DecodeMoonshineGreedyCached(EncoderNet, DecoderNet: TNNet;
  Waveform: TNNetVolume;
  StartTokenId, EOSTokenId, MaxNewTokens: integer): TNeuralIntegerArray;
var
  EncStates: TNNetLayer;
  Session: TNNetStreamingDecoder;
  StepIn, Logits: TNNetVolume;
  DecSeqLen, AbsPos, Next, MaxCache, ResCount: integer;
begin
  SetLength(Result, 0);
  if MaxNewTokens < 1 then exit;
  // (1) Encode the waveform ONCE and cache the hidden states in the decoder's
  // second TNNetInput - they are constant across every decode step, so the
  // per-layer cross-attention re-reads them unchanged (nothing to grow).
  EncStates := Seq2SeqEncoderStatesInput(DecoderNet);
  EncoderNet.Compute(Waveform);
  if EncoderNet.GetLastLayer().Output.Size <> EncStates.Output.Size then
    raise EArgumentException.Create('DecodeMoonshineGreedyCached: encoder ' +
      'output size ' + IntToStr(EncoderNet.GetLastLayer().Output.Size) +
      ' does not match the decoder''s encoder-states input size ' +
      IntToStr(EncStates.Output.Size) + ' (frames/d_model mismatch?).');
  EncStates.Output.Copy(EncoderNet.GetLastLayer().Output);
  // The incremental path feeds the decoder ONE token per step, so its first
  // TNNetInput (the token ids) must be built at width 1 - a wider decoder
  // would have TNNet.Compute reject the width-1 step volume outright. Build
  // the cached decoder with DecSeqLen = 1 (the cache, not the input width,
  // carries the growing context).
  DecSeqLen := DecoderNet.GetFirstLayer().Output.Size;
  if DecSeqLen <> 1 then
    raise EArgumentException.Create('DecodeMoonshineGreedyCached: the ' +
      'decoder''s token input must be width 1 for incremental decode (built ' +
      'at DecSeqLen=' + IntToStr(DecSeqLen) + '); build it with DecSeqLen=1.');
  // The session's KV cache is the real context capacity.
  MaxCache := MaxNewTokens + 1;
  StepIn := TNNetVolume.Create(1, 1, 1);
  // (2) Arm the self-attn SDPA KV caches + RoPE PositionOffset. The session
  // feeds ONE token per StepForward at its absolute position, appending only
  // that token's K/V - O(1) per step instead of re-running the whole prefix.
  Session := TNNetStreamingDecoder.Create(DecoderNet, MaxCache);
  // #17: pre-size Result to the token cap (generation never exceeds
  // MaxNewTokens), carry a fill count, and trim once after the loop - instead
  // of a grow-by-one SetLength per emitted token.
  SetLength(Result, MaxNewTokens);
  ResCount := 0;
  try
    Session.Reset();
    AbsPos := 0;
    StepIn.FData[0] := StartTokenId;
    // Rule #8: the last-layer output volume identity is invariant across steps.
    Logits := Session.Output();
    while True do
    begin
      Session.StepForward(StepIn, AbsPos);
      // Width-1 step: the next-token distribution is the single output row 0
      // (argmax ties to the lowest id, like GetClassOnPixel everywhere else).
      Next := Logits.GetClassOnPixel(0, 0);
      Result[ResCount] := Next;
      Inc(ResCount);
      if Next = EOSTokenId then break;
      if ResCount >= MaxNewTokens then break;
      // Cache capacity reached: the token just generated cannot be fed back.
      Inc(AbsPos);
      if AbsPos >= MaxCache then break;
      StepIn.FData[0] := Next;
    end;
  finally
    Session.Free;
    StepIn.Free;
  end;
  SetLength(Result, ResCount);
end;

function DecodeSeq2SeqForcedPrefixCached(DecoderNet: TNNet;
  EncoderStates: TNNetVolume;
  const ForcedPrefix: array of integer;
  EOSTokenId, MaxNewTokens: integer; SuppressedTokenId: integer = -1;
  OnToken: TNNetSeq2SeqTokenEvent = nil): TNeuralIntegerArray;
var
  EncStates: TNNetLayer;
  Session: TNNetStreamingDecoder;
  StepIn, Logits: TNNetVolume;
  DecSeqLen, AbsPos, Next, MaxCache, MaxLearnedPos, PrefixHi, i,
    ResCount: integer;
begin
  SetLength(Result, 0);
  if MaxNewTokens < 1 then exit;
  PrefixHi := High(ForcedPrefix);
  if PrefixHi < 0 then
    raise EArgumentException.Create('DecodeSeq2SeqForcedPrefixCached: ' +
      'ForcedPrefix is empty - at least one forced token is required to seed ' +
      'the first logits row.');
  // (1) Cache the PRE-COMPUTED encoder states in the decoder's second
  // TNNetInput - the caller already ran the encoder once. They are constant
  // across every decode step, so the per-layer cross-attention re-reads them
  // unchanged (nothing to grow).
  EncStates := Seq2SeqEncoderStatesInput(DecoderNet);
  if EncoderStates.Size <> EncStates.Output.Size then
    raise EArgumentException.Create('DecodeSeq2SeqForcedPrefixCached: ' +
      'encoder states size ' + IntToStr(EncoderStates.Size) +
      ' does not match the decoder''s encoder-states input size ' +
      IntToStr(EncStates.Output.Size) + ' (EncSeqLen/d_model mismatch?).');
  EncStates.Output.Copy(EncoderStates);
  // The incremental path feeds the decoder ONE token per step, so its first
  // TNNetInput (the token ids) must be width 1; the cache carries context.
  DecSeqLen := DecoderNet.GetFirstLayer().Output.Size;
  if DecSeqLen <> 1 then
    raise EArgumentException.Create('DecodeSeq2SeqForcedPrefixCached: the ' +
      'decoder''s token input must be width 1 for incremental decode (built ' +
      'at DecSeqLen=' + IntToStr(DecSeqLen) + '); build it with DecSeqLen=1.');
  if SuppressedTokenId >= DecoderNet.GetLastLayer().Output.Depth then
    raise EArgumentException.Create('DecodeSeq2SeqForcedPrefixCached: ' +
      'SuppressedTokenId ' + IntToStr(SuppressedTokenId) + ' is not below ' +
      'the vocabulary size ' +
      IntToStr(DecoderNet.GetLastLayer().Output.Depth) + '.');
  // Cache capacity: the whole forced prologue plus every generated token.
  MaxCache := Length(ForcedPrefix) + MaxNewTokens;
  StepIn := TNNetVolume.Create(1, 1, 1);
  // (2) Arm the self-attn SDPA KV caches + RoPE PositionOffset (cross-attention
  // is NOT a TNNetScaledDotProductAttention, so the scan skips it - its encoder
  // K/V stay fixed). Prefill the forced prologue one token per StepForward, then
  // autoregress from the LAST forced token's logits row.
  Session := TNNetStreamingDecoder.Create(DecoderNet, MaxCache);
  // #17: pre-size Result to the token cap, carry a fill count, trim once after
  // the loop - instead of a grow-by-one SetLength per emitted token.
  SetLength(Result, MaxNewTokens);
  ResCount := 0;
  try
    // A step past the last row of a position table would read foreign memory.
    MaxLearnedPos := High(Session.FLearnedPos);
    for i := 0 to MaxLearnedPos do
      MaxCache := Min(MaxCache, Session.FLearnedPos[i].MaxPosition);
    if Length(ForcedPrefix) > MaxCache then
      raise EArgumentException.Create('DecodeSeq2SeqForcedPrefixCached: ' +
        'ForcedPrefix has ' + IntToStr(Length(ForcedPrefix)) + ' tokens, ' +
        'the decoder only ' + IntToStr(MaxCache) + ' positions.');
    Session.Reset();
    AbsPos := 0;
    // Prefill all forced tokens. Each appends only its K/V to the cache; only
    // the LAST one's output row seeds generation (earlier rows are discarded,
    // exactly as a full forward over the prefix would discard non-final rows).
    for i := 0 to PrefixHi do
    begin
      StepIn.FData[0] := ForcedPrefix[i];
      Session.StepForward(StepIn, AbsPos);
      if i < PrefixHi then Inc(AbsPos);
    end;
    // AbsPos now indexes the LAST forced token; its logits predict the first
    // generated token.
    // Rule #8: the last-layer output volume identity is invariant across steps.
    Logits := Session.Output();
    while True do
    begin
      if SuppressedTokenId >= 0 then
        Logits.FData[SuppressedTokenId] := -MaxSingle;
      // Width-1 step: the next-token distribution is the single output row 0
      // (argmax ties to the lowest id, like GetClassOnPixel everywhere else).
      Next := Logits.GetClassOnPixel(0, 0);
      Result[ResCount] := Next;
      Inc(ResCount);
      if Assigned(OnToken) then OnToken(Next, ResCount);
      if Next = EOSTokenId then break;
      if ResCount >= MaxNewTokens then break;
      // Cache capacity reached: the token just generated cannot be fed back.
      Inc(AbsPos);
      if AbsPos >= MaxCache then break;
      StepIn.FData[0] := Next;
      Session.StepForward(StepIn, AbsPos);
    end;
  finally
    Session.Free;
    StepIn.Free;
  end;
  SetLength(Result, ResCount);
end;

function DecodeSeq2SeqSampled(EncoderNet, DecoderNet: TNNet;
  const SourceTokens: array of integer;
  StartTokenId, EOSTokenId, MaxNewTokens: integer;
  Sampler: TNNetSamplerBase;
  Temperature: TNeuralFloat = 1.0): TNeuralIntegerArray;
var
  EncStates: TNNetLayer;
  EncToks, DecToks, Probs: TNNetVolume;
  Logits: TNNetVolume;          // the decoder's own output volume (not owned)
  Targets: TNeuralIntegerArray; // StartTokenId + generated prefix
  EncSeqLen, DecSeqLen, VocabSize: integer;
  EncSeqLenM1, DecSeqLenM1, VocabSizeM1: integer;
  CurLen, Pos, Next, Base, ResCount: integer;
  MaxLogit, SumExp, InvT: TNeuralFloat;
  ProbsPtr: TNeuralFloatArrPtr;
begin
  SetLength(Result, 0);
  if MaxNewTokens < 1 then exit;
  EncSeqLen := EncoderNet.GetFirstLayer().Output.Size;
  if Length(SourceTokens) <> EncSeqLen then
    raise EArgumentException.Create('DecodeSeq2SeqSampled: ' +
      IntToStr(Length(SourceTokens)) + ' source tokens but the encoder was ' +
      'built at EncSeqLen ' + IntToStr(EncSeqLen) + '.');
  EncStates := Seq2SeqEncoderStatesInput(DecoderNet);
  if EncoderNet.GetLastLayer().Output.Size <> EncStates.Output.Size then
    raise EArgumentException.Create('DecodeSeq2SeqSampled: encoder output ' +
      'size ' + IntToStr(EncoderNet.GetLastLayer().Output.Size) +
      ' does not match the decoder''s encoder-states input size ' +
      IntToStr(EncStates.Output.Size) + ' (EncSeqLen/d_model mismatch?).');
  DecSeqLen := DecoderNet.GetFirstLayer().Output.Size;
  Logits := DecoderNet.GetLastLayer().Output;
  VocabSize := Logits.Depth;
  EncSeqLenM1 := EncSeqLen - 1;
  DecSeqLenM1 := DecSeqLen - 1;
  VocabSizeM1 := VocabSize - 1;
  if Temperature < csDecodeMinTemperature then
    Temperature := csDecodeMinTemperature;
  EncToks := TNNetVolume.Create(EncSeqLen, 1, 1);
  DecToks := TNNetVolume.Create(DecSeqLen, 1, 1);
  Probs := TNNetVolume.Create(VocabSize, 1, 1);
  try
    // (1) Encode the source ONCE and cache the hidden states in the
    // decoder's second input - they are constant across decode steps.
    for Pos := 0 to EncSeqLenM1 do EncToks.FData[Pos] := SourceTokens[Pos];
    EncoderNet.Compute(EncToks);
    EncStates.Output.Copy(EncoderNet.GetLastLayer().Output);
    // (2) Autoregress the target from StartTokenId. Positions past the
    // prefix are padded with StartTokenId: causal self-attention makes them
    // invisible to the rows at < CurLen, so row CurLen-1 is exactly what a
    // longer real prefix would produce there.
    SetLength(Targets, DecSeqLen);
    Targets[0] := StartTokenId;
    CurLen := 1;
    // #5/#11: the StartTokenId padding past the prefix is invariant and the
    // prefix only grows (CurLen is monotone), so fill the pad ONCE here and
    // rewrite only the [0..CurLen-1] prefix each step.
    DecToks.Fill(StartTokenId);
    // #17: pre-size Result to the token cap, carry a fill count, trim once
    // after the loop - instead of a grow-by-one SetLength per emitted token.
    SetLength(Result, MaxNewTokens);
    ResCount := 0;
    while True do
    begin
      // #5/#11: positions 0..CurLen-2 already hold these Targets from prior
      // iterations (DecToks is Fill'd once above and never reset; Compute does
      // not mutate its input; Targets is append-only), so only the newly
      // appended prefix slot needs writing each step. O(1) instead of O(CurLen).
      DecToks.FData[CurLen - 1] := Targets[CurLen - 1];
      DecoderNet.Compute(DecToks);
      if Sampler = nil then
        // Greedy: argmax over the logits row (Temperature-invariant).
        Next := Logits.GetClassOnPixel(CurLen - 1, 0)
      else
      begin
        // Stable softmax of the row at Temperature, then the sampler draws.
        // Rule #13/App D: copy the logits row into Probs and run the stable
        // softmax with the bulk primitives (no per-element scalar NeuralExp).
        // These are raw logits, so no SafeLogProb floor is involved.
        Base := (CurLen - 1) * VocabSize;
        Move(Logits.FData[Base], Probs.FData[0], VocabSize * csNeuralFloatSize);
        MaxLogit := Probs.GetMax();
        InvT := 1.0 / Temperature;
        Probs.Mul(InvT);
        ProbsPtr := TNeuralFloatArrPtr(Probs.GetRawPtr(0));
        // (x - Max)/T = x/T - Max/T, so the shift rides along with the fused
        // exp-and-sum pass instead of costing its own Add and GetSum sweeps.
        SumExp := TNNetVolume.ExpShiftSum(ProbsPtr, ProbsPtr,
          MaxLogit * InvT, VocabSize);
        if SumExp <= 0 then SumExp := 1.0;
        Probs.Mul(1.0 / SumExp);
        Next := Sampler.GetToken(Probs);
      end;
      Result[ResCount] := Next;
      Inc(ResCount);
      // EOS is appended and counted (mirroring GenerateTokensStreamed).
      if Next = EOSTokenId then break;
      if ResCount >= MaxNewTokens then break;
      // Build-time decoder capacity reached: the token just generated cannot
      // be fed back as input.
      if CurLen >= DecSeqLen then break;
      Targets[CurLen] := Next;
      Inc(CurLen);
    end;
  finally
    Probs.Free;
    DecToks.Free;
    EncToks.Free;
  end;
  SetLength(Result, ResCount);
end;

// Insertion sort token beams in DESCENDING Score. Strictly-less comparison
// keeps earlier-inserted beams ahead on ties (candidates are appended in
// token-id order, so ties resolve to the lowest token id - matching the
// first-max rule of the greedy argmax). Small arrays, B is tiny.
procedure SortTokenBeamsByScore(var Beams: TNNetTokenDecodeResultArray);
var
  I, J: integer;
  BeamsHi: integer;
  Tmp: TNNetTokenDecodeResult;
begin
  BeamsHi := High(Beams);
  for I := 1 to BeamsHi do
  begin
    Tmp := Beams[I];
    J := I - 1;
    while (J >= 0) and (Beams[J].Score < Tmp.Score) do
    begin
      Beams[J + 1] := Beams[J];
      Dec(J);
    end;
    Beams[J + 1] := Tmp;
  end;
end;

function DecodeSeq2SeqBeamSearchAll(EncoderNet, DecoderNet: TNNet;
  const SourceTokens: array of integer;
  StartTokenId, EOSTokenId, MaxNewTokens: integer;
  BeamWidth: integer; LengthPenalty: TNeuralFloat): TNNetTokenDecodeResultArray;
var
  EncStates: TNNetLayer;
  EncToks, DecToks: TNNetVolume;
  Logits: TNNetVolume;          // the decoder's own output volume (not owned)
  LogProbs: array of TNeuralFloat;
  Live: TNNetTokenDecodeResultArray;     // still-growing beams
  Finished: TNNetTokenDecodeResultArray; // beams that emitted EOSTokenId
  NewLive: TNNetTokenDecodeResultArray;  // next frontier, built from survivors
  Cand: TBeamCandidateArray;             // expansion candidates per step
  PCand: PBeamCandidate;
  NewBeam: TNNetTokenDecodeResult;
  EncSeqLen, DecSeqLen, VocabSize, EffMaxNew: integer;
  EncSeqLenM1, DecSeqLenM1, VocabSizeM1, LiveHi: integer;
  Step, B, I, T, Pos, PrevLen, CandCount: integer;
  KeepCount, MaxKeepIdx, ParentIdx, ParentLen: integer;
  ParentToks: TNeuralIntegerArray;
  LogitsRowPtr, LogProbsPtr: TNeuralFloatArrPtr;
  MaxLogit, SumExp, CutScore, InvDenExt, NewSumLP: TNeuralFloat;
  LnSumExp, LnTiny, LP: TNeuralFloat;
  AllDominated: boolean;
  BSumLP: TNeuralFloat;
  BToks: TNeuralIntegerArray;
begin
  SetLength(Result, 0);
  if MaxNewTokens < 1 then exit;
  if BeamWidth < 1 then BeamWidth := 1;
  EncSeqLen := EncoderNet.GetFirstLayer().Output.Size;
  if Length(SourceTokens) <> EncSeqLen then
    raise EArgumentException.Create('DecodeSeq2SeqBeamSearchAll: ' +
      IntToStr(Length(SourceTokens)) + ' source tokens but the encoder was ' +
      'built at EncSeqLen ' + IntToStr(EncSeqLen) + '.');
  EncStates := Seq2SeqEncoderStatesInput(DecoderNet);
  if EncoderNet.GetLastLayer().Output.Size <> EncStates.Output.Size then
    raise EArgumentException.Create('DecodeSeq2SeqBeamSearchAll: encoder ' +
      'output size ' + IntToStr(EncoderNet.GetLastLayer().Output.Size) +
      ' does not match the decoder''s encoder-states input size ' +
      IntToStr(EncStates.Output.Size) + ' (EncSeqLen/d_model mismatch?).');
  DecSeqLen := DecoderNet.GetFirstLayer().Output.Size;
  Logits := DecoderNet.GetLastLayer().Output;
  VocabSize := Logits.Depth;
  EncSeqLenM1 := EncSeqLen - 1;
  DecSeqLenM1 := DecSeqLen - 1;
  VocabSizeM1 := VocabSize - 1;
  // Build-time decoder capacity: a beam with G generated tokens re-forwards
  // a (1 + G)-token prefix, so generation caps at DecSeqLen tokens - the
  // same stopping rule as DecodeSeq2SeqGreedy's "CurLen >= DecSeqLen" break.
  EffMaxNew := MaxNewTokens;
  if EffMaxNew > DecSeqLen then EffMaxNew := DecSeqLen;
  SetLength(LogProbs, VocabSize);
  EncToks := TNNetVolume.Create(EncSeqLen, 1, 1);
  DecToks := TNNetVolume.Create(DecSeqLen, 1, 1);
  try
    // (1) Encode the source ONCE and cache the hidden states in the
    // decoder's second input - constant across all beams and steps.
    for Pos := 0 to EncSeqLenM1 do EncToks.FData[Pos] := SourceTokens[Pos];
    EncoderNet.Compute(EncToks);
    EncStates.Output.Copy(EncoderNet.GetLastLayer().Output);

    // (2) Candidate loop. Every live beam at step S carries S-1 generated
    // tokens, so the whole live front shares one prefix length per step.
    SetLength(Live, 1);
    SetLength(Live[0].Tokens, 0);
    Live[0].SumLogProb := 0;
    Live[0].Score := 0;
    Live[0].Finished := False;
    SetLength(Finished, 0);
    // #5: the SafeLogProb floor Ln(csTinyProb) is a constant across every beam
    // and step - compute it once, not per beam per step.
    LnTiny := SafeLogProb(0);
    // #5/#11: the StartTokenId padding is invariant and position 0 is always
    // StartTokenId; the shared prefix length only grows. Fill the whole row
    // ONCE, then each beam rewrites only its [1..PrevLen] prefix slots below.
    DecToks.Fill(StartTokenId);
    // #17: the live frontier never exceeds BeamWidth beams and each yields at
    // most VocabSize candidates, so this is the pool's capacity for EVERY step.
    // Allocate it once here and carry a fill count; never resize inside a step.
    SetLength(Cand, BeamWidth * VocabSize);

    for Step := 1 to EffMaxNew do
    begin
      if Length(Live) = 0 then Break;

      // Early stop (same idiom as DecodeBeamSearchAll): once BeamWidth
      // finished beams exist and no live beam outscores the BeamWidth-th
      // finished one, stop growing. A growing beam's sum-log-prob only
      // decreases, so its current score is used as the prune bound.
      if Length(Finished) >= BeamWidth then
      begin
        SortTokenBeamsByScore(Finished);
        CutScore := Finished[BeamWidth - 1].Score;
        AllDominated := True;
        LiveHi := High(Live);
        for B := 0 to LiveHi do
          if Live[B].Score > CutScore then AllDominated := False;
        if AllDominated then Break;
      end;

      // Expand every live beam by every vocabulary token.
      CandCount := 0;
      PCand := @Cand[0];
      LiveHi := High(Live);
      for B := 0 to LiveHi do
      begin
        // #11: Live[B] fields are invariant across the vocab (T) loop - hoist.
        // BToks references the same dynarray (refcount), not a copy.
        BToks := Live[B].Tokens;
        BSumLP := Live[B].SumLogProb;
        PrevLen := Length(BToks); // = Step - 1
        // StartTokenId + generated prefix, padded with StartTokenId: causal
        // self-attention makes the padding invisible to row PrevLen (same
        // re-forward convention as DecodeSeq2SeqSampled).
        // DecToks was Fill(StartTokenId)'d once; positions past the prefix stay
        // StartTokenId, so only the [1..PrevLen] prefix needs (re)writing here.
        for Pos := 1 to PrevLen do
          DecToks.FData[Pos] := BToks[Pos - 1];
        DecoderNet.Compute(DecToks);
        // Stable softmax of the logits row at the last prefix position,
        // then SafeLogProb - the log image of the greedy/sampled row.
        // #12/#18: bind the row base once, then take the row max and the
        // exp-sum with the vectorized primitives. The exp values land in
        // LogProbs, which the log-space rewrite below overwrites in place.
        LogitsRowPtr := TNeuralFloatArrPtr(@Logits.FData[PrevLen * VocabSize]);
        LogProbsPtr := TNeuralFloatArrPtr(@LogProbs[0]);
        MaxLogit := TNNetVolume.MaxValue(LogitsRowPtr, VocabSize);
        SumExp := TNNetVolume.ExpShiftSum(LogProbsPtr, LogitsRowPtr, MaxLogit,
          VocabSize);
        if SumExp <= 0 then SumExp := 1.0;
        // Rule #14: log(exp(x)/SumExp) = x - Ln(SumExp), so collapse the per-vocab
        // NeuralExp + divide + Ln (SafeLogProb) to a single subtraction. Ln(SumExp)
        // is computed once per beam-step; the SafeLogProb floor is preserved by
        // clamping to Ln(csTinyProb) (obtained exactly as SafeLogProb(0)).
        LnSumExp := Ln(SumExp);
        for T := 0 to VocabSizeM1 do
        begin
          LP := LogitsRowPtr^[T] - MaxLogit - LnSumExp;
          if LP < LnTiny then LP := LnTiny;
          LogProbs[T] := LP;
        end;
        // PrevLen is fixed across the vocab loop, so the length-penalty
        // denominator (a Power call) is invariant - compute its reciprocal once.
        InvDenExt := 1.0 / LengthPenaltyDenominator(PrevLen + 1, LengthPenalty);
        for T := 0 to VocabSizeM1 do
        begin
          NewSumLP := BSumLP + LogProbs[T];
          if T = EOSTokenId then
          begin
            // One allocation instead of Copy(PrevLen)+SetLength(PrevLen+1)'s two
            // (rule #4/#17): size once, then Move the prefix in.
            SetLength(NewBeam.Tokens, PrevLen + 1);
            if PrevLen > 0 then
              Move(BToks[0], NewBeam.Tokens[0], PrevLen * csIntegerSize);
            NewBeam.Tokens[PrevLen] := T; // EOS included, like greedy
            NewBeam.SumLogProb := NewSumLP;
            NewBeam.Finished := True;
            NewBeam.Score := NewSumLP * InvDenExt;
            SetLength(Finished, Length(Finished) + 1);
            Finished[High(Finished)] := NewBeam;
            NewBeam.Tokens := nil;
          end
          else
          begin
            // #17: no per-candidate token array here - the prefix is copied
            // below, for survivors only.
            PCand^.SumLogProb := NewSumLP;
            PCand^.Score := NewSumLP * InvDenExt;
            PCand^.ParentIdx := B;
            PCand^.LastToken := T;
            Inc(PCand);
            Inc(CandCount);
          end;
        end;
      end;

      // Re-prune the survivors to the top BeamWidth by penalised score.
      KeepCount := BeamWidth;
      if KeepCount > CandCount then KeepCount := CandCount;
      SelectTopBeamCandidates(Cand, CandCount, KeepCount);
      SetLength(NewLive, KeepCount);
      MaxKeepIdx := KeepCount - 1;
      for I := 0 to MaxKeepIdx do
      begin
        ParentIdx := Cand[I].ParentIdx;
        ParentToks := Live[ParentIdx].Tokens;
        ParentLen := Length(ParentToks);
        SetLength(NewLive[I].Tokens, ParentLen + 1);
        if ParentLen > 0 then
          Move(ParentToks[0], NewLive[I].Tokens[0], ParentLen * csIntegerSize);
        NewLive[I].Tokens[ParentLen] := Cand[I].LastToken;
        NewLive[I].SumLogProb := Cand[I].SumLogProb;
        NewLive[I].Score := Cand[I].Score;
        NewLive[I].Finished := False;
      end;
      Live := NewLive;
      NewLive := nil;
    end;

    // Merge remaining live beams into the pool (MaxNewTokens/capacity hit).
    LiveHi := High(Live);
    for B := 0 to LiveHi do
    begin
      SetLength(Finished, Length(Finished) + 1);
      Finished[High(Finished)] := Live[B];
    end;
    SortTokenBeamsByScore(Finished);
    Result := Finished;
  finally
    DecToks.Free;
    EncToks.Free;
  end;
end;

function DecodeSeq2SeqBeamSearch(EncoderNet, DecoderNet: TNNet;
  const SourceTokens: array of integer;
  StartTokenId, EOSTokenId, MaxNewTokens: integer;
  BeamWidth: integer; LengthPenalty: TNeuralFloat): TNeuralIntegerArray;
var
  All: TNNetTokenDecodeResultArray;
begin
  All := DecodeSeq2SeqBeamSearchAll(EncoderNet, DecoderNet, SourceTokens,
    StartTokenId, EOSTokenId, MaxNewTokens, BeamWidth, LengthPenalty);
  if Length(All) > 0
  then Result := Copy(All[0].Tokens, 0, Length(All[0].Tokens))
  else SetLength(Result, 0);
end;

// ---------------------------------------------------------------------------
// Needle-in-a-haystack harness implementation.

// Insert NeedleFact into Filler at depth DepthFraction (0..1), snapped to the
// nearest space so a word is never sliced mid-token. Depth 0 prepends, depth 1
// appends.
function NeedleSpliceAt(const Filler, NeedleFact: string;
  DepthFraction: TNeuralFloat): string;
var
  Len, SplicePos, PadLen, FactLen, TailLen, OutPos: integer;
begin
  Len := Length(Filler);
  if DepthFraction < 0 then DepthFraction := 0;
  if DepthFraction > 1 then DepthFraction := 1;
  SplicePos := Round(DepthFraction * Len);
  if SplicePos < 0 then SplicePos := 0;
  if SplicePos > Len then SplicePos := Len;
  // Snap forward to the next space so we splice on a word boundary.
  while (SplicePos > 0) and (SplicePos < Len) and
    (Filler[SplicePos] <> ' ') do Inc(SplicePos);
  // #23: size the result once and fill it with Moves. The head keeps a
  // separating space only when it does not already end in one.
  PadLen := 0;
  if (SplicePos > 0) and (Filler[SplicePos] <> ' ') then PadLen := 1;
  FactLen := Length(NeedleFact);
  TailLen := Len - SplicePos;
  SetLength(Result, SplicePos + PadLen + FactLen + 1 + TailLen);
  OutPos := 0;
  if SplicePos > 0 then
  begin
    Move(Filler[1], Result[1], SplicePos);
    OutPos := SplicePos;
  end;
  if PadLen = 1 then
  begin
    Result[OutPos + 1] := ' ';
    Inc(OutPos);
  end;
  if FactLen > 0 then
  begin
    Move(NeedleFact[1], Result[OutPos + 1], FactLen);
    Inc(OutPos, FactLen);
  end;
  Result[OutPos + 1] := ' ';
  Inc(OutPos);
  if TailLen > 0 then Move(Filler[SplicePos + 1], Result[OutPos + 1], TailLen);
end;

function NeedleInHaystackReport(
  const ContextLengths: array of integer;
  const DepthFractions: array of TNeuralFloat;
  const NeedleFact, NeedleAnswer, Question: string;
  Filler: TNeedleFillerCallback;
  Generate: TNeedleGenerateCallback;
  Data: Pointer): TNeedleInHaystackResult;
var
  d, c: integer;
  DepthFractionsHi, ContextLengthsHi: integer;
  FillerText, Haystack, Prompt, Output, AnswerLow: string;
  Cell: TNeedleCell;
  S: TStringList;
  Line: string;
begin
  DepthFractionsHi := High(DepthFractions);
  ContextLengthsHi := High(ContextLengths);
  SetLength(Result.DepthFractions, Length(DepthFractions));
  for d := 0 to DepthFractionsHi do Result.DepthFractions[d] := DepthFractions[d];
  SetLength(Result.ContextLengths, Length(ContextLengths));
  for c := 0 to ContextLengthsHi do Result.ContextLengths[c] := ContextLengths[c];

  SetLength(Result.Cells, Length(DepthFractions), Length(ContextLengths));
  Result.HitCount := 0;
  Result.TotalCount := 0;
  AnswerLow := LowerCase(NeedleAnswer);

  for d := 0 to DepthFractionsHi do
    for c := 0 to ContextLengthsHi do
    begin
      FillerText := Filler(ContextLengths[c], Data);
      Haystack := NeedleSpliceAt(FillerText, NeedleFact, DepthFractions[d]);
      Prompt := Haystack + ' ' + Question;
      Output := Generate(Prompt, Data);

      Cell.ContextLen := ContextLengths[c];
      Cell.DepthFraction := DepthFractions[d];
      Cell.Prompt := Prompt;
      Cell.Output := Output;
      Cell.Hit := (AnswerLow <> '') and (Pos(AnswerLow, LowerCase(Output)) > 0);
      Result.Cells[d][c] := Cell;

      Inc(Result.TotalCount);
      if Cell.Hit then Inc(Result.HitCount);
    end;

  if Result.TotalCount > 0
  then Result.Accuracy := Result.HitCount / Result.TotalCount
  else Result.Accuracy := 0;

  // Render the grid: rows = depth %, cols = context length.
  S := TStringList.Create;
  try
    S.Add('Needle-in-a-Haystack retrieval grid (. = miss, X = hit)');
    Line := 'depth\len ';
    for c := 0 to ContextLengthsHi do
      Line := Line + Format('%7d', [ContextLengths[c]]);
    S.Add(Line);
    for d := 0 to DepthFractionsHi do
    begin
      Line := Format('%7.0f%% ', [DepthFractions[d] * 100]);
      for c := 0 to ContextLengthsHi do
        if Result.Cells[d][c].Hit
        then Line := Line + '      X'
        else Line := Line + '      .';
      S.Add(Line);
    end;
    S.Add(Format('Overall: %d/%d retrieved (%.1f%% accuracy)',
      [Result.HitCount, Result.TotalCount, Result.Accuracy * 100]));
    Result.Report := S.Text;
  finally
    S.Free;
  end;
end;

type
  // Carries the TNNet and MaxLen through the convenience overload's callbacks.
  TNeedleGreedyContext = record
    NN: TNNet;
    MaxLen: integer;
  end;
  PNeedleGreedyContext = ^TNeedleGreedyContext;

function NeedleLoremFiller(CharCount: integer; Data: Pointer): string;
const
  cLorem = 'the quick brown fox jumps over the lazy dog while a calm river ' +
           'flows past green hills and a small village sleeps under stars ';
var
  LoremLen, ChunkLen, OutPos: integer;
begin
  Result := '';
  if CharCount < 1 then exit;
  // #23: one allocation and repeated Moves instead of a quadratic append
  // chain that is then truncated.
  LoremLen := Length(cLorem);
  SetLength(Result, CharCount);
  OutPos := 0;
  while OutPos < CharCount do
  begin
    ChunkLen := LoremLen;
    if OutPos + ChunkLen > CharCount then ChunkLen := CharCount - OutPos;
    Move(cLorem[1], Result[OutPos + 1], ChunkLen);
    Inc(OutPos, ChunkLen);
  end;
end;

function NeedleGreedyGenerate(const Prompt: string; Data: Pointer): string;
var
  Ctx: PNeedleGreedyContext;
begin
  Ctx := PNeedleGreedyContext(Data);
  Result := DecodeGreedy(Ctx^.NN, Prompt, Ctx^.MaxLen).Text;
end;

function NeedleInHaystackReport(NN: TNNet;
  const ContextLengths: array of integer;
  const DepthFractions: array of TNeuralFloat;
  const NeedleFact, NeedleAnswer, Question: string;
  MaxLen: integer): TNeedleInHaystackResult;
var
  Ctx: TNeedleGreedyContext;
begin
  Ctx.NN := NN;
  Ctx.MaxLen := MaxLen;
  Result := NeedleInHaystackReport(ContextLengths, DepthFractions,
    NeedleFact, NeedleAnswer, Question,
    @NeedleLoremFiller, @NeedleGreedyGenerate, @Ctx);
end;

end.
