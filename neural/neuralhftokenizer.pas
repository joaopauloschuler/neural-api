(*
neuralhftokenizer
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

// neuralhftokenizer -- loads the HuggingFace single-file fast-tokenizer
// format (tokenizer.json) so the pretrained-checkpoint importers in
// neuralpretrained.pas (examples/GPT2Import, examples/LlamaImport) can take
// text prompts end to end instead of raw token ids.
//
// Supported (the three families the importers need):
//   * Byte-level BPE (GPT-2 / distilgpt2 / SmolLM2): the GPT-2
//     bytes-to-unicode alphabet, the GPT-2 pre-tokenization regex
//     ('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|
//      \s+(?!\S)|\s+) and ranked merges.
//   * Metaspace BPE with byte fallback (Llama / TinyLlama / Mistral): the
//     Prepend("▁") + Replace(" "->"▁") normalizer chain, whole-segment BPE
//     (no pre-tokenizer), <0xNN> byte-fallback tokens and the
//     Replace/ByteFallback/Fuse/Strip decoder chain. The Metaspace
//     PRE_TOKENIZER variant (Mistral-v0.x / legacy=false Llama exports:
//     replacement, prepend_scheme always/first/never, split) and the
//     Metaspace decoder are supported too. A LITERAL Split pre_tokenizer
//     ({"String": ...} pattern, behavior MergedWithPrevious /
//     MergedWithNext / Isolated / Removed) applies to the normalized text
//     on this path - the Gemma-3 / Gemma-4 / EmbeddingGemma-2 form
//     (Replace(" "->"▁") normalizer + Split(" ", MergedWithPrevious)).
//   * Split-regex byte-level BPE (Qwen2/Qwen3, Llama-3 style):
//     Sequence[Split(pattern, behavior=Isolated), ByteLevel(use_regex=
//     false)]. No regex engine is vendored -- the shipped pattern string
//     is matched verbatim against the known Qwen2 (\p{N}) and
//     Llama-3/cl100k (\p{N}{1,3}) pattern literals and dispatched to a
//     hand-written splitter; unknown patterns raise EHFTokenizerError.
//   * WordPiece (BERT / MiniLM / all-MiniLM-L6-v2): BertNormalizer
//     (clean_text, handle_chinese_chars, strip_accents, lowercase),
//     BertPreTokenizer (whitespace split + isolated punctuation), greedy
//     longest-match-first WordPiece with the "##" continuation prefix and
//     the WordPiece decoder (space join, "##" strip, cleanup). Strip-accents
//     covers Latin-1 Supplement and Latin Extended-A (cafe/naive/resume
//     class); marks on exotic scripts pass through -- same approximation
//     stance as the \p{L} tables below. Like the BPE families, special
//     tokens ([CLS]/[SEP]/...) are NEVER auto-injected: BERT-style callers
//     add them via TokenToId('[CLS]') / TokenToId('[SEP]') (see
//     BertTokenizeSentence in neuralpretrained.pas).
//
//   * Unigram (SentencePiece-Unigram: ALBERT / T5 / XLNet / DeBERTa-v3):
//     the `vocab` array of [piece, log_prob] pairs plus unk_id, Viterbi
//     maximum-log-probability segmentation over the vocab pieces, with a
//     single fused <unk> covering each run of characters no piece can
//     cover (HF behavior). Composes with the Metaspace pre_tokenizer /
//     decoder that these tokenizers ship with.
//
//   * Raw SentencePiece `.model` protobuf (LoadSentencePieceModel, also
//     auto-dispatched from LoadFromFile by the '.model' extension or a
//     non-'{' first byte): the ModelProto wire format is hand-decoded (no
//     vendored proto library) into the SAME Unigram structures as the
//     tokenizer.json-Unigram path -- pieces (text, score, type) + the
//     trainer_spec unk/bos/eos ids -- and the SentencePiece Metaspace
//     convention is wired so Encode/Decode behave identically. This is what
//     T5 / ALBERT / XLNet / DeBERTa-v3 / mBART(-Unigram) checkpoints ship
//     when they carry NO tokenizer.json. Both UNIGRAM and BPE model_types are
//     read; a WORD/CHAR ModelProto raises EHFTokenizerError. A BPE .model
//     stores only scored pieces (no merge list), so the merges are
//     reconstructed from the pieces (ReconstructBPEMerges, matching HF's
//     generate_merges) and routed through the metaspace byte-level-BPE path --
//     this covers the NLLB / mBART-BPE / DeBERTa-v3 sentencepiece.bpe.model
//     exports. The SentencePiece precompiled_charsmap (an opaque per-model
//     normalization trie, usually NFKC-derived) is NOT parsed/applied here; a
//     tokenizer.json that declares a standard NFKC/NFKD normalizer IS applied
//     in full (see UnicodeNormalize).
//
// NOT supported (raises EHFTokenizerError with a clear message):
//   * model.type <> "BPE"/"WordPiece"/"Unigram".
//   * A raw SentencePiece .model whose trainer_spec.model_type is WORD / CHAR
//     (only UNIGRAM and BPE are read from the protobuf -- use tokenizer.json
//     for WORD/CHAR).
//
// Unicode \p{L} / \p{N} / \p{M} classification for the pre-tokenization
// regexes uses EXACT general-category range tables (Unicode 15.0,
// neuralunicodeclasses.inc, auto-generated by
// tools/gen_unicode_class_tables.py) with a binary search per non-ASCII
// codepoint -- validated by real-vocab fuzzing against HF `tokenizers`
// on the Qwen3.6-27B tokenizer.
//
// Special/added tokens are matched verbatim in the input text (HF fast
// tokenizer behavior) and their ids are exposed (BosId/EosId/UnkId), but
// they are never auto-injected: Encode('hello') returns only content ids.
//
// TNeuralMarianTokenizer (below TNeuralHFTokenizer) is the exception: it
// reads the source.spm + vocab.json pair of the Marian / OPUS-MT translation
// checkpoints and appends the end-of-sentence id.
//
// BPE-dropout (Provilkov et al. 2020) is available on the byte-level / BPE
// merge loop via the DropoutProb property (default 0.0 = OFF = bit-identical
// eval; set during TRAINING only to subword-regularize).
//
// Parity with HF `tokenizers` is pinned by tests/TestNeuralHFTokenizer.pas
// against fixtures generated by tools/hf_tokenizer_fixture.py and
// tools/hf_unigram_fixture.py.

unit neuralhftokenizer;
{$include neuralnetwork.inc}
{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralgguf;

const
  // Names a JSON text that has no file in an error message.
  csJSONTextName = 'The JSON text';

type
  EHFTokenizerError = class(Exception);

  TNeuralAddedToken = record
    Content: string;
    Id: integer;
    Special: boolean;
    // Matched against the lowercased text (Content is lowercase), as HF
    // normalized added tokens on a lowercasing normalizer (CLIP).
    Normalized: boolean;
    // A GGUF USER_DEFINED piece: Special here, but text, not a control token.
    UserDefined: boolean;
  end;

  // A byte span of a text; Start is 1-based.
  TNeuralTextSpan = record Start, Len: integer; end;
  TNeuralTextSpanArray = array of TNeuralTextSpan;

  // One emitted token's char span in the ORIGINAL input text. Start is the
  // 1-based byte index of the first char of the token's surface text; Length
  // is the byte length. Copy(Text, Start, Length) slices the surface text
  // back. WordId is the 0-based index of the whitespace-split word the token
  // belongs to (subword -> word alignment, HF word_ids() equivalent), or -1
  // for a token with no surface text in the input (e.g. an added/special
  // token like [CLS]). The HF (start,end) convention is (Start-1, Start-1+Length).
  TNeuralTokenOffset = record
    Id: integer;
    Start: integer;   // 1-based byte offset into the input text
    Length: integer;  // byte length of the surface text (0 if none)
    WordId: integer;  // 0-based whitespace word index, or -1
  end;
  TNeuralTokenOffsetArray = array of TNeuralTokenOffset;

  // One BPE merge-table entry for the pair hash: a pointer to the
  // 'left'#1'right' key string owned by FMerges (its body is stable while the
  // list is untouched), the key length, and the merge rank.
  TNeuralHFMergeEntry = record
    Key: PAnsiChar;
    KeyLen: integer;
    Rank: integer;
  end;

  // A candidate adjacent pair of the heap merge loop of BPEWord: Key is
  // rank shl 32 + left symbol slot; the stamps are those of both symbols.
  TNeuralHFPairEntry = record
    Key: Int64;
    StampLeft, StampRight: integer;
  end;

  { TNeuralHFTokenizer }
  // Encoder/decoder for the HuggingFace tokenizer.json fast-tokenizer
  // format (byte-level BPE, metaspace/byte-fallback BPE and BERT
  // WordPiece).
  // Coded by Claude (AI).
  TNeuralHFTokenizer = class(TObject)
    private
      FVocab: TStringList;        // token -> id (Objects hold the id)
      FMerges: TStringList;       // left#1right -> rank (Objects hold rank)
      FIdToToken: array of string;
      FAddedTokens: array of TNeuralAddedToken;
      // Special ids Decode keeps even with SkipSpecialTokens (KeepOnDecode).
      FDecodeKeptIds: array of integer;
      // id -> index into FAddedTokens (-1 = not an added token), sized
      // MaxAddedId+1. Replaces the per-id linear scan on the detokenize path,
      // which the chat engine re-runs for the whole sequence per emitted token.
      // Built lazily (load-time cost only) and invalidated wherever
      // FAddedTokens is (re)written.
      FAddedIdToIndex: array of integer;
      // First-byte gate for the added-token scan: true exactly for the bytes
      // some added token starts with. Encode reads one array element per
      // input byte instead of scanning every added token -- the Llama-3
      // family carries 256+ reserved special tokens, so the scan is otherwise
      // 256 iterations PER INPUT BYTE. Built with (and invalidated by the
      // same flag as) FAddedIdToIndex.
      FAddedFirstByte: array[byte] of boolean;
      FAddedIdIndexBuilt: boolean;
      // Some added token is Normalized: Encode also scans a lowercased copy.
      FHasNormalizedAddedTokens: boolean;
      // Per FAddedTokens entry: a control token. Set only while
      // EncodeWithPlainSpans runs; nil otherwise.
      FIsControlToken: array of boolean;
      // model flags
      FByteFallback, FFuseUnk, FIgnoreMerges: boolean;
      FUnkId, FBosId, FEosId: integer;
      // Unigram (SentencePiece-Unigram: ALBERT/T5/XLNet/DeBERTa-v3) family
      FUnigram: boolean;          // model.type = Unigram
      FUniScore: array of double; // per-id piece log-prob (score), id-indexed
      FUniMinScore: double;       // min vocab score (unk penalty base)
      FUniMaxPieceChars: integer; // longest vocab piece in codepoints (Viterbi look-back bound)
      // WordPiece (BERT) family
      FWordPiece: boolean;        // model.type = WordPiece
      FWPPrefix: string;          // continuing_subword_prefix ('##')
      FWPMaxChars: integer;       // max_input_chars_per_word
      FBertLowercase: boolean;    // BertNormalizer lowercase
      FBertStripAccents: boolean; // BertNormalizer strip_accents (resolved)
      FBertCleanText: boolean;    // BertNormalizer clean_text
      FBertHandleChinese: boolean;// BertNormalizer handle_chinese_chars
      FDecWordPieceCleanup: boolean; // WordPiece decoder cleanup flag
      // CLIP (LoadCLIPVocabAndMerges, or the CLIP Split in a tokenizer.json):
      // CLIP split, byte-level alphabet, FEndOfWordSuffix on the last symbol.
      FClipPreTok: boolean;
      FEndOfWordSuffix: string;
      // pre-tokenizer / normalizer
      FByteLevel: boolean;        // ByteLevel pre-tokenizer present
      FAddPrefixSpace: boolean;
      // ByteLevel use_regex: when false a STANDALONE ByteLevel pre_tokenizer
      // does NOT apply the GPT-2 regex split -- the whole segment is one
      // chunk fed straight to the byte-level alphabet. (Inside a
      // Sequence[Split, ByteLevel] the upstream Split already did the
      // splitting, so ByteLevel always has use_regex=false there.) Default
      // true = legacy GPT-2 behavior.
      FByteLevelUseRegex: boolean;
      // Split pre-tokenizer (Qwen2 / Llama-3 cl100k-style pattern)
      FSplitPreTok: boolean;
      // 1 (Qwen2 and Nemotron-H \p{N}) or 3 (cl100k and o200k \p{N}{1,3})
      FSplitDigitsMax: integer;
      // Qwen3.5/3.6 variant of the Qwen2 pattern: letter runs are
      // [\p{L}\p{M}]+ (combining marks JOIN the run) and the punct class
      // excludes \p{M}. False = the legacy \p{L}-only classes.
      FSplitMarksJoin: boolean;
      // DeepSeek-V2/V3 multi-Split+Digits pre-tokenizer (a distinct splitter
      // from the cl100k family -- see SplitDeepSeekPieces).
      FDeepSeekPreTok: boolean;
      // o200k_base / GPT-4o-family Split pattern (case-aware letter runs --
      // see SplitO200kPieces).
      FO200kPreTok: boolean;
      // The o200k letter runs take a contraction suffix (Nemotron-H: false).
      FO200kContractions: boolean;
      // Digits pre-tokenizer BEFORE ByteLevel (StarCoder2/SantaCoder:
      // Sequence[Digits, ByteLevel]): numeric codepoints are isolated on the
      // RAW text ahead of the GPT-2 regex split. individual_digits=true ->
      // every numeric codepoint is its own piece.
      FDigitsPreTok: boolean;
      FDigitsIndividual: boolean;
      // Falcon-family 4-stage Sequence (Punctuation(Contiguous) -> ByteLevel
      // -> Digits(individual=false) -> Split three-ASCII-digits), detected
      // as a WHOLE and dispatched to SplitFalconMappedPieces: the digit
      // stages run on the byte-MAPPED text, unlike the generic Digits path.
      FFalconPreTok: boolean;
      // Metaspace pre-tokenizer (Llama-2 / Mistral SentencePiece-BPE)
      FMetaspacePreTok: boolean;
      FMSReplacement: string;     // usually U+2581
      FMSPrependScheme: string;   // 'always' | 'first' | 'never'
      FMSSplit: boolean;          // split before each replacement char
      // Split pre-tokenizer with a LITERAL pattern ({"String": ...}, not
      // {"Regex": ...}) on the metaspace/byte-fallback BPE path - the
      // Gemma-3 / Gemma-4 / EmbeddingGemma-2 tokenizer.json ships
      // Split(" ", MergedWithPrevious) behind a Replace(" " -> U+2581)
      // normalizer. '' = off. Behavior is one of MergedWithPrevious /
      // MergedWithNext / Isolated / Removed (invert=false only).
      FLiteralSplit: string;
      FLiteralSplitBehavior: string;
      // Unicode normalization form to apply to input before everything else.
      // '' = none; 'NFC'/'NFD' = real canonical normalization; 'NFKC'/'NFKD' =
      // real compatibility normalization (compat decompositions folded -- see
      // UnicodeNormalize).
      FNormUnicodeForm: string;
      FNormPrepend: string;       // Prepend normalizer content ('' = none)
      FNormReplaceFrom: array of string; // Replace normalizers, in order
      FNormReplaceTo: array of string;
      // decoder
      FDecReplaceFrom: array of string;  // decoder Replace rules, in order
      FDecReplaceTo: array of string;
      FDecStripLeft: integer;     // decoder Strip(' ', start, 0)
      // GPT-2 bytes<->unicode table
      FByteToCP: array[0..255] of cardinal;
      // The same table already UTF-8 encoded: the byte-level alphabet symbol
      // for each input byte. A lookup is a refcount copy, where
      // CodePointToUTF8(FByteToCP[b]) allocated a fresh string per byte.
      FByteToStr: array[0..255] of string;
      FCPToByte: array[0..$143] of integer;
      // SentencePiece '<0xNN>' byte-piece ids (or -1 if absent), indexed by
      // byte value 0..255. Built once per load (immutable vocab) so the unk
      // byte-fallback path needs no per-byte string build + VocabFind.
      FBytePieceId: array[0..255] of integer;
      FBytePieceTableBuilt: boolean;
      FKeysMangled: boolean;
      // BPE-dropout (Provilkov et al. 2020): probability of skipping each
      // otherwise-applicable merge during TRAINING tokenization, so the model
      // sees alternative subword segmentations of the same text. Default 0.0
      // = OFF = bit-identical to deterministic eval/inference tokenization.
      FDropoutProb: TNeuralFloat;
      // Scratch merge-rank cache for BPEWord: one entry per adjacent symbol
      // pair of the word being merged. Grown lazily and reused across words,
      // so the merge loop itself never allocates.
      FBPERanks: array of integer;
      // Reusable symbol list for the per-word BPE merge loop. BPEWord mutates
      // its symbol list, so this is cleared and refilled per word and is never
      // live at two places at once -- every encode branch below fills it,
      // BPEs it, and is done with it before the next word.
      FSymbolBuf: TStringList;
      // Heap merge loop of BPEWordHeap: symbols in their original slots,
      // linked by FBPEPrev/FBPENext (-1 ends); FBPEStamp changes on every
      // change of a symbol (-1 once merged away). Reused across words.
      FBPEHeapMinSymbols: integer;
      FBPESym: array of string;
      FBPEPrev, FBPENext, FBPEStamp: array of integer;
      FBPEHeap: array of TNeuralHFPairEntry;
      // Open-addressed hash over FMerges, keyed on the SAME 'left'#1'right'
      // byte sequence the sorted-list Find() matched -- but probed straight
      // from the two symbols, so a rank lookup neither builds the temporary
      // key string nor walks a 17-deep binary search. Slots hold the
      // FMergeEntry index + 1; 0 is an empty slot.
      FMergeEntry: array of TNeuralHFMergeEntry;
      FMergeHash: array of integer;
      FMergeHashMask: integer;
      FMergeHashBuilt: boolean;
      procedure BuildMergeHash();
      procedure DetectKeyMangling();
      function FixJSONKey(const Key: string): string;
      procedure BuildByteTable();
      procedure BuildBytePieceTable();
      procedure ClearState();
      function VocabFind(const Token: string): integer; // id or -1
      function MergeRank(const A, B: string): integer;  // rank or MaxInt
      procedure BPEWord(const Symbols: TStringList; Ids: TIntegerList);
      // Deterministic BPEWord merges through a min-heap of (rank, left slot):
      // O(n log n) for n symbols; same ids as the rescan loop of BPEWord.
      procedure BPEWordHeap(const Symbols: TStringList; Ids: TIntegerList);
      // Reconstructs FMerges from BPE-.model pieces (HF generate_merges).
      // PieceScoreV non-empty: a higher merged-piece score ranks first.
      procedure ReconstructBPEMerges(const PieceTextV: array of string;
        APieceCount: integer; const PieceScoreV: array of double);
      procedure UnigramWord(const PieceText: string; Ids: TIntegerList);
      procedure EmitTokenOrFallback(const Symbol: string; Ids: TIntegerList);
      // For a control token that merges spelled out of plain text: emits its
      // codepoints one by one. False for a single codepoint. Apart from
      // EmitTokenOrFallback, whose hot path then has no managed temporary.
      function EmitCodePoints(const Symbol: string; Ids: TIntegerList): boolean;
      function BertNormalize(const Segment: string): string;
      procedure BertPieces(const Segment: string; Pieces: TStringList);
      procedure WordPieceWord(const WordText: string; Ids: TIntegerList);
      procedure EncodeSegment(const Segment: string; Ids: TIntegerList;
        IsFirstSegment: boolean);
      procedure ByteLevelPieces(const Segment: string; Pieces: TStringList);
      procedure SplitClipPieces(const Segment: string; Pieces: TStringList);
      // Fills FVocab / FIdToToken from a BPE vocab object (token -> id).
      procedure LoadBPEVocabObject(VocabObj: TJSONObject;
        ShieldedKeys: TStringList);
      // ClearState, then LoadBPEVocabObject from a vocab.json file.
      procedure LoadBPEVocabFile(const VocabFile: string);
      procedure SplitCl100kPieces(const Segment: string;
        Pieces: TStringList);
      procedure SplitDeepSeekPieces(const Segment: string;
        Pieces: TStringList);
      procedure SplitO200kPieces(const Segment: string;
        Pieces: TStringList);
      procedure SplitDigitsPieces(const Segment: string;
        IndividualDigits: boolean; Pieces: TStringList);
      procedure SplitFalconMappedPieces(const Segment: string;
        Pieces: TStringList);
      procedure MapPieceToByteLevel(const Piece: string;
        Symbols: TStringList);
      // Longest added token at Position; Normalized ones match in LowerText.
      // A control token that touches PlainSpan (Len 0 = none) does not match.
      function FindAddedToken(const Text, LowerText: string; Position: integer;
        const PlainSpan: TNeuralTextSpan; out TokenIndex: integer): boolean;
      // True for a control token while EncodeWithPlainSpans runs.
      function IsBlockedControlId(Id: integer): boolean;
      procedure EncodeText(const Text: string;
        const PlainSpans: TNeuralTextSpanArray; Ids: TIntegerList);
      function IsAddedTokenId(Id: integer; out TokenIndex: integer): boolean;
      procedure BuildAddedIdIndex();
      // Sets the fields of the regex Split pre-tokenizer whose tokenizer.json
      // pattern is Pattern; raises EHFTokenizerError for any other pattern.
      procedure ApplySplitPattern(const Pattern: string);
      // Sets the byte-level pre-tokenizer fields for a GGUF tokenizer.ggml.pre
      // value ('' = key absent); raises EHFTokenizerError for any other value.
      procedure ApplyGGUFPreTokenizerName(const PreName: string);
      // The tokenizer.ggml.pre value that ApplyGGUFPreTokenizerName maps back
      // onto this byte-level tokenizer's fields, or '' when there is none.
      function GGUFPreTokenizerName(): string;
    protected
      // The id UnigramWord emits for one fused run of characters no piece
      // covers; SurfaceText is that run.
      function UnknownSpanId(const SurfaceText: string): integer; virtual;
    public
      constructor Create();
      destructor Destroy(); override;

      // Loads a HuggingFace tokenizer.json file. A path ending in '.model'
      // (or whose first byte is not '{') is dispatched to the raw
      // SentencePiece ModelProto reader (LoadSentencePieceModel).
      procedure LoadFromFile(const FileName: string);

      // Loads a raw SentencePiece `.model` (sentencepiece.bpe.model /
      // spm.model / tokenizer.model) ModelProto protobuf, as shipped by
      // T5 / ALBERT / XLNet / DeBERTa-v3 / mBART(-Unigram) checkpoints that
      // carry no tokenizer.json. Only the UNIGRAM model_type is supported
      // (the Viterbi path); a BPE/WORD/CHAR ModelProto raises
      // EHFTokenizerError ("use tokenizer.json"). The pieces (text, score,
      // type) populate the SAME internal Unigram structures the
      // tokenizer.json-Unigram path uses, and the SentencePiece Metaspace
      // convention (add_dummy_prefix -> prepend U+2581, space -> U+2581) is
      // wired so Encode/Decode behave identically. The SentencePiece
      // precompiled_charsmap (opaque per-model normalization trie) is NOT
      // parsed/applied here; a standard NFKC/NFKD normalizer declared in a
      // tokenizer.json IS applied in full (see UnicodeNormalize).
      procedure LoadSentencePieceModel(const FileName: string);

      // Loads a CLIP tokenizer from its slow-tokenizer files (the tokenizer/
      // folder of Stable Diffusion 1.x/2.x); LoadFromFile reads tokenizer.json.
      procedure LoadCLIPVocabAndMerges(const VocabFile, MergesFile: string);
      // TokenIds := (count,1,1) CLIP text input <bos> Text <eos>, filled with eos up to
      // MinTokenCount. Result: the count without the filling; a long Text is not cut.
      function EncodeCLIPText(const Text: string; TokenIds: TNNetVolume;
        MinTokenCount: integer = 0): integer;

      // Loads the tokenizer straight from the tokenizer.ggml.* metadata of a
      // .gguf checkpoint, so a single .gguf file is self-contained for
      // generation (no sidecar tokenizer.json / .model needed). Opens the
      // file through TNNetGGUFReader, reads tokenizer.ggml.model and the
      // tokens / scores / token_type (and, for gpt2, merges) arrays, and
      // populates the SAME internal structures the tokenizer.json / .model
      // loaders use, so Encode/Decode behave identically.
      //   * tokenizer.ggml.model = "llama" -> SentencePiece BPE (merges from
      //     ReconstructBPEMerges, no split at U+2581); "t5" -> Unigram
      //     (Viterbi). Both: U+2581 for space, <0xNN> byte fallback,
      //     tokenizer.ggml.add_space_prefix false (absent: false for a Gemma
      //     general.architecture, true otherwise) -> no prepended U+2581,
      //     special pieces (token_type CONTROL/UNKNOWN/USER_DEFINED) exposed
      //     as added tokens.
      //   * tokenizer.ggml.model = "gpt2"   -> byte-level BPE: tokens + the
      //     tokenizer.ggml.merges array fed into the BPE path with the GPT-2
      //     bytes<->unicode table and the pre-tokenizer tokenizer.ggml.pre
      //     names; USER_DEFINED pieces become non-special added tokens.
      //   * "bert" / "no_vocab" (and any other value) raise EHFTokenizerError
      //     (deferred). Special-token ids come from
      //     tokenizer.ggml.{bos,eos,unknown,padding}_token_id when present.
      procedure LoadFromGGUF(const FileName: string);

      // Emits this tokenizer's vocabulary as a GGUF tokenizer.ggml.* metadata
      // block on an open TNNetGGUFWriter, the exact inverse of LoadFromGGUF.
      // Writes tokenizer.ggml.model ("gpt2" for byte-level BPE, "t5" for
      // Unigram, "llama" for BPE with scores and the U+2581 Prepend + Replace
      // normalizer), the id-indexed .tokens / .scores / .token_type arrays,
      // .add_space_prefix ("t5" / "llama"), the .merges and .pre values
      // (byte-level BPE only), and
      // the scalar bos/eos/unknown token ids when present. The caller adds the
      // rest of the file (general.* metadata + tensors) and calls SaveToFile.
      // Raises EHFTokenizerError for the WordPiece path (no GGUF "bert" model
      // support yet) - mirrors LoadFromGGUF's supported-model set.
      procedure SaveTokenizerToGGUF(Writer: TNNetGGUFWriter);

      // Text -> token ids. Special tokens are matched if present verbatim
      // in the text but never auto-injected.
      procedure Encode(const Text: string; Ids: TIntegerList); overload;
      function Encode(const Text: string): TNeuralIntegerArray; overload;
      // Encode, but no control token comes from the bytes of PlainSpans
      // (ascending, disjoint). Control tokens: special ones and ControlTexts.
      function EncodeWithPlainSpans(const Text: string;
        const PlainSpans: TNeuralTextSpanArray;
        const ControlTexts: array of string): TNeuralIntegerArray;
      function HasAddedToken(const Content: string): boolean;

      // Encode + offset mapping (HF return_offsets_mapping + word_ids
      // equivalent). Returns one TNeuralTokenOffset per emitted token id with
      // the (Start,Length) byte span in Text and the whitespace word index.
      // Alignment is byte-exact: each non-special token's decoded surface bytes
      // are consumed, byte for byte, against the original text from a running
      // cursor (NOT a post-hoc whole-surface search), so byte-fallback
      // fragments and metaspace/leading-space tokens that the old heuristic
      // left unmapped now all get a span. A multi-byte UTF-8 char split across
      // several <0xNN> byte tokens yields a per-byte span on each fragment
      // (each points at its byte sub-range of that same source char). Synthetic
      // prepended spaces (add_dummy_prefix / AddPrefixSpace) are dropped.
      // Added/special tokens and a true unk with no source bytes keep
      // Start=0/Length=0/WordId=-1. Works for the byte-level BPE, metaspace
      // BPE, byte-fallback Unigram and WordPiece paths.
      function EncodeWithOffsets(const Text: string): TNeuralTokenOffsetArray;

      // Token ids -> text. SkipSpecialTokens drops added special tokens
      // (BOS/EOS/...) from the output, like HF decode(skip_special_tokens).
      function Decode(const Ids: array of integer;
        SkipSpecialTokens: boolean = true): string; overload;
      function Decode(Ids: TIntegerList;
        SkipSpecialTokens: boolean = true): string; overload;
      // Decodes only the first Count ids of Ids, for callers that grow their
      // id array with spare capacity instead of resizing it per token.
      function DecodeCount(const Ids: array of integer; Count: integer;
        SkipSpecialTokens: boolean = true): string;
      function DecodeToken(Id: integer): string;
      // True when Decode is an exact left-to-right concatenation of the
      // per-id pieces, so Decode(A + B) = Decode(A) + Decode(B). That holds
      // for every model except WordPiece (which space-joins and runs a
      // whole-string punctuation cleanup) and for decoders that strip leading
      // spaces at position 0 (which only applies to the first piece).
      // Streaming callers use it to detokenize one new id per step instead of
      // re-decoding the whole reply.
      function DecodeIsConcatenative(): boolean;

      // Unicode normalization of UTF-8 text. Compat=False: canonical (NFC if
      // Compose else NFD); Compat=True: compatibility (NFKC if Compose else
      // NFKD). Exposed for testing and reuse; the encode path applies the
      // normalizer declared in the tokenizer.json automatically.
      class function NormalizeUnicodeText(const Text: string;
        Compose: boolean; Compat: boolean = false): string;

      // TOKEN-HEALING vocab prefix scan (byte-level-BPE sibling of
      // neuraldecode's TStringListInt PrepareTokenHealing). Returns every
      // vocabulary id whose STORED SURFACE has Fragment as a prefix, after
      // mapping Fragment into the SAME surface space the vocab is stored in
      // (byte-level: each raw byte -> its GPT-2 byte-alphabet codepoint;
      // metaspace: spaces -> U+2581; WordPiece/plain: raw). So healing can
      // re-roll the boundary token to any vocab entry that EXTENDS the
      // trailing prompt fragment. Matching happens in surface space, so a
      // multi-byte UTF-8 fragment whose bytes map to several alphabet
      // codepoints still scans correctly. Added (special) tokens are not
      // included. Empty Fragment -> empty result.
      function PrefixScanVocab(const Fragment: string): TNeuralIntegerArray;
      // Maps a raw text Fragment into the storage surface space used by
      // PrefixScanVocab / FIdToToken (byte alphabet / metaspace / raw).
      // Exposed for callers that want to build the healing constraint
      // themselves; mirrors what DecodeToken inverts.
      function FragmentToSurface(const Fragment: string): string;

      function GetVocabSize(): integer;
      function TokenToId(const Token: string): integer; // -1 if absent
      function IdToToken(Id: integer): string;
      function AddedTokenCount(): integer;
      function GetAddedToken(Index: integer): TNeuralAddedToken;
      // Registers Content as a non-special added token (HF add_tokens) with the
      // next free id, returned; a CLIP tokenizer stores and matches it lowercased.
      function AddToken(const Content: string): integer;
      // Registers vocab entry Content as a special token, split out of the text
      // before BPE as HF special tokens are; returns its id (kept if added).
      function AddSpecialToken(const Content: string): integer;
      // Decode keeps special token Id in the text even when it skips the
      // other special tokens: delimiters a caller must still see, such as
      // Gemma 4's '<|channel>' / '<channel|>' around a thought, which the
      // chat template cuts from model history by their text.
      procedure KeepOnDecode(Id: integer);

      property UnkId: integer read FUnkId; // -1 if none
      property BosId: integer read FBosId; // -1 if none
      property EosId: integer read FEosId; // -1 if none
      property IsByteLevel: boolean read FByteLevel;
      property IsWordPiece: boolean read FWordPiece;
      property IsUnigram: boolean read FUnigram;
      // BPE-dropout merge-skip probability for the rank-based BPE merge loop.
      // 0.0 (default) = deterministic / OFF (bit-identical eval); set to e.g.
      // 0.1 during TRAINING only to subword-regularize. Uses the global RNG,
      // so reseed RandSeed for reproducible segmentations. No effect on the
      // WordPiece or Unigram paths (only the BPE merge loop drops merges).
      property DropoutProb: TNeuralFloat read FDropoutProb write FDropoutProb;
      // A word of more symbols than this takes the heap merge loop
      // (BPEWordHeap); shorter words take the rescan loop. Same ids either way.
      property BPEHeapMinSymbols: integer read FBPEHeapMinSymbols
        write FBPEHeapMinSymbols;
  end;

  { TNeuralMarianTokenizer }
  // Tokenizer of a Marian / OPUS-MT translation checkpoint: source.spm splits
  // the text and vocab.json, shared by both languages, holds the model's ids.
  // Coded by Claude (AI).
  TNeuralMarianTokenizer = class(TObject)
    private
      FSourcePieces: TNeuralHFTokenizer; // source.spm
      FVocabulary: TNeuralHFTokenizer;   // vocab.json, token <-> id only
      FVocabIdOfPiece: array of integer; // source.spm id -> vocab.json id
      FUnkId, FEosId, FPadId: integer;
      // Text as SentencePiece's nmt_nfkc rule leaves it: NFKC, single spaces.
      class function NormalizeText(const Text: string): string;
    public
      constructor Create();
      destructor Destroy(); override;
      // Raises EHFTokenizerError unless SourceSpm is a unigram model and
      // VocabJson holds </s>, <unk> and <pad>.
      procedure LoadFromFiles(const SourceSpm, VocabJson: string);
      // The ids of Text with EosId appended; special tokens typed in Text are
      // plain text.
      function Encode(const Text: string): TNeuralIntegerArray;
      // The text of Ids in either language, without </s>, <pad> and <unk>.
      function Decode(const Ids: array of integer): string;
      function GetVocabSize(): integer;
      property UnkId: integer read FUnkId;
      property EosId: integer read FEosId;
      property PadId: integer read FPadId;
  end;

// fpjson portability helpers, exported for the other HF-JSON readers
// (neuralchat.pas reads tokenizer_config.json with them):
//   * HFDecodeUnicodeEscapes decodes \uXXXX escapes (incl. surrogate
//     pairs) to raw UTF-8 up front, because fpjson pipes them through the
//     widestring manager and mangles non-ASCII to '?' in programs without
//     LazUTF8/cwstring. OnlyNonASCII keeps the escapes of ASCII characters
//     and lone surrogates, so text that is still to be parsed stays valid JSON.
//   * HFParseJSONRaw parses WITHOUT joUTF8 (TJSONParser.Create(S, [])),
//     so string values keep their raw UTF-8 bytes. FileName names the text in
//     the EHFTokenizerError of one that nests deeper than csMaxJSONDepth.
function HFDecodeUnicodeEscapes(const S: string;
  OnlyNonASCII: boolean = false): string;
function HFParseJSONRaw(const S: string;
  const FileName: string = csJSONTextName): TJSONData;
// Reads the 4 hex digits of a JSON \uXXXX escape at HexPos (1-based, just past
// the 'u'), pairing a high surrogate with a directly following \uDC00-\uDFFF.
// True: CP and ByteCount (4 or 10) are set. False: ByteCount is the offset of
// the first missing or non-hex digit.
function HFReadUnicodeEscape(const S: string; HexPos: integer;
  out CP: cardinal; out ByteCount: integer): boolean;

// Decodes the UTF-8 code point at byte Position (1-based) and advances past
// it; invalid bytes come back as-is. CodePointCount uses the same rule.
function NextCodePoint(const S: string; var Position: integer): cardinal;
function CodePointCount(const S: string): integer;
// Trailing bytes of S that open a UTF-8 sequence S has not finished; 0 when
// S ends on a whole code point or on bytes no sequence could complete.
function Utf8IncompleteTailLen(const S: string): integer;
function CodePointToUTF8(CP: cardinal): string;
// Writes CP as UTF-8 at P[OutPos] and advances OutPos (up to 4 bytes); the
// same encoding as CodePointToUTF8 without its string allocation.
procedure HFWriteCodePointUTF8(P: PAnsiChar; var OutPos: integer;
  CP: cardinal); inline;

// Unicode classes and case maps shared with neuralg2p. IsLetterCP is exact
// \p{L}; the case maps cover ASCII, Latin-1 and Latin Extended-A only.
function IsWhitespaceCP(CP: cardinal): boolean;
function IsLetterCP(CP: cardinal): boolean;
function LowercaseCP(CP: cardinal): cardinal;
function UppercaseCP(CP: cardinal): cardinal;
// Unaccented base letter over Latin-1 and Latin Extended-A; 0 = no canonical
// decomposition (ł, ø, æ, ...), 1 = a bare combining mark (drop it).
function StripAccentBaseCP(CP: cardinal): cardinal;
// NFD/NFC (Compat=False) or NFKD/NFKC (Compat=True) of a UTF-8 string.
function UnicodeNormalize(const S: string; Compose: boolean;
  Compat: boolean = false): string;

// fpjson's TJSONObject stores member names in a TFPHashObjectList whose
// keys are SHORTSTRINGS: every object key is silently truncated to its
// first 255 bytes. Keys that share a 255-byte prefix then collide and
// parsing raises EJSON "Duplicate object member" -- the GPT-NeoX tokenizer
// lineage (mamba/mamba2, pythia, gpt-neox-20b, stablelm-alpha) carries
// whitespace-run vocab keys up to 1024 bytes, and StarCoder2/GPT-2 have
// 256..512-byte indentation keys that would silently alias even without
// the exception.
//   * HFShieldLongJSONKeys scans the (already escape-decoded) JSON text
//     and replaces the content of every object KEY longer than 255 bytes
//     with a short unique ASCII placeholder, recording
//     '<placeholder>=<original unescaped key>' in ShieldedKeys.
//   * HFUnshieldJSONKey maps a retrieved key back: the original for a
//     placeholder, the key unchanged otherwise.
// String VALUES have no length limit in fpjson, so only keys need this.
function HFShieldLongJSONKeys(const S: string;
  ShieldedKeys: TStrings): string;
function HFUnshieldJSONKey(const Key: string;
  ShieldedKeys: TStrings): string;

implementation

uses
  jsonparser, Math, StrUtils, neuralminhash;

const
  csMergeSep = #1;
  csMetaspace = #$E2#$96#$81; // '▁' U+2581 in UTF-8
  // The two cl100k-style Split pre_tokenizer patterns shipped with the
  // already-importable checkpoint families (matched VERBATIM; anything
  // else raises EHFTokenizerError -- no regex engine is vendored).
  // Qwen2/Qwen2.5/Qwen3: single-digit \p{N}.
  csQwen2SplitPattern =
    '(?i:''s|''t|''re|''ve|''m|''ll|''d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|' +
    ' ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+';
  // Qwen3.5/3.6: same as Qwen2 except (1) letter runs are [\p{L}\p{M}]+ --
  // combining marks JOIN the letter run -- and (2) the punct class excludes
  // \p{M}. Dispatched to SplitCl100kPieces with FSplitMarksJoin=true.
  csQwen35SplitPattern =
    '(?i:''s|''t|''re|''ve|''m|''ll|''d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|' +
    '\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+';
  // CLIP (Removed, invert=true; SplitClipPieces). transformers prefixes it with
  // the special-token alternatives csClipSpecialSplitPrefix.
  csClipSplitPattern =
    '''s|''t|''re|''ve|''m|''ll|''d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+';
  csClipSpecialSplitPrefix = '<\|startoftext\|>|<\|endoftext\|>|';
  // Llama-3 / cl100k / GPT-4 style: digit runs capped at 3.
  csCl100kSplitPattern =
    '(?i:''s|''t|''re|''ve|''m|''ll|''d)|[^\r\n\p{L}\p{N}]?\p{L}+|' +
    '\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+';
  // o200k_base / GPT-4o family (gpt-4o, gpt-4o-mini, o1/o3). Differs from
  // cl100k: the single letter-run alternation is split into two case-aware
  // alternations ([\p{Lu}...]*[\p{Ll}...]+ and [\p{Lu}...]+[\p{Ll}...]*),
  // the contraction suffix rides each letter run, \p{N}{1,3} digit groups,
  // and the punct run trails [\r\n/]* (note the extra '/'). Matched VERBATIM
  // -- dispatched to SplitO200kPieces.
  csO200kSplitPattern =
    '[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*' +
    '[\p{Ll}\p{Lo}\p{M}]+(?i:''s|''t|''re|''ve|''m|''ll|''d)?|' +
    '[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+' +
    '[\p{Ll}\p{Lo}\p{M}]*(?i:''s|''t|''re|''ve|''m|''ll|''d)?|' +
    '\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+';
  // o200k_harmony (OpenAI gpt-oss tokenizer.json): identical to
  // csO200kSplitPattern except the two LOWERCASE letter-run classes also
  // carry \p{Lm}. SplitO200kPieces does not tell \p{Lm} from the other
  // letters, so it splits both patterns alike.
  csO200kHarmonySplitPattern =
    '[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*' +
    '[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:''s|''t|''re|''ve|''m|''ll|''d)?|' +
    '[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+' +
    '[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:''s|''t|''re|''ve|''m|''ll|''d)?|' +
    '\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+';
  // Nemotron-H family: o200k_harmony without the contraction suffixes and
  // with one number per piece.
  csNemotronHSplitPattern =
    '[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*' +
    '[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|' +
    '[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+' +
    '[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|' +
    '\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+';

// Compact CANONICAL Unicode tables (decomposition, composition, combining
// class) backing the NFD/NFC normalizers below. AUTO-GENERATED from Python
// unicodedata by tools/gen_nfc_tables.py; regenerate with
//   /home/bpsa/x/bin/python tools/gen_nfc_tables.py neural/neuralnfctables.inc
// Hangul is handled algorithmically (NOT tabled); NFKC/NFKD compatibility
// decompositions ARE tabled (cNFKCDecompIdx/cNFKCDecompPool, see
// UnicodeNormalize).
{$include neuralnfctables.inc}

{ ---------------------------------------------------------------- }
{ UTF-8 helpers                                                     }
{ ---------------------------------------------------------------- }

// Decodes the codepoint starting at byte Position (1-based); advances
// Position past it. Invalid bytes are returned as-is (latin-1 style).
function NextCodePoint(const S: string; var Position: integer): cardinal;
var
  B: byte;
  Extra, Cnt: integer;
begin
  B := Ord(S[Position]);
  Inc(Position);
  if B < $80 then Exit(B);
  if (B and $E0) = $C0 then begin Result := B and $1F; Extra := 1; end
  else if (B and $F0) = $E0 then begin Result := B and $0F; Extra := 2; end
  else if (B and $F8) = $F0 then begin Result := B and $07; Extra := 3; end
  else Exit(B); // invalid lead byte
  for Cnt := 1 to Extra do
  begin
    if (Position > Length(S)) or ((Ord(S[Position]) and $C0) <> $80) then
      Exit(B); // truncated/invalid sequence
    Result := (Result shl 6) or (cardinal(Ord(S[Position])) and $3F);
    Inc(Position);
  end;
end;

// Number of Unicode codepoints in S (same segmentation NextCodePoint uses).
function CodePointCount(const S: string): integer;
var
  Position, Len: integer;
begin
  Result := 0;
  Position := 1;
  Len := Length(S);
  while Position <= Len do
  begin
    NextCodePoint(S, Position);
    Inc(Result);
  end;
end;

function Utf8IncompleteTailLen(const S: string): integer;
var
  Len, Pos, Need: integer;
  B: byte;
begin
  Result := 0;
  Len := Length(S);
  Pos := Len;
  // Back over at most three continuation bytes to the candidate lead byte.
  while (Pos > 0) and (Len - Pos < 3) and ((Ord(S[Pos]) and $C0) = $80) do
    Dec(Pos);
  if Pos = 0 then exit;
  B := Ord(S[Pos]);
  if (B and $E0) = $C0 then Need := 2
  else if (B and $F0) = $E0 then Need := 3
  else if (B and $F8) = $F0 then Need := 4
  else exit; // ASCII, a run of stray continuation bytes, or an invalid lead
  if Len - Pos + 1 < Need then Result := Len - Pos + 1;
end;

function CodePointToUTF8(CP: cardinal): string;
begin
  if CP < $80 then
    Result := Chr(CP)
  else if CP < $800 then
    Result := Chr($C0 or (CP shr 6)) + Chr($80 or (CP and $3F))
  else if CP < $10000 then
    Result := Chr($E0 or (CP shr 12)) + Chr($80 or ((CP shr 6) and $3F)) +
      Chr($80 or (CP and $3F))
  else
    Result := Chr($F0 or (CP shr 18)) + Chr($80 or ((CP shr 12) and $3F)) +
      Chr($80 or ((CP shr 6) and $3F)) + Chr($80 or (CP and $3F));
end;

procedure HFWriteCodePointUTF8(P: PAnsiChar; var OutPos: integer;
  CP: cardinal);
begin
  if CP < $80 then
  begin
    P[OutPos] := Chr(CP);
    Inc(OutPos);
  end
  else if CP < $800 then
  begin
    P[OutPos] := Chr($C0 or (CP shr 6));
    P[OutPos + 1] := Chr($80 or (CP and $3F));
    Inc(OutPos, 2);
  end
  else if CP < $10000 then
  begin
    P[OutPos] := Chr($E0 or (CP shr 12));
    P[OutPos + 1] := Chr($80 or ((CP shr 6) and $3F));
    P[OutPos + 2] := Chr($80 or (CP and $3F));
    Inc(OutPos, 3);
  end
  else
  begin
    P[OutPos] := Chr($F0 or (CP shr 18));
    P[OutPos + 1] := Chr($80 or ((CP shr 12) and $3F));
    P[OutPos + 2] := Chr($80 or ((CP shr 6) and $3F));
    P[OutPos + 3] := Chr($80 or (CP and $3F));
    Inc(OutPos, 4);
  end;
end;

{ ---------------------------------------------------------------- }
{ Unicode canonical normalization (NFD / NFC)                       }
{                                                                   }
{ Real canonical decomposition + canonical ordering (NFD) and       }
{ canonical composition (NFC), driven by the compact tables in      }
{ neuralnfctables.inc plus the algorithmic Hangul L/V/T arithmetic. }
{ Coded by Claude (AI).                                             }
{ ---------------------------------------------------------------- }

const
  cHangulSBase = $AC00;
  cHangulLBase = $1100;
  cHangulVBase = $1161;
  cHangulTBase = $11A7;
  cHangulLCount = 19;
  cHangulVCount = 21;
  cHangulTCount = 28;
  cHangulNCount = cHangulVCount * cHangulTCount; // 588
  cHangulSCount = cHangulLCount * cHangulNCount; // 11172

// Canonical_Combining_Class for CP (0 when unlisted). Binary search.
function NFCCombiningClass(CP: cardinal): integer;
var
  Lo, Hi, Mid: integer;
begin
  Lo := 0;
  Hi := cNFCCombClassCount - 1;
  while Lo <= Hi do
  begin
    Mid := (Lo + Hi) div 2;
    if cNFCCombClass[Mid][0] = CP then Exit(integer(cNFCCombClass[Mid][1]))
    else if cNFCCombClass[Mid][0] < CP then Lo := Mid + 1
    else Hi := Mid - 1;
  end;
  Result := 0;
end;

type
  // One row of a 3-column decomposition table: the key CP, then two values.
  TNFCDecompRow = array[0..2] of cardinal;

// Binary search of a decomposition table sorted by its key column: the row
// index of CP, or -1.
function FindNFCDecompRow(const Table: array of TNFCDecompRow;
  CP: cardinal): integer;
var
  Lo, Hi, Mid: integer;
begin
  Lo := 0;
  Hi := High(Table);
  while Lo <= Hi do
  begin
    Mid := (Lo + Hi) div 2;
    if Table[Mid][0] = CP then Exit(Mid)
    else if Table[Mid][0] < CP then Lo := Mid + 1
    else Hi := Mid - 1;
  end;
  Result := -1;
end;

// One-step canonical decomposition of CP. Returns True and fills A (and B,
// or 0 for a singleton) when CP has a tabled canonical decomposition.
function NFCDecomposeStep(CP: cardinal; out A, B: cardinal): boolean;
var
  Row: integer;
begin
  Row := FindNFCDecompRow(cNFCDecomp, CP);
  Result := Row >= 0;
  if Result then
  begin
    A := cNFCDecomp[Row][1];
    B := cNFCDecomp[Row][2];
  end;
end;

// Canonical composition of a starter A with following char B. Returns the
// composite CP or 0 when (A,B) does not canonically compose. Hangul L+V and
// LV+T compositions are handled algorithmically.
function NFCComposePair(A, B: cardinal): cardinal;
var
  Lo, Hi, Mid: integer;
  LIndex, VIndex, TIndex, SIndex: integer;
begin
  // Hangul: L + V
  if (A >= cHangulLBase) and (A < cHangulLBase + cHangulLCount) and
     (B >= cHangulVBase) and (B < cHangulVBase + cHangulVCount) then
  begin
    LIndex := integer(A) - cHangulLBase;
    VIndex := integer(B) - cHangulVBase;
    Exit(cardinal(cHangulSBase + (LIndex * cHangulVCount + VIndex) * cHangulTCount));
  end;
  // Hangul: LV + T
  if (A >= cHangulSBase) and (A < cHangulSBase + cHangulSCount) and
     (((integer(A) - cHangulSBase) mod cHangulTCount) = 0) and
     (B > cHangulTBase) and (B < cHangulTBase + cHangulTCount) then
  begin
    SIndex := integer(A) - cHangulSBase;
    TIndex := integer(B) - cHangulTBase;
    Exit(cardinal(integer(A) + TIndex));
  end;
  Lo := 0;
  Hi := cNFCComposeCount - 1;
  while Lo <= Hi do
  begin
    Mid := (Lo + Hi) div 2;
    if cNFCCompose[Mid][0] = A then
    begin
      if cNFCCompose[Mid][1] = B then Exit(cNFCCompose[Mid][2])
      else if cNFCCompose[Mid][1] < B then Lo := Mid + 1
      else Hi := Mid - 1;
    end
    else if cNFCCompose[Mid][0] < A then Lo := Mid + 1
    else Hi := Mid - 1;
  end;
  Result := 0;
end;

// Compatibility (NFKD) decomposition of CP. Returns True and the (Offset,
// Length) span into cNFKCDecompPool of CP's full NFKD expansion when CP has a
// tabled compatibility decomposition. Binary search by CP.
function NFKCDecomposeStep(CP: cardinal; out Offset, Count: integer): boolean;
var
  Row: integer;
begin
  Row := FindNFCDecompRow(cNFKCDecompIdx, CP);
  Result := Row >= 0;
  if Result then
  begin
    Offset := integer(cNFKCDecompIdx[Row][1]);
    Count := integer(cNFKCDecompIdx[Row][2]);
  end;
end;

// Recursively decompose CP, appending resulting codepoints to Buf (1-based
// dynamic array; Len is the live length). Hangul is decomposed
// algorithmically. When Compat is True the COMPATIBILITY (NFKD) decomposition
// is applied (compat-tagged mappings are pre-expanded fully in the table, so
// no recursion through them is needed); otherwise pure canonical (NFD).
procedure NFCDecomposeRec(CP: cardinal; var Buf: array of cardinal;
  var Len: integer; Compat: boolean);
var
  A, B: cardinal;
  SIndex, LIndex, VIndex, TIndex: integer;
  Offset, Count, K, CountM1: integer;
begin
  if Compat and NFKCDecomposeStep(CP, Offset, Count) then
  begin
    // Pool holds the FULL recursive NFKD expansion; any canonical parts in it
    // are already canonical (NFKD result), so copy verbatim.
    CountM1 := Count - 1;
    for K := 0 to CountM1 do
    begin
      Buf[Len] := cNFKCDecompPool[Offset + K]; Inc(Len);
    end;
    Exit;
  end;
  if (CP >= cHangulSBase) and (CP < cHangulSBase + cHangulSCount) then
  begin
    SIndex := integer(CP) - cHangulSBase;
    LIndex := SIndex div cHangulNCount;
    VIndex := (SIndex mod cHangulNCount) div cHangulTCount;
    TIndex := SIndex mod cHangulTCount;
    Buf[Len] := cardinal(cHangulLBase + LIndex); Inc(Len);
    Buf[Len] := cardinal(cHangulVBase + VIndex); Inc(Len);
    if TIndex > 0 then
    begin
      Buf[Len] := cardinal(cHangulTBase + TIndex); Inc(Len);
    end;
    Exit;
  end;
  if NFCDecomposeStep(CP, A, B) then
  begin
    NFCDecomposeRec(A, Buf, Len, Compat);
    if B <> 0 then NFCDecomposeRec(B, Buf, Len, Compat);
  end
  else
  begin
    Buf[Len] := CP; Inc(Len);
  end;
end;

// Canonical ordering: stable sort runs of combining marks (ccc<>0) by
// combining class (insertion sort on the ccc key is stable and exact).
procedure NFCCanonicalOrder(var Buf: array of cardinal; Len: integer);
var
  I, CCI, CCPrev: integer;
  Tmp: cardinal;
begin
  // CCPrev carries the combining class of Buf[I - 1] across iterations (-1 =
  // not known yet), so a run of combining marks costs one table lookup per
  // element instead of two: stepping forward makes the current element the
  // previous one, and the swap at I = 1 puts the element whose class CCPrev
  // already holds into slot 1. Only the backtrack step exposes a fresh
  // neighbour, so only it has to re-look-up.
  I := 1;
  CCPrev := -1;
  while I < Len do
  begin
    CCI := NFCCombiningClass(Buf[I]);
    if CCI <> 0 then
    begin
      if CCPrev < 0 then CCPrev := NFCCombiningClass(Buf[I - 1]);
      if (CCPrev <> 0) and (CCPrev > CCI) then
      begin
        Tmp := Buf[I];
        Buf[I] := Buf[I - 1];
        Buf[I - 1] := Tmp;
        if I > 1 then
        begin
          Dec(I);
          CCPrev := -1;
          continue;
        end;
        Inc(I);
        continue;
      end;
    end;
    Inc(I);
    CCPrev := CCI;
  end;
end;

// Returns S normalized to one of the four forms. Input and output are UTF-8.
//   Compat=False: canonical -- NFD (Compose=False) / NFC (Compose=True).
//   Compat=True : compatibility -- NFKD (Compose=False) / NFKC (Compose=True);
//                 compatibility decompositions (ligatures, full/half-width,
//                 super/subscripts, fractions, no-break space, ...) are folded
//                 BEFORE canonical ordering, then canonical compose for NFKC.
function UnicodeNormalize(const S: string; Compose: boolean;
  Compat: boolean = false): string;
var
  Buf: array of cardinal;
  Len, Position, CP, OutLen: integer;
  StarterPos: integer;
  StarterCC, CC, Composite: integer;
  I, LenM1, OutPos, Total, Factor: integer;
  PBuf: PAnsiChar;
begin
  if S = '' then Exit('');
  // Per-codepoint worst-case expansion of the tables in neuralnfctables.inc:
  // 4 for a full canonical (NFD) decomposition, 18 for the longest
  // compatibility (NFKD) one. Length(S) counts bytes, so it already bounds the
  // codepoint count from above.
  if Compat then Factor := 18 else Factor := 4;
  Total := Length(S);
  SetLength(Buf, Total * Factor + 8);
  Len := 0;
  Position := 1;
  while Position <= Total do
  begin
    CP := integer(NextCodePoint(S, Position));
    NFCDecomposeRec(cardinal(CP), Buf, Len, Compat);
  end;
  NFCCanonicalOrder(Buf, Len);

  if Compose then
  begin
    // Canonical composition (Unicode 3.11 algorithm). StarterPos tracks the
    // last starter we may still compose onto; StarterCC is the ccc of the
    // most recent character between the starter and the candidate.
    OutLen := 0;
    StarterPos := -1;
    StarterCC := 0;
    LenM1 := Len - 1;
    for I := 0 to LenM1 do
    begin
      CC := NFCCombiningClass(Buf[I]);
      // Candidate Buf[I] may compose onto the starter unless it is BLOCKED:
      // it is blocked when some character sits between the starter and the
      // candidate whose ccc is >= the candidate's ccc (StarterCC tracks the
      // max ccc seen since the starter). A candidate immediately after the
      // starter (StarterCC = 0) is never blocked.
      if (StarterPos >= 0) and ((StarterCC < CC) or
         ((StarterCC = 0) and (CC = 0))) then
      begin
        Composite := integer(NFCComposePair(Buf[StarterPos], Buf[I]));
        if (Composite <> 0) and (NFCCombiningClass(cardinal(Composite)) = 0)
        then
        begin
          Buf[StarterPos] := cardinal(Composite);
          continue; // candidate consumed; keep same starter
        end;
      end;
      if CC = 0 then
      begin
        StarterPos := OutLen;
        StarterCC := 0;
      end
      else
        StarterCC := CC;
      Buf[OutLen] := Buf[I];
      Inc(OutLen);
    end;
    Len := OutLen;
  end;

  // #18/#23: build the UTF-8 result by encoding straight into a preallocated
  // buffer through a carried 0-based cursor -- no per-codepoint string
  // fragment, no repeated concatenation. Each codepoint takes at most 4 bytes.
  SetLength(Result, Len * 4);
  PBuf := PAnsiChar(Result);
  OutPos := 0;
  LenM1 := Len - 1;
  for I := 0 to LenM1 do
    HFWriteCodePointUTF8(PBuf, OutPos, Buf[I]);
  SetLength(Result, OutPos);
end;

{ ---------------------------------------------------------------- }
{ Unicode character classes for the GPT-2 pre-tokenization regex    }
{ ---------------------------------------------------------------- }

function IsWhitespaceCP(CP: cardinal): boolean;
begin
  Result := ((CP >= 9) and (CP <= 13)) or (CP = 32) or (CP = $85) or
    (CP = $A0) or (CP = $1680) or ((CP >= $2000) and (CP <= $200A)) or
    (CP = $2028) or (CP = $2029) or (CP = $202F) or (CP = $205F) or
    (CP = $3000);
end;

// Exact Unicode general-category range tables for \p{L} / \p{N} / \p{M}
// (neuralunicodeclasses.inc, auto-generated by
// tools/gen_unicode_class_tables.py). These replaced the historical
// hand-written "major scripts" approximation: real-vocab fuzzing against
// the Qwen3.6-27B tokenizer showed the approximation splits differently
// from HF `tokenizers` whenever an uncovered script character (Bengali
// letters, Gujarati digits, ...) borders a covered class -- the Qwen3.5
// pattern's [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ alternative is especially
// sensitive.
{$include neuralunicodeclasses.inc}

// Binary search over an ascending inclusive-[lo,hi] range table.
function CPInRanges(CP: cardinal;
  const Ranges: array of TUnicodeRangePair): boolean;
var
  Lo, Hi, Mid: integer;
begin
  Lo := 0;
  Hi := High(Ranges);
  while Lo <= Hi do
  begin
    Mid := (Lo + Hi) shr 1;
    if CP < Ranges[Mid][0] then Hi := Mid - 1
    else if CP > Ranges[Mid][1] then Lo := Mid + 1
    else Exit(true);
  end;
  Result := false;
end;

// \p{L} -- exact Unicode category L* (ASCII fast path first).
function IsLetterCP(CP: cardinal): boolean;
begin
  if CP < 128 then
    Exit(((CP >= Ord('A')) and (CP <= Ord('Z'))) or
      ((CP >= Ord('a')) and (CP <= Ord('z'))));
  Result := CPInRanges(CP, cUnicodeLetterRanges);
end;

// \p{N} -- exact Unicode category N* (ASCII fast path first).
function IsNumberCP(CP: cardinal): boolean;
begin
  if CP < 128 then
    Exit((CP >= Ord('0')) and (CP <= Ord('9')));
  Result := CPInRanges(CP, cUnicodeNumberRanges);
end;

// [^\s\p{L}\p{N}] -- the "other"/punctuation class of the byte-level
// pre-tokenization regexes.
function IsOtherCP(CP: cardinal): boolean;
begin
  Result := (not IsWhitespaceCP(CP)) and (not IsLetterCP(CP)) and
    (not IsNumberCP(CP));
end;

// \p{M} -- exact Unicode category M* (Mn, Mc, Me), used by the Qwen3.5
// marks-join-letters Split mode.
function IsMarkCP(CP: cardinal): boolean;
begin
  if CP < 128 then Exit(false);
  Result := CPInRanges(CP, cUnicodeMarkRanges);
end;

// Punctuation for the BERT pre-tokenizer: HF treats every ASCII
// non-alphanumeric printable as punctuation (33-47, 58-64, 91-96, 123-126)
// plus Unicode category P. The category-P part is approximated over the
// common blocks (Latin-1 punctuation, General Punctuation, CJK symbols,
// fullwidth forms) -- same stance as IsLetterCP above.
function IsBertPunctuationCP(CP: cardinal): boolean;
begin
  Result :=
    ((CP >= 33) and (CP <= 47)) or
    ((CP >= 58) and (CP <= 64)) or
    ((CP >= 91) and (CP <= 96)) or
    ((CP >= 123) and (CP <= 126)) or
    (CP = $A1) or (CP = $A7) or (CP = $AB) or (CP = $B6) or (CP = $B7) or
    (CP = $BB) or (CP = $BF) or
    ((CP >= $2010) and (CP <= $2027)) or       // General Punctuation
    ((CP >= $2030) and (CP <= $205E)) or
    ((CP >= $3001) and (CP <= $3003)) or       // CJK punctuation
    ((CP >= $3008) and (CP <= $3011)) or
    ((CP >= $FF01) and (CP <= $FF0F)) or       // fullwidth ASCII punct
    ((CP >= $FF1A) and (CP <= $FF20)) or
    ((CP >= $FF3B) and (CP <= $FF40)) or
    ((CP >= $FF5B) and (CP <= $FF65));
end;

// CJK ideographs for BertNormalizer handle_chinese_chars (HF's
// _is_chinese_char ranges).
function IsCJKIdeographCP(CP: cardinal): boolean;
begin
  Result :=
    ((CP >= $4E00) and (CP <= $9FFF)) or
    ((CP >= $3400) and (CP <= $4DBF)) or
    ((CP >= $F900) and (CP <= $FAFF)) or
    ((CP >= $20000) and (CP <= $2A6DF)) or
    ((CP >= $2A700) and (CP <= $2B73F)) or
    ((CP >= $2B740) and (CP <= $2B81F)) or
    ((CP >= $2B820) and (CP <= $2CEAF)) or
    ((CP >= $2F800) and (CP <= $2FA1F));
end;

// NFD base letter for strip_accents over Latin-1 Supplement and Latin
// Extended-A: returns the unaccented base codepoint, or 0 when the
// character has no canonical decomposition (ae/oe ligatures, stroked
// letters, thorn, eth, dotless i, ...) or is outside the covered blocks.
// Combining marks themselves (U+0300..U+036F) return 1 meaning "drop".
function StripAccentBaseCP(CP: cardinal): cardinal;
begin
  Result := 0;
  if (CP >= $300) and (CP <= $36F) then Exit(1); // bare combining mark
  case CP of
    // Latin-1 Supplement
    $C0..$C5: Result := Ord('A');
    $C7: Result := Ord('C');
    $C8..$CB: Result := Ord('E');
    $CC..$CF: Result := Ord('I');
    $D1: Result := Ord('N');
    $D2..$D6: Result := Ord('O');
    $D9..$DC: Result := Ord('U');
    $DD: Result := Ord('Y');
    $E0..$E5: Result := Ord('a');
    $E7: Result := Ord('c');
    $E8..$EB: Result := Ord('e');
    $EC..$EF: Result := Ord('i');
    $F1: Result := Ord('n');
    $F2..$F6: Result := Ord('o');
    $F9..$FC: Result := Ord('u');
    $FD, $FF: Result := Ord('y');
    // Latin Extended-A (pairs upper/lower; gaps = no decomposition)
    $100, $102, $104: Result := Ord('A');
    $101, $103, $105: Result := Ord('a');
    $106, $108, $10A, $10C: Result := Ord('C');
    $107, $109, $10B, $10D: Result := Ord('c');
    $10E: Result := Ord('D');
    $10F: Result := Ord('d');
    $112, $114, $116, $118, $11A: Result := Ord('E');
    $113, $115, $117, $119, $11B: Result := Ord('e');
    $11C, $11E, $120, $122: Result := Ord('G');
    $11D, $11F, $121, $123: Result := Ord('g');
    $124: Result := Ord('H');
    $125: Result := Ord('h');
    $128, $12A, $12C, $12E, $130: Result := Ord('I');
    $129, $12B, $12D, $12F: Result := Ord('i');
    $134: Result := Ord('J');
    $135: Result := Ord('j');
    $136: Result := Ord('K');
    $137: Result := Ord('k');
    $139, $13B, $13D: Result := Ord('L');
    $13A, $13C, $13E: Result := Ord('l');
    $143, $145, $147: Result := Ord('N');
    $144, $146, $148: Result := Ord('n');
    $14C, $14E, $150: Result := Ord('O');
    $14D, $14F, $151: Result := Ord('o');
    $154, $156, $158: Result := Ord('R');
    $155, $157, $159: Result := Ord('r');
    $15A, $15C, $15E, $160: Result := Ord('S');
    $15B, $15D, $15F, $161: Result := Ord('s');
    $162, $164: Result := Ord('T');
    $163, $165: Result := Ord('t');
    $168, $16A, $16C, $16E, $170, $172: Result := Ord('U');
    $169, $16B, $16D, $16F, $171, $173: Result := Ord('u');
    $174: Result := Ord('W');
    $175: Result := Ord('w');
    $176, $178: Result := Ord('Y');
    $177: Result := Ord('y');
    $179, $17B, $17D: Result := Ord('Z');
    $17A, $17C, $17E: Result := Ord('z');
  end;
end;

// Lowercase for the BertNormalizer over ASCII, Latin-1 and Latin
// Extended-A (after strip_accents most input is ASCII anyway).
function LowercaseCP(CP: cardinal): cardinal;
begin
  Result := CP;
  if (CP >= Ord('A')) and (CP <= Ord('Z')) then Exit(CP + 32);
  if ((CP >= $C0) and (CP <= $DE)) and (CP <> $D7) then Exit(CP + 32);
  if CP = $178 then Exit($FF); // Y diaeresis
  // Latin Extended-A: upper/lower alternate in pairs.
  if (CP >= $100) and (CP <= $177) then
  begin
    if ((CP <= $137) or ((CP >= $14A) and (CP <= $177))) and
      ((CP and 1) = 0) then Exit(CP + 1);
    if (CP >= $139) and (CP <= $148) and ((CP and 1) = 1) then Exit(CP + 1);
  end;
  if (CP >= $179) and (CP <= $17E) and ((CP and 1) = 1) then Exit(CP + 1);
end;

// LowercaseCP over every code point of UTF-8 S. Keeps the byte length, so
// byte positions in the result are the positions in S.
function LowercaseCodePoints(const S: string): string;
var
  Position, CPStart, OutPos, TextLen: integer;
  CP, LowerCP: cardinal;
begin
  Result := S;
  UniqueString(Result);
  TextLen := Length(S);
  Position := 1;
  while Position <= TextLen do
  begin
    CPStart := Position;
    CP := NextCodePoint(S, Position);
    LowerCP := LowercaseCP(CP);
    // LowercaseCP stays below U+0180: one byte for ASCII, else two.
    if (LowerCP <> CP) and
      ((Position - CPStart = 1) = (LowerCP < $80)) then
    begin
      OutPos := CPStart - 1;
      HFWriteCodePointUTF8(PAnsiChar(Result), OutPos, LowerCP);
    end;
  end;
end;

// Inverse of LowercaseCP over the same blocks (ASCII, Latin-1, Latin
// Extended-A); every other code point comes back unchanged.
function UppercaseCP(CP: cardinal): cardinal;
begin
  Result := CP;
  if (CP >= Ord('a')) and (CP <= Ord('z')) then Exit(CP - 32);
  if (CP >= $E0) and (CP <= $FE) and (CP <> $F7) then Exit(CP - 32);
  if CP = $FF then Exit($178);
  if (CP >= $101) and (CP <= $17E) and (LowercaseCP(CP - 1) = CP) then
    Exit(CP - 1);
end;

{ ---------------------------------------------------------------- }
{ fpjson portability helpers                                        }
{ ---------------------------------------------------------------- }

// The 4 hex digits at HexPos; on failure BadOffset is the offset of the first
// missing or non-hex digit.
function ReadHex4(const S: string; HexPos: integer; out Value: cardinal;
  out BadOffset: integer): boolean;
var
  DigitOffset, DigitPos, TextLen: integer;
  Digit: char;
begin
  Value := 0;
  TextLen := Length(S);
  for DigitOffset := 0 to 3 do
  begin
    DigitPos := HexPos + DigitOffset;
    BadOffset := DigitOffset;
    if DigitPos > TextLen then Exit(false);
    Digit := S[DigitPos];
    case Digit of
      '0'..'9': Value := (Value shl 4) or cardinal(Ord(Digit) - Ord('0'));
      'a'..'f': Value := (Value shl 4) or cardinal(Ord(Digit) - Ord('a') + 10);
      'A'..'F': Value := (Value shl 4) or cardinal(Ord(Digit) - Ord('A') + 10);
      else Exit(false);
    end;
  end;
  Result := true;
end;

function HFReadUnicodeEscape(const S: string; HexPos: integer;
  out CP: cardinal; out ByteCount: integer): boolean;
var
  LowCP: cardinal;
  LowBadOffset: integer;
begin
  Result := ReadHex4(S, HexPos, CP, ByteCount);
  if not Result then exit;
  ByteCount := 4;
  if (CP >= $D800) and (CP <= $DBFF) and (HexPos + 5 <= Length(S)) and
    (S[HexPos + 4] = '\') and (S[HexPos + 5] = 'u') and
    ReadHex4(S, HexPos + 6, LowCP, LowBadOffset) and (LowCP >= $DC00) and
    (LowCP <= $DFFF) then
  begin
    CP := $10000 + ((CP - $D800) shl 10) + (LowCP - $DC00);
    ByteCount := 10;
  end;
end;

// fpjson converts \uXXXX escapes through the widestring manager; without
// one installed (plain FPC programs that don't use LazUTF8/cwstring) every
// non-ASCII escape decodes to '?'. Decode them to raw UTF-8 up front so
// parsing is environment-independent. Backslash handling is exact: the
// scan steps over every two-character escape, so "\\u0041" (literal
// backslash) is never decoded.
function DecodeUnicodeEscapes(const S: string;
  OnlyNonASCII: boolean = false): string;
var
  Position, Total, EscapeLen: integer;
  CP: cardinal;

var
  OutPos: integer;
  PBuf: PAnsiChar;

  // Writes into the preallocated Result buffer through the 0-based cursor
  // OutPos. Plain Result := Result + c is QUADRATIC in this unit:
  // {$CODEPAGE UTF8} (via neuralnetwork.inc) defeats FPC's in-place append
  // optimization, so every concat copies the whole accumulated string -- a
  // 466 KB BERT tokenizer.json then takes minutes instead of milliseconds.
  // Escapes never grow the text (6 or 12 escape bytes become at most 4 UTF-8
  // bytes), so Length(S) is a safe upper bound for the output size.
  procedure AppendChar(C: char); inline;
  begin
    PBuf[OutPos] := C;
    Inc(OutPos);
  end;

begin
  Total := Length(S);
  SetLength(Result, Total);
  PBuf := PAnsiChar(Result);
  OutPos := 0;
  Position := 1;
  while Position <= Total do
  begin
    if (S[Position] = '\') and (Position < Total) then
    begin
      if (S[Position + 1] = 'u') and
        HFReadUnicodeEscape(S, Position + 2, CP, EscapeLen) and
        not (OnlyNonASCII and ((CP < $80) or
        ((CP >= $D800) and (CP <= $DFFF)))) then
      begin
        Inc(Position, 2 + EscapeLen);
        // Encodes straight into the buffer: no intermediate string fragment.
        HFWriteCodePointUTF8(PBuf, OutPos, CP);
      end
      else
      begin // any other escape: copy verbatim, never reinterpret char 2
        AppendChar(S[Position]);
        AppendChar(S[Position + 1]);
        Inc(Position, 2);
      end;
    end
    else
    begin
      AppendChar(S[Position]);
      Inc(Position);
    end;
  end;
  SetLength(Result, OutPos);
end;

function HFDecodeUnicodeEscapes(const S: string;
  OnlyNonASCII: boolean): string;
begin
  Result := DecodeUnicodeEscapes(S, OnlyNonASCII);
end;

{ ---------------------------------------------------------------- }
{ TNeuralHFTokenizer                                                }
{ ---------------------------------------------------------------- }

constructor TNeuralHFTokenizer.Create();
begin
  inherited Create();
  FVocab := TStringList.Create();
  FVocab.Sorted := true;
  FVocab.CaseSensitive := true;
  FVocab.UseLocale := false;
  FVocab.Duplicates := dupIgnore;
  FMerges := TStringList.Create();
  FMerges.Sorted := true;
  FMerges.CaseSensitive := true;
  FMerges.UseLocale := false;
  FMerges.Duplicates := dupIgnore;
  FSymbolBuf := TStringList.Create();
  FDropoutProb := 0.0;
  // Up to 4 symbols both merge loops take the same time; above, the heap is faster.
  FBPEHeapMinSymbols := 4;
  BuildByteTable();
  ClearState();
end;

destructor TNeuralHFTokenizer.Destroy();
begin
  FSymbolBuf.Free;
  FMerges.Free;
  FVocab.Free;
  inherited Destroy();
end;

procedure TNeuralHFTokenizer.ClearState();
begin
  FVocab.Clear;
  FMerges.Clear;
  FMergeHashBuilt := false;      // merge pair hash must be rebuilt
  SetLength(FIdToToken, 0);
  SetLength(FAddedTokens, 0);
  FAddedIdIndexBuilt := false;   // added-token id map must be rebuilt
  SetLength(FNormReplaceFrom, 0);
  SetLength(FNormReplaceTo, 0);
  SetLength(FDecReplaceFrom, 0);
  SetLength(FDecReplaceTo, 0);
  FByteFallback := false;
  FBytePieceTableBuilt := false;
  FFuseUnk := false;
  FIgnoreMerges := false;
  FUnigram := false;
  FUniMaxPieceChars := 1;
  SetLength(FUniScore, 0);
  FUniMinScore := 0;
  FByteLevel := false;
  FAddPrefixSpace := false;
  FByteLevelUseRegex := true;
  FSplitPreTok := false;
  FSplitDigitsMax := 1;
  FSplitMarksJoin := false;
  FDeepSeekPreTok := false;
  FO200kPreTok := false;
  FO200kContractions := false;
  FDigitsPreTok := false;
  FDigitsIndividual := false;
  FFalconPreTok := false;
  FMetaspacePreTok := false;
  FMSReplacement := csMetaspace;
  FMSPrependScheme := 'always';
  FMSSplit := true;
  FLiteralSplit := '';
  FLiteralSplitBehavior := '';
  FWordPiece := false;
  FWPPrefix := '##';
  FWPMaxChars := 100;
  FBertLowercase := false;
  FBertStripAccents := false;
  FBertCleanText := false;
  FBertHandleChinese := false;
  FDecWordPieceCleanup := false;
  FClipPreTok := false;
  FEndOfWordSuffix := '';
  FNormPrepend := '';
  FNormUnicodeForm := '';
  FDecStripLeft := 0;
  FUnkId := -1;
  FBosId := -1;
  FEosId := -1;
end;

// Precomputes the '<0xNN>' SentencePiece byte-piece id for every byte value
// 0..255 once, after the (immutable) vocab has finished loading. The unk
// byte-fallback path then indexes FBytePieceId[b] instead of building a
// '<0xNN>' string and running VocabFind per byte on every fallback.
procedure TNeuralHFTokenizer.BuildBytePieceTable();
var
  B: integer;
begin
  for B := 0 to 255 do
    FBytePieceId[B] := VocabFind('<0x' + IntToHex(B, 2) + '>');
  FBytePieceTableBuilt := true;
end;

// The GPT-2 bytes-to-unicode table: printable latin-1 bytes map to
// themselves; the rest map to 256, 257, ... in byte order.
procedure TNeuralHFTokenizer.BuildByteTable();
var
  B, Shifted, CPToByteHi: integer;
  CP: cardinal;
begin
  CPToByteHi := High(FCPToByte);
  for B := 0 to CPToByteHi do FCPToByte[B] := -1;
  Shifted := 0;
  for B := 0 to 255 do
  begin
    if ((B >= 33) and (B <= 126)) or ((B >= 161) and (B <= 172)) or
      (B >= 174) then
      CP := cardinal(B)
    else
    begin
      CP := cardinal(256 + Shifted);
      Inc(Shifted);
    end;
    FByteToCP[B] := CP;
    FByteToStr[B] := CodePointToUTF8(CP);
    FCPToByte[CP] := B;
  end;
end;

// The whole file as raw bytes.
function HFReadFileBytes(const FileName: string): string;
var
  FS: TFileStream;
begin
  FS := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    SetLength(Result, FS.Size);
    if FS.Size > 0 then FS.ReadBuffer(Result[1], FS.Size);
  finally
    FS.Free;
  end;
end;

// fpjson stores object keys as raw bytes but converts them through the
// widestring manager on retrieval; in programs without a UTF-8 manager
// (no LazUTF8/cwstring) each raw UTF-8 byte of a key comes back latin-1
// re-encoded. The conversion is injective, so probe once with a known
// non-ASCII key and invert it when present.
// Parses JSON WITHOUT joUTF8: with that option (the GetJSON default) the
// scanner pipes string values through the widestring manager, which turns
// non-ASCII into '?' in programs without a UTF-8 manager. Without it the
// scanner copies raw bytes, which is exactly right for UTF-8 files whose
// \uXXXX escapes were already decoded by DecodeUnicodeEscapes.
function ParseJSONRaw(const S: string;
  const FileName: string = csJSONTextName): TJSONData;
var
  Parser: TJSONParser;
begin
  RaiseIfJSONNestsTooDeep(S, FileName, EHFTokenizerError);
  Parser := TJSONParser.Create(S, []);
  try
    Result := Parser.Parse;
  finally
    Parser.Free;
  end;
end;

function HFParseJSONRaw(const S, FileName: string): TJSONData;
begin
  Result := ParseJSONRaw(S, FileName);
end;

// Decodes the two-character escapes of a JSON string body to the bytes
// fpjson would have produced (\uXXXX is already handled upstream by
// DecodeUnicodeEscapes, so only \" \\ \/ \b \f \n \r \t remain).
function UnescapeJSONStringBody(const S: string): string;
var
  Position, Total, OutPos: integer;
  C: char;
begin
  Total := Length(S);
  SetLength(Result, Total);
  OutPos := 0;
  Position := 1;
  while Position <= Total do
  begin
    C := S[Position];
    if (C = '\') and (Position < Total) then
    begin
      Inc(Position);
      case S[Position] of
        'b': C := #8;
        'f': C := #12;
        'n': C := #10;
        'r': C := #13;
        't': C := #9;
        else C := S[Position]; // '"', '\', '/': the char itself
      end;
    end;
    Inc(OutPos);
    Result[OutPos] := C;
    Inc(Position);
  end;
  SetLength(Result, OutPos);
end;

function HFShieldLongJSONKeys(const S: string;
  ShieldedKeys: TStrings): string;
const
  // TFPHashObjectList (fpjson's member-name store) truncates shortstring
  // keys to this many bytes.
  csMaxHashKeyBytes = 255;
var
  SpanStart, SpanEnd: array of integer; // key-content byte spans, inclusive
  SpanCnt, SpanCntM1: integer;
  Position, Total, ContentStart, ContentEnd, Look: integer;
  Cnt, Prev: integer;
  Marker, Placeholder: string;
begin
  Result := S;
  Total := Length(S);
  SpanCnt := 0;
  Position := 1;
  while Position <= Total do
  begin
    if S[Position] = '"' then
    begin
      ContentStart := Position + 1;
      Position := ContentStart;
      while (Position <= Total) and (S[Position] <> '"') do
        if S[Position] = '\' then Inc(Position, 2) else Inc(Position);
      ContentEnd := Position - 1;
      Inc(Position); // step past the closing quote
      if ContentEnd - ContentStart + 1 > csMaxHashKeyBytes then
      begin
        // a string is an object KEY exactly when the next non-whitespace
        // byte is ':' (a value is followed by ',', '}' or ']')
        Look := Position;
        while (Look <= Total) and (S[Look] in [' ', #9, #10, #13]) do
          Inc(Look);
        if (Look <= Total) and (S[Look] = ':') then
        begin
          if SpanCnt = Length(SpanStart) then
          begin
            SetLength(SpanStart, SpanCnt * 2 + 4);
            SetLength(SpanEnd, SpanCnt * 2 + 4);
          end;
          SpanStart[SpanCnt] := ContentStart;
          SpanEnd[SpanCnt] := ContentEnd;
          Inc(SpanCnt);
        end;
      end;
    end
    else
      Inc(Position);
  end;
  if SpanCnt = 0 then exit;
  // grow the marker until it appears nowhere in the document, so a
  // placeholder can never collide with a real key
  Marker := '~neural.longkey.';
  while Pos(Marker, S) > 0 do Marker := '~' + Marker;
  Result := '';
  Prev := 1;
  SpanCntM1 := SpanCnt - 1;
  for Cnt := 0 to SpanCntM1 do
  begin
    Placeholder := Marker + IntToStr(ShieldedKeys.Count) + '~';
    ShieldedKeys.Add(Placeholder + '=' + UnescapeJSONStringBody(
      Copy(S, SpanStart[Cnt], SpanEnd[Cnt] - SpanStart[Cnt] + 1)));
    // spans are rare (a handful of whitespace-run vocab keys), so plain
    // concatenation stays linear in practice
    Result := Result + Copy(S, Prev, SpanStart[Cnt] - Prev) + Placeholder;
    Prev := SpanEnd[Cnt] + 1;
  end;
  Result := Result + Copy(S, Prev, Total - Prev + 1);
end;

function HFUnshieldJSONKey(const Key: string;
  ShieldedKeys: TStrings): string;
var
  Cnt, CntMax, EqPos, KeyLen: integer;
  Entry: string;
begin
  Result := Key;
  if (ShieldedKeys = nil) or (ShieldedKeys.Count = 0) then exit;
  // Every placeholder HFShieldLongJSONKeys writes starts with the '~'-prefixed
  // marker, so any other key -- i.e. essentially the whole vocab, one call per
  // entry -- is rejected here without the Pos scan and Copy below.
  if (Key = '') or (Key[1] <> '~') then exit;
  CntMax := ShieldedKeys.Count - 1;
  KeyLen := Length(Key);
  for Cnt := 0 to CntMax do
  begin
    Entry := ShieldedKeys[Cnt];
    EqPos := Pos('=', Entry);
    if (EqPos - 1 = KeyLen) and (Copy(Entry, 1, EqPos - 1) = Key) then
      Exit(Copy(Entry, EqPos + 1, Length(Entry)));
  end;
end;

procedure TNeuralHFTokenizer.DetectKeyMangling();
var
  Probe: TJSONData;
  Key: string;
begin
  Probe := ParseJSONRaw('{"' + #$C3#$A2 + '": 1}');
  try
    Key := TJSONObject(Probe).Names[0];
  finally
    Probe.Free;
  end;
  if Key = #$C3#$A2 then
    FKeysMangled := false
  else if Key = #$C3#$83#$C2#$A2 then
    FKeysMangled := true
  else
    raise EHFTokenizerError.Create('Unsupported string codepage ' +
      'environment: JSON keys decode neither raw nor latin-1 re-encoded. ' +
      'Add the LazUTF8 (or cwstring) unit to your program.');
end;

function TNeuralHFTokenizer.FixJSONKey(const Key: string): string;
var
  Position, Total, OutPos: integer;
  CP: cardinal;
  PBuf: PAnsiChar;
begin
  if not FKeysMangled then Exit(Key);
  // #23: every unshielded codepoint is <= 255, so it consumes 1 or 2 input
  // bytes and emits exactly 1 -- Length(Key) is an upper bound for the output.
  // Preallocating and carrying a cursor avoids the quadratic Result + Chr(CP)
  // concatenation over a ~150k-entry vocab.
  Total := Length(Key);
  SetLength(Result, Total);
  PBuf := PAnsiChar(Result);
  OutPos := 0;
  Position := 1;
  while Position <= Total do
  begin
    CP := NextCodePoint(Key, Position);
    if CP > 255 then Exit(Key); // not the latin-1 pattern: keep verbatim
    PBuf[OutPos] := Chr(CP);
    Inc(OutPos);
  end;
  SetLength(Result, OutPos);
end;

// Ends a bulk fill of one of the sorted lookup lists (FVocab / FMerges).
//
// Those lists are kept Sorted so Find() is a binary search, but inserting into
// a sorted TStringList is O(n) per key (binary search + a memmove of the whole
// tail), i.e. O(n^2) over a 150k-entry vocab. The load paths therefore fill
// with Sorted=false (plain append) and call this once at the end: the
// Sorted:=true assignment performs a single O(n log n) sort.
//
// Sorted+dupIgnore silently dropped a repeated key while TStrings.AddObject
// still overwrote the payload, so the surviving entry carried the id/rank of
// the LAST insertion; an unsorted append keeps both, so the duplicates have to
// be collapsed here. Every caller adds ascending ids/ranks -- so keeping the
// highest Objects value reproduces "last insertion wins" exactly -- except the
// tokenizer.json BPE vocab object, whose ids come from the JSON; there a
// collision needs two distinct JSON keys to coincide after unshielding, and
// the highest id is then a deterministic choice.
procedure HFEndBulkFill(L: TStringList);
var
  Cnt: integer;
begin
  L.Sorted := true;
  for Cnt := L.Count - 1 downto 1 do
    if L[Cnt] = L[Cnt - 1] then
    begin
      if PtrInt(L.Objects[Cnt]) > PtrInt(L.Objects[Cnt - 1]) then
        L.Objects[Cnt - 1] := L.Objects[Cnt];
      L.Delete(Cnt);
    end;
end;

function TNeuralHFTokenizer.VocabFind(const Token: string): integer;
var
  Idx: integer;
begin
  if FVocab.Find(Token, Idx)
  then Result := integer(PtrInt(FVocab.Objects[Idx]))
  else Result := -1;
end;

// FNV1a32 of the stored key A + csMergeSep + B, computed without concatenating.
function HFMergePairHash(PA: PAnsiChar; LenA: integer;
  PB: PAnsiChar; LenB: integer): cardinal;
begin
  Result := FNV1a32Continue(FNV1a32Step(FNV1a32(PA, LenA), byte(csMergeSep)),
    PB, LenB);
end;

// Indexes the finished merge table for pair lookup. Runs once per load, from
// the first MergeRank call; every FMerges fill site invalidates it.
//
// FMergeEntry[].Key points INTO the FMerges strings rather than copying them,
// so the index is valid only while FMerges is left unmodified -- any add,
// delete, sort or edit must clear FMergeHashBuilt so this rebuilds.
procedure TNeuralHFTokenizer.BuildMergeHash();
var
  Cnt, MergesCnt, MergesCntM1, Cap, Slot: integer;
  Key: string;
begin
  MergesCnt := FMerges.Count;
  SetLength(FMergeEntry, MergesCnt);
  Cap := 16;
  while Cap < MergesCnt * 2 do Cap := Cap shl 1;
  SetLength(FMergeHash, Cap);
  FillDWord(FMergeHash[0], Cap, 0);
  FMergeHashMask := Cap - 1;
  MergesCntM1 := MergesCnt - 1;
  for Cnt := 0 to MergesCntM1 do
  begin
    Key := FMerges[Cnt];
    FMergeEntry[Cnt].Key := PAnsiChar(Key);
    FMergeEntry[Cnt].KeyLen := Length(Key);
    FMergeEntry[Cnt].Rank := integer(PtrInt(FMerges.Objects[Cnt]));
    Slot := integer(FNV1a32(PAnsiChar(Key), Length(Key))) and
      FMergeHashMask;
    while FMergeHash[Slot] <> 0 do Slot := (Slot + 1) and FMergeHashMask;
    FMergeHash[Slot] := Cnt + 1;
  end;
  FMergeHashBuilt := true;
end;

function TNeuralHFTokenizer.MergeRank(const A, B: string): integer;
var
  Slot, Idx, LenA, LenB, KeyLen: integer;
  PA, PB, PKey: PAnsiChar;
begin
  if not FMergeHashBuilt then BuildMergeHash();
  PA := PAnsiChar(A);
  PB := PAnsiChar(B);
  LenA := Length(A);
  LenB := Length(B);
  KeyLen := LenA + 1 + LenB;
  Slot := integer(HFMergePairHash(PA, LenA, PB, LenB)) and FMergeHashMask;
  while true do
  begin
    Idx := FMergeHash[Slot] - 1;
    if Idx < 0 then exit(High(integer));
    if FMergeEntry[Idx].KeyLen = KeyLen then
    begin
      PKey := FMergeEntry[Idx].Key;
      // Compares the three parts in place, so a symbol that itself contains
      // the separator byte matches exactly what the concatenated key did.
      if (PKey[LenA] = csMergeSep) and
        (CompareByte(PA^, PKey^, LenA) = 0) and
        (CompareByte(PB^, PKey[LenA + 1], LenB) = 0) then
        exit(FMergeEntry[Idx].Rank);
    end;
    Slot := (Slot + 1) and FMergeHashMask;
  end;
end;

procedure TNeuralHFTokenizer.LoadFromFile(const FileName: string);
var
  Root: TJSONData;
  RootObj, ModelObj, Entry: TJSONObject;
  MergesArr, AddedArr, SubArr, VocabArr: TJSONArray;
  Cnt, UniCPLen: integer;
  VocabCnt, MergesCnt, AddedCnt: integer;
  VocabCntM1, AddedCntM1: integer;
  Score: double;
  Left, Right, MergeStr, NormType, Content: string;
  SpacePos: integer;
  Node: TJSONData;
  ShieldedKeys: TStringList;
  // Normalizers only the CLIP splitter supports, checked after pre_tokenizer.
  HasLowercaseNormalizer, HasWhitespaceCollapse: boolean;

  procedure AddNormalizer(NormObj: TJSONObject);
  var
    Kind: string;
    InnerArr: TJSONArray;
    InnerCnt, InnerMax: integer;
  begin
    Kind := NormObj.Get('type', '');
    if Kind = 'Sequence' then
    begin
      InnerArr := NormObj.Arrays['normalizers'];
      InnerMax := InnerArr.Count - 1;
      for InnerCnt := 0 to InnerMax do
        AddNormalizer(InnerArr.Objects[InnerCnt]);
    end
    else if Kind = 'Prepend' then
      FNormPrepend := NormObj.Get('prepend', '')
    else if (Kind = 'Replace') and
      (NormObj.Objects['pattern'].Get('Regex', '') = '\s+') and
      (NormObj.Get('content', '') = ' ') then
      // CLIP: whitespace only separates pieces in SplitClipPieces.
      HasWhitespaceCollapse := true
    else if Kind = 'Lowercase' then
      HasLowercaseNormalizer := true
    else if Kind = 'Replace' then
    begin
      SetLength(FNormReplaceFrom, Length(FNormReplaceFrom) + 1);
      SetLength(FNormReplaceTo, Length(FNormReplaceTo) + 1);
      FNormReplaceFrom[High(FNormReplaceFrom)] :=
        NormObj.Objects['pattern'].Get('String', '');
      FNormReplaceTo[High(FNormReplaceTo)] := NormObj.Get('content', '');
    end
    else if Kind = 'BertNormalizer' then
    begin
      FBertCleanText := NormObj.Get('clean_text', true);
      FBertHandleChinese := NormObj.Get('handle_chinese_chars', true);
      FBertLowercase := NormObj.Get('lowercase', true);
      // strip_accents: null means "follow lowercase" (HF semantics)
      Node := NormObj.Find('strip_accents');
      if (Node = nil) or Node.IsNull then
        FBertStripAccents := FBertLowercase
      else
        FBertStripAccents := Node.AsBoolean;
    end
    else if (Kind = 'NFC') or (Kind = 'NFD') then
      // REAL canonical Unicode normalization (Qwen2/3 ship a bare NFC
      // normalizer). Applied to input by UnicodeNormalize before any
      // pre-tokenization, driven by the compact canonical tables in
      // neuralnfctables.inc + algorithmic Hangul. Last writer wins inside a
      // Sequence (HF applies them in order, but canonical NFC/NFD are
      // idempotent so the final form is what matters).
      FNormUnicodeForm := Kind
    else if (Kind = 'NFKC') or (Kind = 'NFKD') then
      // REAL COMPATIBILITY normalization. UnicodeNormalize applies the
      // compatibility decomposition mappings in neuralnfctables.inc
      // (cNFKCDecompIdx/Pool: ligatures, full/half-width forms, super/
      // subscripts, fractions, no-break space, ...) before canonical ordering,
      // then canonical compose for NFKC.
      FNormUnicodeForm := Kind
    else
      raise EHFTokenizerError.Create('Unsupported normalizer type: ' + Kind);
  end;

  // Returns the Split "pattern.Regex" string of a pre_tokenizer child, or ''
  // when the child is not a Split or carries no Regex pattern.
  function ChildRegex(Child: TJSONObject): string;
  var
    PatNode: TJSONData;
  begin
    Result := '';
    if Child.Get('type', '') <> 'Split' then Exit;
    PatNode := Child.Find('pattern');
    if (PatNode <> nil) and (PatNode is TJSONObject) then
      Result := TJSONObject(PatNode).Get('Regex', '');
  end;

  // Detects the DeepSeek-V2 / V2-Lite / V3 pre-tokenizer Sequence as a WHOLE.
  // These ship several Split stages with huge explicit Unicode letter/punct/
  // CJK ranges plus a Digits(individual) stage -- behaviorally a \s?-prefixed
  // letter/number/punct/CJK/newline splitter with single-digit isolation,
  // which SplitDeepSeekPieces reproduces. Matched by distinctive substrings of
  // the shipped patterns (the literals span thousands of codepoints, so a
  // verbatim multi-KB string constant is intentionally avoided).
  function MatchesDeepSeekSequence(Arr: TJSONArray): boolean;
  var
    I, ArrMax: integer;
    HasNL, HasLetters, HasDigits, HasByteLevel: boolean;
    R, Kind2: string;
  begin
    Result := false;
    HasNL := false; HasLetters := false; HasDigits := false;
    HasByteLevel := false;
    ArrMax := Arr.Count - 1;
    for I := 0 to ArrMax do
    begin
      Kind2 := Arr.Objects[I].Get('type', '');
      if (Kind2 = 'Digits') and Arr.Objects[I].Get('individual_digits', false)
        then HasDigits := true;
      if Kind2 = 'ByteLevel' then HasByteLevel := true;
      R := ChildRegex(Arr.Objects[I]);
      // The JSON loader unescapes "[\r\n]" to "[" + CR + LF + "]"; accept
      // both the unescaped and the verbatim-backslash forms.
      if (R = '[' + #13 + #10 + ']') or (R = '[\r\n]') then HasNL := true;
      // the V2/V2-Lite/coder letter class starts with "\s?[A-Za-z" / "\s?\p{L}";
      // V3 packs digits first then a CJK class then a punct+letter class.
      if (Pos('\s?[A-Za-z', R) = 1) or (Pos('\s?\p{L}', R) = 1) then
        HasLetters := true;
    end;
    // V2/V2-Lite/coder shape: [\r\n] + \s?letters + ... + Digits + ByteLevel.
    Result := HasNL and HasLetters and HasDigits and HasByteLevel;
  end;

  // Detects the Falcon-family pre-tokenizer Sequence as a WHOLE:
  //   Punctuation(Contiguous) -> ByteLevel(use_regex=true) ->
  //   Digits(individual_digits=false) -> Split("[0-9][0-9][0-9]", Isolated)
  // (falcon-7b/40b/rw and falcon-mamba all ship exactly this). Stage ORDER
  // matters here: the digit isolation and three-digit chunking run on the
  // byte-MAPPED text, which SplitFalconMappedPieces reproduces in one pass.
  // Recursing child-by-child would both hit the unsupported standalone
  // Punctuation kind and mis-order the digit stages.
  function MatchesFalconSequence(Arr: TJSONArray): boolean;
  begin
    Result := (Arr.Count = 4) and
      (Arr.Objects[0].Get('type', '') = 'Punctuation') and
      (Arr.Objects[0].Get('behavior', '') = 'Contiguous') and
      (Arr.Objects[1].Get('type', '') = 'ByteLevel') and
      Arr.Objects[1].Get('use_regex', true) and
      (not Arr.Objects[1].Get('add_prefix_space', false)) and
      (Arr.Objects[2].Get('type', '') = 'Digits') and
      (not Arr.Objects[2].Get('individual_digits', false)) and
      (ChildRegex(Arr.Objects[3]) = '[0-9][0-9][0-9]') and
      (Arr.Objects[3].Get('behavior', '') = 'Isolated') and
      (not Arr.Objects[3].Get('invert', false));
  end;

  procedure AddPreTokenizer(PreObj: TJSONObject);
  var
    Kind, Pattern, LiteralPattern, LiteralBehavior: string;
    InnerArr: TJSONArray;
    InnerCnt, InnerMax: integer;
    SubNode: TJSONData;
  begin
    Kind := PreObj.Get('type', '');
    if (FLiteralSplit <> '') and
      ((Kind = 'ByteLevel') or (Kind = 'Metaspace') or (Kind = 'Digits')) then
      raise EHFTokenizerError.Create(
        'Unsupported pre_tokenizer combination: ' + Kind +
        ' after a literal Split');
    if Kind = 'Sequence' then
    begin
      InnerArr := PreObj.Arrays['pretokenizers'];
      // The DeepSeek-V2/V2-Lite/V3 pre-tokenizer is a Sequence of several
      // Split stages + a Digits(individual) stage + ByteLevel(use_regex=
      // false). It is NOT a single cl100k-style pattern, so it is detected
      // as a WHOLE (by its distinctive Split-pattern set) and dispatched to
      // the dedicated SplitDeepSeekPieces splitter rather than recursed
      // into child-by-child.
      if MatchesDeepSeekSequence(InnerArr) then
      begin
        FDeepSeekPreTok := true;
        FByteLevel := true;
        FByteLevelUseRegex := false;
        FAddPrefixSpace := false;
        Exit;
      end;
      if MatchesFalconSequence(InnerArr) then
      begin
        FFalconPreTok := true;
        FByteLevel := true;
        FByteLevelUseRegex := false;
        FAddPrefixSpace := false;
        Exit;
      end;
      InnerMax := InnerArr.Count - 1;
      for InnerCnt := 0 to InnerMax do
        AddPreTokenizer(InnerArr.Objects[InnerCnt]);
    end
    else if Kind = 'ByteLevel' then
    begin
      FByteLevel := true;
      FAddPrefixSpace := PreObj.Get('add_prefix_space', false);
      // use_regex (default true): a standalone ByteLevel with use_regex=false
      // skips the GPT-2 regex split (one chunk -> byte alphabet). When a
      // Split pre-tokenizer already ran upstream, the ByteLevel's own
      // use_regex is moot (FSplitPreTok/FDeepSeekPreTok take the split path).
      FByteLevelUseRegex := PreObj.Get('use_regex', true);
    end
    else if Kind = 'BertPreTokenizer' then
      // whitespace split + isolated punctuation; keyed off FWordPiece in
      // EncodeSegment (BertPieces), nothing else to configure
    else if Kind = 'Digits' then
    begin
      // Digits on the RAW text (StarCoder2/SantaCoder: Sequence[Digits,
      // ByteLevel]). Only the digits-BEFORE-ByteLevel order is supported on
      // this generic path -- the digits-AFTER order changes piece boundaries
      // (the digit test then sees the byte-mapped text) and is only handled
      // by the whole-sequence Falcon match above.
      if FByteLevel then
        raise EHFTokenizerError.Create(
          'Unsupported pre_tokenizer order: Digits after ByteLevel');
      FDigitsPreTok := true;
      FDigitsIndividual := PreObj.Get('individual_digits', false);
    end
    else if Kind = 'Metaspace' then
    begin
      // Llama-2/Mistral SentencePiece-BPE: space -> U+2581 replacement,
      // optional prepend, optional split before each replacement.
      FMetaspacePreTok := true;
      FMSReplacement := PreObj.Get('replacement', csMetaspace);
      SubNode := PreObj.Find('prepend_scheme');
      if (SubNode <> nil) and not SubNode.IsNull then
        FMSPrependScheme := SubNode.AsString
      // legacy serialization (tokenizers < 0.14): add_prefix_space
      else if PreObj.Get('add_prefix_space', true) then
        FMSPrependScheme := 'always'
      else
        FMSPrependScheme := 'never';
      FMSSplit := PreObj.Get('split', true);
    end
    else if Kind = 'Split' then
    begin
      // No regex engine is vendored: the shipped pattern is matched
      // verbatim against the known cl100k-family literals and dispatched
      // to the hand-written splitter (SplitCl100kPieces).
      Pattern := '';
      LiteralPattern := '';
      SubNode := PreObj.Find('pattern');
      if (SubNode <> nil) and (SubNode is TJSONObject) then
      begin
        Pattern := TJSONObject(SubNode).Get('Regex', '');
        if Pattern = '' then
          LiteralPattern := TJSONObject(SubNode).Get('String', '');
      end;
      if LiteralPattern <> '' then
      begin
        // LITERAL Split (Gemma-3/4: Split(" ", MergedWithPrevious) after a
        // Replace(" " -> U+2581) normalizer). Only the metaspace /
        // byte-fallback BPE path applies it (see EncodeSegment); a byte-level
        // or regex-split tokenizer combined with it is rejected rather than
        // silently mis-split.
        LiteralBehavior := PreObj.Get('behavior', '');
        if ((LiteralBehavior <> 'MergedWithPrevious') and
          (LiteralBehavior <> 'MergedWithNext') and
          (LiteralBehavior <> 'Isolated') and
          (LiteralBehavior <> 'Removed')) or
          PreObj.Get('invert', false) then
          raise EHFTokenizerError.Create(
            'Unsupported literal Split pre_tokenizer behavior "' +
            LiteralBehavior + '" (MergedWithPrevious, MergedWithNext, ' +
            'Isolated or Removed, invert=false)');
        if FByteLevel or FSplitPreTok or FO200kPreTok or FMetaspacePreTok or
          (FLiteralSplit <> '') then
          raise EHFTokenizerError.Create(
            'Unsupported pre_tokenizer combination: a literal Split is ' +
            'only supported alone on the metaspace BPE path');
        FLiteralSplit := LiteralPattern;
        FLiteralSplitBehavior := LiteralBehavior;
        Exit;
      end;
      if (Pattern = csClipSplitPattern) or
        (Pattern = csClipSpecialSplitPrefix + csClipSplitPattern) then
      begin
        // The special-token alternatives need no code: an uncased one splits
        // into the same pieces, and ByteLevel's regex re-splits a cased one.
        if (PreObj.Get('behavior', '') <> 'Removed') or
          not PreObj.Get('invert', false) then
          raise EHFTokenizerError.Create('Unsupported CLIP Split behavior "' +
            PreObj.Get('behavior', '') + '" (only Removed, invert=true)');
        FClipPreTok := true;
        Exit;
      end;
      if (PreObj.Get('behavior', '') <> 'Isolated') or
        PreObj.Get('invert', false) then
        raise EHFTokenizerError.Create(
          'Unsupported Split pre_tokenizer behavior "' +
          PreObj.Get('behavior', '') + '" (only Isolated, invert=false)');
      ApplySplitPattern(Pattern);
    end
    else
      raise EHFTokenizerError.Create(
        'Unsupported pre_tokenizer type: ' + Kind);
  end;

  procedure AddDecoder(DecObj: TJSONObject);
  var
    Kind: string;
    InnerArr: TJSONArray;
    InnerCnt, InnerMax: integer;
  begin
    Kind := DecObj.Get('type', '');
    if Kind = 'Sequence' then
    begin
      InnerArr := DecObj.Arrays['decoders'];
      InnerMax := InnerArr.Count - 1;
      for InnerCnt := 0 to InnerMax do
        AddDecoder(InnerArr.Objects[InnerCnt]);
    end
    else if Kind = 'Replace' then
    begin
      SetLength(FDecReplaceFrom, Length(FDecReplaceFrom) + 1);
      SetLength(FDecReplaceTo, Length(FDecReplaceTo) + 1);
      FDecReplaceFrom[High(FDecReplaceFrom)] :=
        DecObj.Objects['pattern'].Get('String', '');
      FDecReplaceTo[High(FDecReplaceTo)] := DecObj.Get('content', '');
    end
    else if Kind = 'Strip' then
      FDecStripLeft := DecObj.Get('start', 0)
    else if Kind = 'Metaspace' then
    begin
      // replacement -> ' ' on every token, then strip the prepended
      // leading space (unless prepend_scheme/add_prefix_space says never).
      SetLength(FDecReplaceFrom, Length(FDecReplaceFrom) + 1);
      SetLength(FDecReplaceTo, Length(FDecReplaceTo) + 1);
      FDecReplaceFrom[High(FDecReplaceFrom)] :=
        DecObj.Get('replacement', csMetaspace);
      FDecReplaceTo[High(FDecReplaceTo)] := ' ';
      Node := DecObj.Find('prepend_scheme');
      if (Node <> nil) and not Node.IsNull then
      begin
        if Node.AsString <> 'never' then FDecStripLeft := 1;
      end
      else if DecObj.Get('add_prefix_space', true) then
        FDecStripLeft := 1;
    end
    else if Kind = 'WordPiece' then
    begin
      FWPPrefix := DecObj.Get('prefix', '##');
      FDecWordPieceCleanup := DecObj.Get('cleanup', true);
    end
    else if (Kind = 'ByteLevel') or (Kind = 'ByteFallback') or
      (Kind = 'Fuse') then
      // ByteLevel/ByteFallback decoding is keyed off the model flags;
      // Fuse only concatenates, which Decode does anyway.
    else
      raise EHFTokenizerError.Create('Unsupported decoder type: ' + Kind);
  end;

var
  RawJson: string;
begin
  // Raw SentencePiece .model protobuf dispatch: by extension, or by sniffing
  // the first byte (every tokenizer.json starts with '{'; a ModelProto
  // starts with the protobuf tag 0x0A for field 1 = pieces).
  if LowerCase(ExtractFileExt(FileName)) = '.model' then
  begin
    LoadSentencePieceModel(FileName);
    Exit;
  end;
  RaiseIfGitLfsPointer(FileName, EHFTokenizerError);
  ClearState();
  DetectKeyMangling();
  RawJson := HFReadFileBytes(FileName);
  // Sniff: a non-'{' first non-whitespace byte means this is a binary
  // ModelProto saved under a non-.model name (e.g. some tokenizer.model).
  if (Length(RawJson) > 0) and (RawJson[1] <> '{') and (RawJson[1] <> #$EF) then
  begin
    LoadSentencePieceModel(FileName);
    Exit;
  end;
  // decode \uXXXX up front (see DecodeUnicodeEscapes), shield object keys
  // longer than fpjson's 255-byte member-name limit (see
  // HFShieldLongJSONKeys: GPT-NeoX-lineage vocabs carry whitespace-run
  // keys up to 1024 bytes) and parse raw
  ShieldedKeys := TStringList.Create();
  Root := nil;
  try
    Root := ParseJSONRaw(HFShieldLongJSONKeys(
      DecodeUnicodeEscapes(RawJson), ShieldedKeys), FileName);
    if not (Root is TJSONObject) then
      raise EHFTokenizerError.Create('tokenizer.json: root is not an object');
    RootObj := TJSONObject(Root);

    // ---- model -------------------------------------------------
    ModelObj := RootObj.Objects['model'];
    FWordPiece := ModelObj.Get('type', '') = 'WordPiece';
    FUnigram := ModelObj.Get('type', '') = 'Unigram';
    // pre-2021 tokenizer.json files (e.g. openai-community/gpt2) omit
    // model.type entirely; the merges key marks them as BPE
    if (not FWordPiece) and (not FUnigram) and
      (ModelObj.Get('type', '') <> 'BPE') and
      not ((ModelObj.Get('type', '') = '') and
        (ModelObj.IndexOfName('merges') >= 0)) then
      raise EHFTokenizerError.Create('Unsupported model.type "' +
        ModelObj.Get('type', '') +
        '" (only BPE, WordPiece and Unigram are supported)');
    FByteFallback := ModelObj.Get('byte_fallback', false);
    FFuseUnk := ModelObj.Get('fuse_unk', false);
    FIgnoreMerges := ModelObj.Get('ignore_merges', false);
    if FWordPiece then
    begin
      FWPPrefix := ModelObj.Get('continuing_subword_prefix', '##');
      FWPMaxChars := ModelObj.Get('max_input_chars_per_word', 100);
    end
    else if not FUnigram then
    begin
      FEndOfWordSuffix := ModelObj.Get('end_of_word_suffix', '');
      if ModelObj.Get('continuing_subword_prefix', '') <> '' then
        raise EHFTokenizerError.Create('Unsupported BPE ' +
          'continuing_subword_prefix "' +
          ModelObj.Get('continuing_subword_prefix', '') + '"');
    end;

    // vocab. BPE/WordPiece: an object token -> id. Unigram: an ARRAY of
    // [piece, log_prob] pairs whose 0-based index IS the id.
    if FUnigram then
    begin
      VocabArr := ModelObj.Arrays['vocab'];
      VocabCnt := VocabArr.Count;
      SetLength(FIdToToken, VocabCnt);
      SetLength(FUniScore, VocabCnt);
      FUniMinScore := 0;
      FUniMaxPieceChars := 1;
      VocabCntM1 := VocabCnt - 1;
      FVocab.Sorted := false;
      for Cnt := 0 to VocabCntM1 do
      begin
        SubArr := TJSONArray(VocabArr.Items[Cnt]);
        Content := FixJSONKey(SubArr.Strings[0]);
        Score := SubArr.Floats[1];
        FVocab.AddObject(Content, TObject(PtrInt(Cnt)));
        FIdToToken[Cnt] := Content;
        FUniScore[Cnt] := Score;
        if (Cnt = 0) or (Score < FUniMinScore) then FUniMinScore := Score;
        UniCPLen := CodePointCount(Content);
        if UniCPLen > FUniMaxPieceChars then FUniMaxPieceChars := UniCPLen;
      end;
      HFEndBulkFill(FVocab);
      // unk_id is an INDEX into the vocab array (not a token string).
      Node := ModelObj.Find('unk_id');
      if (Node <> nil) and not Node.IsNull then FUnkId := Node.AsInteger;
    end
    else
      LoadBPEVocabObject(ModelObj.Objects['vocab'], ShieldedKeys);

    // merges: ["a b", ...] (old) or [["a","b"], ...] (new).
    // WordPiece (greedy longest-match) and Unigram (Viterbi) have no merges.
    if FWordPiece or FUnigram then
      MergesArr := nil
    else
      MergesArr := ModelObj.Arrays['merges'];
    if MergesArr <> nil then
    begin
    MergesCnt := MergesArr.Count - 1;
    FMerges.Sorted := false;
    for Cnt := 0 to MergesCnt do
    begin
      Node := MergesArr.Items[Cnt];
      if Node is TJSONArray then
      begin
        SubArr := TJSONArray(Node);
        Left := SubArr.Strings[0];
        Right := SubArr.Strings[1];
      end
      else
      begin
        MergeStr := Node.AsString;
        SpacePos := Pos(' ', MergeStr);
        Left := Copy(MergeStr, 1, SpacePos - 1);
        Right := Copy(MergeStr, SpacePos + 1, Length(MergeStr));
      end;
      FMerges.AddObject(Left + csMergeSep + Right, TObject(PtrInt(Cnt)));
    end;
    HFEndBulkFill(FMerges);
    FMergeHashBuilt := false;   // merge pair hash must be rebuilt
    end;

    // unk token
    Node := ModelObj.Find('unk_token');
    if (Node <> nil) and not Node.IsNull then
      FUnkId := VocabFind(Node.AsString);

    // ---- added tokens -------------------------------------------
    Node := RootObj.Find('added_tokens');
    if (Node <> nil) and (Node is TJSONArray) then
    begin
      AddedArr := TJSONArray(Node);
      AddedCnt := AddedArr.Count;
      SetLength(FAddedTokens, AddedCnt);
      FAddedIdIndexBuilt := false;   // added-token id map must be rebuilt
      AddedCntM1 := AddedCnt - 1;
      for Cnt := 0 to AddedCntM1 do
      begin
        Entry := AddedArr.Objects[Cnt];
        FAddedTokens[Cnt].Content := Entry.Get('content', '');
        FAddedTokens[Cnt].Id := Entry.Get('id', -1);
        FAddedTokens[Cnt].Special := Entry.Get('special', false);
        FAddedTokens[Cnt].Normalized := Entry.Get('normalized', false);
        Content := FAddedTokens[Cnt].Content;
        if FAddedTokens[Cnt].Special then
        begin
          if (Content = '<s>') or (Content = '<|startoftext|>') then
            FBosId := FAddedTokens[Cnt].Id;
          if (Content = '</s>') or (Content = '<|endoftext|>') or
            (Content = '<|im_end|>') then
            FEosId := FAddedTokens[Cnt].Id;
          if (Content = '<unk>') and (FUnkId < 0) then
            FUnkId := FAddedTokens[Cnt].Id;
        end;
      end;
      // GPT-2 family: <|endoftext|> doubles as BOS.
      if (FBosId < 0) and (FEosId >= 0) then FBosId := FEosId;
    end;

    // ---- normalizer / pre_tokenizer / decoder -------------------
    HasLowercaseNormalizer := false;
    HasWhitespaceCollapse := false;
    Node := RootObj.Find('normalizer');
    if (Node <> nil) and (Node is TJSONObject) then
      AddNormalizer(TJSONObject(Node));
    Node := RootObj.Find('pre_tokenizer');
    if (Node <> nil) and (Node is TJSONObject) then
      AddPreTokenizer(TJSONObject(Node));
    // The generic Digits path is only wired into the ByteLevel branch of
    // EncodeSegment; accepting it alongside any other pipeline would
    // silently skip the digit isolation.
    if FDigitsPreTok and (not FByteLevel) then
      raise EHFTokenizerError.Create(
        'Unsupported pre_tokenizer: Digits without ByteLevel');
    if (HasLowercaseNormalizer or HasWhitespaceCollapse or
      (FEndOfWordSuffix <> '')) and not FClipPreTok then
      raise EHFTokenizerError.Create('Unsupported tokenizer.json: the ' +
        'Lowercase / Replace(\s+) normalizers and end_of_word_suffix are ' +
        'only supported with the CLIP Split pre_tokenizer');
    if FClipPreTok and ((not FByteLevel) or FAddPrefixSpace) then
      raise EHFTokenizerError.Create('Unsupported CLIP pre_tokenizer: the ' +
        'Split must be followed by ByteLevel(add_prefix_space=false)');
    if FClipPreTok then FBertLowercase := HasLowercaseNormalizer;
    // HF matches a normalized added token in the normalized text; only the
    // CLIP lowercase is modelled (see FindAddedToken).
    HasLowercaseNormalizer := FClipPreTok and HasLowercaseNormalizer;
    AddedCntM1 := High(FAddedTokens);
    for Cnt := 0 to AddedCntM1 do
      if FAddedTokens[Cnt].Normalized then
      begin
        FAddedTokens[Cnt].Normalized := HasLowercaseNormalizer;
        if HasLowercaseNormalizer then
          FAddedTokens[Cnt].Content :=
            LowercaseCodePoints(FAddedTokens[Cnt].Content);
      end;
    Node := RootObj.Find('decoder');
    if (Node <> nil) and (Node is TJSONObject) then
      AddDecoder(TJSONObject(Node));
  finally
    Root.Free;
    ShieldedKeys.Free;
  end;
end;

procedure TNeuralHFTokenizer.LoadBPEVocabObject(VocabObj: TJSONObject;
  ShieldedKeys: TStringList);
var
  Cnt, TokenId, MaxId, MaxVocabPos: integer;
  Content, Restored: string;
begin
  MaxId := -1;
  MaxVocabPos := VocabObj.Count - 1;
  for Cnt := 0 to MaxVocabPos do
    MaxId := Max(MaxId, VocabObj.Items[Cnt].AsInteger);
  SetLength(FIdToToken, MaxId + 1);
  FVocab.Sorted := false;
  for Cnt := 0 to MaxVocabPos do
  begin
    TokenId := VocabObj.Items[Cnt].AsInteger;
    Content := VocabObj.Names[Cnt];
    Restored := HFUnshieldJSONKey(Content, ShieldedKeys);
    if Restored <> Content then
      // shielded long key: raw bytes captured before fpjson, so the
      // widestring-manager mangling FixJSONKey inverts never happened
      Content := Restored
    else
      Content := FixJSONKey(Content);
    FVocab.AddObject(Content, TObject(PtrInt(TokenId)));
    FIdToToken[TokenId] := Content;
  end;
  HFEndBulkFill(FVocab);
end;

procedure TNeuralHFTokenizer.LoadBPEVocabFile(const VocabFile: string);
var
  Root: TJSONData;
  ShieldedKeys: TStringList;
begin
  RaiseIfGitLfsPointer(VocabFile, EHFTokenizerError);
  ClearState();
  DetectKeyMangling();
  Root := nil;
  ShieldedKeys := TStringList.Create();
  try
    Root := ParseJSONRaw(HFShieldLongJSONKeys(
      DecodeUnicodeEscapes(HFReadFileBytes(VocabFile)), ShieldedKeys), VocabFile);
    if not (Root is TJSONObject) then
      raise EHFTokenizerError.Create(VocabFile + ': root is not an object');
    LoadBPEVocabObject(TJSONObject(Root), ShieldedKeys);
  finally
    Root.Free;
    ShieldedKeys.Free;
  end;
end;

procedure TNeuralHFTokenizer.LoadCLIPVocabAndMerges(const VocabFile,
  MergesFile: string);
const
  csSpecialTokens: array[0..1] of string = ('<|startoftext|>',
    '<|endoftext|>');
var
  MergeLines: TStringList;
  MergeLine: string;
  LinePos, MaxLinePos, SpacePos, Rank, SpecialPos, TokenId: integer;
begin
  RaiseIfGitLfsPointer(MergesFile, EHFTokenizerError);
  LoadBPEVocabFile(VocabFile);
  MergeLines := TStringList.Create();
  try
    // merges.txt: an optional '#version' header, then one 'left right' per
    // line; the rank is the line's position among the merges.
    MergeLines.LoadFromFile(MergesFile);
    MaxLinePos := MergeLines.Count - 1;
    Rank := 0;
    FMerges.Sorted := false;
    for LinePos := 0 to MaxLinePos do
    begin
      MergeLine := MergeLines[LinePos];
      if (MergeLine = '') or ((LinePos = 0) and
        (Copy(MergeLine, 1, 9) = '#version:')) then continue;
      SpacePos := Pos(' ', MergeLine);
      if SpacePos <= 1 then
        raise EHFTokenizerError.Create(MergesFile + ': line ' +
          IntToStr(LinePos + 1) + ' is not a "left right" merge.');
      FMerges.AddObject(Copy(MergeLine, 1, SpacePos - 1) + csMergeSep +
        Copy(MergeLine, SpacePos + 1, Length(MergeLine)),
        TObject(PtrInt(Rank)));
      Inc(Rank);
    end;
    HFEndBulkFill(FMerges);
    FMergeHashBuilt := false;   // merge pair hash must be rebuilt
  finally
    MergeLines.Free;
  end;
  // transformers CLIPTokenizer: NFC + lowercase normalizer (whitespace only
  // separates pieces), the CLIP Split regex, ByteLevel, BPE with '</w>'.
  FClipPreTok := true;
  FByteLevel := true;
  FEndOfWordSuffix := '</w>';
  FNormUnicodeForm := 'NFC';
  FBertLowercase := true;
  FAddedIdIndexBuilt := false;
  for SpecialPos := 0 to High(csSpecialTokens) do
  begin
    TokenId := VocabFind(csSpecialTokens[SpecialPos]);
    if TokenId < 0 then
      raise EHFTokenizerError.Create(VocabFile + ' has no ' +
        csSpecialTokens[SpecialPos] + ' token.');
    SetLength(FAddedTokens, Length(FAddedTokens) + 1);
    FAddedTokens[High(FAddedTokens)].Content := csSpecialTokens[SpecialPos];
    FAddedTokens[High(FAddedTokens)].Id := TokenId;
    FAddedTokens[High(FAddedTokens)].Special := true;
  end;
  FBosId := FAddedTokens[0].Id;
  FEosId := FAddedTokens[1].Id;
  FUnkId := FEosId;
end;

function TNeuralHFTokenizer.EncodeCLIPText(const Text: string;
  TokenIds: TNNetVolume; MinTokenCount: integer = 0): integer;
var
  TextIds: TNeuralIntegerArray;
  TokenPos, MaxTokenPos: integer;
begin
  if (FBosId < 0) or (FEosId < 0) then
    raise EHFTokenizerError.Create('EncodeCLIPText: the tokenizer has no start ' +
      'or end token.');
  TextIds := Encode(Text);
  Result := Length(TextIds) + 2;
  TokenIds.ReSize(Max(Result, MinTokenCount), 1, 1);
  TokenIds.Fill(FEosId);
  TokenIds.FData[0] := FBosId;
  MaxTokenPos := High(TextIds);
  for TokenPos := 0 to MaxTokenPos do
    TokenIds.FData[TokenPos + 1] := TextIds[TokenPos];
end;

type
  TMergeCand = record
    Left, Right: string;
    LeftId, RightId, PieceId, LenL, LenR, Seq: integer;
    PieceScore: double;
  end;
  TMergeCandArray = array of TMergeCand;

// True when A sorts strictly before B under (-PieceScore, PieceId, LenL,
// LenR, Seq).
function MergeCandBefore(const A, B: TMergeCand): boolean; inline;
begin
  if A.PieceScore <> B.PieceScore then exit(A.PieceScore > B.PieceScore);
  if A.PieceId <> B.PieceId then exit(A.PieceId < B.PieceId);
  if A.LenL <> B.LenL then exit(A.LenL < B.LenL);
  if A.LenR <> B.LenR then exit(A.LenR < B.LenR);
  Result := A.Seq < B.Seq;
end;

// Median-of-three quicksort over the index permutation Order, ordering by
// MergeCandBefore. Recursion is on the smaller partition only, so the stack
// depth stays O(log n).
procedure SortMergeCandOrder(const Cands: TMergeCandArray;
  var Order: array of integer; ALo, AHi: integer);
var
  Lo, Hi, I, J, Mid, PivotIdx, Swap: integer;
begin
  Lo := ALo;
  Hi := AHi;
  while Lo < Hi do
  begin
    if Hi - Lo < 12 then
    begin
      // small run: insertion sort
      for I := Lo + 1 to Hi do
      begin
        Swap := Order[I];
        J := I - 1;
        while (J >= Lo) and MergeCandBefore(Cands[Swap], Cands[Order[J]]) do
        begin
          Order[J + 1] := Order[J];
          Dec(J);
        end;
        Order[J + 1] := Swap;
      end;
      exit;
    end;
    Mid := Lo + (Hi - Lo) div 2;
    if MergeCandBefore(Cands[Order[Mid]], Cands[Order[Lo]]) then
    begin
      Swap := Order[Mid]; Order[Mid] := Order[Lo]; Order[Lo] := Swap;
    end;
    if MergeCandBefore(Cands[Order[Hi]], Cands[Order[Lo]]) then
    begin
      Swap := Order[Hi]; Order[Hi] := Order[Lo]; Order[Lo] := Swap;
    end;
    if MergeCandBefore(Cands[Order[Hi]], Cands[Order[Mid]]) then
    begin
      Swap := Order[Hi]; Order[Hi] := Order[Mid]; Order[Mid] := Swap;
    end;
    PivotIdx := Order[Mid];
    I := Lo;
    J := Hi;
    repeat
      while MergeCandBefore(Cands[Order[I]], Cands[PivotIdx]) do Inc(I);
      while MergeCandBefore(Cands[PivotIdx], Cands[Order[J]]) do Dec(J);
      if I <= J then
      begin
        Swap := Order[I]; Order[I] := Order[J]; Order[J] := Swap;
        Inc(I);
        Dec(J);
      end;
    until I > J;
    if J - Lo < Hi - I then
    begin
      if Lo < J then SortMergeCandOrder(Cands, Order, Lo, J);
      Lo := I;
    end
    else
    begin
      if I < Hi then SortMergeCandOrder(Cands, Order, I, Hi);
      Hi := J;
    end;
  end;
end;

// Reconstructs the byte-level-BPE merge table (FMerges) from a BPE
// SentencePiece ModelProto's scored pieces. A BPE .model carries NO explicit
// merge list, so we derive it byte-for-byte the way HuggingFace's
// transformers.tokenization_utils_base.generate_merges does for the BPE
// branch of SpmConverter (called with vocab only -> ascending rank order):
//
//   merges = []
//   for piece (in id order):
//     local = [(l, r, piece_id) for each codepoint split where both halves
//              are in the vocab]              # piece_id stands in for "score"
//     local.sort(key=(id_l, id_r))
//     merges += local
//   merges.sort(key=(piece_id, len_cp(l), len_cp(r)))   # STABLE, ascending
//   rank = position in the final list
//
// Both Python len() and slicing are over CODEPOINTS, so the split scan and the
// length keys here iterate codepoints (NextCodePoint), not raw bytes -- this
// matters for the multi-byte learned pieces. Verified id-identical to the
// sentencepiece encoder (TestSentencePieceBPEModelParity) including the
// non-ASCII byte-fallback path; no approximation. With PieceScoreV (GGUF
// "llama") the merged piece's score is the first key, highest first.
procedure TNeuralHFTokenizer.ReconstructBPEMerges(
  const PieceTextV: array of string; APieceCount: integer;
  const PieceScoreV: array of double);
var
  Cands: TMergeCandArray;
  Order: array of integer;      // permutation produced by the final sort
  Boundaries: array of integer; // 1-based byte offsets of codepoint starts
  NumCP, Pos, CnPiece, SplitI, ByteSplit, LId, RId, NLocal, I, J, Seq: integer;
  L, R, Piece: string;
  Tmp: TMergeCand;
  LocalStart, NCand: integer;
  APieceCountM1, NumCPM1, CandsHi: integer;
begin
  Seq := 0;
  NCand := 0;
  SetLength(Cands, 0);
  APieceCountM1 := APieceCount - 1;
  for CnPiece := 0 to APieceCountM1 do
  begin
    Piece := PieceTextV[CnPiece];
    if Piece = '' then continue;
    // Codepoint boundary table (1-based byte offsets, plus end sentinel).
    SetLength(Boundaries, Length(Piece) + 1);
    NumCP := 0;
    Pos := 1;
    while Pos <= Length(Piece) do
    begin
      Boundaries[NumCP] := Pos;
      NextCodePoint(Piece, Pos);
      Inc(NumCP);
    end;
    Boundaries[NumCP] := Pos;
    if NumCP < 2 then continue;  // single codepoint -> no split
    LocalStart := NCand;
    // Each codepoint split (1..NumCP-1) where both halves are in the vocab.
    NumCPM1 := NumCP - 1;
    for SplitI := 1 to NumCPM1 do
    begin
      ByteSplit := Boundaries[SplitI];
      L := Copy(Piece, 1, ByteSplit - 1);
      R := Copy(Piece, ByteSplit, Length(Piece) - ByteSplit + 1);
      LId := VocabFind(L);
      if LId < 0 then continue;
      RId := VocabFind(R);
      if RId < 0 then continue;
      // amortized growth: appending one slot at a time reallocates per merge
      if NCand = Length(Cands) then
        SetLength(Cands, 1024 + Length(Cands) * 2);
      with Cands[NCand] do
      begin
        Left := L; Right := R;
        LeftId := LId; RightId := RId;
        PieceId := CnPiece;
        if CnPiece <= High(PieceScoreV) then PieceScore := PieceScoreV[CnPiece]
        else PieceScore := 0;
        LenL := SplitI;            // codepoint length of L
        LenR := NumCP - SplitI;    // codepoint length of R
        Seq := 0;                  // filled after local sort
      end;
      Inc(NCand);
    end;
    // local sort by (LeftId, RightId) -- insertion sort over this piece's run.
    NLocal := NCand - LocalStart;
    CandsHi := NCand - 1;
    for I := LocalStart + 1 to CandsHi do
    begin
      Tmp := Cands[I];
      J := I - 1;
      while (J >= LocalStart) and
        ((Cands[J].LeftId > Tmp.LeftId) or
         ((Cands[J].LeftId = Tmp.LeftId) and (Cands[J].RightId > Tmp.RightId)))
      do
      begin
        Cands[J + 1] := Cands[J];
        Dec(J);
      end;
      Cands[J + 1] := Tmp;
    end;
    if NLocal = 0 then ;  // silence unused-warning path
  end;

  // Stamp the append/sequence order (after all local sorts) -- this is the
  // tie-break that reproduces Python's stable sort.
  CandsHi := NCand - 1;
  for I := 0 to CandsHi do Cands[I].Seq := I;

  // Final sort by (-PieceScore, PieceId, LenL, LenR, Seq) -> merge rank. Seq is
  // the candidate's unique append index, so the key is a TOTAL order: no two
  // candidates compare equal and the sort needs no stability of its own. Only
  // the permutation is sorted; the record array stays put.
  SetLength(Order, NCand);
  for I := 0 to CandsHi do Order[I] := I;
  SortMergeCandOrder(Cands, Order, 0, CandsHi);

  // Position in the final list IS the rank (lower rank = applied first).
  FMerges.Sorted := false;
  for I := 0 to CandsHi do
  begin
    J := Order[I];
    FMerges.AddObject(Cands[J].Left + csMergeSep + Cands[J].Right,
      TObject(PtrInt(I)));
  end;
  HFEndBulkFill(FMerges);
  FMergeHashBuilt := false;   // merge pair hash must be rebuilt
end;

{ ---------------------------------------------------------------- }
{ Raw SentencePiece ModelProto protobuf reader                      }
{ ---------------------------------------------------------------- }
//
// Hand-decoded protobuf wire format (no vendored proto library). The
// SentencePiece ModelProto (sentencepiece_model.proto) is:
//   field 1  pieces        repeated message SentencePiece
//                            f1 piece (string), f2 score (float/fixed32),
//                            f3 type (enum 1=NORMAL 2=UNKNOWN 3=CONTROL
//                            4=USER_DEFINED 5=UNUSED 6=BYTE)
//   field 2  trainer_spec  message
//                            f3  model_type (1=UNIGRAM 2=BPE 3=WORD 4=CHAR)
//                            f40 unk_id, f41 bos_id, f42 eos_id, f43 pad_id
//   field 3  normalizer_spec (precompiled_charsmap etc. -- ignored here)
// Wire tag = (field_number shl 3) or wire_type; wire_type 0=varint,
// 1=fixed64, 2=length-delimited, 5=fixed32. Negative ids are stored as
// their two's-complement uint64 (e.g. pad_id -1 == high(uint64)).
procedure TNeuralHFTokenizer.LoadSentencePieceModel(const FileName: string);
var
  FS: TFileStream;
  Buf: array of byte;
  BufLen: integer;
  PieceTextV: array of string;  // piece text, id-indexed
  PieceTypeV: array of integer; // piece type, id-indexed
  PieceCount: integer;
  PieceCountM1: integer;
  ModelType: integer;           // trainer_spec.model_type (default UNIGRAM)
  SpmUnk, SpmBos, SpmEos: integer;
  Cnt, UniCPLen: integer;
  Score: single;

  // Reads a base-128 varint at Pos (0-based into Buf), advances Pos.
  function ReadVarint(var Pos: integer): QWord;
  var
    Shift: integer;
    B: byte;
  begin
    Result := 0;
    Shift := 0;
    repeat
      if Pos >= BufLen then
        raise EHFTokenizerError.Create(
          'SentencePiece .model: truncated varint');
      B := Buf[Pos];
      Inc(Pos);
      Result := Result or (QWord(B and $7F) shl Shift);
      Inc(Shift, 7);
    until (B and $80) = 0;
  end;

  // Sign-recovers a uint64 wire id to a signed integer (HF/SPM convention:
  // an "unset" id of -1 is serialized as 2^64-1).
  function ToSignedId(V: QWord): integer;
  begin
    if V > QWord($7FFFFFFFFFFFFFFF) then
      Result := integer(Int64(V))   // negative (e.g. -1)
    else
      Result := integer(V);
  end;

  // Parses one SentencePiece submessage [Start, Stop) into Text/Typ/Score.
  procedure ParsePiece(Start, Stop: integer; out Text: string;
    out Typ: integer; out PScore: single);
  var
    P, FieldNum, WireType, Len: integer;
    V: QWord;
    U: cardinal;
  begin
    Text := '';
    Typ := 1; // NORMAL
    PScore := 0;
    P := Start;
    while P < Stop do
    begin
      V := ReadVarint(P);
      FieldNum := integer(V shr 3);
      WireType := integer(V and 7);
      case WireType of
        0: // varint  -> f3 type
          begin
            V := ReadVarint(P);
            if FieldNum = 3 then Typ := integer(V);
          end;
        1: Inc(P, 8); // fixed64 (none used in a piece)
        2: // length-delimited -> f1 piece string
          begin
            Len := integer(ReadVarint(P));
            if FieldNum = 1 then
            begin
              SetLength(Text, Len);
              if Len > 0 then Move(Buf[P], Text[1], Len);
            end;
            Inc(P, Len);
          end;
        5: // fixed32 -> f2 score (little-endian IEEE-754 single)
          begin
            if P + 4 > Stop then
              raise EHFTokenizerError.Create(
                'SentencePiece .model: truncated fixed32');
            U := cardinal(Buf[P]) or (cardinal(Buf[P + 1]) shl 8) or
              (cardinal(Buf[P + 2]) shl 16) or (cardinal(Buf[P + 3]) shl 24);
            if FieldNum = 2 then PScore := single((@U)^);
            Inc(P, 4);
          end;
      else
        raise EHFTokenizerError.Create(
          'SentencePiece .model: bad wire type in piece');
      end;
    end;
  end;

  // Parses the trainer_spec submessage [Start, Stop): model_type + ids.
  procedure ParseTrainerSpec(Start, Stop: integer);
  var
    P, FieldNum, WireType, Len: integer;
    V: QWord;
  begin
    P := Start;
    while P < Stop do
    begin
      V := ReadVarint(P);
      FieldNum := integer(V shr 3);
      WireType := integer(V and 7);
      case WireType of
        0:
          begin
            V := ReadVarint(P);
            case FieldNum of
              3:  ModelType := integer(V);
              40: SpmUnk := ToSignedId(V);
              41: SpmBos := ToSignedId(V);
              42: SpmEos := ToSignedId(V);
              // 43 = pad_id (unused here)
            end;
          end;
        1: Inc(P, 8);
        2: begin Len := integer(ReadVarint(P)); Inc(P, Len); end;
        5: Inc(P, 4);
      else
        raise EHFTokenizerError.Create(
          'SentencePiece .model: bad wire type in trainer_spec');
      end;
    end;
  end;

  // Top-level ModelProto walk: collect pieces (field 1) and trainer_spec
  // (field 2). normalizer_spec (field 3) and everything else is skipped.
  procedure ParseModelProto();
  var
    P, FieldNum, WireType, Len: integer;
    V: QWord;
    PText: string;
    PTyp: integer;
  begin
    P := 0;
    while P < BufLen do
    begin
      V := ReadVarint(P);
      FieldNum := integer(V shr 3);
      WireType := integer(V and 7);
      case WireType of
        0: ReadVarint(P);
        1: Inc(P, 8);
        2:
          begin
            Len := integer(ReadVarint(P));
            if FieldNum = 1 then // a SentencePiece
            begin
              ParsePiece(P, P + Len, PText, PTyp, Score);
              if PieceCount >= Length(PieceTextV) then
              begin
                SetLength(PieceTextV, Length(PieceTextV) * 2 + 16);
                SetLength(PieceTypeV, Length(PieceTextV));
                SetLength(FUniScore, Length(PieceTextV));
              end;
              PieceTextV[PieceCount] := PText;
              PieceTypeV[PieceCount] := PTyp;
              FUniScore[PieceCount] := Score;
              Inc(PieceCount);
            end
            else if FieldNum = 2 then // trainer_spec
              ParseTrainerSpec(P, P + Len);
            Inc(P, Len);
          end;
        5: Inc(P, 4);
      else
        raise EHFTokenizerError.Create(
          'SentencePiece .model: bad wire type at top level');
      end;
    end;
  end;

begin
  RaiseIfGitLfsPointer(FileName, EHFTokenizerError);
  ClearState();
  // NOTE: DetectKeyMangling() is intentionally NOT called -- the .model
  // reader handles raw bytes itself (no fpjson involved), so no key
  // mangling can occur and the probe (which parses JSON) would be wasted.
  FS := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    BufLen := FS.Size;
    SetLength(Buf, BufLen);
    if BufLen > 0 then FS.ReadBuffer(Buf[0], BufLen);
  finally
    FS.Free;
  end;

  PieceCount := 0;
  ModelType := 1;   // UNIGRAM default (matches SPM proto default)
  SpmUnk := -1;
  SpmBos := -1;
  SpmEos := -1;
  ParseModelProto();

  if (ModelType <> 1) and (ModelType <> 2) then
    raise EHFTokenizerError.Create(
      'SentencePiece .model: only the UNIGRAM and BPE model_types are ' +
      'supported by the raw-.model reader (model_type=' + IntToStr(ModelType) +
      '; WORD/CHAR not supported -- use tokenizer.json instead).');
  if PieceCount = 0 then
    raise EHFTokenizerError.Create('SentencePiece .model: no pieces found.');

  // Populate the SAME internal structures the tokenizer.json path uses:
  // FVocab (token->id), FIdToToken (id->token); for UNIGRAM also FUniScore /
  // FUniMinScore; for BPE the reconstructed FMerges (see below). The 0-based
  // piece index IS the id.
  FUnigram := ModelType = 1;
  SetLength(FIdToToken, PieceCount);
  SetLength(FUniScore, PieceCount);
  FUniMinScore := 0;
  FUniMaxPieceChars := 1;
  FByteFallback := false;
  PieceCountM1 := PieceCount - 1;
  FVocab.Sorted := false;
  for Cnt := 0 to PieceCountM1 do
  begin
    FVocab.AddObject(PieceTextV[Cnt], TObject(PtrInt(Cnt)));
    FIdToToken[Cnt] := PieceTextV[Cnt];
    if (Cnt = 0) or (FUniScore[Cnt] < FUniMinScore) then
      FUniMinScore := FUniScore[Cnt];
    UniCPLen := CodePointCount(PieceTextV[Cnt]);
    if UniCPLen > FUniMaxPieceChars then FUniMaxPieceChars := UniCPLen;
    // SentencePiece BYTE pieces (type 6) are the <0x00>..<0xFF> byte-
    // fallback alphabet. Their presence means byte_fallback=true: unknown
    // bytes route through <0xNN> on encode and those pieces decode back to
    // their raw byte (EmitTokenOrFallback / DecodeToken), so a run of byte
    // pieces reassembles the original multi-byte UTF-8 sequence.
    if PieceTypeV[Cnt] = 6 then FByteFallback := true;
  end;
  HFEndBulkFill(FVocab);

  // model_type=BPE: the ModelProto stores ONLY scored pieces -- no explicit
  // merge list (unlike a tokenizer.json BPE model). Reconstruct the merges
  // from the pieces, byte-for-byte matching HuggingFace's
  // transformers.tokenization_utils_base.generate_merges (the algorithm
  // SpmConverter uses for model_type==BPE):
  //   * vocab = {piece -> id}; iterate pieces in id order.
  //   * for each piece, for every split point (l, r) with BOTH halves in the
  //     vocab, collect a candidate merge; within one piece the candidates are
  //     ordered by (id_l, id_r).
  //   * concatenate all candidates (pieces in id order), then STABLE-sort the
  //     whole list by (id of the merged piece, len(l), len(r)) ascending --
  //     the resulting order IS the merge rank.
  // The metaspace + reconstructed-merge + byte-fallback path is then routed
  // through the SAME BPEWord / EmitTokenOrFallback machinery the GGUF "gpt2"
  // and tokenizer.json BPE paths use. Verified id-identical to the
  // sentencepiece encoder over ASCII *and* non-ASCII (byte-fallback) inputs
  // by TestSentencePieceBPEModelParity -- no approximation, full parity.
  if ModelType = 2 then
    ReconstructBPEMerges(PieceTextV, PieceCount, []);

  // Special-token ids straight from trainer_spec (authoritative for SPM).
  if SpmUnk >= 0 then FUnkId := SpmUnk;
  if SpmBos >= 0 then FBosId := SpmBos;
  if SpmEos >= 0 then FEosId := SpmEos;

  // SentencePiece always uses the Metaspace convention: add_dummy_prefix
  // prepends U+2581 and every space becomes U+2581. Wire the SAME
  // pre-tokenizer + decoder the tokenizer.json Unigram path gets from its
  // Metaspace pre_tokenizer / decoder entries (prepend always, split on the
  // metaspace, replacement U+2581 -> ' ' on decode, strip one leading space).
  FMetaspacePreTok := true;
  FMSReplacement := csMetaspace;
  FMSPrependScheme := 'always';
  FMSSplit := true;
  SetLength(FDecReplaceFrom, 1);
  SetLength(FDecReplaceTo, 1);
  FDecReplaceFrom[0] := csMetaspace;
  FDecReplaceTo[0] := ' ';
  FDecStripLeft := 1;

  // Expose the special pieces as added tokens so they round-trip verbatim
  // in the input text and Decode(skip_special_tokens) drops them, matching
  // the tokenizer.json path's added_tokens handling.
  SetLength(FAddedTokens, 0);
  FAddedIdIndexBuilt := false;   // added-token id map must be rebuilt
  PieceCountM1 := PieceCount - 1;
  for Cnt := 0 to PieceCountM1 do
    if (PieceTypeV[Cnt] = 2) or (PieceTypeV[Cnt] = 3) then // UNKNOWN/CONTROL
    begin
      SetLength(FAddedTokens, Length(FAddedTokens) + 1);
      FAddedTokens[High(FAddedTokens)].Content := PieceTextV[Cnt];
      FAddedTokens[High(FAddedTokens)].Id := Cnt;
      FAddedTokens[High(FAddedTokens)].Special := true;
    end;
end;

procedure TNeuralHFTokenizer.ApplySplitPattern(const Pattern: string);
begin
  if Pattern = csQwen2SplitPattern then
  begin
    FSplitDigitsMax := 1;
    FSplitPreTok := true;
  end
  else if Pattern = csQwen35SplitPattern then
  begin
    // Qwen2 pattern with [\p{L}\p{M}]+ letter runs (marks join) and a
    // \p{M}-excluding punct class -- same splitter, marks-join mode.
    FSplitDigitsMax := 1;
    FSplitMarksJoin := true;
    FSplitPreTok := true;
  end
  else if Pattern = csCl100kSplitPattern then
  begin
    FSplitDigitsMax := 3;
    FSplitPreTok := true;
  end
  else if (Pattern = csO200kSplitPattern) or
    (Pattern = csO200kHarmonySplitPattern) then
  begin
    // case-aware multi-alternation splitter (distinct from cl100k);
    // SplitO200kPieces splits the harmony variant (gpt-oss) alike
    FSplitDigitsMax := 3;
    FO200kContractions := true;
    FO200kPreTok := true;
  end
  else if Pattern = csNemotronHSplitPattern then
  begin
    FSplitDigitsMax := 1;
    FO200kPreTok := true;
  end
  else
    raise EHFTokenizerError.Create(
      'Unsupported Split pre_tokenizer pattern (only the Qwen2, ' +
      'Qwen3.5, Llama-3/cl100k, o200k and Nemotron-H patterns are ' +
      'recognized): ' +
      Pattern);
end;

procedure TNeuralHFTokenizer.ApplyGGUFPreTokenizerName(const PreName: string);
begin
  // A file without the key gets the cl100k split; llama.cpp gives "dbrx" the
  // llama3 regex and "refact" the smollm one (digits, then the GPT-2 regex).
  if (PreName = '') or (PreName = 'llama-bpe') or (PreName = 'llama3') or
    (PreName = 'llama-v3') or (PreName = 'dbrx') then
    ApplySplitPattern(csCl100kSplitPattern)
  else if PreName = 'qwen2' then
    ApplySplitPattern(csQwen2SplitPattern)
  else if (PreName = 'smollm') or (PreName = 'refact') then
  begin
    FDigitsPreTok := true;
    FDigitsIndividual := true;
  end
  // "default" and "gpt-2": the ByteLevel GPT-2 regex ClearState leaves set.
  else if (PreName <> 'default') and (PreName <> 'gpt-2') then
    raise EHFTokenizerError.Create('GGUF tokenizer.ggml.pre "' + PreName +
      '" is not supported (only qwen2, llama-bpe, llama3, llama-v3, dbrx, ' +
      'smollm, refact, default and gpt-2).');
end;

function TNeuralHFTokenizer.GGUFPreTokenizerName(): string;
begin
  Result := '';
  if FDeepSeekPreTok or FO200kPreTok or FFalconPreTok or FClipPreTok or
    FMetaspacePreTok or (FLiteralSplit <> '') or FSplitMarksJoin or
    FAddPrefixSpace then
    exit;
  if FSplitPreTok then
  begin
    if FDigitsPreTok then exit;
    if FSplitDigitsMax = 1 then Result := 'qwen2'
    else if FSplitDigitsMax = 3 then Result := 'llama-bpe';
  end
  else if FByteLevelUseRegex then
  begin
    if not FDigitsPreTok then Result := 'gpt-2'
    else if FDigitsIndividual then Result := 'smollm';
  end;
end;

procedure TNeuralHFTokenizer.LoadFromGGUF(const FileName: string);
// GGUF tokenizer.ggml.token_type enum (llama.cpp llama_token_attr / the
// legacy llama_token_type values shipped in tokenizer.ggml.token_type):
//   1 = NORMAL, 2 = UNKNOWN, 3 = CONTROL, 4 = USER_DEFINED, 5 = UNUSED,
//   6 = BYTE. CONTROL / UNKNOWN / USER_DEFINED pieces are exposed as added
//   tokens so they round-trip verbatim; Decode(skip_special) drops them,
//   except the "gpt2" path's USER_DEFINED pieces, which are not special.
var
  Reader: TNNetGGUFReader;
  Model, Arch: string;
  TokCount, Cnt, TokCountM1: integer;
  ScoreCount, TypeCount, MergeCount, MergeCountM1: Int64;
  HasScores, HasTypes: boolean;
  TokType: integer;
  Content, MergeStr, Left, Right: string;
  SpacePos: integer;
  UniCPLen: integer;
  MetaBos, MetaEos, MetaUnk: Int64;
  AddSpacePrefix: boolean;
begin
  ClearState();
  // No JSON is involved (the GGUF reader handles raw bytes), so the fpjson
  // key-mangling probe would be wasted, like the .model path.
  Reader := TNNetGGUFReader.Create(FileName);
  try
    Model := Reader.GetMetaString('tokenizer.ggml.model', '');
    if Model = '' then
      raise EHFTokenizerError.Create('GGUF: no tokenizer.ggml.model metadata ' +
        'in ' + FileName + ' (file carries no embedded tokenizer).');

    TokCount := integer(Reader.GetMetaArrayCount('tokenizer.ggml.tokens'));
    if TokCount = 0 then
      raise EHFTokenizerError.Create('GGUF: tokenizer.ggml.tokens is empty ' +
        'in ' + FileName + '.');
    TokCountM1 := TokCount - 1;

    ScoreCount := Reader.GetMetaArrayCount('tokenizer.ggml.scores');
    TypeCount := Reader.GetMetaArrayCount('tokenizer.ggml.token_type');
    HasScores := ScoreCount = TokCount;
    HasTypes := TypeCount = TokCount;

    // ---- vocab (the 0-based array index IS the id) ----
    SetLength(FIdToToken, TokCount);
    FUniMaxPieceChars := 1;
    FVocab.Sorted := false;
    for Cnt := 0 to TokCountM1 do
    begin
      Content := Reader.GetMetaArrayString('tokenizer.ggml.tokens', Cnt);
      FVocab.AddObject(Content, TObject(PtrInt(Cnt)));
      FIdToToken[Cnt] := Content;
      UniCPLen := CodePointCount(Content);
      if UniCPLen > FUniMaxPieceChars then FUniMaxPieceChars := UniCPLen;
    end;
    HFEndBulkFill(FVocab);

    // ---- special-token ids (authoritative scalar metadata) ----
    MetaBos := Reader.GetMetaInt('tokenizer.ggml.bos_token_id', -1);
    MetaEos := Reader.GetMetaInt('tokenizer.ggml.eos_token_id', -1);
    MetaUnk := Reader.GetMetaInt('tokenizer.ggml.unknown_token_id', -1);
    if MetaBos >= 0 then FBosId := integer(MetaBos);
    if MetaEos >= 0 then FEosId := integer(MetaEos);
    if MetaUnk >= 0 then FUnkId := integer(MetaUnk);

    if (Model = 'llama') or (Model = 't5') then
    begin
      // SentencePiece with scores: "t5" is Unigram (Viterbi), "llama" is BPE.
      // Both: U+2581 for space, <0xNN> byte fallback.
      FUnigram := Model = 't5';
      FByteFallback := true;
      SetLength(FUniScore, TokCount);
      FUniMinScore := 0;
      for Cnt := 0 to TokCountM1 do
      begin
        if HasScores
        then FUniScore[Cnt] :=
          Reader.GetMetaArrayNumber('tokenizer.ggml.scores', Cnt)
        else FUniScore[Cnt] := 0;
        if (Cnt = 0) or (FUniScore[Cnt] < FUniMinScore) then
          FUniMinScore := FUniScore[Cnt];
      end;
      // An absent key means "prepend", except on Gemma files, whose Hugging
      // Face tokenizer.json has no Prepend normalizer.
      Arch := Reader.GetMetaString('general.architecture', '');
      AddSpacePrefix := Reader.GetMetaBool('tokenizer.ggml.add_space_prefix',
        (Arch <> 'gemma') and (Arch <> 'gemma2') and (Arch <> 'gemma3'));
      if FUnigram then
      begin
        // Metaspace pre-tokenizer (same wiring the .model path uses).
        FMetaspacePreTok := true;
        FMSReplacement := csMetaspace;
        if AddSpacePrefix then FMSPrependScheme := 'always'
        else FMSPrependScheme := 'never';
      end
      else
      begin
        // llama.cpp's SentencePiece BPE merges the highest-score pair first,
        // prepends U+2581 even before a space and merges across U+2581: the
        // Prepend + Replace normalizer pair.
        ReconstructBPEMerges(FIdToToken, TokCount, FUniScore);
        if AddSpacePrefix then FNormPrepend := csMetaspace;
        SetLength(FNormReplaceFrom, 1);
        SetLength(FNormReplaceTo, 1);
        FNormReplaceFrom[0] := ' ';
        FNormReplaceTo[0] := csMetaspace;
      end;
      SetLength(FDecReplaceFrom, 1);
      SetLength(FDecReplaceTo, 1);
      FDecReplaceFrom[0] := csMetaspace;
      FDecReplaceTo[0] := ' ';
      FDecStripLeft := 1;

      // Expose CONTROL / UNKNOWN / USER_DEFINED pieces as added tokens.
      SetLength(FAddedTokens, 0);
      FAddedIdIndexBuilt := false;   // added-token id map must be rebuilt
      for Cnt := 0 to TokCountM1 do
      begin
        if HasTypes
        then TokType := integer(Round(
          Reader.GetMetaArrayNumber('tokenizer.ggml.token_type', Cnt)))
        else TokType := 1;
        if (TokType = 2) or (TokType = 3) or (TokType = 4) then
        begin
          SetLength(FAddedTokens, Length(FAddedTokens) + 1);
          FAddedTokens[High(FAddedTokens)].Content := FIdToToken[Cnt];
          FAddedTokens[High(FAddedTokens)].Id := Cnt;
          FAddedTokens[High(FAddedTokens)].Special := true;
          FAddedTokens[High(FAddedTokens)].UserDefined := TokType = 4;
        end;
      end;
    end
    else if Model = 'gpt2' then
    begin
      FByteLevel := true;
      ApplyGGUFPreTokenizerName(
        Reader.GetMetaString('tokenizer.ggml.pre', ''));
      MergeCount := Reader.GetMetaArrayCount('tokenizer.ggml.merges');
      MergeCountM1 := MergeCount - 1;
      FMerges.Sorted := false;
      for Cnt := 0 to MergeCountM1 do
      begin
        MergeStr := Reader.GetMetaArrayString('tokenizer.ggml.merges', Cnt);
        SpacePos := Pos(' ', MergeStr);
        if SpacePos <= 0 then continue;
        Left := Copy(MergeStr, 1, SpacePos - 1);
        Right := Copy(MergeStr, SpacePos + 1, Length(MergeStr));
        FMerges.AddObject(Left + csMergeSep + Right, TObject(PtrInt(Cnt)));
      end;
      HFEndBulkFill(FMerges);
      FMergeHashBuilt := false;   // merge pair hash must be rebuilt

      // CONTROL pieces become special added tokens (e.g. <|endoftext|>);
      // USER_DEFINED pieces (e.g. Qwen3's <think>) non-special ones, so
      // Decode(skip_special) keeps them.
      SetLength(FAddedTokens, 0);
      FAddedIdIndexBuilt := false;   // added-token id map must be rebuilt
      for Cnt := 0 to TokCountM1 do
      begin
        if HasTypes
        then TokType := integer(Round(
          Reader.GetMetaArrayNumber('tokenizer.ggml.token_type', Cnt)))
        else TokType := 1;
        if (TokType = 3) or (TokType = 4) then
        begin
          SetLength(FAddedTokens, Length(FAddedTokens) + 1);
          FAddedTokens[High(FAddedTokens)].Content := FIdToToken[Cnt];
          FAddedTokens[High(FAddedTokens)].Id := Cnt;
          FAddedTokens[High(FAddedTokens)].Special := TokType = 3;
        end;
      end;
      // GPT-2 family: <|endoftext|> doubles as BOS when no explicit bos id.
      if (FBosId < 0) and (FEosId >= 0) then FBosId := FEosId;
    end
    else
      raise EHFTokenizerError.Create('GGUF tokenizer.ggml.model "' + Model +
        '" is not supported (only "llama" SentencePiece BPE, "t5" Unigram ' +
        'and "gpt2" byte-level BPE; "bert"/"no_vocab" are deferred).');
  finally
    Reader.Free;
  end;
end;

procedure TNeuralHFTokenizer.SaveTokenizerToGGUF(Writer: TNNetGGUFWriter);
// Inverse of LoadFromGGUF: serialize the in-memory vocab/merges/specials into
// a tokenizer.ggml.* metadata block. token_type follows the llama.cpp enum
// (1=NORMAL, 2=UNKNOWN, 3=CONTROL); added special pieces are tagged CONTROL
// (the unk piece UNKNOWN) so the reader re-exposes them as added tokens.
var
  TokCount, Cnt, SepPos, Rank, MaxRank, Mi, MergesNum: integer;
  TokCountM1, MergesNumM1, MergesHi, AddedHi: integer;
  Tokens, Merges: array of string;
  Scores: array of single;
  Types: array of Int64;
  Sep, Combined, Left, Right, PreName: string;
begin
  if Writer = nil then
    raise EHFTokenizerError.Create('SaveTokenizerToGGUF: nil writer.');
  if FWordPiece then
    raise EHFTokenizerError.Create('SaveTokenizerToGGUF: the WordPiece (BERT) ' +
      'path has no GGUF "bert" tokenizer.ggml.model yet (only byte-level BPE ' +
      '"gpt2", Unigram "t5" and SentencePiece BPE "llama").');
  if FEndOfWordSuffix <> '' then
    raise EHFTokenizerError.Create('SaveTokenizerToGGUF: GGUF has no field ' +
      'for the CLIP end_of_word_suffix "' + FEndOfWordSuffix + '".');

  TokCount := Length(FIdToToken);
  if TokCount = 0 then
    raise EHFTokenizerError.Create('SaveTokenizerToGGUF: empty vocabulary ' +
      '(load a tokenizer first).');

  // ---- id-indexed tokens / scores / token_type ----
  SetLength(Tokens, TokCount);
  SetLength(Scores, TokCount);
  SetLength(Types, TokCount);
  TokCountM1 := TokCount - 1;
  for Cnt := 0 to TokCountM1 do
  begin
    Tokens[Cnt] := FIdToToken[Cnt];
    if Cnt <= High(FUniScore)
    then Scores[Cnt] := FUniScore[Cnt]
    else Scores[Cnt] := 0;
    Types[Cnt] := 1; // NORMAL (overridden below for added/special pieces)
  end;
  // Tag added pieces: special -> CONTROL (3); the unk piece -> UNKNOWN (2);
  // a non-special byte-level piece -> USER_DEFINED (4).
  AddedHi := High(FAddedTokens);
  for Cnt := 0 to AddedHi do
    if (FAddedTokens[Cnt].Id >= 0) and (FAddedTokens[Cnt].Id <= High(Types)) then
    begin
      if FAddedTokens[Cnt].Id = FUnkId then Types[FAddedTokens[Cnt].Id] := 2
      else if FAddedTokens[Cnt].Special then Types[FAddedTokens[Cnt].Id] := 3
      else if FByteLevel then Types[FAddedTokens[Cnt].Id] := 4;
    end;
  if (FUnkId >= 0) and (FUnkId <= High(Types)) and (Types[FUnkId] = 1) then
    Types[FUnkId] := 2;

  if FByteLevel then
  begin
    PreName := GGUFPreTokenizerName();
    if PreName = '' then
      raise EHFTokenizerError.Create('SaveTokenizerToGGUF: this byte-level ' +
        'pre-tokenizer has no tokenizer.ggml.pre value that LoadFromGGUF ' +
        'maps back (supported: qwen2, llama-bpe, smollm, gpt-2).');
    Writer.AddMetaString('tokenizer.ggml.model', 'gpt2');
    Writer.AddMetaString('tokenizer.ggml.pre', PreName);
  end
  else if FUnigram then Writer.AddMetaString('tokenizer.ggml.model', 't5')
  else if (not FMetaspacePreTok) and (FMerges.Count > 0) and
    (Length(FUniScore) = TokCount) and (Length(FNormReplaceFrom) = 1) and
    (FNormReplaceFrom[0] = ' ') and (FNormReplaceTo[0] = csMetaspace) and
    ((FNormPrepend = '') or (FNormPrepend = csMetaspace)) then
    Writer.AddMetaString('tokenizer.ggml.model', 'llama')
  else
    raise EHFTokenizerError.Create('SaveTokenizerToGGUF: this tokenizer is ' +
      'neither byte-level BPE, nor Unigram, nor BPE with scores and the ' +
      'U+2581 Prepend + Replace normalizer; no GGUF model mapping.');
  if FUnigram then
    Writer.AddMetaBool('tokenizer.ggml.add_space_prefix',
      FMSPrependScheme <> 'never')
  else if not FByteLevel then
    Writer.AddMetaBool('tokenizer.ggml.add_space_prefix', FNormPrepend <> '');

  Writer.AddMetaStringArray('tokenizer.ggml.tokens', Tokens);
  Writer.AddMetaFloat32Array('tokenizer.ggml.scores', Scores);
  Writer.AddMetaInt32Array('tokenizer.ggml.token_type', Types);

  // ---- merges (byte-level BPE only), restored to rank order ----
  if FByteLevel and (FMerges.Count > 0) then
  begin
    Sep := csMergeSep;
    MaxRank := 0;
    MergesNum := FMerges.Count;
    MergesNumM1 := MergesNum - 1;
    for Cnt := 0 to MergesNumM1 do
    begin
      Rank := integer(PtrInt(FMerges.Objects[Cnt]));
      if Rank > MaxRank then MaxRank := Rank;
    end;
    // Ranks are dense 0..N-1 (LoadFromFile/LoadFromGGUF assign the array
    // index); slot each "Left Right" string back into its rank position.
    SetLength(Merges, MaxRank + 1);
    MergesHi := High(Merges);
    for Cnt := 0 to MergesHi do Merges[Cnt] := '';
    for Mi := 0 to MergesNumM1 do
    begin
      Combined := FMerges[Mi];
      Rank := integer(PtrInt(FMerges.Objects[Mi]));
      SepPos := Pos(Sep, Combined);
      if SepPos <= 0 then continue;
      Left := Copy(Combined, 1, SepPos - 1);
      Right := Copy(Combined, SepPos + Length(Sep), Length(Combined));
      if (Rank >= 0) and (Rank <= High(Merges)) then
        Merges[Rank] := Left + ' ' + Right;
    end;
    Writer.AddMetaStringArray('tokenizer.ggml.merges', Merges);
  end;

  // ---- scalar special-token ids ----
  if FBosId >= 0 then
    Writer.AddMetaUInt32('tokenizer.ggml.bos_token_id', cardinal(FBosId));
  if FEosId >= 0 then
    Writer.AddMetaUInt32('tokenizer.ggml.eos_token_id', cardinal(FEosId));
  if FUnkId >= 0 then
    Writer.AddMetaUInt32('tokenizer.ggml.unknown_token_id', cardinal(FUnkId));
end;

function TNeuralHFTokenizer.FindAddedToken(const Text, LowerText: string;
  Position: integer; const PlainSpan: TNeuralTextSpan;
  out TokenIndex: integer): boolean;
var
  Cnt, BestLen, ContentLen, AddedHi, TextLen: integer;
  Content: string;
  Source: PChar;
begin
  Result := false;
  TokenIndex := -1;
  BestLen := 0;
  AddedHi := High(FAddedTokens);
  TextLen := Length(Text);
  for Cnt := 0 to AddedHi do
  begin
    Content := FAddedTokens[Cnt].Content;
    ContentLen := Length(Content);
    if FAddedTokens[Cnt].Normalized then Source := @LowerText[Position]
    else Source := @Text[Position];
    // Match Content against the source at Position without a Copy()
    // allocation. Bound + first-byte guards short-circuit before the
    // CompareMem read (BestLen >= 0 => ContentLen >= 1 when the length test
    // passes, so Source[0] and Content[1] are in range).
    if (ContentLen > BestLen) and
      (Position + ContentLen - 1 <= TextLen) and
      (Source^ = Content[1]) and
      CompareMem(Source, @Content[1], ContentLen) then
    begin
      if (PlainSpan.Len > 0) and FIsControlToken[Cnt] and
        (Position < PlainSpan.Start + PlainSpan.Len) and
        (Position + ContentLen > PlainSpan.Start) then continue;
      BestLen := ContentLen;
      TokenIndex := Cnt;
      Result := true;
    end;
  end;
end;

// Builds the id -> FAddedTokens index map and the first-byte prefilter. First
// match wins, matching the linear scan this replaces. Load-time only: never
// called from a decode loop after the first lookup (rule #17).
procedure TNeuralHFTokenizer.BuildAddedIdIndex();
var
  Cnt, AddedHi, MaxId, TokId, MapHi: integer;
  Content: string;
begin
  AddedHi := High(FAddedTokens);
  FillChar(FAddedFirstByte, SizeOf(FAddedFirstByte), 0);
  FHasNormalizedAddedTokens := false;
  for Cnt := 0 to AddedHi do
  begin
    // An empty added token can never match, so it must not pass the prefilter.
    Content := FAddedTokens[Cnt].Content;
    if Content = '' then continue;
    FAddedFirstByte[byte(Content[1])] := true;
    if FAddedTokens[Cnt].Normalized then
    begin
      FHasNormalizedAddedTokens := true;
      FAddedFirstByte[byte(UpCase(Content[1]))] := true;
      // Latin-1 / Latin Extended-A case pairs can differ in the lead byte.
      if (Content[1] >= #$C3) and (Content[1] <= #$C5) then
      begin
        FAddedFirstByte[$C3] := true;
        FAddedFirstByte[$C4] := true;
        FAddedFirstByte[$C5] := true;
      end;
    end;
  end;
  MaxId := -1;
  for Cnt := 0 to AddedHi do
    if FAddedTokens[Cnt].Id > MaxId then MaxId := FAddedTokens[Cnt].Id;
  SetLength(FAddedIdToIndex, MaxId + 1);
  MapHi := MaxId;
  for Cnt := 0 to MapHi do FAddedIdToIndex[Cnt] := -1;
  for Cnt := 0 to AddedHi do
  begin
    TokId := FAddedTokens[Cnt].Id;
    // Negative ids (a malformed added_tokens entry) stay out of the map and
    // fall back to the scan below.
    if (TokId >= 0) and (FAddedIdToIndex[TokId] < 0) then
      FAddedIdToIndex[TokId] := Cnt;
  end;
  FAddedIdIndexBuilt := true;
end;

function TNeuralHFTokenizer.IsAddedTokenId(Id: integer;
  out TokenIndex: integer): boolean;
var
  Cnt, AddedHi: integer;
begin
  Result := false;
  TokenIndex := -1;
  if not FAddedIdIndexBuilt then BuildAddedIdIndex();
  // O(1) for every non-negative id: the map spans 0..MaxAddedId, so an id past
  // its end cannot be an added token at all.
  if Id >= 0 then
  begin
    if Id > High(FAddedIdToIndex) then exit(false);
    TokenIndex := FAddedIdToIndex[Id];
    if TokenIndex >= 0 then exit(true);
    exit(false);
  end;
  // Negative ids only: keep the original scan (first match wins).
  AddedHi := High(FAddedTokens);
  for Cnt := 0 to AddedHi do
    if FAddedTokens[Cnt].Id = Id then
    begin
      TokenIndex := Cnt;
      Exit(true);
    end;
end;

// Code points of a pre-tokenizer segment, and the 1-based byte offset where
// each starts (plus a sentinel one past the last byte).
type
  TPieceCodePoints = array of cardinal;
  TPieceByteOffsets = array of integer;

// Decodes Segment into CPs and CPByte; returns the code point count.
function DecodePieceCodePoints(const Segment: string;
  var CPs: TPieceCodePoints; var CPByte: TPieceByteOffsets): integer;
var
  Position, SegLen: integer;
begin
  SegLen := Length(Segment);
  SetLength(CPs, SegLen);
  SetLength(CPByte, SegLen + 1);
  Result := 0;
  Position := 1;
  while Position <= SegLen do
  begin
    CPByte[Result] := Position;
    CPs[Result] := NextCodePoint(Segment, Position);
    Inc(Result);
  end;
  CPByte[Result] := Position; // sentinel: one past the last byte
  SetLength(CPs, Result);
  SetLength(CPByte, Result + 1);
end;

// [\r\n]
function IsNewlineCP(CP: cardinal): boolean; inline;
begin
  Result := (CP = 10) or (CP = 13);
end;

// 's|'t|'re|'ve|'m|'ll|'d at StartIdx (the (?i:...) form when IgnoreCase):
// the match length, or 0.
function MatchContractionAt(const CPs: TPieceCodePoints; StartIdx: integer;
  IgnoreCase: boolean): integer;
var
  C1, C2: cardinal;
  MaxCPPos: integer;
begin
  Result := 0;
  MaxCPPos := High(CPs);
  if StartIdx > MaxCPPos then Exit;
  if CPs[StartIdx] <> Ord('''') then Exit;
  if StartIdx + 1 > MaxCPPos then Exit;
  C1 := CPs[StartIdx + 1];
  if IgnoreCase and (C1 >= Ord('A')) and (C1 <= Ord('Z')) then Inc(C1, 32);
  if (C1 = Ord('s')) or (C1 = Ord('t')) or (C1 = Ord('m')) or
    (C1 = Ord('d')) then Exit(2);
  if StartIdx + 2 > MaxCPPos then Exit;
  C2 := CPs[StartIdx + 2];
  if IgnoreCase and (C2 >= Ord('A')) and (C2 <= Ord('Z')) then Inc(C2, 32);
  if ((C1 = Ord('r')) and (C2 = Ord('e'))) or
    ((C1 = Ord('v')) and (C2 = Ord('e'))) or
    ((C1 = Ord('l')) and (C2 = Ord('l'))) then Exit(3);
end;

// \p{N}{1,MaxCount} at the number Idx: the last index of the run.
function NumberRunEnd(const CPs: TPieceCodePoints; Idx, Total,
  MaxCount: integer): integer;
var
  DigitCnt: integer;
begin
  Result := Idx;
  DigitCnt := 1;
  while (Result + 1 < Total) and (DigitCnt < MaxCount) and
    IsNumberCP(CPs[Result + 1]) do
  begin
    Inc(Result);
    Inc(DigitCnt);
  end;
end;

// \s*[\r\n]+ | \s+(?!\S) | \s+ at the whitespace Idx: the last index of the
// piece. HasNewlineAlt=false drops \s*[\r\n]+ (the GPT-2 pattern).
function WhitespacePieceEnd(const CPs: TPieceCodePoints; Idx, Total: integer;
  HasNewlineAlt: boolean): integer;
var
  RunEnd, Position: integer;
begin
  RunEnd := Idx;
  while (RunEnd + 1 < Total) and IsWhitespaceCP(CPs[RunEnd + 1]) do
    Inc(RunEnd);
  // \s*[\r\n]+ : up to (and including) the LAST newline in the run
  if HasNewlineAlt then
    for Position := RunEnd downto Idx do
      if IsNewlineCP(CPs[Position]) then Exit(Position);
  // \s+(?!\S) : a run before non-space leaves its last char to attach to
  // what follows; a trailing run, or \s+ on a single char, takes it all
  if (RunEnd + 1 < Total) and (RunEnd > Idx) then Result := RunEnd - 1
  else Result := RunEnd;
end;

// Splits a byte-level segment with the GPT-2 pre-tokenization regex:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
procedure TNeuralHFTokenizer.ByteLevelPieces(const Segment: string;
  Pieces: TStringList);
var
  CPs: TPieceCodePoints;
  CPByte: TPieceByteOffsets;
  Total, Idx, RunEnd: integer;

  // #12: slice the byte range in one Copy instead of concatenating per-codepoint
  // substrings (which is O(n^2) across a run).
  function Collect(StartIdx, EndIdx: integer): string;
  begin
    Result := Copy(Segment, CPByte[StartIdx],
      CPByte[EndIdx + 1] - CPByte[StartIdx]);
  end;

begin
  Total := DecodePieceCodePoints(Segment, CPs, CPByte);

  Idx := 0;
  while Idx < Total do
  begin
    // contractions
    RunEnd := MatchContractionAt(CPs, Idx, false);
    if RunEnd > 0 then
    begin
      Pieces.Add(Collect(Idx, Idx + RunEnd - 1));
      Inc(Idx, RunEnd);
      continue;
    end;
    if (CPs[Idx] = 32) and (Idx + 1 < Total) and IsLetterCP(CPs[Idx + 1]) then
    begin // " ?\p{L}+"
      RunEnd := Idx + 1;
      while (RunEnd + 1 < Total) and IsLetterCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    else if (CPs[Idx] = 32) and (Idx + 1 < Total) and
      IsNumberCP(CPs[Idx + 1]) then
    begin // " ?\p{N}+"
      RunEnd := Idx + 1;
      while (RunEnd + 1 < Total) and IsNumberCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    else if (CPs[Idx] = 32) and (Idx + 1 < Total) and
      (not IsWhitespaceCP(CPs[Idx + 1])) then
    begin // " ?[^\s\p{L}\p{N}]+"
      RunEnd := Idx + 1;
      while (RunEnd + 1 < Total) and IsOtherCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    else if IsLetterCP(CPs[Idx]) then
    begin
      RunEnd := Idx;
      while (RunEnd + 1 < Total) and IsLetterCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    else if IsNumberCP(CPs[Idx]) then
    begin
      RunEnd := Idx;
      while (RunEnd + 1 < Total) and IsNumberCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    else if not IsWhitespaceCP(CPs[Idx]) then
    begin
      RunEnd := Idx;
      while (RunEnd + 1 < Total) and IsOtherCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    else
    begin // whitespace run: \s+(?!\S) | \s+
      RunEnd := WhitespacePieceEnd(CPs, Idx, Total, false);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end;
  end;
end;

// CLIP Split pattern 's|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+
// (behavior removed, inverted): whitespace only separates the matches.
procedure TNeuralHFTokenizer.SplitClipPieces(const Segment: string;
  Pieces: TStringList);
var
  CPs: TPieceCodePoints;
  CPByte: TPieceByteOffsets;
  Total, Idx, RunEnd: integer;
begin
  Total := DecodePieceCodePoints(Segment, CPs, CPByte);
  Idx := 0;
  while Idx < Total do
  begin
    RunEnd := MatchContractionAt(CPs, Idx, true);
    if RunEnd > 0 then RunEnd := Idx + RunEnd - 1
    else if IsLetterCP(CPs[Idx]) then
    begin
      RunEnd := Idx;
      while (RunEnd + 1 < Total) and IsLetterCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
    end
    else if IsNumberCP(CPs[Idx]) then RunEnd := Idx
    else if IsWhitespaceCP(CPs[Idx]) then
    begin
      Inc(Idx);
      continue;
    end
    else
    begin
      RunEnd := Idx;
      while (RunEnd + 1 < Total) and IsOtherCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
    end;
    Pieces.Add(Copy(Segment, CPByte[Idx], CPByte[RunEnd + 1] - CPByte[Idx]));
    Idx := RunEnd + 1;
  end;
end;

// The Digits pre-tokenizer: isolates \p{N} codepoints from everything else.
// IndividualDigits=true -> every numeric codepoint is its own piece
// (StarCoder2); false -> maximal numeric runs are single pieces (Falcon).
procedure TNeuralHFTokenizer.SplitDigitsPieces(const Segment: string;
  IndividualDigits: boolean; Pieces: TStringList);
var
  Position, RunStart, CPStart, SegLen: integer;
  InDigits: boolean;
begin
  SegLen := Length(Segment);
  Position := 1;
  RunStart := 1;
  InDigits := false;
  while Position <= SegLen do
  begin
    CPStart := Position;
    if IsNumberCP(NextCodePoint(Segment, Position)) then
    begin
      if (CPStart > RunStart) and (not InDigits) then
      begin
        Pieces.Add(Copy(Segment, RunStart, CPStart - RunStart));
        RunStart := CPStart;
      end;
      InDigits := true;
      if IndividualDigits then
      begin
        Pieces.Add(Copy(Segment, CPStart, Position - CPStart));
        RunStart := Position;
        InDigits := false;
      end;
    end
    else
    begin
      if InDigits and (CPStart > RunStart) then
      begin
        Pieces.Add(Copy(Segment, RunStart, CPStart - RunStart));
        RunStart := CPStart;
      end;
      InDigits := false;
    end;
  end;
  if RunStart <= SegLen then
    Pieces.Add(Copy(Segment, RunStart, SegLen - RunStart + 1));
end;

// Reproduces the Falcon-family pre-tokenizer Sequence in one pass:
//   1. Punctuation(Contiguous): maximal punctuation runs isolated,
//   2. ByteLevel(use_regex=true): GPT-2 regex split within each piece,
//      then the bytes->unicode alphabet mapping,
//   3. Digits(individual_digits=false): numeric-codepoint runs isolated on
//      the MAPPED text -- self-mapped latin-1 bytes B2/B3/B9/BC/BD/BE render
//      as numeric superscripts/fractions and split too, e.g. Cyrillic 'м'
//      (D0 BC) becomes 'Ð' + '¼' exactly as HF does,
//   4. Split("[0-9][0-9][0-9]", Isolated): ASCII digit runs chunked into
//      threes left-to-right, remainder (1-2 digits) trailing.
// Emits byte-MAPPED pieces: the caller BPEs them per codepoint WITHOUT a
// MapPieceToByteLevel pass.
procedure TNeuralHFTokenizer.SplitFalconMappedPieces(const Segment: string;
  Pieces: TStringList);
var
  SubPieces, DigitRuns: TStringList;
  Position, CPStart, RunStart, SegLen: integer;
  InPunct, CPPunct: boolean;

  // stage 4: cut every run of >=3 ASCII digits into leading triples; the
  // gaps and the 1-2 digit remainders coalesce with what follows them.
  procedure ChunkThreeDigits(const Piece: string);
  var
    BytePos, PieceStart, RunLen, PieceLen: integer;
  begin
    PieceLen := Length(Piece);
    BytePos := 1;
    PieceStart := 1;
    while BytePos <= PieceLen do
    begin
      if Piece[BytePos] in ['0'..'9'] then
      begin
        RunLen := 1;
        while (BytePos + RunLen <= PieceLen) and
          (Piece[BytePos + RunLen] in ['0'..'9']) do
          Inc(RunLen);
        if RunLen >= 3 then
        begin
          if BytePos > PieceStart then
            Pieces.Add(Copy(Piece, PieceStart, BytePos - PieceStart));
          while RunLen >= 3 do
          begin
            Pieces.Add(Copy(Piece, BytePos, 3));
            Inc(BytePos, 3);
            Dec(RunLen, 3);
          end;
          PieceStart := BytePos;
          Inc(BytePos, RunLen);
        end
        else
          Inc(BytePos, RunLen);
      end
      else
        Inc(BytePos);
    end;
    if PieceStart <= PieceLen then
      Pieces.Add(Copy(Piece, PieceStart, PieceLen - PieceStart + 1));
  end;

  // stages 2-4 for one punctuation-stage piece
  procedure EmitRun(const Run: string);
  var
    Cnt, SubCnt, ByteCnt, SubLen, SubPiecesM1, DigitRunsM1: integer;
    MapPos, EncLen: integer;
    Mapped, Piece, Encoded: string;
  begin
    SubPieces.Clear;
    ByteLevelPieces(Run, SubPieces);
    SubPiecesM1 := SubPieces.Count - 1;
    for Cnt := 0 to SubPiecesM1 do
    begin
      Piece := SubPieces[Cnt];
      SubLen := Length(Piece);
      // #23: one SetLength to a justified bound plus a carried write index.
      // Every byte-level alphabet codepoint is <= $143, so it encodes to at
      // most 2 UTF-8 bytes and 2 * SubLen bounds the mapped text.
      SetLength(Mapped, SubLen * 2);
      MapPos := 0;
      for ByteCnt := 1 to SubLen do
      begin
        Encoded := FByteToStr[Ord(Piece[ByteCnt])];
        EncLen := Length(Encoded);
        Move(Encoded[1], Mapped[MapPos + 1], EncLen);
        Inc(MapPos, EncLen);
      end;
      SetLength(Mapped, MapPos);
      DigitRuns.Clear;
      SplitDigitsPieces(Mapped, false, DigitRuns);
      DigitRunsM1 := DigitRuns.Count - 1;
      for SubCnt := 0 to DigitRunsM1 do
        ChunkThreeDigits(DigitRuns[SubCnt]);
    end;
  end;

begin
  SegLen := Length(Segment);
  SubPieces := TStringList.Create();
  DigitRuns := TStringList.Create();
  try
    // stage 1: Punctuation(Contiguous) over the raw codepoints
    Position := 1;
    RunStart := 1;
    InPunct := false;
    while Position <= SegLen do
    begin
      CPStart := Position;
      CPPunct := IsBertPunctuationCP(NextCodePoint(Segment, Position));
      if (CPStart > RunStart) and (CPPunct <> InPunct) then
      begin
        EmitRun(Copy(Segment, RunStart, CPStart - RunStart));
        RunStart := CPStart;
      end;
      InPunct := CPPunct;
    end;
    if RunStart <= SegLen then
      EmitRun(Copy(Segment, RunStart, SegLen - RunStart + 1));
  finally
    DigitRuns.Free;
    SubPieces.Free;
  end;
end;

// Splits a segment with the cl100k-style Split pre_tokenizer pattern
// (Qwen2 with \p{N}, Llama-3/cl100k with \p{N}{1,3}):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ |
//   \p{N}{1,FSplitDigitsMax} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ |
//   \s+(?!\S) | \s+
// FSplitMarksJoin=true selects the Qwen3.5/3.6 variant of the same
// pattern: the letter run is [\p{L}\p{M}]+ (combining marks JOIN it, via
// IsRunCP below) and the punct class is [^\s\p{L}\p{M}\p{N}] (IsPunctCP).
// With FSplitMarksJoin=false both predicates reduce to IsLetterCP/
// IsOtherCP, i.e. the legacy behavior byte-for-byte.
// Hand-written ordered-alternation matcher (no regex engine), validated
// against HF `tokenizers` Split(behavior=Isolated, invert=false).
procedure TNeuralHFTokenizer.SplitCl100kPieces(const Segment: string;
  Pieces: TStringList);
var
  CPs: TPieceCodePoints;
  CPByte: TPieceByteOffsets;
  Total, Idx, RunEnd, DigitsMax: integer;
  MarksJoin, IdxIsRun: boolean;

  // the letter-run class: \p{L}, or [\p{L}\p{M}] in marks-join mode
  function IsRunCP(CP: cardinal): boolean;
  begin
    Result := IsLetterCP(CP) or (MarksJoin and IsMarkCP(CP));
  end;

  // the punct class: [^\s\p{L}\p{N}], minus \p{M} in marks-join mode
  function IsPunctCP(CP: cardinal): boolean;
  begin
    Result := IsOtherCP(CP) and ((not MarksJoin) or (not IsMarkCP(CP)));
  end;

  // #12: slice the byte range in one Copy instead of per-codepoint concat.
  function Collect(StartIdx, EndIdx: integer): string;
  begin
    Result := Copy(Segment, CPByte[StartIdx],
      CPByte[EndIdx + 1] - CPByte[StartIdx]);
  end;

begin
  MarksJoin := FSplitMarksJoin; // hoisted field read (hot loop)
  DigitsMax := FSplitDigitsMax; // #19: hoisted field read (inner digit loop)
  Total := DecodePieceCodePoints(Segment, CPs, CPByte);

  Idx := 0;
  while Idx < Total do
  begin
    // 1. case-insensitive contractions
    RunEnd := MatchContractionAt(CPs, Idx, true);
    if RunEnd > 0 then
    begin
      Pieces.Add(Collect(Idx, Idx + RunEnd - 1));
      Inc(Idx, RunEnd);
      continue;
    end;
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+  (optional ONE non-CR/LF non-letter
    //    non-number char glued to a letter run; marks-join mode widens the
    //    run class to [\p{L}\p{M}])
    IdxIsRun := IsRunCP(CPs[Idx]);
    if IdxIsRun or ((not IsNewlineCP(CPs[Idx])) and
      (not IsNumberCP(CPs[Idx])) and (Idx + 1 < Total) and
      IsRunCP(CPs[Idx + 1])) then
    begin
      RunEnd := Idx;
      if not IdxIsRun then Inc(RunEnd); // the optional char
      while (RunEnd + 1 < Total) and IsRunCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    // 3. \p{N}{1,DigitsMax}
    else if IsNumberCP(CPs[Idx]) then
    begin
      RunEnd := NumberRunEnd(CPs, Idx, Total, DigitsMax);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*  (punct class excludes \p{M} in
    //    marks-join mode)
    else if IsPunctCP(CPs[Idx]) or ((CPs[Idx] = 32) and (Idx + 1 < Total)
      and IsPunctCP(CPs[Idx + 1])) then
    begin
      RunEnd := Idx; // the optional leading space or the first punct char
      while (RunEnd + 1 < Total) and IsPunctCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      while (RunEnd + 1 < Total) and IsNewlineCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    else
    begin // 5-7. \s*[\r\n]+ | \s+(?!\S) | \s+
      RunEnd := WhitespacePieceEnd(CPs, Idx, Total, true);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end;
  end;
end;

// Splits a segment with the DeepSeek-V2 / V2-Lite pre-tokenizer Sequence,
// which (unlike the cl100k family) is a chain of several Split stages plus a
// Digits(individual) stage. Behaviorally, in left-to-right order:
//   [\r\n]              -> every CR and LF is its OWN single-char piece
//   \s?[\p{L}]+         -> optional ONE leading space + maximal LETTER run
//                          (Latin/Greek/Cyrillic/... but NOT CJK)
//   \s?[punct]+         -> optional ONE leading space + maximal PUNCT run
//   [CJK]+              -> maximal CJK run (no leading-space prefix)
//   Digits(individual)  -> every digit is its OWN single-char piece
//   \s+$ / interior ws  -> a whitespace run with NO eligible following
//                          letter/punct keeps the WHOLE run as one piece;
//                          before a letter/punct the LAST space is peeled off
//                          as that run's \s? prefix (the rest stay as one
//                          piece).
// Validated against HF `tokenizers` for ASCII text, digits, ASCII/fullwidth
// punctuation, whitespace (incl. tabs/CR/LF) and CJK. NON-ASCII LETTERS use
// the same \p{L} approximation as IsLetterCP (see unit header) -- the HF onig
// engine isolates some precomposed Latin-1 letters that this table groups,
// so exact parity is only guaranteed over the validated classes.
procedure TNeuralHFTokenizer.SplitDeepSeekPieces(const Segment: string;
  Pieces: TStringList);
var
  CPs: TPieceCodePoints;
  CPByte: TPieceByteOffsets;
  Total, Idx, RunEnd: integer;

  // #12: slice the byte range in one Copy instead of per-codepoint concat.
  function Collect(StartIdx, EndIdx: integer): string;
  begin
    Result := Copy(Segment, CPByte[StartIdx],
      CPByte[EndIdx + 1] - CPByte[StartIdx]);
  end;

  // DeepSeek CJK class: U+0800..U+9FA5 and Hangul U+AC00..U+D7FF.
  function IsCJK(CP: cardinal): boolean;
  begin
    Result := ((CP >= $800) and (CP <= $9FA5)) or
      ((CP >= $AC00) and (CP <= $D7FF));
  end;

  // DeepSeek letter class (NOT CJK -- CJK is its own stage above).
  function IsDSLetter(CP: cardinal): boolean;
  begin
    Result := IsLetterCP(CP) and (not IsCJK(CP));
  end;

  // \s but NOT CR/LF (those are isolated by the [\r\n] stage first).
  function IsSpace(CP: cardinal): boolean;
  begin
    Result := IsWhitespaceCP(CP) and (not IsNewlineCP(CP));
  end;

  // punct class: everything that is not space, letter, digit, CJK, newline.
  function IsPunct(CP: cardinal): boolean;
  begin
    Result := (not IsSpace(CP)) and (not IsNewlineCP(CP)) and
      (not IsDSLetter(CP)) and (not IsNumberCP(CP)) and (not IsCJK(CP));
  end;

begin
  Total := DecodePieceCodePoints(Segment, CPs, CPByte);

  Idx := 0;
  while Idx < Total do
  begin
    // 1. [\r\n] : each CR / LF isolated
    if IsNewlineCP(CPs[Idx]) then
    begin
      Pieces.Add(Collect(Idx, Idx));
      Inc(Idx);
    end
    // 2. \s?[\p{L}]+  (optional ONE leading space glued to a letter run)
    else if IsDSLetter(CPs[Idx]) or ((CPs[Idx] = 32) and (Idx + 1 < Total)
      and IsDSLetter(CPs[Idx + 1])) then
    begin
      RunEnd := Idx;
      if not IsDSLetter(CPs[Idx]) then Inc(RunEnd); // the optional space
      while (RunEnd + 1 < Total) and IsDSLetter(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    // 3. \s?[punct]+  (optional ONE leading space glued to a punct run)
    else if IsPunct(CPs[Idx]) or ((CPs[Idx] = 32) and (Idx + 1 < Total)
      and IsPunct(CPs[Idx + 1])) then
    begin
      RunEnd := Idx;
      if not IsPunct(CPs[Idx]) then Inc(RunEnd); // the optional space
      while (RunEnd + 1 < Total) and IsPunct(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    // 4. [CJK]+  (no leading-space prefix)
    else if IsCJK(CPs[Idx]) then
    begin
      RunEnd := Idx;
      while (RunEnd + 1 < Total) and IsCJK(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    // 5. Digits(individual) : each digit isolated
    else if IsNumberCP(CPs[Idx]) then
    begin
      Pieces.Add(Collect(Idx, Idx));
      Inc(Idx);
    end
    else
    begin
      // whitespace run (no CR/LF inside -- those were isolated above). The
      // run extends to the next CR/LF or end. If it is followed by a letter
      // or punct, the LAST space becomes that run's \s? prefix; otherwise
      // (digit / CJK / end) the whole run is one piece.
      RunEnd := Idx;
      while (RunEnd + 1 < Total) and IsSpace(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      if (RunEnd + 1 < Total) and (RunEnd > Idx) and
        (IsDSLetter(CPs[RunEnd + 1]) or IsPunct(CPs[RunEnd + 1])) then
      begin
        Pieces.Add(Collect(Idx, RunEnd - 1));
        Idx := RunEnd; // last space attaches to the following run
      end
      else
      begin
        Pieces.Add(Collect(Idx, RunEnd));
        Idx := RunEnd + 1;
      end;
    end;
  end;
end;

// Splits Segment by the o200k, o200k harmony or Nemotron-H Split pattern. A
// letter above U+017F outside IsCJKLetterCP counts as \p{Ll} only here.
procedure TNeuralHFTokenizer.SplitO200kPieces(const Segment: string;
  Pieces: TStringList);
var
  CPs: TPieceCodePoints;
  CPByte: TPieceByteOffsets;
  Total, Idx, RunEnd: integer;

  // #12: slice the byte range in one Copy instead of per-codepoint concat.
  function Collect(StartIdx, EndIdx: integer): string;
  begin
    Result := Copy(Segment, CPByte[StartIdx],
      CPByte[EndIdx + 1] - CPByte[StartIdx]);
  end;

  // \p{Lo} approximated by the IsCJKIdeographCP ranges, U+3040..U+30FF and
  // the Hangul syllables.
  function IsCJKLetterCP(CP: cardinal): boolean;
  begin
    Result := IsCJKIdeographCP(CP) or ((CP >= $3040) and (CP <= $30FF)) or
      ((CP >= $AC00) and (CP <= $D7A3));
  end;

  // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]: marks, CJK letters and, up to U+017F,
  // the letters LowercaseCP changes and the Lo letters U+00AA and U+00BA.
  function IsUpperLetterCP(CP: cardinal): boolean;
  begin
    if CP < 128 then Exit((CP >= Ord('A')) and (CP <= Ord('Z')));
    if IsMarkCP(CP) then Exit(true);
    if not IsLetterCP(CP) then Exit(false);
    if CP <= $17F then
      Exit((LowercaseCP(CP) <> CP) or (CP = $AA) or (CP = $BA));
    Result := IsCJKLetterCP(CP);
  end;

  // [\p{Ll}\p{Lo}\p{M}] (harmony: also \p{Lm}): marks and every letter that is
  // not uppercase by the same approximation.
  function IsLowerLetterCP(CP: cardinal): boolean;
  begin
    if CP < 128 then Exit((CP >= Ord('a')) and (CP <= Ord('z')));
    if IsMarkCP(CP) then Exit(true);
    if not IsLetterCP(CP) then Exit(false);
    Result := (CP > $17F) or (LowercaseCP(CP) = CP);
  end;

  // Tries the two letter alternations at Idx: the index of the last matched
  // codepoint, or -1 when neither matches.
  function MatchLetterAlt(Idx: integer): integer;
  var
    P, LettersStart, UpperEnd: integer;
    HasLead: boolean;
  begin
    P := Idx;
    // optional leading non-CR/LF non-letter non-number char (a mark too)
    // #2/#8: Total = Length(CPs) here (set after decode), so P < Total == P <= High(CPs)
    HasLead := (P < Total) and (not IsNewlineCP(CPs[P])) and
      (not IsLetterCP(CPs[P])) and (not IsNumberCP(CPs[P]));
    if HasLead then Inc(P);
    LettersStart := P;
    while (P < Total) and IsUpperLetterCP(CPs[P]) do Inc(P);
    UpperEnd := P - 1;
    if (P < Total) and IsLowerLetterCP(CPs[P]) then
    begin
      // alt 1: the uppercase run, then the greedy lowercase run
      while (P < Total) and IsLowerLetterCP(CPs[P]) do Inc(P);
      Result := P - 1;
    end
    else
    begin
      // alt 1 backtracks: [\p{Ll}...]+ is the last codepoint of the
      // uppercase run that the lowercase class also takes (a mark, Lo)
      Result := UpperEnd;
      while (Result >= LettersStart) and
        (not IsLowerLetterCP(CPs[Result])) do
        Dec(Result);
      if Result < LettersStart then
      begin
        if HasLead and IsLowerLetterCP(CPs[Idx]) then
          Result := Idx // alt 1 without the lead: a lead mark alone
        else if UpperEnd >= LettersStart then
          Result := UpperEnd // alt 2: [\p{Lu}...]+ with an empty lowercase run
        else
          Exit(-1); // the punctuation or whitespace alternation takes the run
      end;
    end;
    if FO200kContractions then
      Inc(Result, MatchContractionAt(CPs, Result + 1, true));
  end;

begin
  Total := DecodePieceCodePoints(Segment, CPs, CPByte);

  Idx := 0;
  while Idx < Total do
  begin
    // 1+2. letter alternations (case-aware) -- tried before everything else
    RunEnd := MatchLetterAlt(Idx);
    if RunEnd >= Idx then
    begin
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
      continue;
    end;
    // 3. \p{N}{1,FSplitDigitsMax}
    if IsNumberCP(CPs[Idx]) then
    begin
      RunEnd := NumberRunEnd(CPs, Idx, Total, FSplitDigitsMax);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    // 4.  ?[^\s\p{L}\p{N}]+[\r\n/]*   (note: trailing run includes '/')
    else if IsOtherCP(CPs[Idx]) or ((CPs[Idx] = 32) and (Idx + 1 < Total)
      and IsOtherCP(CPs[Idx + 1])) then
    begin
      RunEnd := Idx; // optional leading space or first punct char
      while (RunEnd + 1 < Total) and IsOtherCP(CPs[RunEnd + 1]) do
        Inc(RunEnd);
      while (RunEnd + 1 < Total) and (IsNewlineCP(CPs[RunEnd + 1]) or
        (CPs[RunEnd + 1] = Ord('/'))) do
        Inc(RunEnd);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end
    else
    begin // 5-7. \s*[\r\n]+ | \s+(?!\S) | \s+
      RunEnd := WhitespacePieceEnd(CPs, Idx, Total, true);
      Pieces.Add(Collect(Idx, RunEnd));
      Idx := RunEnd + 1;
    end;
  end;
end;

// Fills Symbols with the byte-level alphabet symbols of a raw piece (one
// mapped codepoint per input byte).
procedure TNeuralHFTokenizer.MapPieceToByteLevel(const Piece: string;
  Symbols: TStringList);
var
  Cnt, PieceLen: integer;
begin
  Symbols.Clear;
  PieceLen := Length(Piece);
  for Cnt := 1 to PieceLen do
    Symbols.Add(FByteToStr[Ord(Piece[Cnt])]);
end;

procedure TNeuralHFTokenizer.EmitTokenOrFallback(const Symbol: string;
  Ids: TIntegerList);
var
  TokenId, Cnt, SymbolLen, StartCount: integer;
begin
  TokenId := VocabFind(Symbol);
  if (TokenId >= 0) and IsBlockedControlId(TokenId) then
  begin
    if EmitCodePoints(Symbol, Ids) then Exit;
    TokenId := -1;
  end;
  if TokenId >= 0 then
  begin
    Ids.Add(TokenId);
    Exit;
  end;
  if FByteFallback then
  begin
    // Byte-piece id table is built once per load (immutable vocab), so a
    // fallback byte is an array read instead of a '<0xNN>' string build plus
    // a 151k-entry binary search.
    if not FBytePieceTableBuilt then BuildBytePieceTable();
    SymbolLen := Length(Symbol);
    // #4: single pass with rollback -> one lookup per byte instead of two.
    // Emit each byte token as it is found; if any is missing, restore Ids to
    // its entry length and fall back to <unk> (unchanged semantics: no
    // partial byte run is ever left behind).
    StartCount := Ids.Count;
    for Cnt := 1 to SymbolLen do
    begin
      TokenId := FBytePieceId[Ord(Symbol[Cnt])];
      if TokenId < 0 then
      begin
        Ids.Count := StartCount;
        if (FUnkId >= 0) and ((not FFuseUnk) or (Ids.Count = 0) or
          (Ids[Ids.Count - 1] <> FUnkId)) then
          Ids.Add(FUnkId);
        Exit;
      end;
      Ids.Add(TokenId);
    end;
  end
  else if (FUnkId >= 0) and ((not FFuseUnk) or (Ids.Count = 0) or
    (Ids[Ids.Count - 1] <> FUnkId)) then
    Ids.Add(FUnkId);
end;

function TNeuralHFTokenizer.EmitCodePoints(const Symbol: string;
  Ids: TIntegerList): boolean;
var
  Position, CPStart, SymbolLen: integer;
begin
  SymbolLen := Length(Symbol);
  Position := 1;
  NextCodePoint(Symbol, Position);
  Result := Position <= SymbolLen;
  if not Result then exit;
  Position := 1;
  while Position <= SymbolLen do
  begin
    CPStart := Position;
    NextCodePoint(Symbol, Position);
    EmitTokenOrFallback(Copy(Symbol, CPStart, Position - CPStart), Ids);
  end;
end;

function TNeuralHFTokenizer.IsBlockedControlId(Id: integer): boolean;
var
  TokenIndex: integer;
begin
  Result := (FIsControlToken <> nil) and IsAddedTokenId(Id, TokenIndex) and
    FIsControlToken[TokenIndex];
end;

// Ranked BPE merge loop over the symbols of one word/piece.
procedure TNeuralHFTokenizer.BPEWord(const Symbols: TStringList;
  Ids: TIntegerList);
var
  Cnt, BestIdx, BestRank, Rank, WholeId, SymMax, SymCntM2: integer;
  SymCount, PairMax, TailCnt, WholeLen, WritePos: integer;
  Whole, Left, Right: string;
begin
  if Symbols.Count = 0 then exit;
  // With BPE-dropout active, skip the whole-word fast path so the merge loop
  // below runs and dropout can produce an alternative segmentation.
  if FIgnoreMerges and (FDropoutProb <= 0) then
  begin
    SymMax := Symbols.Count - 1;
    WholeLen := 0;
    for Cnt := 0 to SymMax do Inc(WholeLen, Length(Symbols[Cnt]));
    SetLength(Whole, WholeLen);
    WritePos := 1;
    for Cnt := 0 to SymMax do
    begin
      Left := Symbols[Cnt];
      if Left <> '' then Move(Left[1], Whole[WritePos], Length(Left));
      Inc(WritePos, Length(Left));
    end;
    WholeId := VocabFind(Whole);
    if (WholeId >= 0) and not IsBlockedControlId(WholeId) then
    begin
      Ids.Add(WholeId);
      Exit;
    end;
  end;
  if FDropoutProb > 0 then
  begin
    // BPE-dropout (Provilkov et al. 2020): with probability FDropoutProb skip
    // an otherwise-applicable merge, so the segmentation falls back to shorter
    // symbols. Train-time only; the symbols still concatenate back to the
    // original word, so decode round-trips. The Random draw happens once per
    // ranked pair per pass, so the DRAW COUNT - and with it the segmentation
    // for a given seed - is part of the observable behaviour. That pins this
    // path to the full rescan below; a cached-rank version would draw a
    // different number of times.
    while Symbols.Count > 1 do
    begin
      BestIdx := -1;
      BestRank := High(integer);
      SymCntM2 := Symbols.Count - 2;
      // #7/#14: carry Left := Right so each symbol is fetched from the list
      // once per pass instead of twice (this iteration's right symbol is the
      // next iteration's left symbol).
      Left := Symbols[0];
      for Cnt := 0 to SymCntM2 do
      begin
        Right := Symbols[Cnt + 1];
        Rank := MergeRank(Left, Right);
        Left := Right; // carry: next left symbol (before any continue)
        if (Rank < High(integer)) and (Random < FDropoutProb) then
          continue;
        if Rank < BestRank then
        begin
          BestRank := Rank;
          BestIdx := Cnt;
        end;
      end;
      if BestIdx < 0 then break;
      Symbols[BestIdx] := Symbols[BestIdx] + Symbols[BestIdx + 1];
      Symbols.Delete(BestIdx + 1);
    end;
  end
  else if Symbols.Count > FBPEHeapMinSymbols then
  begin
    BPEWordHeap(Symbols, Ids);
    exit;
  end
  else
  begin
    // Deterministic merge loop with cached pair ranks. Re-ranking every pair
    // after every merge is O(n^2) MergeRank calls per word, and each one
    // builds a temporary 'A </w> B' string and binary-searches a ~150k-entry
    // sorted list. Applying a merge at BestIdx only invalidates the two pairs
    // touching the merge point, so recompute exactly those and slide the tail
    // ranks down; the per-pass scan then reads a plain integer array.
    SymCount := Symbols.Count;
    if Length(FBPERanks) < SymCount then SetLength(FBPERanks, SymCount);
    PairMax := SymCount - 2;
    Left := Symbols[0];
    for Cnt := 0 to PairMax do
    begin
      Right := Symbols[Cnt + 1];
      FBPERanks[Cnt] := MergeRank(Left, Right);
      Left := Right;
    end;
    while SymCount > 1 do
    begin
      BestIdx := -1;
      BestRank := High(integer);
      PairMax := SymCount - 2;
      // Strict '<' keeps the original tie-break: the lowest rank wins, and
      // among equal ranks the lowest pair index.
      for Cnt := 0 to PairMax do
        if FBPERanks[Cnt] < BestRank then
        begin
          BestRank := FBPERanks[Cnt];
          BestIdx := Cnt;
        end;
      if BestIdx < 0 then break;
      Symbols[BestIdx] := Symbols[BestIdx] + Symbols[BestIdx + 1];
      Symbols.Delete(BestIdx + 1);
      Dec(SymCount);
      // Old pair k (k >= BestIdx + 2) is now pair k - 1.
      TailCnt := SymCount - BestIdx - 2;
      if TailCnt > 0 then
        Move(FBPERanks[BestIdx + 2], FBPERanks[BestIdx + 1],
          TailCnt * csIntegerSize);
      if BestIdx > 0 then
        FBPERanks[BestIdx - 1] :=
          MergeRank(Symbols[BestIdx - 1], Symbols[BestIdx]);
      if BestIdx < SymCount - 1 then
        FBPERanks[BestIdx] := MergeRank(Symbols[BestIdx], Symbols[BestIdx + 1]);
    end;
  end;
  SymMax := Symbols.Count - 1;
  for Cnt := 0 to SymMax do
    EmitTokenOrFallback(Symbols[Cnt], Ids);
end;

procedure TNeuralHFTokenizer.BPEWordHeap(const Symbols: TStringList;
  Ids: TIntegerList);
var
  SymCount, SymMax, HeapCount, Slot, Left, Right, After: integer;
  Top: TNeuralHFPairEntry;

  procedure SiftDown(Pos: integer);
  var
    Child: integer;
    Entry: TNeuralHFPairEntry;
  begin
    Entry := FBPEHeap[Pos];
    while true do
    begin
      Child := 2 * Pos + 1;
      if Child >= HeapCount then break;
      if (Child + 1 < HeapCount) and
        (FBPEHeap[Child + 1].Key < FBPEHeap[Child].Key) then Inc(Child);
      if FBPEHeap[Child].Key >= Entry.Key then break;
      FBPEHeap[Pos] := FBPEHeap[Child];
      Pos := Child;
    end;
    FBPEHeap[Pos] := Entry;
  end;

  // Appends the pair (PairLeft, PairRight) when the merges hold it; the
  // caller sifts it up, or heapifies after the first fill.
  function AppendPair(PairLeft, PairRight: integer): boolean;
  var
    Rank: integer;
  begin
    Rank := MergeRank(FBPESym[PairLeft], FBPESym[PairRight]);
    Result := Rank < High(integer);
    if not Result then exit;
    FBPEHeap[HeapCount].Key := (Int64(Rank) shl 32) or PairLeft;
    FBPEHeap[HeapCount].StampLeft := FBPEStamp[PairLeft];
    FBPEHeap[HeapCount].StampRight := FBPEStamp[PairRight];
    Inc(HeapCount);
  end;

  procedure PushPair(PairLeft, PairRight: integer);
  var
    Pos, Parent: integer;
    Entry: TNeuralHFPairEntry;
  begin
    if not AppendPair(PairLeft, PairRight) then exit;
    Pos := HeapCount - 1;
    Entry := FBPEHeap[Pos];
    while Pos > 0 do
    begin
      Parent := (Pos - 1) shr 1;
      if FBPEHeap[Parent].Key <= Entry.Key then break;
      FBPEHeap[Pos] := FBPEHeap[Parent];
      Pos := Parent;
    end;
    FBPEHeap[Pos] := Entry;
  end;

begin
  SymCount := Symbols.Count;
  SymMax := SymCount - 1;
  if Length(FBPESym) < SymCount then
  begin
    SetLength(FBPESym, SymCount);
    SetLength(FBPEPrev, SymCount);
    SetLength(FBPENext, SymCount);
    SetLength(FBPEStamp, SymCount);
  end;
  // At most SymCount - 1 initial pairs plus two new pairs per merge.
  if Length(FBPEHeap) < 3 * SymCount then SetLength(FBPEHeap, 3 * SymCount);
  for Slot := 0 to SymMax do
  begin
    FBPESym[Slot] := Symbols[Slot];
    FBPEPrev[Slot] := Slot - 1;
    FBPENext[Slot] := Slot + 1;
    FBPEStamp[Slot] := 0;
  end;
  FBPENext[SymMax] := -1;
  HeapCount := 0;
  for Slot := 0 to SymMax - 1 do AppendPair(Slot, Slot + 1);
  for Slot := (HeapCount div 2) - 1 downto 0 do SiftDown(Slot);
  while HeapCount > 0 do
  begin
    Top := FBPEHeap[0];
    Dec(HeapCount);
    if HeapCount > 0 then
    begin
      FBPEHeap[0] := FBPEHeap[HeapCount];
      SiftDown(0);
    end;
    // FBPENext[Left] changes only when Left merges, which changes its
    // stamp, so equal stamps mean the entry is still the pair at Left.
    Left := integer(Top.Key and $FFFFFFFF);
    if FBPEStamp[Left] <> Top.StampLeft then continue;
    Right := FBPENext[Left];
    if (Right < 0) or (FBPEStamp[Right] <> Top.StampRight) then continue;
    FBPESym[Left] := FBPESym[Left] + FBPESym[Right];
    FBPESym[Right] := '';
    Inc(FBPEStamp[Left]);
    FBPEStamp[Right] := -1;
    After := FBPENext[Right];
    FBPENext[Left] := After;
    if After >= 0 then FBPEPrev[After] := Left;
    if FBPEPrev[Left] >= 0 then PushPair(FBPEPrev[Left], Left);
    if After >= 0 then PushPair(Left, After);
  end;
  Slot := 0;
  while Slot >= 0 do
  begin
    EmitTokenOrFallback(FBPESym[Slot], Ids);
    FBPESym[Slot] := '';
    Slot := FBPENext[Slot];
  end;
end;

// Unigram (SentencePiece) Viterbi segmentation of one pre-tokenized piece.
// Builds the best (maximum total log-prob) segmentation into vocab pieces;
// any single character not starting a vocab piece is covered by a 1-char
// <unk> node with score FUniMinScore - kUnkPenalty (HF's kUnkPenalty=10.0).
// Adjacent <unk> nodes are fused into one emitted <unk> id (HF behavior).
procedure TNeuralHFTokenizer.UnigramWord(const PieceText: string;
  Ids: TIntegerList);
const
  kUnkPenalty = 10.0;
var
  CPStart: array of integer;  // byte offset (1-based) where char i starts
  SegId: array of integer;    // backtracked ids, collected in reverse
  SegStart: array of integer; // backtracked start CHAR index of each segment
  Total, Position, SegCnt, I, J, BestPrev, TokenId: integer;
  JM1, CPJ, CPI, PieceLen, IStart: integer;
  BSI: double;
  BestScore: array of double; // best score to reach char-boundary J (0..Total)
  BackPtr: array of integer;  // start char index of the piece ending at J
  BackId: array of integer;   // vocab id of that piece, or -1 for unk
  CandScore, UnkScore: double;
  Sub: string;
  // The current run of unknown characters: its first char (-1 = none) and the
  // position in Ids of its one id.
  UnkRunStart, UnkIdPos: integer;

  // Sets the id of the run of unknown characters that ends before CharEnd.
  procedure CloseUnknownRun(CharEnd: integer);
  begin
    if (UnkRunStart >= 0) and (UnkIdPos >= 0) then
      Ids[UnkIdPos] := UnknownSpanId(Copy(PieceText, CPStart[UnkRunStart],
        CPStart[CharEnd] - CPStart[UnkRunStart]));
    UnkRunStart := -1;
  end;

  // Emits the SentencePiece <0xNN> BYTE pieces for the raw bytes of the
  // single-char unk span [CharStart, CharEnd) (char indices). Returns True
  // when every needed byte piece exists; False otherwise (caller falls back
  // to <unk>). byte_fallback ALWAYS covers all 256 bytes, so this succeeds
  // whenever FByteFallback is set on a real model.
  function EmitByteFallback(CharStart, CharEnd: integer): boolean;
  var
    K, BId, KStart, StartCount: integer;
    KEndM1: integer;
  begin
    Result := false;
    if not FByteFallback then Exit;
    // Byte-piece id table is built once per load (immutable vocab).
    if not FBytePieceTableBuilt then BuildBytePieceTable();
    KStart := CPStart[CharStart];
    KEndM1 := CPStart[CharEnd] - 1;
    // #4: single pass with rollback -> VocabFind once per byte instead of
    // twice. Roll Ids back to entry length if any byte piece is missing, so
    // no partial run is emitted (unchanged all-or-nothing semantics).
    StartCount := Ids.Count;
    for K := KStart to KEndM1 do
    begin
      BId := FBytePieceId[Ord(PieceText[K])];
      if BId < 0 then
      begin
        Ids.Count := StartCount;
        Exit;
      end;
      Ids.Add(BId);
    end;
    Result := true;
  end;

begin
  if PieceText = '' then exit;
  // Char-boundary table: CPStart[i] is the 1-based byte offset of char i,
  // with a sentinel one past the last byte.
  PieceLen := Length(PieceText);
  SetLength(CPStart, PieceLen + 1);
  Total := 0;
  Position := 1;
  while Position <= PieceLen do
  begin
    CPStart[Total] := Position;
    NextCodePoint(PieceText, Position);
    Inc(Total);
  end;
  CPStart[Total] := Position;
  if Total = 0 then exit;

  UnkScore := FUniMinScore - kUnkPenalty;
  SetLength(BestScore, Total + 1);
  SetLength(BackPtr, Total + 1);
  SetLength(BackId, Total + 1);
  for I := 1 to Total do
  begin
    BestScore[I] := NegInfinity;
    BackPtr[I] := -1;
    BackId[I] := -1;
  end;
  BestScore[0] := 0;

  // Forward DP: BestScore[J] = best total log-prob for chars [0..J).
  for J := 1 to Total do
  begin
    JM1 := J - 1;
    CPJ := CPStart[J]; // #17: invariant across the inner I loop
    // A span of (J - I) chars longer than the longest vocab piece can never be
    // found by VocabFind; the only node that fires past that width is the
    // single-char unk at I = J-1, which stays in range since FUniMaxPieceChars
    // >= 1. Bounding the look-back turns the DP from O(n^2) into O(n*L).
    IStart := J - FUniMaxPieceChars;
    if IStart < 0 then IStart := 0;
    for I := IStart to JM1 do
    begin
      BSI := BestScore[I]; // #4: bound once per I iteration
      if BSI = NegInfinity then continue;
      CPI := CPStart[I];
      Sub := Copy(PieceText, CPI, CPJ - CPI);
      TokenId := VocabFind(Sub);
      if (TokenId >= 0) and not IsBlockedControlId(TokenId) then
        CandScore := BSI + FUniScore[TokenId]
      else if J = I + 1 then
      begin
        // single-character unk node (spans exactly one character)
        CandScore := BSI + UnkScore;
        TokenId := -1;
      end
      else
        continue;
      if CandScore > BestScore[J] then
      begin
        BestScore[J] := CandScore;
        BackPtr[J] := I;
        BackId[J] := TokenId;
      end;
    end;
  end;

  // Backtrack (collect ids in reverse), then emit forward, fusing adjacent
  // unk ids into one.
  SetLength(SegId, Total);
  SetLength(SegStart, Total);
  SegCnt := 0;
  J := Total;
  while J > 0 do
  begin
    BestPrev := BackPtr[J];
    if BestPrev < 0 then BestPrev := J - 1; // safety (shouldn't happen)
    SegId[SegCnt] := BackId[J];
    SegStart[SegCnt] := BestPrev; // start char index (unk spans 1 char)
    Inc(SegCnt);
    J := BestPrev;
  end;
  UnkRunStart := -1;
  UnkIdPos := -1;
  for I := SegCnt - 1 downto 0 do
    if SegId[I] < 0 then
    begin
      // Unknown char: with byte_fallback, decompose it into its <0xNN> BYTE
      // pieces (SentencePiece behavior) instead of emitting one fused <unk>.
      if EmitByteFallback(SegStart[I], SegStart[I] + 1) then
        CloseUnknownRun(SegStart[I])
      else if UnkRunStart < 0 then
      begin
        UnkRunStart := SegStart[I];
        if FUnkId >= 0 then UnkIdPos := Ids.Add(FUnkId);
      end;
    end
    else
    begin
      CloseUnknownRun(SegStart[I]);
      Ids.Add(SegId[I]);
    end;
  CloseUnknownRun(Total);
end;

function TNeuralHFTokenizer.UnknownSpanId(const SurfaceText: string): integer;
begin
  Result := FUnkId;
end;

// BertNormalizer: clean_text -> handle_chinese_chars -> strip_accents ->
// lowercase (HF order). clean_text drops control chars and canonicalizes
// \t\n\r to spaces; handle_chinese_chars pads CJK ideographs with spaces.
function TNeuralHFTokenizer.BertNormalize(const Segment: string): string;
var
  Position, SegLen, OutPos: integer;
  CP, Base: cardinal;
  PBuf: PAnsiChar;
begin
  SegLen := Length(Segment);
  // #23: one SetLength to a justified bound, a carried write index, one final
  // truncate. Only handle_chinese_chars lengthens the text -- it wraps a CJK
  // ideograph (3 or 4 UTF-8 bytes) in two spaces -- and neither accent
  // stripping nor lowercasing ever grows a codepoint's encoding, so 2 * SegLen
  // bounds the output.
  SetLength(Result, SegLen * 2);
  PBuf := PAnsiChar(Result);
  OutPos := 0;
  Position := 1;
  while Position <= SegLen do
  begin
    CP := NextCodePoint(Segment, Position);
    if FBertCleanText then
    begin
      if (CP = 0) or (CP = $FFFD) then continue;
      if (CP = 9) or (CP = 10) or (CP = 13) then CP := 32
      else if (CP < 32) or (CP = 127) then continue; // other control chars
    end;
    if FBertHandleChinese and IsCJKIdeographCP(CP) then
    begin
      PBuf[OutPos] := ' ';
      Inc(OutPos);
      HFWriteCodePointUTF8(PBuf, OutPos, CP);
      PBuf[OutPos] := ' ';
      Inc(OutPos);
      continue;
    end;
    if FBertStripAccents then
    begin
      Base := StripAccentBaseCP(CP);
      if Base = 1 then continue; // bare combining mark: drop
      if Base <> 0 then CP := Base;
    end;
    if FBertLowercase then CP := LowercaseCP(CP);
    HFWriteCodePointUTF8(PBuf, OutPos, CP);
  end;
  SetLength(Result, OutPos);
end;

// BertPreTokenizer: split on whitespace, then isolate every punctuation
// character as its own piece.
procedure TNeuralHFTokenizer.BertPieces(const Segment: string;
  Pieces: TStringList);
var
  Position, RunStart, RunFrom, SegLen: integer;
  CP: cardinal;
begin
  // #23: a word is a CONTIGUOUS run of Segment, so it is sliced with one Copy
  // when it ends instead of being accumulated codepoint by codepoint.
  // RunFrom = 0 means no run is open.
  RunFrom := 0;
  Position := 1;
  SegLen := Length(Segment);
  while Position <= SegLen do
  begin
    RunStart := Position;
    CP := NextCodePoint(Segment, Position);
    if IsWhitespaceCP(CP) then
    begin
      if RunFrom > 0 then
        Pieces.Add(Copy(Segment, RunFrom, RunStart - RunFrom));
      RunFrom := 0;
    end
    else if IsBertPunctuationCP(CP) then
    begin
      if RunFrom > 0 then
        Pieces.Add(Copy(Segment, RunFrom, RunStart - RunFrom));
      RunFrom := 0;
      Pieces.Add(Copy(Segment, RunStart, Position - RunStart));
    end
    else if RunFrom = 0 then
      RunFrom := RunStart;
  end;
  if RunFrom > 0 then Pieces.Add(Copy(Segment, RunFrom, Position - RunFrom));
end;

// Greedy longest-match-first WordPiece over one pre-tokenized word:
// repeatedly take the LONGEST vocab entry matching a prefix of what is
// left ('##' + suffix when not at the word start); any failure marks the
// WHOLE word as [UNK] (HF semantics).
procedure TNeuralHFTokenizer.WordPieceWord(const WordText: string;
  Ids: TIntegerList);
var
  CPByte: array of integer; // 1-based byte offset where each char starts (+sentinel)
  Total, Position, WordLen: integer;
  StartIdx, EndIdx, TokenId, Found, Cnt, MatchedCnt, BStart: integer;
  Sub: string;
  Matched: TIntegerList;
begin
  // split the word into codepoints, recording byte offsets so a substring can
  // be sliced with a single Copy (#13) instead of per-codepoint concatenation.
  WordLen := Length(WordText);
  SetLength(CPByte, WordLen + 1);
  Total := 0;
  Position := 1;
  while Position <= WordLen do
  begin
    CPByte[Total] := Position;
    NextCodePoint(WordText, Position);
    Inc(Total);
  end;
  CPByte[Total] := Position; // sentinel: one past the last byte
  if Total = 0 then exit;
  if Total > FWPMaxChars then
  begin
    if FUnkId >= 0 then Ids.Add(FUnkId);
    exit;
  end;
  Matched := TIntegerList.Create();
  try
    StartIdx := 0;
    while StartIdx < Total do
    begin
      Found := -1;
      EndIdx := Total;
      BStart := CPByte[StartIdx]; // #11/#4: invariant across the EndIdx loop
      while EndIdx > StartIdx do
      begin
        Sub := Copy(WordText, BStart, CPByte[EndIdx] - BStart);
        if StartIdx > 0 then Sub := FWPPrefix + Sub;
        TokenId := VocabFind(Sub);
        if (TokenId >= 0) and not IsBlockedControlId(TokenId) then
        begin
          Found := TokenId;
          break;
        end;
        Dec(EndIdx);
      end;
      if Found < 0 then
      begin // whole word becomes [UNK]
        if FUnkId >= 0 then Ids.Add(FUnkId);
        exit;
      end;
      Matched.Add(Found);
      StartIdx := EndIdx;
    end;
    MatchedCnt := Matched.Count - 1;
    for Cnt := 0 to MatchedCnt do Ids.Add(Matched[Cnt]);
  finally
    Matched.Free;
  end;
end;

procedure TNeuralHFTokenizer.EncodeSegment(const Segment: string;
  Ids: TIntegerList; IsFirstSegment: boolean);
var
  Pieces, DigitPieces: TStringList;
  Cnt, Position, RunStart, PieceStart, PiecesCnt, NormReplaceHi: integer;
  PieceLen, LastSymbolPos: integer;
  MSLen, NormLen: integer;
  Normalized: string;
  Seg, Piece: string;

  // BPEs Normalized[PieceFrom..PieceTo] (1-based bytes) over codepoints.
  procedure BPECodePoints(PieceFrom, PieceTo: integer);
  var
    BytePos, CPStart: integer;
  begin
    if FUnigram then
    begin
      UnigramWord(Copy(Normalized, PieceFrom, PieceTo - PieceFrom + 1), Ids);
      exit;
    end;
    FSymbolBuf.Clear;
    BytePos := PieceFrom;
    while BytePos <= PieceTo do
    begin
      CPStart := BytePos;
      NextCodePoint(Normalized, BytePos);
      FSymbolBuf.Add(Copy(Normalized, CPStart, BytePos - CPStart));
    end;
    BPEWord(FSymbolBuf, Ids);
  end;

  // BPECodePoints over a possibly EMPTY range (literal-Split pieces).
  procedure BPEPiece(PieceFrom, PieceTo: integer);
  begin
    if PieceTo >= PieceFrom then BPECodePoints(PieceFrom, PieceTo);
  end;

begin
  if Segment = '' then exit;
  // Unicode normalization runs FIRST, before any pre-tokenization, matching
  // HF where the normalizer precedes the pre_tokenizer. All four forms are
  // real: NFC/NFD canonical, NFKC/NFKD compatibility (compat decompositions
  // applied before canonical ordering -- see UnicodeNormalize).
  if FNormUnicodeForm = 'NFC' then
    Seg := UnicodeNormalize(Segment, True)
  else if FNormUnicodeForm = 'NFD' then
    Seg := UnicodeNormalize(Segment, False)
  else if FNormUnicodeForm = 'NFKC' then
    Seg := UnicodeNormalize(Segment, True, True)
  else if FNormUnicodeForm = 'NFKD' then
    Seg := UnicodeNormalize(Segment, False, True)
  else
    Seg := Segment;
  if FWordPiece then
  begin
    Pieces := TStringList.Create();
    try
      BertPieces(BertNormalize(Seg), Pieces);
      PiecesCnt := Pieces.Count - 1;
      for Cnt := 0 to PiecesCnt do
        WordPieceWord(Pieces[Cnt], Ids);
    finally
      Pieces.Free;
    end;
  end
  else if FClipPreTok then
  begin
    // BertNormalize only lowercases here (the other Bert flags are off).
    Pieces := TStringList.Create();
    try
      SplitClipPieces(BertNormalize(Seg), Pieces);
      PiecesCnt := Pieces.Count - 1;
      for Cnt := 0 to PiecesCnt do
      begin
        MapPieceToByteLevel(Pieces[Cnt], FSymbolBuf);
        LastSymbolPos := FSymbolBuf.Count - 1;
        FSymbolBuf[LastSymbolPos] := FSymbolBuf[LastSymbolPos] +
          FEndOfWordSuffix;
        BPEWord(FSymbolBuf, Ids);
      end;
    finally
      Pieces.Free;
    end;
  end
  else if FDeepSeekPreTok then
  begin
    // DeepSeek-V2/V2-Lite multi-Split+Digits Sequence, then byte-level
    // alphabet + BPE per piece (NO GPT-2 regex pass).
    Pieces := TStringList.Create();
    try
      SplitDeepSeekPieces(Seg, Pieces);
      PiecesCnt := Pieces.Count - 1;
      for Cnt := 0 to PiecesCnt do
      begin
        MapPieceToByteLevel(Pieces[Cnt], FSymbolBuf);
        BPEWord(FSymbolBuf, Ids);
      end;
    finally
      Pieces.Free;
    end;
  end
  else if FO200kPreTok then
  begin
    // Sequence[Split(o200k-style), ByteLevel(use_regex=false)]:
    // case-aware hand-written splitter, then byte-level alphabet + BPE
    // per piece (NO GPT-2 regex pass).
    Pieces := TStringList.Create();
    try
      SplitO200kPieces(Seg, Pieces);
      PiecesCnt := Pieces.Count - 1;
      for Cnt := 0 to PiecesCnt do
      begin
        MapPieceToByteLevel(Pieces[Cnt], FSymbolBuf);
        BPEWord(FSymbolBuf, Ids);
      end;
    finally
      Pieces.Free;
    end;
  end
  else if FFalconPreTok then
  begin
    // Falcon 4-stage Sequence: the splitter emits byte-MAPPED pieces (its
    // digit stages run on the mapped text), so BPE consumes them per
    // codepoint directly, with NO MapPieceToByteLevel pass.
    Pieces := TStringList.Create();
    try
      SplitFalconMappedPieces(Seg, Pieces);
      PiecesCnt := Pieces.Count - 1;
      for Cnt := 0 to PiecesCnt do
      begin
        FSymbolBuf.Clear;
        Piece := Pieces[Cnt];
        PieceLen := Length(Piece);
        Position := 1;
        while Position <= PieceLen do
        begin
          RunStart := Position;
          NextCodePoint(Piece, Position);
          FSymbolBuf.Add(Copy(Piece, RunStart, Position - RunStart));
        end;
        BPEWord(FSymbolBuf, Ids);
      end;
    finally
      Pieces.Free;
    end;
  end
  else if FSplitPreTok then
  begin
    // Sequence[Split(cl100k-style), ByteLevel(use_regex=false)]:
    // hand-written splitter, then byte-level alphabet + BPE per piece
    // (NO GPT-2 regex pass).
    Pieces := TStringList.Create();
    try
      SplitCl100kPieces(Seg, Pieces);
      PiecesCnt := Pieces.Count - 1;
      for Cnt := 0 to PiecesCnt do
      begin
        MapPieceToByteLevel(Pieces[Cnt], FSymbolBuf);
        BPEWord(FSymbolBuf, Ids);
      end;
    finally
      Pieces.Free;
    end;
  end
  else if FByteLevel then
  begin
    Pieces := TStringList.Create();
    try
      if FDigitsPreTok then
      begin
        // Digits stage FIRST on the raw text (HF order: Digits precedes
        // ByteLevel, whose prefix space lands on the first digit-stage
        // piece), then the GPT-2 regex within each piece -- regex matches
        // never cross piece boundaries.
        DigitPieces := TStringList.Create();
        try
          SplitDigitsPieces(Seg, FDigitsIndividual, DigitPieces);
          if FAddPrefixSpace and (DigitPieces.Count > 0) and
            (Copy(DigitPieces[0], 1, 1) <> ' ') then
            DigitPieces[0] := ' ' + DigitPieces[0];
          PiecesCnt := DigitPieces.Count - 1;
          for Cnt := 0 to PiecesCnt do
            if FByteLevelUseRegex then
              ByteLevelPieces(DigitPieces[Cnt], Pieces)
            else
              Pieces.Add(DigitPieces[Cnt]);
        finally
          DigitPieces.Free;
        end;
      end
      else
      begin
        Normalized := Seg;
        if FAddPrefixSpace and (Length(Normalized) > 0) and
          (Normalized[1] <> ' ') then
          Normalized := ' ' + Normalized;
        if FByteLevelUseRegex then
          ByteLevelPieces(Normalized, Pieces)
        else if Length(Normalized) > 0 then
          // use_regex=false: NO GPT-2 regex split -- the whole segment is a
          // single chunk fed straight to the byte-level alphabet + BPE.
          Pieces.Add(Normalized);
      end;
      PiecesCnt := Pieces.Count - 1;
      for Cnt := 0 to PiecesCnt do
      begin
        MapPieceToByteLevel(Pieces[Cnt], FSymbolBuf);
        BPEWord(FSymbolBuf, Ids);
      end;
    finally
      Pieces.Free;
    end;
  end
  else
  begin
    // metaspace family: normalizer chain first (Prepend/Replace --
    // Llama-2 style files do metaspace HERE and have no pre_tokenizer)
    Normalized := FNormPrepend + Seg;
    NormReplaceHi := High(FNormReplaceFrom);
    for Cnt := 0 to NormReplaceHi do
      Normalized := StringReplace(Normalized, FNormReplaceFrom[Cnt],
        FNormReplaceTo[Cnt], [rfReplaceAll]);
    if FMetaspacePreTok then
    begin
      // Metaspace pre_tokenizer (Mistral / legacy=false Llama style):
      // space -> replacement, prepend per scheme (never doubled; 'first'
      // only on the segment starting at input offset 0 -- HF semantics),
      // then optionally split before each replacement.
      Normalized := StringReplace(Normalized, ' ', FMSReplacement,
        [rfReplaceAll]);
      if (FMSPrependScheme = 'always') or
        ((FMSPrependScheme = 'first') and IsFirstSegment) then
        if Copy(Normalized, 1, Length(FMSReplacement)) <> FMSReplacement
        then Normalized := FMSReplacement + Normalized;
      if FMSSplit then
      begin
        PieceStart := 1;
        Position := 1;
        MSLen := Length(FMSReplacement);
        NormLen := Length(Normalized);
        while Position <= NormLen do
        begin
          RunStart := Position;
          NextCodePoint(Normalized, Position);
          // alloc-free equivalent of Copy(Normalized,RunStart,MSLen)=FMSReplacement
          if (RunStart > PieceStart) and
            (RunStart + MSLen - 1 <= NormLen) and
            (Normalized[RunStart] = FMSReplacement[1]) and
            CompareMem(@Normalized[RunStart], @FMSReplacement[1], MSLen) then
          begin // new piece starts at each replacement (MergedWithNext)
            BPECodePoints(PieceStart, RunStart - 1);
            PieceStart := RunStart;
          end;
        end;
        BPECodePoints(PieceStart, NormLen);
        exit;
      end;
    end
    else if FLiteralSplit <> '' then
    begin
      // Literal Split pre_tokenizer on the NORMALIZED text (HF order: the
      // normalizer runs first, so Gemma's Split(" ") after Replace(" " ->
      // U+2581) finds nothing and the segment stays one BPE word - exactly
      // as in HF). Pieces never cross a delimiter boundary.
      MSLen := Length(FLiteralSplit);
      NormLen := Length(Normalized);
      PieceStart := 1;
      Position := 1;
      while Position <= NormLen - MSLen + 1 do
      begin
        if (Normalized[Position] = FLiteralSplit[1]) and
          CompareMem(@Normalized[Position], @FLiteralSplit[1], MSLen) then
        begin
          if FLiteralSplitBehavior = 'MergedWithPrevious' then
          begin
            // delimiter closes the current piece
            BPEPiece(PieceStart, Position + MSLen - 1);
            PieceStart := Position + MSLen;
          end
          else if FLiteralSplitBehavior = 'MergedWithNext' then
          begin
            // delimiter opens the next piece
            BPEPiece(PieceStart, Position - 1);
            PieceStart := Position;
          end
          else
          begin
            // Isolated: delimiter is its own piece; Removed: dropped
            BPEPiece(PieceStart, Position - 1);
            if FLiteralSplitBehavior = 'Isolated' then
              BPEPiece(Position, Position + MSLen - 1);
            PieceStart := Position + MSLen;
          end;
          Inc(Position, MSLen);
        end
        else
          Inc(Position);
      end;
      BPEPiece(PieceStart, NormLen);
      exit;
    end;
    // whole-segment BPE over codepoints
    BPECodePoints(1, Length(Normalized));
  end;
end;

class function TNeuralHFTokenizer.NormalizeUnicodeText(const Text: string;
  Compose: boolean; Compat: boolean): string;
begin
  Result := UnicodeNormalize(Text, Compose, Compat);
end;

function IntegerListToArray(Ids: TIntegerList): TNeuralIntegerArray;
var
  Cnt, IdsCnt, IdsCntM1: integer;
begin
  IdsCnt := Ids.Count;
  SetLength(Result, IdsCnt);
  IdsCntM1 := IdsCnt - 1;
  for Cnt := 0 to IdsCntM1 do Result[Cnt] := Ids[Cnt];
end;

procedure TNeuralHFTokenizer.Encode(const Text: string; Ids: TIntegerList);
begin
  EncodeText(Text, nil, Ids);
end;

function TNeuralHFTokenizer.EncodeWithPlainSpans(const Text: string;
  const PlainSpans: TNeuralTextSpanArray;
  const ControlTexts: array of string): TNeuralIntegerArray;
var
  Ids: TIntegerList;
  Cnt, AddedHi: integer;
begin
  AddedHi := High(FAddedTokens);
  Ids := TIntegerList.Create();
  try
    SetLength(FIsControlToken, AddedHi + 1);
    for Cnt := 0 to AddedHi do
      FIsControlToken[Cnt] :=
        (FAddedTokens[Cnt].Special and not FAddedTokens[Cnt].UserDefined) or
        AnsiMatchStr(FAddedTokens[Cnt].Content, ControlTexts);
    EncodeText(Text, PlainSpans, Ids);
    Result := IntegerListToArray(Ids);
  finally
    FIsControlToken := nil;
    Ids.Free;
  end;
end;

procedure TNeuralHFTokenizer.EncodeText(const Text: string;
  const PlainSpans: TNeuralTextSpanArray; Ids: TIntegerList);
var
  Position, SegStart, TokenIndex, TextLen: integer;
  SpanPos, SpansHi: integer;
  PlainSpan: TNeuralTextSpan; // the first one that ends at or after Position
  LowerText: string;
begin
  if GetVocabSize() = 0 then
    raise EHFTokenizerError.Create('Encode called before LoadFromFile.');
  Position := 1;
  SegStart := 1;
  TextLen := Length(Text); // #2/#5: Text is const, not mutated in loop
  if not FAddedIdIndexBuilt then BuildAddedIdIndex();
  if FHasNormalizedAddedTokens then LowerText := LowercaseCodePoints(Text)
  else LowerText := Text;
  PlainSpan := Default(TNeuralTextSpan);
  SpanPos := 0;
  SpansHi := High(PlainSpans);
  while Position <= TextLen do
  begin
    while (SpanPos <= SpansHi) and
      (Position >= PlainSpan.Start + PlainSpan.Len) do
    begin
      PlainSpan := PlainSpans[SpanPos];
      Inc(SpanPos);
    end;
    // The gate is exact: FindAddedToken only ever matches a token whose first
    // byte equals Text[Position] (or its lowercase for a Normalized token,
    // whose uppercase first byte is gated too), so a closed gate cannot hide
    // a match.
    if FAddedFirstByte[byte(Text[Position])] and
      FindAddedToken(Text, LowerText, Position, PlainSpan, TokenIndex) then
    begin
      if Position > SegStart then
        EncodeSegment(Copy(Text, SegStart, Position - SegStart), Ids,
          SegStart = 1);
      Ids.Add(FAddedTokens[TokenIndex].Id);
      Inc(Position, Length(FAddedTokens[TokenIndex].Content));
      SegStart := Position;
    end
    else
      Inc(Position);
  end;
  if Position > SegStart then
    EncodeSegment(Copy(Text, SegStart, Position - SegStart), Ids,
      SegStart = 1);
end;

function TNeuralHFTokenizer.Encode(const Text: string): TNeuralIntegerArray;
var
  Ids: TIntegerList;
begin
  Ids := TIntegerList.Create();
  try
    Encode(Text, Ids);
    Result := IntegerListToArray(Ids);
  finally
    Ids.Free;
  end;
end;

function TNeuralHFTokenizer.EncodeWithOffsets(
  const Text: string): TNeuralTokenOffsetArray;
var
  Ids: TIntegerList;
  WordOf: array of integer;   // 1-based byte pos -> 0-based word index
  Cnt, Cursor, TokenIndex, SurfPos, SurfLen, StartPos, WordStart: integer;
  IdsCnt, IdsCntM1, TextLen, WPLen: integer;
  InWord: boolean;
  WordCnt: integer;
  Surface: string;
  C: char;
  Matched: boolean;

  // Is byte C whitespace in the original text / a decoded surface?
  function IsWs(Ch: char): boolean; inline;
  begin
    Result := Ch in [' ', #9, #10, #13];
  end;

begin
  Ids := TIntegerList.Create();
  try
    Encode(Text, Ids);
    IdsCnt := Ids.Count;
    SetLength(Result, IdsCnt);

    // Per-byte word index: a word starts at each whitespace -> non-whitespace
    // transition (whitespace-split words, HF word_ids granularity).
    SetLength(WordOf, Length(Text) + 1);
    WordCnt := -1;
    InWord := false;
    TextLen := Length(Text);
    for Cnt := 1 to TextLen do
    begin
      if IsWs(Text[Cnt]) then
        InWord := false
      else
      begin
        if not InWord then begin Inc(WordCnt); InWord := true; end;
      end;
      if InWord then WordOf[Cnt] := WordCnt else WordOf[Cnt] := -1;
    end;

    // Byte-exact alignment by surface-byte consumption (not a post-hoc whole-
    // surface PosEx search). Every non-special token's decoded surface bytes
    // are matched, byte for byte, against the original text starting at a
    // running Cursor; the matched byte span becomes the token's offset. This
    // guarantees a span for byte-fallback fragments and metaspace tokens that
    // the old surface-PosEx heuristic left unmapped:
    //   * a multi-byte UTF-8 char split across several <0xNN> byte tokens: each
    //     byte token consumes exactly its one source byte, so every fragment
    //     points at its byte sub-range of that same source char (CONVENTION:
    //     split-char tokens get a per-byte span, not the whole-char span).
    //   * metaspace ('_' U+2581) and byte-level leading-space tokens: the
    //     surface space is matched against a source space, or, when it is a
    //     synthetic prepended space (add_dummy_prefix / AddPrefixSpace) with no
    //     source space at the cursor, it is skipped without advancing.
    //   * '##' WordPiece continuation prefix is stripped before matching.
    // A token whose surface still cannot be aligned (true unk with no source
    // bytes, e.g. unk_surface) keeps Start=0/Length=0/WordId=-1.
    Cursor := 1;
    IdsCntM1 := IdsCnt - 1;
    WPLen := Length(FWPPrefix);
    for Cnt := 0 to IdsCntM1 do
    begin
      Result[Cnt].Id := Ids[Cnt];
      Result[Cnt].Start := 0;
      Result[Cnt].Length := 0;
      Result[Cnt].WordId := -1;

      // Added/special tokens have no surface text in the input.
      if IsAddedTokenId(Ids[Cnt], TokenIndex) then Continue;

      Surface := DecodeToken(Ids[Cnt]);
      // Strip the WordPiece continuation prefix ('##') so the surface is the
      // raw substring (WordPiece tokens carry no leading-space byte).
      // alloc-free equivalent of Copy(Surface,1,WPLen)=FWPPrefix
      if FWordPiece and (FWPPrefix <> '') and
        (Length(Surface) >= WPLen) and (Surface[1] = FWPPrefix[1]) and
        CompareMem(@Surface[1], @FWPPrefix[1], WPLen) then
        Surface := Copy(Surface, WPLen + 1, MaxInt);
      if Surface = '' then Continue;

      // Consume Surface byte by byte against Text[Cursor..].
      SurfPos := 1;
      SurfLen := Length(Surface);
      StartPos := 0;          // first matched source byte (0 = none yet)
      WordStart := 0;         // first matched NON-whitespace byte (for WordId)
      Matched := true;
      while SurfPos <= SurfLen do
      begin
        C := Surface[SurfPos];
        if IsWs(C) then
        begin
          // A surface whitespace byte: the leading metaspace/prefix space, a
          // real inter-word space, or a pure word-boundary token (whose whole
          // surface is just that space). Claim one source whitespace byte if
          // the source has whitespace at the cursor; if not, it is a synthetic
          // prepended space -- drop it from the surface without advancing.
          if (Cursor <= TextLen) and IsWs(Text[Cursor]) then
          begin
            if StartPos = 0 then StartPos := Cursor;
            Inc(Cursor);
            // collapse any further source whitespace into this one span
            while (Cursor <= TextLen) and IsWs(Text[Cursor]) do
              Inc(Cursor);
          end;
          Inc(SurfPos);
          Continue;
        end;
        // A non-whitespace surface byte must match the source byte exactly.
        // Skip leading source whitespace once (token order stays monotonic).
        while (Cursor <= TextLen) and IsWs(Text[Cursor]) do
          Inc(Cursor);
        if (Cursor <= TextLen) and (Text[Cursor] = C) then
        begin
          if StartPos = 0 then StartPos := Cursor;
          if WordStart = 0 then WordStart := Cursor;
          Inc(Cursor);
          Inc(SurfPos);
        end
        else
        begin
          Matched := false;
          break;
        end;
      end;

      if Matched and (StartPos > 0) then
      begin
        Result[Cnt].Start := StartPos;
        Result[Cnt].Length := Cursor - StartPos;
        // Subword -> word alignment off the first real (non-whitespace) byte:
        // a leading-space byte-level/metaspace token (surface " cat") carries
        // the word of "cat", not the inter-word space. A pure word-boundary
        // token (whole surface is whitespace) has no word -> -1.
        if WordStart > 0 then
          Result[Cnt].WordId := WordOf[WordStart]
        else
          Result[Cnt].WordId := -1;
      end;
    end;
  finally
    Ids.Free;
  end;
end;

// Decodes one NON-added token id to its surface text (byte-level unmapping
// or metaspace replacement + byte-fallback included).
function TNeuralHFTokenizer.DecodeToken(Id: integer): string;
var
  Token, Encoded: string;
  Position, Cnt, DecReplaceHi, HiNib, LoNib, TokenLen: integer;
  OutPos, EncLen: integer;
  CP: cardinal;

  // Hex digit -> nibble value (0..15), or -1 if not a hex digit. Matches the
  // accept/reject set of StrToIntDef('$'+..) without any string allocation.
  function HexNibble(c: char): integer;
  begin
    case c of
      '0'..'9': Result := Ord(c) - Ord('0');
      'a'..'f': Result := Ord(c) - Ord('a') + 10;
      'A'..'F': Result := Ord(c) - Ord('A') + 10;
    else Result := -1;
    end;
  end;

begin
  Result := '';
  if (Id < 0) or (Id > High(FIdToToken)) then exit;
  Token := FIdToToken[Id];
  if FByteLevel then
  begin
    // #23: one preallocated buffer plus a carried write index, instead of a
    // concat per codepoint (quadratic here: {$CODEPAGE UTF8} defeats FPC's
    // in-place append, so every concat copies the whole accumulated string).
    // Bound: a codepoint that maps back to a raw byte emits 1 byte; otherwise
    // NextCodePoint consumed k bytes and CP < 2^(5+6*(k-1)), so re-encoding
    // emits at most max(k, 2) bytes - the only expanding case is a lone
    // invalid/truncated byte >= $80, which grows 1 -> 2. Hence 2 * Length.
    TokenLen := Length(Token);
    SetLength(Result, TokenLen * 2);
    OutPos := 0;
    Position := 1;
    while Position <= TokenLen do
    begin
      CP := NextCodePoint(Token, Position);
      if (CP <= cardinal(High(FCPToByte))) and (FCPToByte[CP] >= 0) then
      begin
        Inc(OutPos);
        Result[OutPos] := Chr(FCPToByte[CP]);
      end
      else
      begin
        Encoded := CodePointToUTF8(CP);
        EncLen := Length(Encoded);
        for Cnt := 1 to EncLen do
        begin
          Inc(OutPos);
          Result[OutPos] := Encoded[Cnt];
        end;
      end;
    end;
    SetLength(Result, OutPos);
  end
  else
  begin
    // byte-fallback token? "<0xNN>"
    if FByteFallback and (Length(Token) = 6) and
      (Token[1] = '<') and (Token[2] = '0') and (Token[3] = 'x') and
      (Token[6] = '>') then
    begin
      HiNib := HexNibble(Token[4]);
      LoNib := HexNibble(Token[5]);
      if (HiNib >= 0) and (LoNib >= 0) then Exit(Chr((HiNib shl 4) or LoNib));
    end;
    Result := Token;
    DecReplaceHi := High(FDecReplaceFrom);
    for Cnt := 0 to DecReplaceHi do
      Result := StringReplace(Result, FDecReplaceFrom[Cnt],
        FDecReplaceTo[Cnt], [rfReplaceAll]);
  end;
end;

function TNeuralHFTokenizer.Decode(const Ids: array of integer;
  SkipSpecialTokens: boolean = true): string;
begin
  Result := DecodeCount(Ids, Length(Ids), SkipSpecialTokens);
end;

function TNeuralHFTokenizer.DecodeIsConcatenative(): boolean;
begin
  Result := (not FWordPiece) and (FDecStripLeft = 0) and
    (FEndOfWordSuffix = '');
end;

function TNeuralHFTokenizer.DecodeCount(const Ids: array of integer;
  Count: integer; SkipSpecialTokens: boolean = true): string;
var
  Cnt, TokenIndex, Stripped, IdsHi, WPLen: integer;
  OutPos, OutCap: integer;
  Piece: string;

  // #23: the pieces land in one geometrically-grown buffer with a carried
  // write index, instead of `Result := Result + Piece` per id - that concat
  // is quadratic here, because {$CODEPAGE UTF8} defeats FPC's in-place
  // append and every concat copies the whole accumulated text. No cheap
  // exact upper bound exists (a non byte-level DecodeToken runs
  // StringReplace, which may grow a piece), so the buffer doubles on demand
  // and is truncated once at the end.
  procedure AppendRange(const S: string; From, Len: integer);
  var
    NewCap: integer;
  begin
    if Len <= 0 then exit;
    if OutPos + Len > OutCap then
    begin
      NewCap := OutCap * 2;
      if NewCap < OutPos + Len then NewCap := OutPos + Len;
      if NewCap < 64 then NewCap := 64;
      OutCap := NewCap;
      SetLength(Result, OutCap);
    end;
    Move(S[From], Result[OutPos + 1], Len);
    Inc(OutPos, Len);
  end;

  procedure AppendStr(const S: string);
  begin
    AppendRange(S, 1, Length(S));
  end;

  function KeptOnDecode(Id: integer): boolean;
  var
    KeptCnt: integer;
  begin
    for KeptCnt := 0 to High(FDecodeKeptIds) do
      if FDecodeKeptIds[KeptCnt] = Id then exit(true);
    Result := false;
  end;

begin
  Result := '';
  OutPos := 0;
  OutCap := 0;
  IdsHi := Count - 1;
  if IdsHi > High(Ids) then IdsHi := High(Ids);
  WPLen := Length(FWPPrefix);
  for Cnt := 0 to IdsHi do
  begin
    if IsAddedTokenId(Ids[Cnt], TokenIndex) then
    begin
      if not (SkipSpecialTokens and FAddedTokens[TokenIndex].Special and
         not KeptOnDecode(Ids[Cnt])) then
      begin
        if FWordPiece and (OutPos > 0) then AppendStr(' ');
        AppendStr(FAddedTokens[TokenIndex].Content);
      end;
    end
    else if FWordPiece then
    begin
      // WordPiece decoder: join with spaces, gluing '##' continuations.
      Piece := DecodeToken(Ids[Cnt]);
      // alloc-free equivalent of Copy(Piece,1,WPLen)=FWPPrefix
      if (FWPPrefix <> '') and
        (Length(Piece) >= WPLen) and (Piece[1] = FWPPrefix[1]) and
        CompareMem(@Piece[1], @FWPPrefix[1], WPLen) then
        AppendRange(Piece, WPLen + 1, Length(Piece) - WPLen)
      else
      begin
        if OutPos > 0 then AppendStr(' ');
        AppendStr(Piece);
      end;
    end
    else
      AppendStr(DecodeToken(Ids[Cnt]));
  end;
  SetLength(Result, OutPos);
  if FWordPiece and FDecWordPieceCleanup then
  begin
    // HF WordPiece decoder cleanup: re-attach punctuation/contractions.
    Result := StringReplace(Result, ' .', '.', [rfReplaceAll]);
    Result := StringReplace(Result, ' ?', '?', [rfReplaceAll]);
    Result := StringReplace(Result, ' !', '!', [rfReplaceAll]);
    Result := StringReplace(Result, ' ,', ',', [rfReplaceAll]);
    Result := StringReplace(Result, ' n''t', 'n''t', [rfReplaceAll]);
    Result := StringReplace(Result, ' ''m', '''m', [rfReplaceAll]);
    Result := StringReplace(Result, ' ''s', '''s', [rfReplaceAll]);
    Result := StringReplace(Result, ' ''ve', '''ve', [rfReplaceAll]);
    Result := StringReplace(Result, ' ''re', '''re', [rfReplaceAll]);
  end;
  // CLIPTokenizer decode: each end-of-word suffix becomes a space, then strip.
  if FEndOfWordSuffix <> '' then
    Result := Trim(StringReplace(Result, FEndOfWordSuffix, ' ', [rfReplaceAll]));
  // decoder Strip(' ', start, 0): drop up to N leading spaces
  Stripped := 0;
  while (Stripped < FDecStripLeft) and (Length(Result) > Stripped) and
    (Result[Stripped + 1] = ' ') do
    Inc(Stripped);
  if Stripped > 0 then Delete(Result, 1, Stripped);
end;

function TNeuralHFTokenizer.Decode(Ids: TIntegerList;
  SkipSpecialTokens: boolean = true): string;
var
  Arr: array of integer;
  Cnt, IdsCnt, IdsCntM1: integer;
begin
  IdsCnt := Ids.Count;
  SetLength(Arr, IdsCnt);
  IdsCntM1 := IdsCnt - 1;
  for Cnt := 0 to IdsCntM1 do Arr[Cnt] := Ids[Cnt];
  Result := Decode(Arr, SkipSpecialTokens);
end;

function TNeuralHFTokenizer.FragmentToSurface(const Fragment: string): string;
var
  Cnt, FragmentLen, OutPos, ByteCnt, EncLen: integer;
  Encoded: string;
begin
  if FByteLevel then
  begin
    // Each raw byte -> its GPT-2 byte-alphabet codepoint (same mapping
    // MapPieceToByteLevel applies during encoding; DecodeToken inverts it).
    // #23: preallocated buffer + carried write index; one UTF-8 encoding is
    // at most 4 bytes, so 4 * Length(Fragment) is a safe upper bound.
    FragmentLen := Length(Fragment);
    SetLength(Result, FragmentLen * 4);
    OutPos := 0;
    for Cnt := 1 to FragmentLen do
    begin
      Encoded := FByteToStr[Ord(Fragment[Cnt])];
      EncLen := Length(Encoded);
      for ByteCnt := 1 to EncLen do
      begin
        Inc(OutPos);
        Result[OutPos] := Encoded[ByteCnt];
      end;
    end;
    SetLength(Result, OutPos);
  end
  else if FMetaspacePreTok then
    // Metaspace: spaces are stored as the replacement char (usually U+2581).
    Result := StringReplace(Fragment, ' ', FMSReplacement, [rfReplaceAll])
  else
    // WordPiece / plain: vocab surfaces ARE the raw text.
    Result := Fragment;
end;

function TNeuralHFTokenizer.PrefixScanVocab(
  const Fragment: string): TNeuralIntegerArray;
var
  Surface: string;
  SurfLen, Id, Count, IdToTokenHi, CandLen: integer;
  SurfFirst: char;
  SurfPtr: pointer;
begin
  SetLength(Result, 0);
  if Fragment = '' then exit;
  Surface := FragmentToSurface(Fragment);
  SurfLen := Length(Surface);
  if SurfLen = 0 then exit;
  SetLength(Result, Length(FIdToToken));
  Count := 0;
  IdToTokenHi := High(FIdToToken);
  SurfFirst := Surface[1];
  SurfPtr := @Surface[1];
  // #16: prefix-match without a Copy() allocation per vocab entry, and #8: the
  // candidate is tested where it sits rather than assigned to a local, which on
  // a 150k vocab is 150k refcount pairs the scan does not need. SurfLen >= 1
  // here, so the length guard also rules out the empty candidate and keeps
  // FIdToToken[Id][1..SurfLen] in range for the first-byte and CompareMem tests.
  for Id := 0 to IdToTokenHi do
  begin
    CandLen := Length(FIdToToken[Id]);
    if (CandLen >= SurfLen) and
       (FIdToToken[Id][1] = SurfFirst) and
       CompareMem(@FIdToToken[Id][1], SurfPtr, SurfLen) then
    begin
      Result[Count] := Id;
      Inc(Count);
    end;
  end;
  SetLength(Result, Count);
end;

function TNeuralHFTokenizer.GetVocabSize(): integer;
begin
  Result := Length(FIdToToken);
end;

function TNeuralHFTokenizer.TokenToId(const Token: string): integer;
var
  TokenIndex, AddedHi: integer;
begin
  Result := VocabFind(Token);
  AddedHi := High(FAddedTokens);
  if Result < 0 then
    for TokenIndex := 0 to AddedHi do
      if FAddedTokens[TokenIndex].Content = Token then
        Exit(FAddedTokens[TokenIndex].Id);
end;

function TNeuralHFTokenizer.IdToToken(Id: integer): string;
var
  TokenIndex: integer;
begin
  if (Id >= 0) and (Id <= High(FIdToToken)) and (FIdToToken[Id] <> '')
  then Result := FIdToToken[Id]
  else if IsAddedTokenId(Id, TokenIndex)
  then Result := FAddedTokens[TokenIndex].Content
  else Result := '';
end;

function TNeuralHFTokenizer.HasAddedToken(const Content: string): boolean;
var
  TokenIndex: integer;
begin
  for TokenIndex := 0 to High(FAddedTokens) do
    if FAddedTokens[TokenIndex].Content = Content then exit(true);
  Result := false;
end;

function TNeuralHFTokenizer.AddedTokenCount(): integer;
begin
  Result := Length(FAddedTokens);
end;

function TNeuralHFTokenizer.GetAddedToken(Index: integer): TNeuralAddedToken;
begin
  Result := FAddedTokens[Index];
end;

function TNeuralHFTokenizer.AddToken(const Content: string): integer;
var
  Stored: string;
  TokenIndex, AddedHi: integer;
begin
  if Content = '' then
    raise EHFTokenizerError.Create('AddToken: empty token.');
  if FClipPreTok then Stored := LowercaseCodePoints(Content)
  else Stored := Content;
  if TokenToId(Stored) >= 0 then
    raise EHFTokenizerError.Create('AddToken: "' + Content +
      '" is already in the vocabulary.');
  Result := GetVocabSize();
  AddedHi := High(FAddedTokens);
  for TokenIndex := 0 to AddedHi do
    if FAddedTokens[TokenIndex].Id >= Result then
      Result := FAddedTokens[TokenIndex].Id + 1;
  SetLength(FAddedTokens, AddedHi + 2);
  FAddedTokens[AddedHi + 1].Content := Stored;
  FAddedTokens[AddedHi + 1].Id := Result;
  FAddedTokens[AddedHi + 1].Special := false;
  FAddedTokens[AddedHi + 1].Normalized := FClipPreTok;
  FAddedIdIndexBuilt := false;
end;

procedure TNeuralHFTokenizer.KeepOnDecode(Id: integer);
var
  Cnt: integer;
begin
  for Cnt := 0 to High(FDecodeKeptIds) do
    if FDecodeKeptIds[Cnt] = Id then exit;
  SetLength(FDecodeKeptIds, Length(FDecodeKeptIds) + 1);
  FDecodeKeptIds[High(FDecodeKeptIds)] := Id;
end;

function TNeuralHFTokenizer.AddSpecialToken(const Content: string): integer;
var
  TokenIndex, AddedHi: integer;
begin
  AddedHi := High(FAddedTokens);
  for TokenIndex := 0 to AddedHi do
    if FAddedTokens[TokenIndex].Content = Content then
      exit(FAddedTokens[TokenIndex].Id);
  Result := TokenToId(Content);
  if Result < 0 then
    raise EHFTokenizerError.Create('AddSpecialToken: "' + Content +
      '" is not in the vocabulary.');
  SetLength(FAddedTokens, AddedHi + 2);
  FAddedTokens[AddedHi + 1].Content := Content;
  FAddedTokens[AddedHi + 1].Id := Result;
  FAddedTokens[AddedHi + 1].Special := true;
  FAddedTokens[AddedHi + 1].Normalized := false;
  FAddedIdIndexBuilt := false;
end;

{ ---------------------------------------------------------------- }
{ TNeuralMarianTokenizer                                            }
{ ---------------------------------------------------------------- }

type
  // source.spm: an unknown run that vocab.json holds as a token gives
  // -1 - (its vocab.json id).
  TMarianSourcePieces = class(TNeuralHFTokenizer)
    private
      FVocabulary: TNeuralHFTokenizer;
    protected
      function UnknownSpanId(const SurfaceText: string): integer; override;
  end;

function TMarianSourcePieces.UnknownSpanId(const SurfaceText: string): integer;
var
  VocabId: integer;
begin
  VocabId := FVocabulary.TokenToId(SurfaceText);
  if VocabId >= 0
    then Result := -1 - VocabId
    else Result := inherited UnknownSpanId(SurfaceText);
end;

constructor TNeuralMarianTokenizer.Create();
begin
  inherited Create();
  FVocabulary := TNeuralHFTokenizer.Create();
  FSourcePieces := TMarianSourcePieces.Create();
  TMarianSourcePieces(FSourcePieces).FVocabulary := FVocabulary;
  FUnkId := -1;
  FEosId := -1;
  FPadId := -1;
end;

destructor TNeuralMarianTokenizer.Destroy();
begin
  FSourcePieces.Free;
  FVocabulary.Free;
  inherited Destroy();
end;

procedure TNeuralMarianTokenizer.LoadFromFiles(const SourceSpm,
  VocabJson: string);

  function RequiredId(const Token: string): integer;
  begin
    Result := FVocabulary.TokenToId(Token);
    if Result < 0 then
      raise EHFTokenizerError.Create(VocabJson + ' has no ' + Token +
        ' token.');
  end;

var
  PieceId, MaxPieceId, VocabId: integer;
begin
  FVocabIdOfPiece := nil;
  FSourcePieces.LoadSentencePieceModel(SourceSpm);
  if not FSourcePieces.IsUnigram then
    raise EHFTokenizerError.Create(SourceSpm +
      ': only a unigram SentencePiece model is supported.');
  FVocabulary.LoadBPEVocabFile(VocabJson);
  FUnkId := RequiredId('<unk>');
  FEosId := RequiredId('</s>');
  FPadId := RequiredId('<pad>');
  MaxPieceId := High(FSourcePieces.FIdToToken);
  SetLength(FVocabIdOfPiece, MaxPieceId + 1);
  for PieceId := 0 to MaxPieceId do
  begin
    VocabId := FVocabulary.TokenToId(FSourcePieces.FIdToToken[PieceId]);
    if VocabId < 0 then VocabId := FUnkId;
    FVocabIdOfPiece[PieceId] := VocabId;
  end;
end;

class function TNeuralMarianTokenizer.NormalizeText(const Text: string): string;
var
  Spaced: string;
  TextLen, ReadPos, CharStart, WritePos, CharLen: integer;
  CodePoint: cardinal;
begin
  // A space replaces a character of one or more bytes, so Spaced never
  // outgrows Text.
  TextLen := Length(Text);
  SetLength(Spaced, TextLen);
  ReadPos := 1;
  WritePos := 1;
  while ReadPos <= TextLen do
  begin
    CharStart := ReadPos;
    CodePoint := NextCodePoint(Text, ReadPos);
    case CodePoint of
      $09, $0A, $0C, $0D, $1680, $200B, $200E, $200F, $2028, $2029, $2581,
      $FEFF, $FFFD:
        begin
          Spaced[WritePos] := ' ';
          Inc(WritePos);
        end;
    else
      CharLen := ReadPos - CharStart;
      Move(Text[CharStart], Spaced[WritePos], CharLen);
      Inc(WritePos, CharLen);
    end;
  end;
  SetLength(Spaced, WritePos - 1);
  // NFKC first: it turns the no-break and ideographic spaces into spaces.
  Result := TNeuralHFTokenizer.NormalizeUnicodeText(Spaced, true, true);
  TextLen := Length(Result);
  WritePos := 1;
  for ReadPos := 1 to TextLen do
    if (Result[ReadPos] <> ' ') or
      ((WritePos > 1) and (Result[WritePos - 1] <> ' ')) then
    begin
      Result[WritePos] := Result[ReadPos];
      Inc(WritePos);
    end;
  if (WritePos > 1) and (Result[WritePos - 1] = ' ') then Dec(WritePos);
  SetLength(Result, WritePos - 1);
end;

function TNeuralMarianTokenizer.Encode(const Text: string): TNeuralIntegerArray;
var
  Normalized: string;
  WholeText: TNeuralTextSpanArray;
  TokenPos, PieceCount, PieceId, VocabId: integer;
begin
  if FVocabIdOfPiece = nil then
    raise EHFTokenizerError.Create('Encode called before LoadFromFiles.');
  Normalized := NormalizeText(Text);
  SetLength(WholeText, 1);
  WholeText[0].Start := 1;
  WholeText[0].Len := Length(Normalized);
  Result := FSourcePieces.EncodeWithPlainSpans(Normalized, WholeText, []);
  PieceCount := Length(Result);
  SetLength(Result, PieceCount + 1);
  for TokenPos := 0 to PieceCount - 1 do
  begin
    PieceId := Result[TokenPos];
    if PieceId < 0
      then VocabId := -1 - PieceId
      else VocabId := FVocabIdOfPiece[PieceId];
    // Text never gives a special token.
    if (VocabId = FEosId) or (VocabId = FPadId) then VocabId := FUnkId;
    Result[TokenPos] := VocabId;
  end;
  Result[PieceCount] := FEosId;
end;

function TNeuralMarianTokenizer.Decode(const Ids: array of integer): string;
var
  TokenPos, MaxTokenPos, TokenId, VocabSize: integer;
begin
  Result := '';
  VocabSize := GetVocabSize();
  MaxTokenPos := High(Ids);
  for TokenPos := 0 to MaxTokenPos do
  begin
    TokenId := Ids[TokenPos];
    if (TokenId < 0) or (TokenId >= VocabSize) or (TokenId = FEosId) or
      (TokenId = FPadId) or (TokenId = FUnkId) then continue;
    Result := Result + FVocabulary.FIdToToken[TokenId];
  end;
  Result := Trim(StringReplace(Result, csMetaspace, ' ', [rfReplaceAll]));
end;

function TNeuralMarianTokenizer.GetVocabSize(): integer;
begin
  Result := Length(FVocabulary.FIdToToken);
end;

end.
