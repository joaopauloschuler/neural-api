unit TestNeuralHFTokenizer;
// Tests for the HuggingFace tokenizer.json loader (neuralhftokenizer.pas).
//
// The flagship tests are the parity batteries: tests/fixtures contains two
// tiny-but-realistic tokenizer.json files (a GPT-2-style byte-level BPE and
// a Llama-style metaspace BPE with byte fallback) plus
// hf_tokenizer_cases.json, all generated against the real HuggingFace
// `tokenizers` library by tools/hf_tokenizer_fixture.py. For every pinned
// case the Pascal Encode must reproduce HF's ids EXACTLY and Decode must
// reproduce HF's decoded string EXACTLY (ASCII, punctuation, contractions,
// multi-space, tabs/newlines, UTF-8 accents, emoji and special tokens are
// all covered).
//
// This unit is coded by Claude (AI).
{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpcunit, testregistry, fpjson, jsonparser,
  neuralvolume, neuralhftokenizer, neuralchat, neuralchathttp, neuralgguf,
  neuraldecode;

type
  TTestNeuralHFTokenizer = class(TTestCase)
  private
    function FixturePath(const FileName: string): string;
    procedure RunParityBattery(const GroupName: string);
  published
    procedure TestByteLevelParityWithHF;
    procedure TestMetaspaceParityWithHF;
    procedure TestWordPieceParityWithHF;
    procedure TestUnigramParityWithHF;
    procedure TestCLIPVocabAndMergesParity;
    procedure TestEncodeCLIPText;
    // CLIP tokenizer.json (tools/make_clip_fast_tokenizer_fixture.py) and the
    // vocab.json + merges.txt path against HF ids, incl. added tokens.
    procedure TestCLIPTokenizerJsonParity;
    procedure TestUnigramSegmentationAndFusedUnk;
    // Raw SentencePiece .model protobuf reader (LoadSentencePieceModel):
    // ids must match the SentencePiece encoder oracle for every pinned
    // case (fixture by tools/make_pico_spm_fixture.py), decode must match
    // for the unk-free cases, and special ids come from trainer_spec.
    procedure TestSentencePieceModelParity;
    procedure TestSentencePieceByteFallbackRoundTrip;
    procedure TestSentencePieceBPEModelParity;
    // TNeuralMarianTokenizer: source.spm pieces looked up in vocab.json
    // (fixture by tools/marian_tokenizer_fixture.py).
    procedure TestMarianTokenizerParity;
    procedure TestMarianTokenizerRejectsWrongFiles;
    procedure TestSplitQwen2ParityWithHF;
    procedure TestSplitCl100kParityWithHF;
    procedure TestSplitQwen35ParityWithHF;
    procedure TestSplitQwen35AsciiMatchesQwen2;
    procedure TestAcceptsQwen35SplitPattern;
    procedure TestSplitDeepSeekParityWithHF;
    procedure TestSplitO200kParityWithHF;
    procedure TestSplitO200kHarmonyParityWithHF;
    procedure TestSplitO200kHarmonyRunsParityWithHF;
    procedure TestSplitNemotronHParityWithHF;
    procedure TestSplitO200kMarksParityWithHF;
    procedure TestSplitO200kHarmonyMarksParityWithHF;
    procedure TestSplitNemotronHMarksParityWithHF;
    procedure TestByteLevelNoRegexParityWithHF;
    procedure TestDigitsByteLevelParityWithHF;
    procedure TestFalconSequenceParityWithHF;
    procedure TestMetaspacePreTokenizerParityWithHF;
    procedure TestRejectsUnknownSplitPattern;
    procedure TestLiteralSplitParityWithHF;
    procedure TestNFCComposesDecomposedInput;
    procedure TestNFDDecomposesPrecomposedInput;
    procedure TestNFKCFoldsCompatibilityForms;
    procedure TestNFKDFoldsCompatibilityForms;
    procedure TestNormalizeReordersMarkRunWithAstralCodePoints;
    procedure TestNFKCNormalizerFoldsTokenIds;
    procedure TestNFCNormalizerFoldsTokenIds;
    // Encode's added-token scan is gated by a first-byte table; the gate
    // must find a token that starts with an ordinary letter, must still
    // prefer the LONGEST match, and must not be opened by an empty token.
    procedure TestAddedTokenScanFindsNonBracketToken;
    // BertNormalizer handle_chinese_chars wraps every CJK ideograph in
    // spaces, so it is the one stage that LENGTHENS the normalized text.
    procedure TestBertNormalizerPadsCJKAndLowercases;
    procedure TestWordPieceSpecialTokenIds;
    procedure TestDuplicateVocabPieceKeepsLastId;
    procedure TestByteLevelSpecialTokenIds;
    procedure TestMetaspaceSpecialTokenIds;
    procedure TestDecodeKeepsSpecialsWhenAsked;
    // Streaming detokenization contract. On a byte-level BPE, Decode is an
    // exact left-to-right concatenation of the per-id pieces, so decoding one
    // new id per step must reproduce the one-shot decode byte for byte -
    // including a multi-byte UTF-8 codepoint split across several tokens,
    // where the individual pieces are incomplete sequences. DecodeCount must
    // honour Count over an array carrying spare capacity past it. WordPiece
    // and leading-space-stripping decoders are NOT concatenative and must
    // report so.
    procedure TestDecodeStreamedMatchesOneShot;
    procedure TestDecodeMultiByteUTF8SplitAcrossTokens;
    procedure TestDecodeIsConcatenativeOnlyWhenSafe;
    procedure TestRejectsNonBPEModel;
    // fpjson's TJSONObject truncates member names to 255 bytes
    // (shortstring-keyed hash), so GPT-NeoX-lineage whitespace-run vocab
    // keys (mamba/pythia/gpt-neox/stablelm, up to 1024 bytes) used to
    // collide and raise EJSON "Duplicate object member". The pre-parse
    // long-key shield must load them intact, distinct and byte-exact.
    procedure TestLongVocabKeysBypassFpjsonNameLimit;
    // The shield/unshield helpers directly: keys with escapes are restored
    // unescaped, long string VALUES are left alone, short keys untouched.
    procedure TestShieldLongJSONKeysHelpers;
    procedure TestJSONNestingCheck;
    procedure TestRequestBodyKeepsUnicodeEscapes;
    procedure TestDeeplyNestedJSONNamesTheFile;
    procedure TestEncodeIntegerArrayHelper;
    procedure TestOffsetMappingRoundTrip;
    procedure TestOffsetMappingWordIds;
    procedure TestOffsetMappingByteFallbackExact;
    // BPE-dropout (Provilkov et al. 2020): p=0 is bit-identical to eval;
    // p=1 is the maximally-split per-byte tokenization; a seeded mid-value
    // run is deterministic and differs from p=0.
    procedure TestDropoutZeroIsBitIdentical;
    procedure TestDropoutOneIsMaximallySplit;
    procedure TestDropoutSeededIsDeterministicAndDiffers;
    // BPEHeapMinSymbols 0 sends every word through the heap merge loop; its
    // ids must equal those of the rescan loop on long equal-rank pieces.
    procedure TestBPEHeapLoopMatchesRescanLoop;
    // GGUF embedded-tokenizer loader (LoadFromGGUF): write the unigram /
    // cl100k-BPE fixture's vocab+scores(+merges) into a temp .gguf as
    // tokenizer.ggml.* (model "t5" / "gpt2"), read it back, and assert
    // Encode/Decode match the tokenizer.json source exactly; plus the
    // unsupported-model rejection.
    procedure TestLoadFromGGUFT5RoundTrip;
    // The metaspace BPE fixture written as "llama" (scores, no merges) gives
    // the ids of the metaspace group; SaveTokenizerToGGUF writes it back.
    procedure TestLoadFromGGUFLlamaSentencePieceBPE;
    // "llama" scores not in id order: the higher-score merge "bc" (id 8)
    // wins over "ab" (id 7) on "abc".
    procedure TestLoadFromGGUFLlamaMergeOrderFollowsScores;
    // No add_space_prefix key: a "gemma" file gets no U+2581 in front, a
    // "llama" file keeps it; an explicit key wins on both.
    procedure TestLoadFromGGUFAbsentSpacePrefixFollowsArchitecture;
    procedure TestLoadFromGGUFGpt2RoundTrip;
    procedure TestLoadFromGGUFRejectsUnsupportedModel;
    // Writer-side complement of TestLoadFromGGUFGpt2RoundTrip: emit a loaded
    // byte-level-BPE tokenizer's vocab+merges via SaveTokenizerToGGUF, read it
    // back with LoadFromGGUF, and assert Encode/Decode stay id-identical.
    procedure TestSaveTokenizerToGGUFGpt2RoundTrip;
    // tokenizer.ggml.pre: each mapped name encodes like the tokenizer.json it
    // came from, SaveTokenizerToGGUF writes it back, and an unknown name raises.
    procedure TestLoadFromGGUFGpt2PreTokNames;
    procedure TestLoadFromGGUFUnknownPreTokRaises;
    // token_type 4 (USER_DEFINED) loads as a non-special added token and
    // SaveTokenizerToGGUF writes it back as 4.
    procedure TestLoadFromGGUFUserDefinedTokenNotSpecial;
    // Token-healing follow-up (a): the byte-level-BPE vocab prefix scan
    // (PrefixScanVocab) returns EXACTLY the vocab ids whose stored surface
    // extends a raw fragment, mapped into the byte-alphabet surface space -
    // including a fragment (' he') that only matches AFTER the space->U+0120
    // byte-alphabet mapping, plus the surface-mapping helper itself.
    procedure TestByteLevelHealingPrefixScan;
    // Token-healing follow-up (b): a multi-token rollback heals a boundary
    // ('Ġse'+'as' -> 'Ġseas...') that single-token rollback ('as' alone, no
    // strict extension) provably does NOT, and the default single-token path
    // is unchanged.
    procedure TestByteLevelHealingMultiTokenRollback;
  end;

  // Tests for the chat templates in neuralchat.pas. The flagship tests
  // are the parity batteries: tests/fixtures/chat_template_cases.json
  // pins, for every (format x conversation) pair, the EXACT string the
  // authentic published chat_template Jinja renders through the
  // transformers apply_chat_template environment (generated by
  // tools/chat_template_fixture.py); ApplyChatTemplate must reproduce it
  // byte for byte, and the pinned raise cases must raise
  // ENeuralChatError.
  // This class is coded by Claude (AI).
  TTestNeuralChat = class(TTestCase)
  private
    function FixturePath(const FileName: string): string;
    procedure RunChatBattery(const FormatName: string);
    // A history whose contents hold Control: PlainTextContent off is the plain
    // encode of the rendered text; on, the ids hold Control's id as often as
    // with harmless contents, and the contents decode back to the same text.
    procedure CheckPlainTextContent(Tok: TNeuralHFTokenizer;
      ChatFormat: TNeuralChatFormat; const Control: string);
    // Runs every pinned case of FormatName through the mini-Jinja
    // INTERPRETER fed that family's AUTHENTIC chat_template string, with
    // the right bos/eos, and asserts byte-exact parity with ground truth.
    procedure RunInterpreterBattery(const FormatName, Bos, Eos: string);
  published
    procedure TestChatMLParityWithJinja;
    procedure TestLlama2ParityWithJinja;
    procedure TestLlama3ParityWithJinja;
    procedure TestZephyrParityWithJinja;
    procedure TestGemmaParityWithJinja;
    procedure TestPhi3ParityWithJinja;
    procedure TestMistralParityWithJinja;
    procedure TestDeepSeekParityWithJinja;
    procedure TestPhi4MiniParityWithJinja;
    procedure TestQwen3_5ParityWithJinja;
    procedure TestQwen3_8ParityWithJinja;
    procedure TestDetectDeepSeekAndPhi4Mini;
    procedure TestLoadChatTemplateFromSiblingJinja;
    procedure TestDetectFormatOnAuthenticTemplates;
    procedure TestFormatNameRoundTrip;
    procedure TestRenderGemma4;
    procedure TestEncodeChatLlama2SpecialTokens;
    procedure TestEncodeChatChatMLAddedToken;
    procedure TestPlainTextContentChatML;
    procedure TestPlainTextContentLlama2;
    procedure TestPlainTextContentQwen35;
    // Vocabularies that hold their control pieces: Unigram and the
    // SentencePiece BPE of a GGUF file.
    procedure TestPlainTextContentUnigram;
    procedure TestPlainTextContentMergedControlPiece;
    procedure TestPlainTextContentAllFormats;
    // Every mark of every format is an added token and stands at both ends of
    // the contents: a span one byte too long would unmatch the markup.
    procedure TestPlainTextContentEveryMark;
    procedure TestInstructedChatMessages;
    // LeadingTokens stay control tokens, the same text in a content does not.
    procedure TestPlainTextContentLeadingTokens;
    procedure TestLoadChatTemplateFromTokenizerConfig;
    procedure TestUnknownFormatRaises;
    // mini-Jinja interpreter (chat templates v2)
    procedure TestInterpreterChatMLParity;
    procedure TestInterpreterLlama3Parity;
    procedure TestInterpreterDeepSeekParity;
    procedure TestInterpreterPhi4MiniParity;
    procedure TestInterpreterZephyrWhitespaceControl;
    procedure TestInterpreterAllBundledTemplatesParity;
    procedure TestInterpreterUnsupportedConstructRaises;
    procedure TestInterpreterWhitespaceControlTrimming;
    procedure TestApplyChatTemplateStringFallback;
    // chat templates v2 follow-ups
    procedure TestQwenDefaultSystemInjection;
    procedure TestLlavaMultimodalTemplate;
    procedure TestContinueFinalMessage;
    procedure TestReturnAssistantTokensMask;
  end;

implementation

function ChatSpan(Start, Len: integer): TNeuralTextSpan;
begin
  Result.Start := Start;
  Result.Len := Len;
end;

function TTestNeuralHFTokenizer.FixturePath(const FileName: string): string;
begin
  Result := 'fixtures' + DirectorySeparator + FileName;
  if not FileExists(Result) then
    Result := 'tests' + DirectorySeparator + 'fixtures' + DirectorySeparator +
      FileName;
  if not FileExists(Result) then
    Fail('Fixture not found: ' + FileName +
      ' (run python3 tools/hf_tokenizer_fixture.py from the repo root).');
end;

// Parse a fixture JSON file from its RAW bytes via TJSONParser(s, []).
// This deliberately AVOIDS GetJSON: the GetJSON string overloads (and any
// joUTF8 path) re-emit multi-byte UTF-8 string values as single Latin-1
// bytes, corrupting non-ASCII case data (e.g. "cafe'", CJK) loaded from
// hf_tokenizer_cases.json / chat_template_cases.json. Reading the raw bytes
// and parsing with an empty options set keeps every UTF-8 byte verbatim.
// See the project note "hf-tokenizer-and-fpjson-traps".
function LoadFixtureJSON(const Path: string): TJSONData;
var
  SS: TStringStream;
  JsonStr: string;
  Parser: TJSONParser;
begin
  SS := TStringStream.Create('');
  try
    SS.LoadFromFile(Path);
    JsonStr := SS.DataString;
  finally
    SS.Free;
  end;
  Parser := TJSONParser.Create(JsonStr, []);
  try
    Result := Parser.Parse;
  finally
    Parser.Free;
  end;
end;

// Loads the tokenizer named by hf_tokenizer_cases.json[GroupName] and
// asserts exact Encode-id and Decode-string parity for every pinned case.
procedure TTestNeuralHFTokenizer.RunParityBattery(const GroupName: string);
var
  Tok: TNeuralHFTokenizer;
  Root: TJSONData;
  Group, CaseObj: TJSONObject;
  Cases, ExpectedIds: TJSONArray;
  Ids: TIntegerList;
  CaseCnt, IdCnt: integer;
  Text, Context: string;
begin
  // Raw-bytes load: the parity cases include non-ASCII text/decoded strings.
  Root := LoadFixtureJSON(FixturePath('hf_tokenizer_cases.json'));
  Tok := TNeuralHFTokenizer.Create();
  Ids := TIntegerList.Create();
  try
    Group := TJSONObject(Root).Objects[GroupName];
    Tok.LoadFromFile(FixturePath(Group.Get('tokenizer', '')));
    AssertTrue(GroupName + ': vocab not loaded', Tok.GetVocabSize() > 10);
    Cases := Group.Arrays['cases'];
    AssertTrue(GroupName + ': no cases pinned', Cases.Count >= 10);
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      CaseObj := Cases.Objects[CaseCnt];
      Text := CaseObj.Get('text', '');
      ExpectedIds := CaseObj.Arrays['ids'];
      Context := GroupName + ' case ' + IntToStr(CaseCnt) + ' "' + Text + '"';
      Ids.Clear;
      Tok.Encode(Text, Ids);
      AssertEquals(Context + ': id count', ExpectedIds.Count, Ids.Count);
      for IdCnt := 0 to ExpectedIds.Count - 1 do
        AssertEquals(Context + ': id[' + IntToStr(IdCnt) + ']',
          ExpectedIds.Integers[IdCnt], Ids[IdCnt]);
      AssertEquals(Context + ': decode',
        CaseObj.Get('decoded', ''), Tok.Decode(Ids, true));
    end;
  finally
    Ids.Free;
    Tok.Free;
    Root.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestByteLevelParityWithHF;
begin
  RunParityBattery('byte_level');
end;

procedure TTestNeuralHFTokenizer.TestMetaspaceParityWithHF;
begin
  RunParityBattery('metaspace');
end;

procedure TTestNeuralHFTokenizer.TestWordPieceParityWithHF;
begin
  RunParityBattery('wordpiece');
end;

// SentencePiece-Unigram (ALBERT/T5/XLNet/DeBERTa-v3 family): Viterbi
// segmentation over the [piece, log_prob] vocab + Metaspace pre_tokenizer.
procedure TTestNeuralHFTokenizer.TestUnigramParityWithHF;
begin
  RunParityBattery('unigram');
end;

// CLIP slow-tokenizer files (the Stable Diffusion tokenizer/ folder) against
// transformers CLIPTokenizer ids from tools/make_pico_sd_pipeline_fixture.py.
procedure TTestNeuralHFTokenizer.TestCLIPVocabAndMergesParity;
var
  Tok: TNeuralHFTokenizer;
  Root: TJSONData;
  Cases, ExpectedIds: TJSONArray;
  CaseObj: TJSONObject;
  Ids: TIntegerList;
  CaseCnt, IdCnt: integer;
  Text, Context, Folder: string;
begin
  Root := LoadFixtureJSON(FixturePath('tiny_sd15_pipeline_io.json'));
  Folder := ExtractFilePath(FixturePath('tiny_sd15' + DirectorySeparator +
    'tokenizer' + DirectorySeparator + 'vocab.json'));
  Tok := TNeuralHFTokenizer.Create();
  Ids := TIntegerList.Create();
  try
    Tok.LoadCLIPVocabAndMerges(Folder + 'vocab.json', Folder + 'merges.txt');
    AssertEquals('bos', Tok.GetVocabSize() - 2, Tok.BosId);
    AssertEquals('eos', Tok.GetVocabSize() - 1, Tok.EosId);
    Cases := TJSONObject(Root).Arrays['tokens'];
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      CaseObj := Cases.Objects[CaseCnt];
      Text := CaseObj.Get('prompt', '');
      ExpectedIds := CaseObj.Arrays['raw_ids'];
      Context := 'case ' + IntToStr(CaseCnt) + ' "' + Text + '"';
      Ids.Clear;
      Tok.Encode(Text, Ids);
      AssertEquals(Context + ': id count', ExpectedIds.Count, Ids.Count);
      for IdCnt := 0 to ExpectedIds.Count - 1 do
        AssertEquals(Context + ': id[' + IntToStr(IdCnt) + ']',
          ExpectedIds.Integers[IdCnt], Ids[IdCnt]);
    end;
    Ids.Clear;
    Tok.Encode('A photo of an  Astronaut!', Ids);
    AssertEquals('decode', 'a photo of an astronaut !', Tok.Decode(Ids, true));
  finally
    Ids.Free;
    Tok.Free;
    Root.Free;
  end;
end;

// EncodeCLIPText against the 77 ids transformers CLIPTokenizer pads to (eos as pad).
procedure TTestNeuralHFTokenizer.TestEncodeCLIPText;
const
  csContextLength = 77;
var
  Tok: TNeuralHFTokenizer;
  Root: TJSONData;
  Cases, PaddedIds: TJSONArray;
  CaseObj: TJSONObject;
  TokenIds: TNNetVolume;
  CasePos, IdPos, TokenCount, FittingCount, LongCount: integer;
  Text, Folder: string;
begin
  Root := LoadFixtureJSON(FixturePath('tiny_sd15_pipeline_io.json'));
  Folder := ExtractFilePath(FixturePath('tiny_sd15' + DirectorySeparator +
    'tokenizer' + DirectorySeparator + 'vocab.json'));
  Tok := TNeuralHFTokenizer.Create();
  TokenIds := TNNetVolume.Create();
  FittingCount := 0;
  LongCount := 0;
  try
    Tok.LoadCLIPVocabAndMerges(Folder + 'vocab.json', Folder + 'merges.txt');
    Cases := TJSONObject(Root).Arrays['tokens'];
    for CasePos := 0 to Cases.Count - 1 do
    begin
      CaseObj := Cases.Objects[CasePos];
      Text := CaseObj.Get('prompt', '');
      PaddedIds := CaseObj.Arrays['input_ids'];
      TokenCount := Tok.EncodeCLIPText(Text, TokenIds, csContextLength);
      AssertEquals('count of "' + Text + '"',
        CaseObj.Arrays['raw_ids'].Count + 2, TokenCount);
      if TokenCount <= csContextLength then
      begin
        Inc(FittingCount);
        AssertEquals('padded size', PaddedIds.Count, TokenIds.SizeX);
        for IdPos := 0 to PaddedIds.Count - 1 do
          AssertEquals('"' + Text + '" id[' + IntToStr(IdPos) + ']',
            PaddedIds.Integers[IdPos], Round(TokenIds.FData[IdPos]));
      end
      else
      begin
        Inc(LongCount);
        AssertEquals('a long text is not cut', TokenCount, TokenIds.SizeX);
        AssertEquals('it ends in eos', Tok.EosId,
          Round(TokenIds.FData[TokenCount - 1]));
      end;
      AssertEquals('same count without filling', TokenCount,
        Tok.EncodeCLIPText(Text, TokenIds));
      AssertEquals('size without filling', TokenCount, TokenIds.Size);
    end;
    AssertTrue('cases that fit and a longer one', (FittingCount > 0) and
      (LongCount > 0));
  finally
    TokenIds.Free;
    Tok.Free;
    Root.Free;
  end;
end;

procedure CheckTokenIds(const Context: string; Expected: TJSONArray;
  Ids: TIntegerList);
var
  IdPos: integer;
begin
  TAssert.AssertEquals(Context + ': id count', Expected.Count, Ids.Count);
  for IdPos := 0 to Expected.Count - 1 do
    TAssert.AssertEquals(Context + ': id[' + IntToStr(IdPos) + ']',
      Expected.Integers[IdPos], Ids[IdPos]);
end;

procedure TTestNeuralHFTokenizer.TestCLIPTokenizerJsonParity;
var
  FastTok, SlowTok, AddedTok: TNeuralHFTokenizer;
  Root: TJSONData;
  Cases, AddedNames: TJSONArray;
  CaseObj: TJSONObject;
  Ids: TIntegerList;
  CaseCnt, NamePos: integer;
  Text, Context, SlowFolder: string;
begin
  Root := LoadFixtureJSON(FixturePath('tiny_sd15_fast_tokenizer_io.json'));
  SlowFolder := ExtractFilePath(FixturePath('tiny_sd15' + DirectorySeparator +
    'tokenizer' + DirectorySeparator + 'vocab.json'));
  FastTok := TNeuralHFTokenizer.Create();
  SlowTok := TNeuralHFTokenizer.Create();
  AddedTok := TNeuralHFTokenizer.Create();
  Ids := TIntegerList.Create();
  try
    FastTok.LoadFromFile(FixturePath('tiny_sd15_fast_tokenizer' +
      DirectorySeparator + 'tokenizer.json'));
    SlowTok.LoadCLIPVocabAndMerges(SlowFolder + 'vocab.json',
      SlowFolder + 'merges.txt');
    AddedTok.LoadFromFile(FixturePath('tiny_sd15_fast_tokenizer' +
      DirectorySeparator + 'added_tokens' + DirectorySeparator +
      'tokenizer.json'));
    AssertEquals('vocab size', SlowTok.GetVocabSize(), FastTok.GetVocabSize());
    AssertEquals('bos', SlowTok.BosId, FastTok.BosId);
    AssertEquals('eos', SlowTok.EosId, FastTok.EosId);
    AssertEquals('unk', SlowTok.UnkId, FastTok.UnkId);
    Cases := TJSONObject(Root).Arrays['cases'];
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      CaseObj := Cases.Objects[CaseCnt];
      Text := CaseObj.Get('text', '');
      Context := 'case ' + IntToStr(CaseCnt) + ' "' + Text + '"';
      Ids.Clear;
      FastTok.Encode(Text, Ids);
      CheckTokenIds('fast ' + Context, CaseObj.Arrays['ids'], Ids);
      // The RobertaProcessing post_processor: [bos] ids [eos].
      Ids.Insert(0, FastTok.BosId);
      Ids.Add(FastTok.EosId);
      CheckTokenIds('fast+special ' + Context,
        CaseObj.Arrays['ids_with_special'], Ids);
      Ids.Clear;
      SlowTok.Encode(Text, Ids);
      CheckTokenIds('slow ' + Context, CaseObj.Arrays['ids'], Ids);
    end;
    Ids.Clear;
    FastTok.Encode('Naïve  CAFÉ!', Ids);
    AssertEquals('fast decode', 'naïve café !', FastTok.Decode(Ids, true));
    AssertEquals('slow decode', 'naïve café !', SlowTok.Decode(Ids, true));
    // Normalized added tokens: read from tokenizer.json, and registered with
    // AddToken on both paths; HF lowercases them and the text with Unicode.
    AddedNames := TJSONObject(Root).Arrays['added_tokens'];
    for NamePos := 0 to AddedNames.Count - 1 do
    begin
      FastTok.AddToken(AddedNames.Strings[NamePos]);
      SlowTok.AddToken(AddedNames.Strings[NamePos]);
    end;
    Cases := TJSONObject(Root).Arrays['added_cases'];
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      CaseObj := Cases.Objects[CaseCnt];
      Text := CaseObj.Get('text', '');
      Context := 'added case ' + IntToStr(CaseCnt) + ' "' + Text + '"';
      Ids.Clear;
      AddedTok.Encode(Text, Ids);
      CheckTokenIds('tokenizer.json ' + Context, CaseObj.Arrays['ids'], Ids);
      Ids.Clear;
      FastTok.Encode(Text, Ids);
      CheckTokenIds('fast AddToken ' + Context, CaseObj.Arrays['ids'], Ids);
      Ids.Clear;
      SlowTok.Encode(Text, Ids);
      CheckTokenIds('slow AddToken ' + Context, CaseObj.Arrays['ids'], Ids);
    end;
  finally
    Ids.Free;
    AddedTok.Free;
    SlowTok.Free;
    FastTok.Free;
    Root.Free;
  end;
end;

// Targeted Unigram checks: the IsUnigram flag, a known multi-character
// Viterbi segmentation, and that a run of out-of-vocab characters between
// known pieces collapses to a SINGLE fused <unk> id (HF behavior).
procedure TTestNeuralHFTokenizer.TestUnigramSegmentationAndFusedUnk;
var
  Tok: TNeuralHFTokenizer;
  Ids: TIntegerList;
  UnkCount, Cnt: integer;
begin
  Tok := TNeuralHFTokenizer.Create();
  Ids := TIntegerList.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_unigram_tokenizer.json'));
    AssertTrue('unigram flag', Tok.IsUnigram);
    AssertTrue('not byte-level', not Tok.IsByteLevel);
    AssertTrue('not wordpiece', not Tok.IsWordPiece);
    AssertTrue('unk id present', Tok.UnkId >= 0);
    AssertTrue('vocab loaded', Tok.GetVocabSize() > 10);

    // "the" is a single multi-char vocab piece; the metaspace prefix makes
    // it "▁the" -> the highest-score segmentation is a single id.
    Ids.Clear;
    Tok.Encode('the', Ids);
    AssertEquals('"the" decodes back', 'the', Tok.Decode(Ids, true));

    // A run of three unknown capitals (Q,X,Z) between known pieces must
    // produce exactly ONE fused <unk>.
    Ids.Clear;
    Tok.Encode('the QXZ cat', Ids);
    UnkCount := 0;
    for Cnt := 0 to Ids.Count - 1 do
      if Ids[Cnt] = Tok.UnkId then Inc(UnkCount);
    AssertEquals('the QXZ run fuses to one unk', 1, UnkCount);
  finally
    Ids.Free;
    Tok.Free;
  end;
end;

// Raw SentencePiece .model protobuf path. The oracle is the SentencePiece
// encoder itself (tools/make_pico_spm_fixture.py): every pinned id list
// must match exactly. Decode is asserted only for cases with no <unk>
// (id 0): the Pascal Decode follows the HF tokenizers metaspace convention
// (unk -> empty surface), whereas the spm reference renders <unk> as its
// unk_surface ' ⁇ ', so the two intentionally differ there.
// A raw SentencePiece .model with byte_fallback=True ships the 256
// <0x00>..<0xFF> BYTE pieces (type 6). The .model reader must flag
// FByteFallback so (1) unknown bytes route through <0xNN> on encode and
// (2) those byte pieces decode back to their RAW byte, reassembling the
// original multi-byte UTF-8 string (instead of emitting the literal text
// "<0xNN>"). Verified by full id-parity vs the sentencepiece oracle AND an
// encode->decode round-trip over 2/3/4-byte UTF-8 chars + a raw control byte.
procedure TTestNeuralHFTokenizer.TestSentencePieceByteFallbackRoundTrip;
var
  Tok: TNeuralHFTokenizer;
  Root: TJSONData;
  Group, CaseObj: TJSONObject;
  Cases, ExpectedIds: TJSONArray;
  Ids: TIntegerList;
  CaseCnt, IdCnt: integer;
  Text, Context, JsonStr: string;
  SS: TStringStream;
  Parser: TJSONParser;
begin
  // Read the cases via TJSONParser(s, []) over the RAW file bytes: the
  // non-ASCII byte-fallback test strings are UTF-8 and must survive verbatim.
  // GetJSON (both the TStream and the joUTF8 string overloads) re-emits
  // multi-byte UTF-8 as a single Latin-1 byte and would corrupt the input.
  SS := TStringStream.Create('');
  try
    SS.LoadFromFile(FixturePath('hf_tokenizer_cases.json'));
    JsonStr := SS.DataString;
  finally
    SS.Free;
  end;
  Parser := TJSONParser.Create(JsonStr, []);
  try
    Root := Parser.Parse;
  finally
    Parser.Free;
  end;
  Tok := TNeuralHFTokenizer.Create();
  Ids := TIntegerList.Create();
  try
    Group := TJSONObject(Root).Objects['spm_bytefallback'];
    Tok.LoadFromFile(FixturePath(Group.Get('tokenizer', '')));
    AssertTrue('spm flag', Tok.IsUnigram);
    AssertTrue('vocab loaded', Tok.GetVocabSize() > 256);
    Cases := Group.Arrays['cases'];
    AssertTrue('no cases pinned', Cases.Count >= 6);
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      CaseObj := Cases.Objects[CaseCnt];
      Text := CaseObj.Get('text', '');
      ExpectedIds := CaseObj.Arrays['ids'];
      Context := 'spm-bf case ' + IntToStr(CaseCnt) + ' "' + Text + '"';
      Ids.Clear;
      Tok.Encode(Text, Ids);
      // encode parity with the sentencepiece byte-fallback oracle
      AssertEquals(Context + ': id count', ExpectedIds.Count, Ids.Count);
      for IdCnt := 0 to ExpectedIds.Count - 1 do
        AssertEquals(Context + ': id[' + IntToStr(IdCnt) + ']',
          ExpectedIds.Integers[IdCnt], Ids[IdCnt]);
      // round-trip: byte pieces must reassemble into the original UTF-8
      AssertEquals(Context + ': round-trip decode', Text, Tok.Decode(Ids, true));
    end;
  finally
    Ids.Free;
    Tok.Free;
    Root.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestMarianTokenizerParity;
var
  Tok: TNeuralMarianTokenizer;
  Root: TJSONData;
  Cases, ExpectedIds: TJSONArray;
  Ids: TNeuralIntegerArray;
  CaseCnt, IdCnt: integer;
  Context: string;
begin
  Root := LoadFixtureJSON(FixturePath('tiny_marian_tokenizer_cases.json'));
  Tok := TNeuralMarianTokenizer.Create();
  try
    Tok.LoadFromFiles(FixturePath('tiny_marian_source.spm'),
      FixturePath('tiny_marian_vocab.json'));
    AssertEquals('eos id', 0, Tok.EosId);
    AssertEquals('unk id', 1, Tok.UnkId);
    AssertEquals('pad id', Tok.GetVocabSize() - 1, Tok.PadId);
    Cases := TJSONObject(Root).Arrays['encode'];
    AssertTrue('no cases pinned', Cases.Count >= 10);
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      ExpectedIds := Cases.Objects[CaseCnt].Arrays['ids'];
      Context := 'marian case ' + IntToStr(CaseCnt);
      Ids := Tok.Encode(Cases.Objects[CaseCnt].Get('text', ''));
      AssertEquals(Context + ': id count', ExpectedIds.Count, Length(Ids));
      for IdCnt := 0 to High(Ids) do
        AssertEquals(Context + ': id[' + IntToStr(IdCnt) + ']',
          ExpectedIds.Integers[IdCnt], Ids[IdCnt]);
    end;
    Cases := TJSONObject(Root).Arrays['decode'];
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      ExpectedIds := Cases.Objects[CaseCnt].Arrays['ids'];
      SetLength(Ids, ExpectedIds.Count);
      for IdCnt := 0 to High(Ids) do Ids[IdCnt] := ExpectedIds.Integers[IdCnt];
      AssertEquals('marian decode ' + IntToStr(CaseCnt),
        Cases.Objects[CaseCnt].Get('text', ''), Tok.Decode(Ids));
    end;
  finally
    Tok.Free;
    Root.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestMarianTokenizerRejectsWrongFiles;
var
  Tok: TNeuralMarianTokenizer;

  procedure AssertRefused(const SourceSpm, VocabJson: string);
  var
    Raised: boolean;
  begin
    Raised := false;
    try
      Tok.LoadFromFiles(FixturePath(SourceSpm), FixturePath(VocabJson));
    except
      on EHFTokenizerError do Raised := true;
    end;
    AssertTrue(SourceSpm + ' with ' + VocabJson + ' must be refused', Raised);
    Raised := false;
    try
      Tok.Encode('cat');
    except
      on EHFTokenizerError do Raised := true;
    end;
    AssertTrue('Encode must raise after a refused load', Raised);
  end;

begin
  Tok := TNeuralMarianTokenizer.Create();
  try
    AssertRefused('tiny_spm_bpe.model', 'tiny_marian_vocab.json');
    // A JSON object without </s>, <unk> and <pad>.
    AssertRefused('tiny_marian_source.spm', 'tiny_vits_tokenizer_vocab.json');
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestSentencePieceModelParity;
var
  Tok: TNeuralHFTokenizer;
  Root: TJSONData;
  Group, CaseObj: TJSONObject;
  Cases, ExpectedIds: TJSONArray;
  Ids: TIntegerList;
  CaseCnt, IdCnt: integer;
  Text, Context: string;
  HasUnk: boolean;
begin
  // Raw-bytes load: the spm_model parity cases include non-ASCII text.
  Root := LoadFixtureJSON(FixturePath('hf_tokenizer_cases.json'));
  Tok := TNeuralHFTokenizer.Create();
  Ids := TIntegerList.Create();
  try
    Group := TJSONObject(Root).Objects['spm_model'];
    // Exercise BOTH entry points: LoadFromFile must auto-dispatch the
    // '.model' extension to the raw protobuf reader.
    Tok.LoadFromFile(FixturePath(Group.Get('tokenizer', '')));
    AssertTrue('spm flag', Tok.IsUnigram);
    AssertTrue('not byte-level', not Tok.IsByteLevel);
    AssertTrue('vocab loaded', Tok.GetVocabSize() > 10);
    // trainer_spec ids (unk=0, bos=1, eos=2 in the fixture).
    AssertEquals('unk id from trainer_spec', 0, Tok.UnkId);
    AssertEquals('bos id from trainer_spec', 1, Tok.BosId);
    AssertEquals('eos id from trainer_spec', 2, Tok.EosId);

    Cases := Group.Arrays['cases'];
    AssertTrue('no cases pinned', Cases.Count >= 10);
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      CaseObj := Cases.Objects[CaseCnt];
      Text := CaseObj.Get('text', '');
      ExpectedIds := CaseObj.Arrays['ids'];
      Context := 'spm case ' + IntToStr(CaseCnt) + ' "' + Text + '"';
      Ids.Clear;
      Tok.Encode(Text, Ids);
      AssertEquals(Context + ': id count', ExpectedIds.Count, Ids.Count);
      HasUnk := false;
      for IdCnt := 0 to ExpectedIds.Count - 1 do
      begin
        AssertEquals(Context + ': id[' + IntToStr(IdCnt) + ']',
          ExpectedIds.Integers[IdCnt], Ids[IdCnt]);
        if ExpectedIds.Integers[IdCnt] = Tok.UnkId then HasUnk := true;
      end;
      if not HasUnk then
        AssertEquals(Context + ': decode',
          CaseObj.Get('decoded', ''), Tok.Decode(Ids, true));
    end;
  finally
    Ids.Free;
    Tok.Free;
    Root.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestSentencePieceBPEModelParity;
var
  Tok: TNeuralHFTokenizer;
  Root: TJSONData;
  Group, CaseObj: TJSONObject;
  Cases, ExpectedIds: TJSONArray;
  Ids: TIntegerList;
  CaseCnt, IdCnt: integer;
  Text, Context, JsonStr: string;
  SS: TStringStream;
  Parser: TJSONParser;
begin
  // model_type=BPE SentencePiece .model: the .model carries ONLY scored
  // pieces (no merge list), so LoadSentencePieceModel reconstructs the merges
  // from the pieces (ReconstructBPEMerges, the HF generate_merges algorithm)
  // and routes encode/decode through the metaspace byte-level-BPE machinery.
  // Parity is asserted against the sentencepiece encoder (the oracle pinned at
  // fixture-build time), which we verified is id-identical to a tokenizers BPE
  // model built from those same reconstructed merges -- over ASCII AND
  // non-ASCII (<0xNN> byte-fallback) inputs, so this is FULL byte parity, not
  // an approximation. This is the flavour NLLB / mBART-BPE / DeBERTa-v3 ship.
  //
  // Raw-bytes load via TJSONParser(s, []): the cases include non-ASCII text
  // (cafe / CJK / emoji / a raw control byte) that must survive verbatim --
  // GetJSON would corrupt multi-byte UTF-8 (see byte-fallback test).
  SS := TStringStream.Create('');
  try
    SS.LoadFromFile(FixturePath('hf_tokenizer_cases.json'));
    JsonStr := SS.DataString;
  finally
    SS.Free;
  end;
  Parser := TJSONParser.Create(JsonStr, []);
  try
    Root := Parser.Parse;
  finally
    Parser.Free;
  end;
  Tok := TNeuralHFTokenizer.Create();
  Ids := TIntegerList.Create();
  try
    Group := TJSONObject(Root).Objects['spm_bpe_model'];
    // LoadFromFile must auto-dispatch the '.model' extension to the protobuf
    // reader, which then dispatches model_type=BPE to the merge path.
    Tok.LoadFromFile(FixturePath(Group.Get('tokenizer', '')));
    AssertTrue('not unigram (BPE)', not Tok.IsUnigram);
    AssertTrue('not byte-level (metaspace BPE)', not Tok.IsByteLevel);
    AssertTrue('byte-fallback vocab loaded', Tok.GetVocabSize() > 256);
    // trainer_spec ids (unk=0, bos=1, eos=2 in the fixture).
    AssertEquals('unk id from trainer_spec', 0, Tok.UnkId);
    AssertEquals('bos id from trainer_spec', 1, Tok.BosId);
    AssertEquals('eos id from trainer_spec', 2, Tok.EosId);

    Cases := Group.Arrays['cases'];
    AssertTrue('no cases pinned', Cases.Count >= 10);
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      CaseObj := Cases.Objects[CaseCnt];
      Text := CaseObj.Get('text', '');
      ExpectedIds := CaseObj.Arrays['ids'];
      Context := 'spm-bpe case ' + IntToStr(CaseCnt) + ' "' + Text + '"';
      Ids.Clear;
      Tok.Encode(Text, Ids);
      // encode parity with the sentencepiece BPE oracle (incl. byte fallback)
      AssertEquals(Context + ': id count', ExpectedIds.Count, Ids.Count);
      for IdCnt := 0 to ExpectedIds.Count - 1 do
        AssertEquals(Context + ': id[' + IntToStr(IdCnt) + ']',
          ExpectedIds.Integers[IdCnt], Ids[IdCnt]);
      // round-trip: pieces + byte pieces reassemble the original UTF-8 text
      AssertEquals(Context + ': round-trip decode', Text,
        Tok.Decode(Ids, true));
    end;
  finally
    Ids.Free;
    Tok.Free;
    Root.Free;
  end;
end;

// Qwen2/Qwen3-style Sequence[Split(cl100k-style regex with \p{N}),
// ByteLevel(use_regex=false)] pre-tokenizer (fixtures generated by
// tools/hf_pretok_fixture.py).
procedure TTestNeuralHFTokenizer.TestSplitQwen2ParityWithHF;
begin
  RunParityBattery('split_qwen2');
end;

// Llama-3/cl100k-style Split pattern (digit runs capped at 3).
procedure TTestNeuralHFTokenizer.TestSplitCl100kParityWithHF;
begin
  RunParityBattery('split_cl100k');
end;

// Qwen3.5/3.6-style Split pattern: the Qwen2 pattern with [\p{L}\p{M}]+
// letter runs (combining marks JOIN the run) and a \p{M}-excluding punct
// class. The pinned cases cover ASCII, per-digit \p{N} splitting, and
// combining marks over the scripts IsMarkCP/IsLetterCP cover exactly:
// Devanagari vowel signs/virama (incl. the ccc=0 spacing signs), Hebrew
// niqqud, Arabic harakat, and letter+U+0301 sequences with no precomposed
// NFC form (x-acute) -- the fixture vocab carries merges that SPAN
// letter<->mark boundaries, so isolating a mark changes the ids.
procedure TTestNeuralHFTokenizer.TestSplitQwen35ParityWithHF;
begin
  RunParityBattery('split_qwen35');
end;

// Backward-compat pin: the qwen35_ascii fixture is the EXACT split_qwen2
// fixture model (same vocab/merges) with only the Split pattern swapped to
// the Qwen3.5 literal, and its cases were asserted id-identical to the
// split_qwen2 cases at fixture-generation time. Passing here proves the
// marks-join mode tokenizes ASCII byte-identically to the Qwen2 path.
procedure TTestNeuralHFTokenizer.TestSplitQwen35AsciiMatchesQwen2;
begin
  RunParityBattery('split_qwen35_ascii');
end;

// The Qwen3.5/3.6 Split pattern literal must be ACCEPTED by the verbatim
// pattern recognizer (companion to TestRejectsUnknownSplitPattern).
procedure TTestNeuralHFTokenizer.TestAcceptsQwen35SplitPattern;
var
  Tok: TNeuralHFTokenizer;
  TempFile: string;
  SL: TStringList;
begin
  TempFile := GetTempDir(true) + 'qwen35_split_tokenizer.json';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    SL.Text := '{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},'
      + ' "pre_tokenizer": {"type": "Split", "pattern":'
      + ' {"Regex": "(?i:''s|''t|''re|''ve|''m|''ll|''d)'
      + '|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}'
      + '| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*'
      + '|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},'
      + ' "behavior": "Isolated", "invert": false}}';
    SL.SaveToFile(TempFile);
    Tok.LoadFromFile(TempFile); // must NOT raise
    AssertEquals('vocab loaded', 1, Tok.GetVocabSize());
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

// DeepSeek-V2/V2-Lite multi-Split+Digits pre_tokenizer Sequence. Cases are
// restricted to the classes SplitDeepSeekPieces reproduces exactly (ASCII
// letters/digits/punct, whitespace incl tabs/CR/LF, and CJK).
procedure TTestNeuralHFTokenizer.TestSplitDeepSeekParityWithHF;
begin
  RunParityBattery('split_deepseek');
end;

// o200k_base / GPT-4o-family Split pattern (case-aware letter alternations,
// \p{N}{1,3} digits, [\r\n/]* punct trailing). Cases are restricted to the
// classes SplitO200kPieces reproduces exactly: ASCII letters (with case
// transitions), digits, punct (incl '/'), whitespace incl tabs/CR/LF, CJK.
procedure TTestNeuralHFTokenizer.TestSplitO200kParityWithHF;
begin
  RunParityBattery('split_o200k');
end;

// o200k_harmony (OpenAI gpt-oss): the o200k pattern with \p{Lm} added to
// the two lowercase letter-run classes. The pinned cases contain no \p{Lm}
// codepoints, so the split_o200k expected ids hold for both patterns; what
// this adds is the RECOGNIZER accepting the harmony literal (it used to
// raise "Unsupported Split pre_tokenizer pattern" on gpt-oss-20b).
procedure TTestNeuralHFTokenizer.TestSplitO200kHarmonyParityWithHF;
begin
  RunParityBattery('split_o200k_harmony');
end;

// o200k_harmony with merges for "...", "!!!" and space runs: a lead char
// without a letter must not become a piece of its own.
procedure TTestNeuralHFTokenizer.TestSplitO200kHarmonyRunsParityWithHF;
begin
  RunParityBattery('split_o200k_harmony_runs');
end;

// Nemotron-H: the harmony pattern without contraction suffixes and with one
// number per piece; the fixture merges cross those splits.
procedure TTestNeuralHFTokenizer.TestSplitNemotronHParityWithHF;
begin
  RunParityBattery('split_nemotronh');
end;

// The three o200k-family patterns on a model whose merges cross combining
// marks, CJK before uppercase ASCII and uppercase Latin-1 letters.
procedure TTestNeuralHFTokenizer.TestSplitO200kMarksParityWithHF;
begin
  RunParityBattery('split_o200k_marks');
end;

procedure TTestNeuralHFTokenizer.TestSplitO200kHarmonyMarksParityWithHF;
begin
  RunParityBattery('split_o200k_harmony_marks');
end;

procedure TTestNeuralHFTokenizer.TestSplitNemotronHMarksParityWithHF;
begin
  RunParityBattery('split_nemotronh_marks');
end;

// STANDALONE ByteLevel(use_regex=false): the GPT-2 regex split must be
// SKIPPED -- the whole segment is one chunk fed to the byte alphabet.
procedure TTestNeuralHFTokenizer.TestByteLevelNoRegexParityWithHF;
begin
  RunParityBattery('bytelevel_noregex');
end;

// StarCoder2/SantaCoder style Sequence[Digits(individual_digits=true),
// ByteLevel(use_regex=true)]: every numeric codepoint isolated on the RAW
// text before the GPT-2 regex split. Cases include ²/٣/१ numerals (the
// \p{N} ranges IsNumberCP covers).
procedure TTestNeuralHFTokenizer.TestDigitsByteLevelParityWithHF;
begin
  RunParityBattery('digits_bytelevel');
end;

// Falcon-family 4-stage Sequence (falcon-7b/40b/rw + falcon-mamba):
// Punctuation(Contiguous) -> ByteLevel(use_regex=true) -> Digits(false) ->
// Split("[0-9][0-9][0-9]", Isolated). The digit stages act on the
// byte-MAPPED text -- the pinned cases include 'м' -> 'Ð'+'¼' (mapped byte
// BC renders as the numeric ¼) and left-to-right 3-digit chunking.
procedure TTestNeuralHFTokenizer.TestFalconSequenceParityWithHF;
begin
  RunParityBattery('falcon_seq');
end;

// Mistral / legacy=false Llama style Metaspace PRE_TOKENIZER
// (prepend_scheme=first, split=true) with the Metaspace decoder.
procedure TTestNeuralHFTokenizer.TestMetaspacePreTokenizerParityWithHF;
begin
  RunParityBattery('metaspace_pretok');
end;

// A Split pre_tokenizer whose pattern is not one of the recognized
// cl100k-family literals must raise (no regex engine is vendored).
procedure TTestNeuralHFTokenizer.TestRejectsUnknownSplitPattern;
var
  Tok: TNeuralHFTokenizer;
  TempFile: string;
  SL: TStringList;
  Raised: boolean;
begin
  TempFile := GetTempDir(true) + 'unknown_split_tokenizer.json';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    SL.Text := '{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},'
      + ' "pre_tokenizer": {"type": "Split", "pattern":'
      + ' {"Regex": "[a-z]+"}, "behavior": "Isolated", "invert": false}}';
    SL.SaveToFile(TempFile);
    Raised := false;
    try
      Tok.LoadFromFile(TempFile);
    except
      on E: EHFTokenizerError do Raised := true;
    end;
    AssertTrue('unknown Split pattern must raise EHFTokenizerError', Raised);
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

// A LITERAL Split pre_tokenizer ({"String": ...} pattern) on the metaspace
// BPE path: the Gemma-3/4 / EmbeddingGemma-2 form (Replace(" " -> U+2581)
// normalizer + Split(" ", MergedWithPrevious) - a no-op on the normalized
// text, exactly as in HF) and a "-" delimiter under every behavior with no
// normalizer. Expected ids are HF `tokenizers` output
// (tools/literal_split_tokenizer_cases.py).
procedure TTestNeuralHFTokenizer.TestLiteralSplitParityWithHF;
const
  csMS = #$E2#$96#$81; // U+2581 as UTF-8
  Texts: array[0..4] of string =
    ('ab c-abc', 'abc--ab', '-ab-', 'a b  c', 'ab');
var
  Tok: TNeuralHFTokenizer;
  TempFile: string;
  SL: TStringList;

  function Spec(const Normalizer, Behavior, Pattern: string): string;
  begin
    Result := '{"model": {"type": "BPE", "byte_fallback": false, ' +
      '"vocab": {"a": 0, "b": 1, "c": 2, "' + csMS + '": 3, "-": 4, ' +
      '" ": 5, "ab": 6, "abc": 7, "' + csMS + 'a": 8, "' + csMS +
      'ab": 9, "c-": 10, "-a": 11, "b' + csMS + '": 12}, ' +
      '"merges": [["a", "b"], ["ab", "c"], ["' + csMS + '", "a"], ["' +
      csMS + 'a", "b"], ["c", "-"], ["-", "a"], ["b", "' + csMS +
      '"]]}, "normalizer": ' + Normalizer + ', "pre_tokenizer": ' +
      '{"type": "Split", "pattern": {"String": "' + Pattern + '"}, ' +
      '"behavior": "' + Behavior + '", "invert": false}}';
  end;

  procedure Check(const Name, Json: string;
    const Expected: array of string);
  var
    Ids: TNeuralIntegerArray;
    S: string;
    i, j: integer;
  begin
    SL.Text := Json;
    SL.SaveToFile(TempFile);
    Tok.LoadFromFile(TempFile);
    for i := 0 to High(Texts) do
    begin
      Ids := Tok.Encode(Texts[i]);
      S := '';
      for j := 0 to High(Ids) do
      begin
        if j > 0 then S := S + ' ';
        S := S + IntToStr(Ids[j]);
      end;
      AssertEquals(Name + ' "' + Texts[i] + '"', Expected[i], S);
    end;
  end;

begin
  TempFile := GetTempDir(true) + 'literal_split_tokenizer.json';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    Check('gemma', Spec('{"type": "Replace", "pattern": {"String": " "}, ' +
      '"content": "' + csMS + '"}', 'MergedWithPrevious', ' '),
      ['6 3 10 7', '7 4 4 6', '4 6 4', '0 3 12 3 2', '6']);
    Check('MergedWithPrevious', Spec('null', 'MergedWithPrevious', '-'),
      ['6 5 10 7', '7 4 4 6', '4 6 4', '0 5 1 5 5 2', '6']);
    Check('MergedWithNext', Spec('null', 'MergedWithNext', '-'),
      ['6 5 2 4 7', '7 4 4 6', '4 6 4', '0 5 1 5 5 2', '6']);
    Check('Isolated', Spec('null', 'Isolated', '-'),
      ['6 5 2 4 7', '7 4 4 6', '4 6 4', '0 5 1 5 5 2', '6']);
    Check('Removed', Spec('null', 'Removed', '-'),
      ['6 5 2 7', '7 6', '6', '0 5 1 5 5 2', '6']);
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

// Canonical NFC: pre-DECOMPOSED input (base + combining mark) must compose
// to the PRECOMPOSED single codepoint, byte-identical to precomposed UTF-8.
// Also pins canonical ordering of stacked marks and Hangul L+V+T composition.
procedure TTestNeuralHFTokenizer.TestNFCComposesDecomposedInput;
var
  eAcuteD, aDiaerD, qStack, hangulD: string;
begin
  // 'e' + U+0301 COMBINING ACUTE  ->  U+00E9 'e' (C3 A9)
  eAcuteD := 'e' + #$CC#$81;
  AssertEquals('NFC e+0301 -> U+00E9 bytes', #$C3#$A9,
    TNeuralHFTokenizer.NormalizeUnicodeText(eAcuteD, True));
  // 'a' + U+0308 COMBINING DIAERESIS  ->  U+00E4 'a' (C3 A4)
  aDiaerD := 'a' + #$CC#$88;
  AssertEquals('NFC a+0308 -> U+00E4 bytes', #$C3#$A4,
    TNeuralHFTokenizer.NormalizeUnicodeText(aDiaerD, True));
  // Already-precomposed input is idempotent under NFC.
  AssertEquals('NFC idempotent on U+00E9', #$C3#$A9,
    TNeuralHFTokenizer.NormalizeUnicodeText(#$C3#$A9, True));
  // Canonical ordering: q + U+0301(ccc230) + U+0323(ccc220). The lower class
  // U+0323 must be reordered BEFORE U+0301; neither composes with q, so the
  // NFC result is q U+0323 U+0301 = 71 CC A3 CC 81.
  qStack := 'q' + #$CC#$81 + #$CC#$A3;
  AssertEquals('NFC canonical-orders stacked marks',
    'q' + #$CC#$A3 + #$CC#$81,
    TNeuralHFTokenizer.NormalizeUnicodeText(qStack, True));
  // Hangul algorithmic composition: U+1100 U+1161 U+11A8 -> U+AC01 (EA B0 81).
  hangulD := #$E1#$84#$80 + #$E1#$85#$A1 + #$E1#$86#$A8;
  AssertEquals('NFC composes Hangul jamo to syllable', #$EA#$B0#$81,
    TNeuralHFTokenizer.NormalizeUnicodeText(hangulD, True));
end;

// A mark run long enough to force MULTIPLE canonical-ordering swaps, mixed
// with a 4-byte (astral) codepoint and a precomposed letter, in all four
// forms. This pins two things at once: the backtracking branch of the
// canonical-ordering pass, and the 4-byte case of the UTF-8 re-encode that
// builds the result. Expected values from Python unicodedata.normalize.
procedure TTestNeuralHFTokenizer.TestNormalizeReordersMarkRunWithAstralCodePoints;
var
  Src, OrderedRun: string;
begin
  // 'q' + U+0301 (ccc 230) + U+0316 (ccc 220) + U+0328 (ccc 202)
  //     + U+1D400 MATHEMATICAL BOLD CAPITAL A (4 UTF-8 bytes) + U+00E9.
  // The three marks arrive in DESCENDING class order, so ordering them needs
  // the pass to walk back more than one position; none composes onto 'q'.
  Src := 'q' + #$CC#$81 + #$CC#$96 + #$CC#$A8 + #$F0#$9D#$90#$80 + #$C3#$A9;
  OrderedRun := 'q' + #$CC#$A8 + #$CC#$96 + #$CC#$81;
  AssertEquals('NFC orders mark run, keeps astral CP',
    OrderedRun + #$F0#$9D#$90#$80 + #$C3#$A9,
    TNeuralHFTokenizer.NormalizeUnicodeText(Src, True));
  AssertEquals('NFD orders mark run, decomposes U+00E9',
    OrderedRun + #$F0#$9D#$90#$80 + 'e' + #$CC#$81,
    TNeuralHFTokenizer.NormalizeUnicodeText(Src, False));
  // NFKC additionally folds U+1D400 to 'A'.
  AssertEquals('NFKC orders mark run, folds astral CP to A',
    OrderedRun + 'A' + #$C3#$A9,
    TNeuralHFTokenizer.NormalizeUnicodeText(Src, True, True));
  AssertEquals('NFKD orders mark run, folds astral CP to A',
    OrderedRun + 'A' + 'e' + #$CC#$81,
    TNeuralHFTokenizer.NormalizeUnicodeText(Src, False, True));
end;

// Canonical NFD: PRECOMPOSED input must decompose to base + combining mark(s),
// byte-identical to the expected decomposed UTF-8. Hangul decomposes via the
// algorithmic S->L/V/T arithmetic.
procedure TTestNeuralHFTokenizer.TestNFDDecomposesPrecomposedInput;
begin
  // U+00E9 'e'  ->  'e' + U+0301  (65 CC 81)
  AssertEquals('NFD U+00E9 -> e+0301', 'e' + #$CC#$81,
    TNeuralHFTokenizer.NormalizeUnicodeText(#$C3#$A9, False));
  // U+00E4 'a'  ->  'a' + U+0308  (61 CC 88)
  AssertEquals('NFD U+00E4 -> a+0308', 'a' + #$CC#$88,
    TNeuralHFTokenizer.NormalizeUnicodeText(#$C3#$A4, False));
  // Already-decomposed input is idempotent under NFD.
  AssertEquals('NFD idempotent on e+0301', 'e' + #$CC#$81,
    TNeuralHFTokenizer.NormalizeUnicodeText('e' + #$CC#$81, False));
  // Hangul U+AC01 -> U+1100 U+1161 U+11A8.
  AssertEquals('NFD decomposes Hangul syllable',
    #$E1#$84#$80 + #$E1#$85#$A1 + #$E1#$86#$A8,
    TNeuralHFTokenizer.NormalizeUnicodeText(#$EA#$B0#$81, False));
end;

// End-to-end: a tokenizer carrying a bare {"type":"NFC"} normalizer (Qwen2/3
// style) must fold a pre-decomposed string to the SAME token ids as the
// precomposed string. A byte-level BPE vocab over the relevant bytes is built
// inline so encoding exercises the real normalize -> pre-tokenize -> BPE path.
procedure TTestNeuralHFTokenizer.TestNFCNormalizerFoldsTokenIds;
var
  Tok: TNeuralHFTokenizer;
  TempFile: string;
  SL: TStringList;
  IdsD, IdsC: TNeuralIntegerArray;
  Cnt: integer;
begin
  TempFile := GetTempDir(true) + 'nfc_bytelevel_tokenizer.json';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    // Minimal byte-level BPE: vocab maps the GPT-2 byte-alphabet chars for
    // the UTF-8 bytes of 'é' precomposed (C3 A9) and decomposed (65 CC 81),
    // no merges, with an NFC normalizer. After NFC both inputs become C3 A9.
    // GPT-2 byte alphabet (bytes_to_unicode): 0x65->U+0065 'e',
    // 0xC3->U+00C3, 0xA9->U+00A9, 0xCC->U+00CC, 0x81->U+0123. After NFC both
    // 'e'+U+0301 and U+00E9 become bytes C3 A9 -> chars U+00C3,U+00A9.
    SL.Text :=
      '{"normalizer": {"type": "NFC"},' +
      ' "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},' +
      ' "model": {"type": "BPE", "vocab":' +
      ' {"e": 0, ' + '"' + #$C3#$83 + '": 1, "' + #$C2#$A9 + '": 2,' +
      ' "' + #$C3#$8C + '": 3, "' + #$C4#$A3 + '": 4}, "merges": []}}';
    SL.SaveToFile(TempFile);
    Tok.LoadFromFile(TempFile);
    // decomposed 'e'+U+0301 and precomposed U+00E9 must tokenize identically
    IdsD := Tok.Encode('e' + #$CC#$81);
    IdsC := Tok.Encode(#$C3#$A9);
    AssertEquals('NFC folds id count', Length(IdsC), Length(IdsD));
    for Cnt := 0 to High(IdsC) do
      AssertEquals('NFC folds id[' + IntToStr(Cnt) + ']', IdsC[Cnt], IdsD[Cnt]);
    // and both are the precomposed byte ids C3 A9 -> tokens 1,2
    AssertEquals('precomposed yields 2 byte ids', 2, Length(IdsC));
    AssertEquals('byte C3 -> id 1', 1, IdsC[0]);
    AssertEquals('byte A9 -> id 2', 2, IdsC[1]);
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

// Compatibility NFKC: compat decompositions (ligatures, full/half-width,
// super/subscripts, fractions, no-break space, circled/parenthesized/roman
// numerals) fold, THEN canonical composition runs. Oracle strings are pinned
// from Python unicodedata.normalize('NFKC', ...). UTF-8 byte literals.
procedure TTestNeuralHFTokenizer.TestNFKCFoldsCompatibilityForms;
  function NFKC(const S: string): string;
  begin
    Result := TNeuralHFTokenizer.NormalizeUnicodeText(S, True, True);
  end;
begin
  // U+FB01 LATIN SMALL LIGATURE FI -> 'fi'
  AssertEquals('NFKC ligature fi -> fi', 'fi', NFKC(#$EF#$AC#$81));
  // U+FF21 FULLWIDTH LATIN CAPITAL LETTER A -> 'A'
  AssertEquals('NFKC fullwidth A -> A', 'A', NFKC(#$EF#$BC#$A1));
  // U+00B2 SUPERSCRIPT TWO -> '2'
  AssertEquals('NFKC superscript 2 -> 2', '2', NFKC(#$C2#$B2));
  // U+00BD VULGAR FRACTION ONE HALF -> '1' U+2044 FRACTION SLASH '2'
  AssertEquals('NFKC fraction 1/2', '1' + #$E2#$81#$84 + '2', NFKC(#$C2#$BD));
  // U+00A0 NO-BREAK SPACE -> U+0020 SPACE
  AssertEquals('NFKC no-break space -> space', ' ', NFKC(#$C2#$A0));
  // U+2460 CIRCLED DIGIT ONE -> '1'
  AssertEquals('NFKC circled 1 -> 1', '1', NFKC(#$E2#$91#$A0));
  // U+2474 PARENTHESIZED DIGIT ONE -> '(1)'
  AssertEquals('NFKC parenthesized 1 -> (1)', '(1)', NFKC(#$E2#$91#$B4));
  // U+2168 ROMAN NUMERAL NINE -> 'IX'
  AssertEquals('NFKC roman IX -> IX', 'IX', NFKC(#$E2#$85#$A8));
  // Compat THEN canonical compose: 'e'+U+0301 (decomposed) followed by
  // U+00B2 superscript two -> U+00E9 'e' (composed) + '2'.
  AssertEquals('NFKC compat-decompose then compose',
    #$C3#$A9 + '2', NFKC('e' + #$CC#$81 + #$C2#$B2));
  // Plain ASCII is untouched.
  AssertEquals('NFKC ASCII identity', 'hello', NFKC('hello'));
end;

// Compatibility NFKD: same compat folds as NFKC but WITHOUT canonical compose,
// so combining marks stay decomposed. Oracle from Python NFKD.
procedure TTestNeuralHFTokenizer.TestNFKDFoldsCompatibilityForms;
  function NFKD(const S: string): string;
  begin
    Result := TNeuralHFTokenizer.NormalizeUnicodeText(S, False, True);
  end;
begin
  AssertEquals('NFKD ligature fi -> fi', 'fi', NFKD(#$EF#$AC#$81));
  AssertEquals('NFKD fullwidth A -> A', 'A', NFKD(#$EF#$BC#$A1));
  AssertEquals('NFKD superscript 2 -> 2', '2', NFKD(#$C2#$B2));
  AssertEquals('NFKD fraction 1/2', '1' + #$E2#$81#$84 + '2', NFKD(#$C2#$BD));
  AssertEquals('NFKD no-break space -> space', ' ', NFKD(#$C2#$A0));
  AssertEquals('NFKD parenthesized 1 -> (1)', '(1)', NFKD(#$E2#$91#$B4));
  // 'e'+U+0301 + U+00B2 stays decomposed under NFKD: 'e' U+0301 '2'.
  AssertEquals('NFKD keeps marks decomposed',
    'e' + #$CC#$81 + '2', NFKD('e' + #$CC#$81 + #$C2#$B2));
end;

// End-to-end: a tokenizer carrying {"type":"NFKC"} must fold a compatibility
// form (fullwidth 'A' U+FF21) to the SAME token ids as plain ASCII 'A'.
procedure TTestNeuralHFTokenizer.TestNFKCNormalizerFoldsTokenIds;
var
  Tok: TNeuralHFTokenizer;
  TempFile: string;
  SL: TStringList;
  IdsW, IdsA: TNeuralIntegerArray;
  Cnt: integer;
begin
  TempFile := GetTempDir(true) + 'nfkc_bytelevel_tokenizer.json';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    // Byte-level BPE, no merges, NFKC normalizer. After NFKC the fullwidth 'A'
    // (U+FF21, bytes EF BC A1) folds to ASCII 'A' (byte 0x41 -> GPT-2 alphabet
    // char 'A'). Vocab maps 'A' so both inputs yield the same single id.
    SL.Text :=
      '{"normalizer": {"type": "NFKC"},' +
      ' "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},' +
      ' "model": {"type": "BPE", "vocab": {"A": 0}, "merges": []}}';
    SL.SaveToFile(TempFile);
    Tok.LoadFromFile(TempFile);
    IdsW := Tok.Encode(#$EF#$BC#$A1); // fullwidth A
    IdsA := Tok.Encode('A');          // ASCII A
    AssertEquals('NFKC folds id count', Length(IdsA), Length(IdsW));
    for Cnt := 0 to High(IdsA) do
      AssertEquals('NFKC folds id[' + IntToStr(Cnt) + ']', IdsA[Cnt], IdsW[Cnt]);
    AssertEquals('ASCII A yields 1 id', 1, Length(IdsA));
    AssertEquals('byte 0x41 -> id 0', 0, IdsA[0]);
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

// The WordPiece (BERT-family) fixture: [PAD]/[UNK]/[CLS]/[SEP]/[MASK]
// specials, no BOS/EOS convention. BERT callers fetch [CLS]/[SEP] via
// TokenToId (BertTokenizeSentence in neuralpretrained.pas).
// A Unigram vocab is an ARRAY, so the same piece can legitimately appear
// twice. The lookup table is filled by bulk append + one sort; this pins the
// duplicate-collapsing rule to what the incremental sorted fill produced --
// the LAST occurrence's id wins, and the id space still spans every entry.
procedure TTestNeuralHFTokenizer.TestDuplicateVocabPieceKeepsLastId;
var
  Tok: TNeuralHFTokenizer;
  TempFile: string;
  SL: TStringList;
begin
  TempFile := GetTempDir(true) + 'dup_vocab_tokenizer.json';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    SL.Text := '{"model": {"type": "Unigram", "unk_id": 0, "vocab":'
      + ' [["<unk>", 0.0], ["a", -1.0], ["b", -2.0], ["a", -3.0]]}}';
    SL.SaveToFile(TempFile);
    Tok.LoadFromFile(TempFile);
    AssertEquals('duplicate piece resolves to the last id', 3,
      Tok.TokenToId('a'));
    AssertEquals('non-duplicate piece is unaffected', 2, Tok.TokenToId('b'));
    AssertEquals('id space spans every array entry', 4, Tok.GetVocabSize());
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

procedure TTestNeuralHFTokenizer.TestAddedTokenScanFindsNonBracketToken;
var
  Tok: TNeuralHFTokenizer;
  Ids: TNeuralIntegerArray;
  TempFile: string;
  SL: TStringList;
begin
  TempFile := GetTempDir(true) + 'added_gate_tokenizer.json';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    SL.Text := '{"added_tokens": ['
      + '{"id": 3, "content": "HEY", "special": true},'
      + '{"id": 4, "content": "HEYA", "special": true},'
      + '{"id": 5, "content": "", "special": true}],'
      + ' "model": {"type": "BPE", "vocab":'
      + ' {"a": 0, "b": 1, "c": 2, "HEY": 3, "HEYA": 4}, "merges": []}}';
    SL.SaveToFile(TempFile);
    Tok.LoadFromFile(TempFile);
    Ids := Tok.Encode('aHEYAb');
    AssertEquals('token count', 3, Length(Ids));
    AssertEquals('leading a', 0, Ids[0]);
    AssertEquals('longest added token wins', 4, Ids[1]);
    AssertEquals('trailing b', 1, Ids[2]);
    // the shorter added token is still reachable on its own
    Ids := Tok.Encode('HEYb');
    AssertEquals('short token count', 2, Length(Ids));
    AssertEquals('short added token', 3, Ids[0]);
    AssertEquals('after short token', 1, Ids[1]);
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

procedure TTestNeuralHFTokenizer.TestBertNormalizerPadsCJKAndLowercases;
var
  Tok: TNeuralHFTokenizer;
  Ids: TNeuralIntegerArray;
  TempFile: string;
  SL: TStringList;
begin
  TempFile := GetTempDir(true) + 'bert_cjk_tokenizer.json';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    SL.Text := '{"model": {"type": "WordPiece", "unk_token": "[UNK]",'
      + ' "continuing_subword_prefix": "##",'
      + ' "max_input_chars_per_word": 100, "vocab":'
      + ' {"[UNK]": 0, "ab": 1, "\u4e2d": 2, "\u6587": 3}},'
      + ' "normalizer": {"type": "BertNormalizer", "clean_text": true,'
      + ' "handle_chinese_chars": true, "strip_accents": false,'
      + ' "lowercase": true},'
      + ' "pre_tokenizer": {"type": "BertPreTokenizer"}}';
    SL.SaveToFile(TempFile);
    Tok.LoadFromFile(TempFile);
    // 'AB' lowercases to a single vocab piece; each CJK ideograph is padded
    // with spaces and so becomes a piece of its own.
    Ids := Tok.Encode('AB' + #$E4#$B8#$AD + #$E6#$96#$87);
    AssertEquals('token count', 3, Length(Ids));
    AssertEquals('lowercased ab', 1, Ids[0]);
    AssertEquals('first ideograph', 2, Ids[1]);
    AssertEquals('second ideograph', 3, Ids[2]);
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

procedure TTestNeuralHFTokenizer.TestWordPieceSpecialTokenIds;
var
  Tok: TNeuralHFTokenizer;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_wordpiece_tokenizer.json'));
    AssertTrue('wordpiece flag', Tok.IsWordPiece);
    AssertTrue('not byte-level', not Tok.IsByteLevel);
    AssertEquals('pad', 0, Tok.TokenToId('[PAD]'));
    AssertEquals('unk', 1, Tok.UnkId);
    AssertEquals('cls', 2, Tok.TokenToId('[CLS]'));
    AssertEquals('sep', 3, Tok.TokenToId('[SEP]'));
    AssertEquals('mask', 4, Tok.TokenToId('[MASK]'));
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestByteLevelSpecialTokenIds;
var
  Tok: TNeuralHFTokenizer;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    AssertTrue('byte-level flag', Tok.IsByteLevel);
    AssertEquals('eos = <|endoftext|>', 0, Tok.EosId);
    AssertEquals('bos doubles as eos in the GPT-2 family', 0, Tok.BosId);
    AssertEquals('no unk in byte-level BPE', -1, Tok.UnkId);
    AssertEquals('added token lookup', 0, Tok.TokenToId('<|endoftext|>'));
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestMetaspaceSpecialTokenIds;
var
  Tok: TNeuralHFTokenizer;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_metaspace_tokenizer.json'));
    AssertTrue('not byte-level', not Tok.IsByteLevel);
    AssertEquals('unk', 0, Tok.UnkId);
    AssertEquals('bos = <s>', 1, Tok.BosId);
    AssertEquals('eos = </s>', 2, Tok.EosId);
    AssertEquals('byte token in model vocab', 3, Tok.TokenToId('<0x00>'));
    AssertEquals('id->token round trip', '<0x00>', Tok.IdToToken(3));
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestDecodeKeepsSpecialsWhenAsked;
var
  Tok: TNeuralHFTokenizer;
  Ids: TIntegerList;
begin
  Tok := TNeuralHFTokenizer.Create();
  Ids := TIntegerList.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_metaspace_tokenizer.json'));
    Tok.Encode('<s>hello</s>', Ids);
    AssertTrue('specials matched in text', Ids.Count >= 3);
    AssertEquals('first id is BOS', Tok.BosId, Ids[0]);
    AssertEquals('last id is EOS', Tok.EosId, Ids[Ids.Count - 1]);
    AssertEquals('skip specials', 'hello', Tok.Decode(Ids, true));
    AssertEquals('keep specials', '<s> hello</s>', Tok.Decode(Ids, false));
    // KeepOnDecode: that one special stays while the others are skipped.
    Tok.KeepOnDecode(Tok.EosId);
    Tok.KeepOnDecode(Tok.EosId);
    AssertEquals('kept special survives the skip', 'hello</s>',
      Tok.Decode(Ids, true));
    AssertEquals('keep specials unchanged', '<s> hello</s>',
      Tok.Decode(Ids, false));
  finally
    Ids.Free;
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestDecodeStreamedMatchesOneShot;
const
  // ASCII + accented latin (2-byte) + CJK (3-byte) + emoji (4-byte).
  cText = 'hello world! caf' + #$C3#$A9 + ' ' + #$E4#$B8#$AD#$E6#$96#$87 +
    ' ' + #$F0#$9F#$98#$80 + ' end';
var
  Tok: TNeuralHFTokenizer;
  Ids: TIntegerList;
  Arr: array of integer;
  One: array[0..0] of integer;
  Cnt, IdsCnt, PadCnt: integer;
  Joined, Full, Prefix: string;
begin
  Tok := TNeuralHFTokenizer.Create();
  Ids := TIntegerList.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    AssertTrue('byte-level decode is concatenative',
      Tok.DecodeIsConcatenative());
    Tok.Encode(cText, Ids);
    IdsCnt := Ids.Count;
    AssertTrue('text produced ids', IdsCnt > 1);
    SetLength(Arr, IdsCnt);
    for Cnt := 0 to IdsCnt - 1 do Arr[Cnt] := Ids[Cnt];
    Full := Tok.Decode(Arr, true);
    AssertEquals('byte-level round trip is exact', cText, Full);
    // Streaming: every step detokenizes ONLY the new id.
    Joined := '';
    for Cnt := 0 to IdsCnt - 1 do
    begin
      One[0] := Arr[Cnt];
      Joined := Joined + Tok.Decode(One, true);
    end;
    AssertEquals('streamed pieces equal one-shot decode', Full, Joined);
    // DecodeCount over an array with spare capacity past Count: every prefix
    // decode is a prefix of the full decode, and Count is honoured (the pad
    // repeats a non-empty id, so ignoring Count would change the output).
    SetLength(Arr, IdsCnt + 7);
    for PadCnt := IdsCnt to IdsCnt + 6 do Arr[PadCnt] := Arr[0];
    for Cnt := 0 to IdsCnt do
    begin
      Prefix := Tok.DecodeCount(Arr, Cnt, true);
      AssertEquals('DecodeCount ' + IntToStr(Cnt) + ' is a prefix',
        Copy(Full, 1, Length(Prefix)), Prefix);
    end;
    AssertEquals('DecodeCount honours Count', Full,
      Tok.DecodeCount(Arr, IdsCnt, true));
  finally
    Ids.Free;
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestDecodeMultiByteUTF8SplitAcrossTokens;
const
  cEmoji = #$F0#$9F#$98#$80; // U+1F600 GRINNING FACE, 4 UTF-8 bytes
var
  Tok: TNeuralHFTokenizer;
  Ids: TIntegerList;
  One: array[0..0] of integer;
  Cnt, IdsCnt: integer;
  Joined, Piece: string;
  SawPartial: boolean;
begin
  Tok := TNeuralHFTokenizer.Create();
  Ids := TIntegerList.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    Tok.Encode(cEmoji, Ids);
    IdsCnt := Ids.Count;
    AssertTrue('emoji is split across several tokens', IdsCnt > 1);
    Joined := '';
    SawPartial := false;
    for Cnt := 0 to IdsCnt - 1 do
    begin
      One[0] := Ids[Cnt];
      Piece := Tok.Decode(One, true);
      // A piece that is a bare UTF-8 continuation byte is not a standalone
      // codepoint - exactly the case a streaming emitter must survive.
      if (Piece <> '') and ((Ord(Piece[1]) and $C0) = $80) then
        SawPartial := true;
      Joined := Joined + Piece;
    end;
    AssertTrue('a piece is an incomplete UTF-8 sequence', SawPartial);
    AssertEquals('pieces reassemble the codepoint', cEmoji, Joined);
  finally
    Ids.Free;
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestDecodeIsConcatenativeOnlyWhenSafe;
var
  Tok: TNeuralHFTokenizer;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    // Metaspace decoder strips a leading space at position 0 only, so the
    // whole-string decode is not the concatenation of the piece decodes.
    Tok.LoadFromFile(FixturePath('tiny_bpe_metaspace_tokenizer.json'));
    AssertTrue('metaspace strip is not concatenative',
      not Tok.DecodeIsConcatenative());
  finally
    Tok.Free;
  end;
  Tok := TNeuralHFTokenizer.Create();
  try
    // WordPiece space-joins pieces and runs a whole-string cleanup.
    Tok.LoadFromFile(FixturePath('tiny_wordpiece_tokenizer.json'));
    AssertTrue('wordpiece is not concatenative',
      not Tok.DecodeIsConcatenative());
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestRejectsNonBPEModel;
var
  Tok: TNeuralHFTokenizer;
  TempFile: string;
  SL: TStringList;
  Raised: boolean;
begin
  // BPE, WordPiece and Unigram are supported; any other model.type must
  // still raise (e.g. a hypothetical/unknown model).
  TempFile := GetTempDir(true) + 'not_bpe_tokenizer.json';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    SL.Text := '{"model": {"type": "FancyNewModel", "vocab": {}}}';
    SL.SaveToFile(TempFile);
    Raised := false;
    try
      Tok.LoadFromFile(TempFile);
    except
      on E: EHFTokenizerError do Raised := true;
    end;
    AssertTrue('unknown model.type must raise EHFTokenizerError', Raised);
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

procedure TTestNeuralHFTokenizer.TestLongVocabKeysBypassFpjsonNameLimit;
var
  Tok: TNeuralHFTokenizer;
  TempFile, LongA, LongB: string;
  SL: TStringList;
  Cnt: integer;
begin
  // 'Ġ' (U+0120, 2 UTF-8 bytes) is the byte-level surface of ' '. 128 and
  // 129 of them are 256 and 258 bytes: both truncate to the same 255-byte
  // shortstring, the exact collision the mamba-130m-hf vocab triggers.
  LongA := '';
  for Cnt := 1 to 128 do LongA := LongA + #$C4#$A0;
  LongB := LongA + #$C4#$A0;
  TempFile := GetTempDir(true) + 'long_key_tokenizer.json';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    SL.Text := '{"model": {"type": "BPE", "vocab": {"a": 0, "' + LongA +
      '": 1, "' + LongB + '": 2}, "merges": []}, ' +
      '"pre_tokenizer": {"type": "ByteLevel"}, ' +
      '"decoder": {"type": "ByteLevel"}}';
    SL.SaveToFile(TempFile);
    Tok.LoadFromFile(TempFile);
    AssertEquals('short key survives the shield pass', 'a', Tok.Decode([0]));
    AssertEquals('256-byte key decodes to 128 spaces',
      StringOfChar(' ', 128), Tok.Decode([1]));
    AssertEquals('258-byte key stays distinct: 129 spaces',
      StringOfChar(' ', 129), Tok.Decode([2]));
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

// Under a code page that is not UTF-8, as in a program without LazUTF8.
procedure TTestNeuralHFTokenizer.TestRequestBodyKeepsUnicodeEscapes;
var
  SavedCodePage: TSystemCodePage;

  procedure CheckText(const JSONText, Expected: string);
  var
    Root: TJSONObject;
    ErrMsg, Value: string;
  begin
    AssertTrue(JSONText + ' is read', ParseJSONObjectBody('{"a":"' + JSONText +
      '"}', Root, ErrMsg));
    try
      Value := Root.Strings['a'];
      AssertTrue(JSONText + ' keeps its bytes', (Length(Value) = Length(Expected)) and
        CompareMem(PChar(Value), PChar(Expected), Length(Expected)));
    finally
      Root.Free;
    end;
  end;

begin
  SavedCodePage := DefaultSystemCodePage;
  SetMultiByteConversionCodePage(CP_ASCII);
  try
    CheckText('\u00e9', #$C3#$A9);
    CheckText('caf\u00E9 \ud83d\ude00!', 'caf'#$C3#$A9' '#$F0#$9F#$98#$80'!');
    CheckText('\u0022\u005c\u000a\u0041', '"\'#10'A');
    CheckText('\\u00e9', '\u00e9');
    CheckText(#$C3#$A9, #$C3#$A9);
  finally
    SetMultiByteConversionCodePage(SavedCodePage);
  end;
end;

procedure TTestNeuralHFTokenizer.TestJSONNestingCheck;
var
  Deep: string;
begin
  Deep := StringOfChar('[', 200000);
  AssertTrue('64 levels', IsJSONNestingWithin(StringOfChar('[', 64) + StringOfChar(']', 64)));
  AssertFalse('65 levels', IsJSONNestingWithin(StringOfChar('[', 65) + StringOfChar(']', 65)));
  AssertFalse('unclosed lists', IsJSONNestingWithin(Deep));
  AssertTrue('closed lists do not add up', IsJSONNestingWithin(StringReplace(
    StringOfChar('.', 1000), '.', '[{}],', [rfReplaceAll])));
  AssertTrue('brackets in a string', IsJSONNestingWithin('["' + Deep + '"]'));
  AssertTrue('brackets in a string with single quotes',
    IsJSONNestingWithin('[''"' + Deep + ''']'));
  AssertTrue('an escaped quote does not close the string',
    IsJSONNestingWithin('["\"' + Deep + '"]'));
  AssertFalse('an escaped backslash does',
    IsJSONNestingWithin('["\\",' + Deep));
  AssertFalse('a double quote in single quotes opens no string',
    IsJSONNestingWithin('[''"'',' + Deep));
  AssertFalse('a single quote in double quotes opens no string',
    IsJSONNestingWithin('["''",' + Deep));
  AssertTrue('an unclosed string', IsJSONNestingWithin('["' + Deep + '\'));
  AssertTrue('an empty text', IsJSONNestingWithin(''));
  AssertTrue('a line break in a string', IsJSONNestingWithin('["a'#10'[" ]'));
  AssertFalse('fpjson reads the brackets after a line break in a string again',
    IsJSONNestingWithin('["a'#10 + Deep + '",'));
  AssertFalse('text after #0 closes no list',
    IsJSONNestingWithin('["a'#10 + Deep + '",'#0']'));
end;

procedure TTestNeuralHFTokenizer.TestDeeplyNestedJSONNamesTheFile;
const
  // \u0022 becomes the closing quote before the text is parsed.
  csBadTexts: array[0..2] of string = ('{"a":', '[''"'',', '["\u0022,');
var
  Tok: TNeuralHFTokenizer;
  TempFile, MergesFile, Msg: string;
  SL: TStringList;
  TextPos, ReaderPos: integer;
begin
  TempFile := GetTempDir(true) + 'nested_tokenizer.json';
  MergesFile := GetTempDir(true) + 'nested_merges.txt';
  SL := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    SL.SaveToFile(MergesFile);
    for TextPos := 0 to High(csBadTexts) do
    begin
      SL.Text := csBadTexts[TextPos] + StringOfChar('[', 200000);
      SL.SaveToFile(TempFile);
      for ReaderPos := 0 to 2 do
      begin
        // LoadFromFile takes a text that does not start with "{" for SentencePiece.
        if (ReaderPos = 0) and (TextPos > 0) then continue;
        Msg := '';
        try
          case ReaderPos of
            0: Tok.LoadFromFile(TempFile);
            1: Tok.LoadCLIPVocabAndMerges(TempFile, MergesFile);
            2: LoadChatTemplateString(TempFile);
          end;
        except
          on E: EHFTokenizerError do Msg := E.Message;
        end;
        AssertEquals('text ' + IntToStr(TextPos) + ', reader ' + IntToStr(ReaderPos),
          TempFile + ' nests lists and objects deeper than 64 levels, so it' +
          ' cannot be read', Msg);
      end;
    end;
  finally
    Tok.Free;
    SL.Free;
    DeleteFile(TempFile);
    DeleteFile(MergesFile);
  end;
end;

procedure TTestNeuralHFTokenizer.TestShieldLongJSONKeysHelpers;
var
  ShieldedKeys: TStringList;
  LongKey, Shielded, Restored: string;
  Root: TJSONData;
  Obj: TJSONObject;
  Cnt: integer;
begin
  ShieldedKeys := TStringList.Create();
  try
    // 300-byte key carrying a \" escape: fpjson would truncate it; the
    // shield must swap it for a placeholder and restore it UNESCAPED.
    LongKey := '\"' + StringOfChar('x', 298);
    Shielded := HFShieldLongJSONKeys(
      '{"' + LongKey + '": 7, "short": 1, "v": "' +
      StringOfChar('y', 300) + '"}', ShieldedKeys);
    AssertEquals('exactly one key shielded', 1, ShieldedKeys.Count);
    Root := HFParseJSONRaw(Shielded);
    try
      Obj := TJSONObject(Root);
      AssertEquals('member count preserved', 3, Obj.Count);
      Restored := '';
      for Cnt := 0 to Obj.Count - 1 do
        if Obj.Items[Cnt].JSONType = jtNumber then
          if Obj.Items[Cnt].AsInteger = 7 then
            Restored := HFUnshieldJSONKey(Obj.Names[Cnt], ShieldedKeys);
      AssertEquals('long key restored unescaped',
        '"' + StringOfChar('x', 298), Restored);
      AssertEquals('short key passes through unshield unchanged',
        'short', HFUnshieldJSONKey('short', ShieldedKeys));
      AssertEquals('long string VALUE is not shielded',
        StringOfChar('y', 300), Obj.Get('v', ''));
    finally
      Root.Free;
    end;
  finally
    ShieldedKeys.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestEncodeIntegerArrayHelper;
var
  Tok: TNeuralHFTokenizer;
  Arr: TNeuralIntegerArray;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    Arr := Tok.Encode('the cat');
    AssertTrue('array helper returns ids', Length(Arr) > 0);
    AssertEquals('decode round-trips the array helper',
      'the cat', Tok.Decode(Arr, true));
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestOffsetMappingRoundTrip;
var
  Tok: TNeuralHFTokenizer;
  Offsets: TNeuralTokenOffsetArray;
  Text, Slice, Joined: string;
  I: integer;
begin
  // Byte-level path: every mapped token's (Start,Length) must slice back to a
  // non-empty substring, spans must be monotonic, and concatenating the mapped
  // surfaces in order must reproduce the input VERBATIM (byte-exact tracing now
  // claims the inter-word spaces too -- no gaps).
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    Text := 'the cat sat';
    Offsets := Tok.EncodeWithOffsets(Text);
    AssertTrue('byte-level offsets emitted', Length(Offsets) > 0);
    Joined := '';
    for I := 0 to High(Offsets) do
      if Offsets[I].Length > 0 then
      begin
        Slice := Copy(Text, Offsets[I].Start, Offsets[I].Length);
        AssertTrue('span ' + IntToStr(I) + ' nonempty slice', Slice <> '');
        if I > 0 then
          AssertTrue('monotonic start',
            Offsets[I].Start >= Offsets[I - 1].Start);
        Joined := Joined + Slice;
      end;
    AssertEquals('mapped surfaces reconstruct the full input', Text, Joined);
  finally
    Tok.Free;
  end;
  // WordPiece path: same invariants (surface stripped of '##').
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_wordpiece_tokenizer.json'));
    Text := 'the cat';
    Offsets := Tok.EncodeWithOffsets(Text);
    AssertTrue('wordpiece offsets emitted', Length(Offsets) > 0);
    for I := 0 to High(Offsets) do
      if Offsets[I].Length > 0 then
        AssertTrue('wp span ' + IntToStr(I) + ' in bounds',
          (Offsets[I].Start >= 1) and
          (Offsets[I].Start + Offsets[I].Length - 1 <= Length(Text)));
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestOffsetMappingWordIds;
var
  Tok: TNeuralHFTokenizer;
  Offsets: TNeuralTokenOffsetArray;
  Text: string;
  I, MaxWord: integer;
begin
  // Three whitespace words -> word ids must be 0,1,2 in non-decreasing order;
  // a subword of word k carries WordId = k (subword -> word alignment).
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    Text := 'the cat sat';
    Offsets := Tok.EncodeWithOffsets(Text);
    MaxWord := -1;
    for I := 0 to High(Offsets) do
      if Offsets[I].WordId >= 0 then
      begin
        AssertTrue('word ids non-decreasing',
          Offsets[I].WordId >= MaxWord);
        MaxWord := Offsets[I].WordId;
      end;
    AssertEquals('three whitespace words -> max word id 2', 2, MaxWord);
  finally
    Tok.Free;
  end;
end;

// Byte-exact offset tracing on the byte-fallback Unigram path. The pinned
// string 'the cafe' (with a real accented e -> UTF-8 C3 A9) tokenizes with the
// two bytes of the accented char split across two <0xNN> byte-fallback tokens
// (ids 198, 172 for this fixture) -- exactly the case the old surface-PosEx
// heuristic left UNMAPPED. Asserts: every non-special token gets a non-zero
// span, the two split-char byte tokens each map to their own single source
// byte of the same char, and concatenating every mapped span (in order)
// reproduces the input verbatim (no gaps), cross-checked against decode.
procedure TTestNeuralHFTokenizer.TestOffsetMappingByteFallbackExact;
var
  Tok: TNeuralHFTokenizer;
  Offsets: TNeuralTokenOffsetArray;
  Text, Joined, Slice: string;
  I, Mapped, ByteFrag, AccentStart: integer;
begin
  // Build the pinned input from explicit bytes so the multi-byte char survives
  // regardless of source-file re-encoding: 'the ' + 'caf' + U+00E9 (C3 A9).
  Text := 'the caf' + Chr($C3) + Chr($A9);
  AccentStart := 8; // 1-based byte index of the first byte (C3) of the accent

  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_spm_bytefallback.model'));
    AssertTrue('byte-fallback unigram fixture', Tok.IsUnigram);
    Offsets := Tok.EncodeWithOffsets(Text);
    AssertTrue('offsets emitted', Length(Offsets) > 0);

    Joined := '';
    Mapped := 0;
    ByteFrag := 0;
    for I := 0 to High(Offsets) do
    begin
      // EVERY token must be mapped (no gaps / unmapped sentinels).
      AssertTrue('token ' + IntToStr(I) + ' has a span',
        Offsets[I].Length > 0);
      AssertTrue('span ' + IntToStr(I) + ' in bounds',
        (Offsets[I].Start >= 1) and
        (Offsets[I].Start + Offsets[I].Length - 1 <= Length(Text)));
      if I > 0 then
        AssertTrue('monotonic start ' + IntToStr(I),
          Offsets[I].Start >= Offsets[I - 1].Start);
      Inc(Mapped);
      // Each byte token of the accented char spans exactly ONE source byte and
      // points inside that char's byte range (per-byte split convention).
      if (Offsets[I].Start >= AccentStart) and (Offsets[I].Length = 1) then
      begin
        Inc(ByteFrag);
        AssertTrue('byte fragment inside accent char',
          (Offsets[I].Start = AccentStart) or
          (Offsets[I].Start = AccentStart + 1));
      end;
      Slice := Copy(Text, Offsets[I].Start, Offsets[I].Length);
      Joined := Joined + Slice;
    end;

    AssertEquals('every token mapped', Length(Offsets), Mapped);
    AssertTrue('accent char split into >=2 byte fragments', ByteFrag >= 2);
    // Every byte of the input is claimed exactly once (the metaspace boundary
    // token carries the inter-word space), so concatenating the mapped spans in
    // order reproduces the input VERBATIM -- no gaps, no unmapped tokens.
    AssertEquals('mapped spans reconstruct the full input', Text, Joined);
    // Cross-check: the decode round-trip recovers the original string.
    AssertEquals('decode round-trips the input',
      Text, Tok.Decode(Tok.Encode(Text), true));
  finally
    Tok.Free;
  end;
end;

// p=0 (default) must reproduce the deterministic byte-level BPE ids exactly
// (bit-identical to eval/inference; mirrors TestNeuralTokenizer).
procedure TTestNeuralHFTokenizer.TestDropoutZeroIsBitIdentical;
var
  Tok: TNeuralHFTokenizer;
  BaseLine, WithZero: TNeuralIntegerArray;
  I: integer;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    AssertEquals('DropoutProb defaults to OFF', 0.0, Tok.DropoutProb, 0.0);
    BaseLine := Tok.Encode('the cat sat on the mat');
    Tok.DropoutProb := 0.0;
    RandSeed := 999; // must be irrelevant at p=0
    WithZero := Tok.Encode('the cat sat on the mat');
    AssertEquals('p=0 id count unchanged', Length(BaseLine), Length(WithZero));
    for I := 0 to High(BaseLine) do
      AssertEquals('p=0 id[' + IntToStr(I) + ']', BaseLine[I], WithZero[I]);
  finally
    Tok.Free;
  end;
end;

// p=1 drops EVERY merge, so the tokenization collapses to the per-byte
// alphabet tokens (the maximally-split segmentation), which still
// round-trips on decode.
procedure TTestNeuralHFTokenizer.TestDropoutOneIsMaximallySplit;
var
  Tok: TNeuralHFTokenizer;
  Ids: TNeuralIntegerArray;
  Text: string;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    Text := 'the cat';
    Tok.DropoutProb := 1.0;
    RandSeed := 1;
    Ids := Tok.Encode(Text);
    // The maximally-split result is one id per UTF-8 byte of the text
    // (every byte maps to its byte-level alphabet token, no merge applied).
    AssertEquals('p=1 emits one id per input byte', Length(Text), Length(Ids));
    AssertEquals('p=1 still round-trips', Text, Tok.Decode(Ids, true));
  finally
    Tok.Free;
  end;
end;

// A seeded mid-value run is deterministic (same seed -> same ids) and
// differs from the p=0 deterministic segmentation.
procedure TTestNeuralHFTokenizer.TestDropoutSeededIsDeterministicAndDiffers;
var
  Tok: TNeuralHFTokenizer;
  Deterministic, RunA, RunB: TNeuralIntegerArray;
  Text: string;
  I: integer;
  Differs: boolean;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    Text := 'the cat sat on the mat';
    Deterministic := Tok.Encode(Text);

    Tok.DropoutProb := 0.5;
    RandSeed := 424242;
    RunA := Tok.Encode(Text);
    RandSeed := 424242;
    RunB := Tok.Encode(Text);

    // Same seed -> identical ids (deterministic given the RNG state).
    AssertEquals('seeded dropout id count stable',
      Length(RunA), Length(RunB));
    for I := 0 to High(RunA) do
      AssertEquals('seeded dropout id[' + IntToStr(I) + ']',
        RunA[I], RunB[I]);

    // The dropout segmentation must differ from the p=0 one (the chosen
    // seed/text actually drops at least one merge).
    Differs := Length(RunA) <> Length(Deterministic);
    if not Differs then
      for I := 0 to High(RunA) do
        if RunA[I] <> Deterministic[I] then Differs := true;
    AssertTrue('seeded dropout differs from deterministic', Differs);
    // And it still round-trips.
    AssertEquals('seeded dropout round-trips', Text, Tok.Decode(RunA, true));
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestBPEHeapLoopMatchesRescanLoop;
var
  Tok: TNeuralHFTokenizer;
  TempFile, Text: string;
  SL, Texts: TStringList;
  HeapIds, RescanIds: TNeuralIntegerArray;
  DrawCount: integer;

  function Repeated(const Part: string; Count: integer): string;
  var
    PartPos: integer;
  begin
    Result := '';
    for PartPos := 1 to Count do Result := Result + Part;
  end;

  function Drawn(const Alphabet: array of string; Count: integer): string;
  var
    DrawPos: integer;
  begin
    Result := '';
    for DrawPos := 1 to Count do
      Result := Result + Alphabet[Random(Length(Alphabet))];
  end;

  procedure CompareLoops(const GroupName: string);
  var
    MaxTextPos, TextPos, I: integer;
  begin
    MaxTextPos := Texts.Count - 1;
    for TextPos := 0 to MaxTextPos do
    begin
      Text := Texts[TextPos];
      Tok.BPEHeapMinSymbols := 0;
      HeapIds := Tok.Encode(Text);
      Tok.BPEHeapMinSymbols := High(integer);
      RescanIds := Tok.Encode(Text);
      AssertEquals(GroupName + ' text ' + IntToStr(TextPos) + ' id count',
        Length(RescanIds), Length(HeapIds));
      for I := 0 to High(RescanIds) do
        AssertEquals(GroupName + ' text ' + IntToStr(TextPos) + ' id[' +
          IntToStr(I) + ']', RescanIds[I], HeapIds[I]);
    end;
  end;

begin
  TempFile := GetTempDir(true) + 'bpe_heap_tokenizer.json';
  SL := TStringList.Create();
  Texts := TStringList.Create();
  Tok := TNeuralHFTokenizer.Create();
  try
    RandSeed := 20261223;
    // No pre_tokenizer: each text is one BPE word. The merges overlap
    // ('a a' then 'aa a' or 'aa aa'), so ties of rank decide the result.
    SL.Text := '{"model": {"type": "BPE", "unk_token": "<unk>", "vocab":'
      + ' {"<unk>": 0, "a": 1, "b": 2, "c": 3, "aa": 4, "ba": 5, "ab": 6,'
      + ' "aaa": 7, "aaaa": 8, "abab": 9, "bab": 10, "caa": 11, "baba": 12,'
      + ' "aaaaaaaa": 13, "ababab": 14, "aba": 15, "aaab": 16},'
      + ' "merges": ["a a", "b a", "a b", "aa a", "aa aa", "ab ab", "b ab",'
      + ' "c aa", "ba ba", "aaaa aaaa", "abab ab", "a ba", "aaa b"]}}';
    SL.SaveToFile(TempFile);
    Tok.LoadFromFile(TempFile);
    Texts.Add(Repeated('a', 5000));
    Texts.Add(Repeated('ab', 3000));
    Texts.Add(Repeated('ba', 1999) + 'a');
    Texts.Add(Repeated('aab', 1500));
    Texts.Add(Repeated('aaac', 1000));
    for DrawCount := 1 to 4 do Texts.Add(Drawn(['a', 'b', 'c', 'aa'], 3000));
    Texts.Add('a');
    Texts.Add('ab');
    CompareLoops('overlap');
    Tok.Free;
    Tok := TNeuralHFTokenizer.Create();
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    Texts.Clear;
    Texts.Add(Repeated('the', 2000));
    Texts.Add(Repeated('A', 5000));
    Texts.Add(Drawn([#$E0#$B8#$81, #$E0#$B8#$99, #$E0#$B8#$B4, #$E0#$B9#$88,
      #$E0#$B8#$B1, #$E0#$B8#$AA, #$E0#$B8#$A7], 3000));
    Texts.Add(Drawn([#$E4#$B8#$AD, #$E6#$96#$87, #$E5#$AD#$97,
      #$E4#$BA#$BA], 3000));
    Texts.Add(Drawn(['A', 'Z', 'a', 'q', '0', '9', '+', '/', 't', 'h', 'e'],
      8000));
    Texts.Add(Drawn(['the ', 'cat', 'sat', ' on', 'mat', 'he', 'at', 'e'],
      2000));
    CompareLoops('bytelevel');
  finally
    Tok.Free;
    Texts.Free;
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

// Writes the tokenizer.ggml.* block of a tokenizer.json fixture plus one dummy
// tensor; "llama" gets scores -id and no merges, Pre '' writes no .pre key.
type
  // How the fixture writer emits tokenizer.ggml.add_space_prefix.
  TGGUFSpacePrefixKey = (gspAbsent, gspFalse, gspTrue);

procedure WriteTokenizerGGUFFromJSON(const JSONPath, GGUFPath, Model,
  Pre: string; BosId, EosId, UnkId: integer;
  SpacePrefixKey: TGGUFSpacePrefixKey = gspAbsent;
  const Architecture: string = 'llama');
var
  FS: TFileStream;
  RawJson: string;
  Root: TJSONData;
  RootObj, ModelObj, VocabObj: TJSONObject;
  VocabArr, MergesArr, AddedArr, Pair: TJSONArray;
  Writer: TNNetGGUFWriter;
  Tokens, Merges: array of string;
  Scores: array of single;
  Types: array of Int64;
  Cnt, Idx, TokId: integer;
  Content: string;
  Dummy: TNNetVolume;
begin
  FS := TFileStream.Create(JSONPath, fmOpenRead or fmShareDenyWrite);
  try
    SetLength(RawJson, FS.Size);
    if FS.Size > 0 then FS.ReadBuffer(RawJson[1], FS.Size);
  finally
    FS.Free;
  end;
  Root := HFParseJSONRaw(HFDecodeUnicodeEscapes(RawJson));
  try
    RootObj := TJSONObject(Root);
    ModelObj := RootObj.Objects['model'];

    if ModelObj.Get('type', '') = 'Unigram' then
    begin
      // Unigram vocab is an array of [piece, log_prob]; index = id.
      VocabArr := ModelObj.Arrays['vocab'];
      SetLength(Tokens, VocabArr.Count);
      SetLength(Scores, VocabArr.Count);
      SetLength(Types, VocabArr.Count);
      for Cnt := 0 to VocabArr.Count - 1 do
      begin
        Pair := TJSONArray(VocabArr.Items[Cnt]);
        Tokens[Cnt] := Pair.Strings[0];
        Scores[Cnt] := Pair.Floats[1];
        Types[Cnt] := 1; // NORMAL (overridden for added/special below)
      end;
    end
    else
    begin
      // BPE vocab is an object token -> id; rebuild the id-indexed list.
      VocabObj := ModelObj.Objects['vocab'];
      Idx := 0;
      for Cnt := 0 to VocabObj.Count - 1 do
        if VocabObj.Items[Cnt].AsInteger > Idx then
          Idx := VocabObj.Items[Cnt].AsInteger;
      SetLength(Tokens, Idx + 1);
      SetLength(Scores, Idx + 1);
      SetLength(Types, Idx + 1);
      for Cnt := 0 to VocabObj.Count - 1 do
      begin
        TokId := VocabObj.Items[Cnt].AsInteger;
        Tokens[TokId] := VocabObj.Names[Cnt];
        if Model = 'llama' then Scores[TokId] := -TokId
        else Scores[TokId] := 0;
        Types[TokId] := 1;
      end;
      if Model <> 'llama' then
      begin
        MergesArr := ModelObj.Arrays['merges'];
        SetLength(Merges, MergesArr.Count);
        for Cnt := 0 to MergesArr.Count - 1 do
          Merges[Cnt] := TJSONArray(MergesArr.Items[Cnt]).Strings[0] + ' ' +
            TJSONArray(MergesArr.Items[Cnt]).Strings[1];
      end;
    end;

    // Tag added_tokens in token_type: the unk piece UNKNOWN=2, a special
    // piece CONTROL=3, any other piece USER_DEFINED=4.
    if RootObj.IndexOfName('added_tokens') >= 0 then
    begin
      AddedArr := RootObj.Arrays['added_tokens'];
      for Cnt := 0 to AddedArr.Count - 1 do
      begin
        TokId := AddedArr.Objects[Cnt].Get('id', -1);
        Content := AddedArr.Objects[Cnt].Get('content', '');
        if (TokId >= 0) and (TokId <= High(Types)) then
        begin
          if Content = '<unk>' then Types[TokId] := 2
          else if AddedArr.Objects[Cnt].Get('special', false) then
            Types[TokId] := 3
          else Types[TokId] := 4;
        end;
      end;
    end;
  finally
    Root.Free;
  end;

  Writer := TNNetGGUFWriter.Create(GGUFPath);
  Dummy := TNNetVolume.Create(4, 1, 1);
  try
    Writer.AddMetaString('general.architecture', Architecture);
    Writer.AddMetaString('tokenizer.ggml.model', Model);
    if Pre <> '' then Writer.AddMetaString('tokenizer.ggml.pre', Pre);
    if SpacePrefixKey <> gspAbsent then
      Writer.AddMetaBool('tokenizer.ggml.add_space_prefix',
        SpacePrefixKey = gspTrue);
    Writer.AddMetaStringArray('tokenizer.ggml.tokens', Tokens);
    Writer.AddMetaFloat32Array('tokenizer.ggml.scores', Scores);
    Writer.AddMetaInt32Array('tokenizer.ggml.token_type', Types);
    if Length(Merges) > 0 then
      Writer.AddMetaStringArray('tokenizer.ggml.merges', Merges);
    if BosId >= 0 then
      Writer.AddMetaUInt32('tokenizer.ggml.bos_token_id', BosId);
    if EosId >= 0 then
      Writer.AddMetaUInt32('tokenizer.ggml.eos_token_id', EosId);
    if UnkId >= 0 then
      Writer.AddMetaUInt32('tokenizer.ggml.unknown_token_id', UnkId);
    Dummy.Fill(0);
    Writer.AddTensorFlat('token_embd.weight', [1, 4], Dummy, gwF32);
    Writer.SaveToFile;
  finally
    Dummy.Free;
    Writer.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestLoadFromGGUFT5RoundTrip;
var
  Src, Gguf: TNeuralHFTokenizer;
  GGUFPath: string;
  Texts: array[0..3] of string;
  T: integer;
  IdsSrc, IdsG: TNeuralIntegerArray;
  K: integer;
begin
  Texts[0] := 'the';
  Texts[1] := 'the cat sat on the mat';
  Texts[2] := 'a man and a dog';
  Texts[3] := 'the QXZ cat';
  GGUFPath := GetTempDir(false) + 'cai_tok_gguf_t5_' +
    IntToStr(Random(1000000)) + '.gguf';
  Src := TNeuralHFTokenizer.Create();
  Gguf := TNeuralHFTokenizer.Create();
  try
    Src.LoadFromFile(FixturePath('tiny_unigram_tokenizer.json'));
    // unk=0, bos=1 (<s>), eos=2 (</s>) per the fixture's added_tokens.
    WriteTokenizerGGUFFromJSON(FixturePath('tiny_unigram_tokenizer.json'),
      GGUFPath, 't5', '', {bos=}1, {eos=}2, {unk=}0);
    Gguf.LoadFromGGUF(GGUFPath);

    AssertTrue('gguf t5 unigram flag', Gguf.IsUnigram);
    AssertEquals('gguf t5 vocab size', Src.GetVocabSize(),
      Gguf.GetVocabSize());
    AssertEquals('gguf t5 unk id', 0, Gguf.UnkId);
    AssertEquals('gguf t5 bos id', 1, Gguf.BosId);
    AssertEquals('gguf t5 eos id', 2, Gguf.EosId);

    for T := 0 to High(Texts) do
    begin
      IdsSrc := Src.Encode(Texts[T]);
      IdsG := Gguf.Encode(Texts[T]);
      AssertEquals('gguf t5 id count "' + Texts[T] + '"',
        Length(IdsSrc), Length(IdsG));
      for K := 0 to High(IdsSrc) do
        AssertEquals('gguf t5 id[' + IntToStr(K) + '] "' + Texts[T] + '"',
          IdsSrc[K], IdsG[K]);
      AssertEquals('gguf t5 decode "' + Texts[T] + '"',
        Src.Decode(IdsSrc, true), Gguf.Decode(IdsG, true));
    end;
  finally
    Gguf.Free;
    Src.Free;
    DeleteFile(GGUFPath);
  end;
end;

// Writes Tok's tokenizer.ggml.* block (SaveTokenizerToGGUF) and one dummy
// tensor into GGUFPath.
procedure SaveTokenizerGGUFFile(Tok: TNeuralHFTokenizer;
  const GGUFPath: string);
var
  Writer: TNNetGGUFWriter;
  Dummy: TNNetVolume;
begin
  Writer := TNNetGGUFWriter.Create(GGUFPath);
  Dummy := TNNetVolume.Create(4, 1, 1);
  try
    Writer.AddMetaString('general.architecture', 'llama');
    Tok.SaveTokenizerToGGUF(Writer);
    Dummy.Fill(0);
    Writer.AddTensorFlat('token_embd.weight', [1, 4], Dummy, gwF32);
    Writer.SaveToFile;
  finally
    Dummy.Free;
    Writer.Free;
  end;
end;

procedure TTestNeuralHFTokenizer.TestLoadFromGGUFLlamaSentencePieceBPE;
var
  Root: TJSONData;
  Group: TJSONObject;
  Cases, WantArr: TJSONArray;
  Src, Gguf, Saved, NoPrefix: TNeuralHFTokenizer;
  Reader: TNNetGGUFReader;
  GGUFPath, SavedPath, NoPrefixPath, Text, Context: string;
  CaseCnt, K: integer;
  IdsSrc, IdsG, IdsSaved: TNeuralIntegerArray;
begin
  Root := LoadFixtureJSON(FixturePath('hf_tokenizer_cases.json'));
  GGUFPath := GetTempDir(false) + 'cai_tok_gguf_spbpe_' +
    IntToStr(Random(1000000)) + '.gguf';
  SavedPath := GetTempDir(false) + 'cai_tok_gguf_spbpe_saved_' +
    IntToStr(Random(1000000)) + '.gguf';
  NoPrefixPath := GetTempDir(false) + 'cai_tok_gguf_spbpe_noprefix_' +
    IntToStr(Random(1000000)) + '.gguf';
  Src := TNeuralHFTokenizer.Create();
  Gguf := TNeuralHFTokenizer.Create();
  Saved := TNeuralHFTokenizer.Create();
  NoPrefix := TNeuralHFTokenizer.Create();
  try
    Group := TJSONObject(Root).Objects['metaspace'];
    Cases := Group.Arrays['cases'];
    Src.LoadFromFile(FixturePath(Group.Get('tokenizer', '')));
    WriteTokenizerGGUFFromJSON(FixturePath(Group.Get('tokenizer', '')),
      GGUFPath, 'llama', '', Src.BosId, Src.EosId, Src.UnkId);
    Gguf.LoadFromGGUF(GGUFPath);
    SaveTokenizerGGUFFile(Gguf, SavedPath);
    Saved.LoadFromGGUF(SavedPath);
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      Text := Cases.Objects[CaseCnt].Get('text', '');
      WantArr := Cases.Objects[CaseCnt].Arrays['ids'];
      Context := 'gguf llama case ' + IntToStr(CaseCnt);
      IdsSrc := Src.Encode(Text);
      IdsG := Gguf.Encode(Text);
      IdsSaved := Saved.Encode(Text);
      AssertEquals(Context + ': fixture id count', WantArr.Count,
        Length(IdsSrc));
      AssertEquals(Context + ': id count', Length(IdsSrc), Length(IdsG));
      AssertEquals(Context + ': saved id count', Length(IdsSrc),
        Length(IdsSaved));
      for K := 0 to High(IdsSrc) do
      begin
        AssertEquals(Context + ': fixture id[' + IntToStr(K) + ']',
          WantArr.Integers[K], IdsSrc[K]);
        AssertEquals(Context + ': id[' + IntToStr(K) + ']', IdsSrc[K],
          IdsG[K]);
        AssertEquals(Context + ': saved id[' + IntToStr(K) + ']', IdsSrc[K],
          IdsSaved[K]);
      end;
      AssertEquals(Context + ': decode', Src.Decode(IdsSrc, true),
        Gguf.Decode(IdsG, true));
    end;

    AssertFalse('gguf llama is not Unigram', Gguf.IsUnigram);
    Reader := TNNetGGUFReader.Create(SavedPath);
    try
      AssertEquals('saved model', 'llama',
        Reader.GetMetaString('tokenizer.ggml.model', ''));
    finally
      Reader.Free;
    end;

    // add_space_prefix false: no U+2581 (id 305) before "Hello".
    WriteTokenizerGGUFFromJSON(FixturePath(Group.Get('tokenizer', '')),
      NoPrefixPath, 'llama', '', Src.BosId, Src.EosId, Src.UnkId, gspFalse);
    NoPrefix.LoadFromGGUF(NoPrefixPath);
    IdsSrc := Src.Encode('Hello world');
    IdsG := NoPrefix.Encode('Hello world');
    AssertEquals('no prefix: first id with prefix', 305, IdsSrc[0]);
    AssertEquals('no prefix: id count', Length(IdsSrc) - 1, Length(IdsG));
    for K := 0 to High(IdsG) do
      AssertEquals('no prefix: id[' + IntToStr(K) + ']', IdsSrc[K + 1],
        IdsG[K]);
    SaveTokenizerGGUFFile(NoPrefix, SavedPath);
    Reader := TNNetGGUFReader.Create(SavedPath);
    try
      AssertFalse('saved add_space_prefix false',
        Reader.GetMetaBool('tokenizer.ggml.add_space_prefix', true));
    finally
      Reader.Free;
    end;
  finally
    NoPrefix.Free;
    Saved.Free;
    Gguf.Free;
    Src.Free;
    Root.Free;
    DeleteFile(GGUFPath);
    DeleteFile(SavedPath);
    DeleteFile(NoPrefixPath);
  end;
end;

procedure TTestNeuralHFTokenizer.TestLoadFromGGUFAbsentSpacePrefixFollowsArchitecture;
const
  csText = 'Hello world';
var
  Root: TJSONData;
  Group: TJSONObject;
  Src, Gguf, Saved: TNeuralHFTokenizer;
  GGUFPath, SavedPath, JSONPath: string;
  IdsSrc: TNeuralIntegerArray;

  procedure AssertIds(const Context: string; Ids: TNeuralIntegerArray;
    WithPrefix: boolean);
  var
    Skip, K: integer;
  begin
    if WithPrefix then Skip := 0 else Skip := 1;
    AssertEquals(Context + ': id count', Length(IdsSrc) - Skip, Length(Ids));
    for K := 0 to High(Ids) do
      AssertEquals(Context + ': id[' + IntToStr(K) + ']', IdsSrc[K + Skip],
        Ids[K]);
  end;

  procedure LoadCase(const Architecture: string;
    SpacePrefixKey: TGGUFSpacePrefixKey);
  begin
    WriteTokenizerGGUFFromJSON(JSONPath, GGUFPath, 'llama', '', Src.BosId,
      Src.EosId, Src.UnkId, SpacePrefixKey, Architecture);
    Gguf.LoadFromGGUF(GGUFPath);
  end;

begin
  Root := LoadFixtureJSON(FixturePath('hf_tokenizer_cases.json'));
  GGUFPath := GetTempDir(false) + 'cai_tok_gguf_arch_prefix_' +
    IntToStr(Random(1000000)) + '.gguf';
  SavedPath := GetTempDir(false) + 'cai_tok_gguf_arch_prefix_saved_' +
    IntToStr(Random(1000000)) + '.gguf';
  Src := TNeuralHFTokenizer.Create();
  Gguf := TNeuralHFTokenizer.Create();
  Saved := TNeuralHFTokenizer.Create();
  try
    Group := TJSONObject(Root).Objects['metaspace'];
    JSONPath := FixturePath(Group.Get('tokenizer', ''));
    Src.LoadFromFile(JSONPath);
    IdsSrc := Src.Encode(csText);
    AssertEquals('source: first id is the U+2581 prefix', 305, IdsSrc[0]);

    LoadCase('llama', gspAbsent);
    AssertIds('llama, no key', Gguf.Encode(csText), true);
    LoadCase('gemma3', gspTrue);
    AssertIds('gemma3, key true', Gguf.Encode(csText), true);
    LoadCase('gemma2', gspAbsent);
    AssertIds('gemma2, no key', Gguf.Encode(csText), false);
    LoadCase('gemma', gspAbsent);
    AssertIds('gemma, no key', Gguf.Encode(csText), false);
    SaveTokenizerGGUFFile(Gguf, SavedPath);
    Saved.LoadFromGGUF(SavedPath);
    AssertIds('gemma, saved as llama', Saved.Encode(csText), false);
  finally
    Saved.Free;
    Gguf.Free;
    Src.Free;
    Root.Free;
    DeleteFile(GGUFPath);
    DeleteFile(SavedPath);
  end;
end;

procedure TTestNeuralHFTokenizer.TestLoadFromGGUFLlamaMergeOrderFollowsScores;
const
  csPieces: array[0..8] of string = ('<unk>', '<s>', '</s>', #$E2#$96#$81,
    'a', 'b', 'c', 'ab', 'bc');
  csScores: array[0..8] of single = (0, 0, 0, -3, -4, -5, -6, -2, -1);
var
  Writer: TNNetGGUFWriter;
  Dummy: TNNetVolume;
  Tok: TNeuralHFTokenizer;
  Types: array of Int64;
  GGUFPath: string;
  Ids: TNeuralIntegerArray;
  PieceId: integer;
begin
  GGUFPath := GetTempDir(false) + 'cai_tok_gguf_spbpe_score_' +
    IntToStr(Random(1000000)) + '.gguf';
  SetLength(Types, Length(csPieces));
  for PieceId := 0 to High(Types) do Types[PieceId] := 1;
  Types[0] := 2;
  Types[1] := 3;
  Types[2] := 3;
  Writer := TNNetGGUFWriter.Create(GGUFPath);
  Dummy := TNNetVolume.Create(4, 1, 1);
  Tok := TNeuralHFTokenizer.Create();
  try
    Writer.AddMetaString('general.architecture', 'llama');
    Writer.AddMetaString('tokenizer.ggml.model', 'llama');
    Writer.AddMetaStringArray('tokenizer.ggml.tokens', csPieces);
    Writer.AddMetaFloat32Array('tokenizer.ggml.scores', csScores);
    Writer.AddMetaInt32Array('tokenizer.ggml.token_type', Types);
    Writer.AddMetaUInt32('tokenizer.ggml.unknown_token_id', 0);
    Dummy.Fill(0);
    Writer.AddTensorFlat('token_embd.weight', [1, 4], Dummy, gwF32);
    Writer.SaveToFile;
    Tok.LoadFromGGUF(GGUFPath);
    Ids := Tok.Encode('abc');
    AssertEquals('id count', 3, Length(Ids));
    AssertEquals('id[0] U+2581', 3, Ids[0]);
    AssertEquals('id[1] a', 4, Ids[1]);
    AssertEquals('id[2] bc', 8, Ids[2]);
  finally
    Tok.Free;
    Dummy.Free;
    Writer.Free;
    DeleteFile(GGUFPath);
  end;
end;

procedure TTestNeuralHFTokenizer.TestLoadFromGGUFGpt2RoundTrip;
var
  Src, Gguf: TNeuralHFTokenizer;
  GGUFPath: string;
  Texts: array[0..3] of string;
  T: integer;
  IdsSrc, IdsG: TNeuralIntegerArray;
  K: integer;
begin
  Texts[0] := 'the cat sat on the mat';
  Texts[1] := 'Hello, world!';
  Texts[2] := 'a man and a dog 123';
  Texts[3] := 'the dog ran';
  GGUFPath := GetTempDir(false) + 'cai_tok_gguf_gpt2_' +
    IntToStr(Random(1000000)) + '.gguf';
  Src := TNeuralHFTokenizer.Create();
  Gguf := TNeuralHFTokenizer.Create();
  try
    // The cl100k fixture is byte-level BPE with the Split pre-tokenizer
    // (digits capped at 3) - exactly the config the gpt2 GGUF path wires.
    Src.LoadFromFile(FixturePath('tiny_bpe_split_cl100k_tokenizer.json'));
    // <|endoftext|> is id 0 and doubles as eos/bos for this GPT-2 family.
    WriteTokenizerGGUFFromJSON(
      FixturePath('tiny_bpe_split_cl100k_tokenizer.json'),
      GGUFPath, 'gpt2', '', {bos=}-1, {eos=}0, {unk=}-1);
    Gguf.LoadFromGGUF(GGUFPath);

    AssertTrue('gguf gpt2 byte-level flag', Gguf.IsByteLevel);
    AssertEquals('gguf gpt2 vocab size', Src.GetVocabSize(),
      Gguf.GetVocabSize());

    for T := 0 to High(Texts) do
    begin
      IdsSrc := Src.Encode(Texts[T]);
      IdsG := Gguf.Encode(Texts[T]);
      AssertEquals('gguf gpt2 id count "' + Texts[T] + '"',
        Length(IdsSrc), Length(IdsG));
      for K := 0 to High(IdsSrc) do
        AssertEquals('gguf gpt2 id[' + IntToStr(K) + '] "' + Texts[T] + '"',
          IdsSrc[K], IdsG[K]);
      AssertEquals('gguf gpt2 decode "' + Texts[T] + '"',
        Src.Decode(IdsSrc, true), Gguf.Decode(IdsG, true));
    end;
  finally
    Gguf.Free;
    Src.Free;
    DeleteFile(GGUFPath);
  end;
end;

procedure TTestNeuralHFTokenizer.TestLoadFromGGUFRejectsUnsupportedModel;
var
  Gguf: TNeuralHFTokenizer;
  GGUFPath: string;
  Writer: TNNetGGUFWriter;
  Dummy: TNNetVolume;
  Raised: boolean;
begin
  GGUFPath := GetTempDir(false) + 'cai_tok_gguf_bert_' +
    IntToStr(Random(1000000)) + '.gguf';
  Writer := TNNetGGUFWriter.Create(GGUFPath);
  Dummy := TNNetVolume.Create(4, 1, 1);
  try
    Writer.AddMetaString('general.architecture', 'bert');
    Writer.AddMetaString('tokenizer.ggml.model', 'bert');
    Writer.AddMetaStringArray('tokenizer.ggml.tokens',
      ['[PAD]', '[UNK]', 'the', 'cat']);
    Dummy.Fill(0);
    Writer.AddTensorFlat('token_embd.weight', [1, 4], Dummy, gwF32);
    Writer.SaveToFile;
  finally
    Dummy.Free;
    Writer.Free;
  end;

  Gguf := TNeuralHFTokenizer.Create();
  Raised := false;
  try
    try
      Gguf.LoadFromGGUF(GGUFPath);
    except
      on E: EHFTokenizerError do Raised := true;
    end;
    AssertTrue('gguf bert tokenizer model rejected', Raised);
  finally
    Gguf.Free;
    DeleteFile(GGUFPath);
  end;
end;

procedure TTestNeuralHFTokenizer.TestSaveTokenizerToGGUFGpt2RoundTrip;
// Pascal tokenizer -> SaveTokenizerToGGUF (writer) -> LoadFromGGUF (reader),
// asserting the merges array survives the write side intact.
var
  Src, Gguf: TNeuralHFTokenizer;
  GGUFPath: string;
  Texts: array[0..3] of string;
  T, K: integer;
  IdsSrc, IdsG: TNeuralIntegerArray;
  Writer: TNNetGGUFWriter;
  Dummy: TNNetVolume;
begin
  Texts[0] := 'the cat sat on the mat';
  Texts[1] := 'Hello, world!';
  Texts[2] := 'a man and a dog 123';
  Texts[3] := 'the dog ran';
  GGUFPath := GetTempDir(false) + 'cai_tok_gguf_wgpt2_' +
    IntToStr(Random(1000000)) + '.gguf';
  Src := TNeuralHFTokenizer.Create();
  Gguf := TNeuralHFTokenizer.Create();
  try
    Src.LoadFromFile(FixturePath('tiny_bpe_split_cl100k_tokenizer.json'));

    // Emit the loaded tokenizer's block (model "gpt2" + tokens + merges +
    // ids) straight through the production writer method.
    Writer := TNNetGGUFWriter.Create(GGUFPath);
    Dummy := TNNetVolume.Create(4, 1, 1);
    try
      Writer.AddMetaString('general.architecture', 'llama');
      Src.SaveTokenizerToGGUF(Writer);
      Dummy.Fill(0);
      Writer.AddTensorFlat('token_embd.weight', [1, 4], Dummy, gwF32);
      Writer.SaveToFile;
    finally
      Dummy.Free;
      Writer.Free;
    end;

    Gguf.LoadFromGGUF(GGUFPath);

    AssertTrue('writer gguf gpt2 byte-level flag', Gguf.IsByteLevel);
    AssertEquals('writer gguf gpt2 vocab size', Src.GetVocabSize(),
      Gguf.GetVocabSize());
    AssertEquals('writer gguf gpt2 eos id', Src.EosId, Gguf.EosId);

    for T := 0 to High(Texts) do
    begin
      IdsSrc := Src.Encode(Texts[T]);
      IdsG := Gguf.Encode(Texts[T]);
      AssertEquals('writer gguf gpt2 id count "' + Texts[T] + '"',
        Length(IdsSrc), Length(IdsG));
      for K := 0 to High(IdsSrc) do
        AssertEquals('writer gguf gpt2 id[' + IntToStr(K) + '] "' +
          Texts[T] + '"', IdsSrc[K], IdsG[K]);
      AssertEquals('writer gguf gpt2 decode "' + Texts[T] + '"',
        Src.Decode(IdsSrc, true), Gguf.Decode(IdsG, true));
    end;
  finally
    Gguf.Free;
    Src.Free;
    DeleteFile(GGUFPath);
  end;
end;

procedure TTestNeuralHFTokenizer.TestLoadFromGGUFGpt2PreTokNames;
const
  csGroups: array[0..7] of string = ('split_qwen2', 'split_cl100k',
    'split_cl100k', 'split_cl100k', 'digits_bytelevel', 'digits_bytelevel',
    'byte_level', 'byte_level');
  csLoadPre: array[0..7] of string = ('qwen2', 'llama-bpe', 'llama-v3',
    'dbrx', 'smollm', 'refact', 'gpt-2', 'default');
  csSavedPre: array[0..7] of string = ('qwen2', 'llama-bpe', 'llama-bpe',
    'llama-bpe', 'smollm', 'smollm', 'gpt-2', 'gpt-2');
  csDigitPre: array[0..5] of string = ('llama-bpe', 'dbrx', 'qwen2',
    'smollm', 'refact', 'gpt-2');
  csDigitIds: array[0..5] of integer = (1, 1, 2, 2, 2, 1);
var
  Root: TJSONData;
  Group: TJSONObject;
  Cases: TJSONArray;
  Src, Gguf: TNeuralHFTokenizer;
  Reader: TNNetGGUFReader;
  GGUFPath, SavedPath, Text, Context: string;
  NameCnt, CaseCnt, K: integer;
  IdsSrc, IdsG: TNeuralIntegerArray;
begin
  Root := LoadFixtureJSON(FixturePath('hf_tokenizer_cases.json'));
  GGUFPath := GetTempDir(false) + 'cai_tok_gguf_pre_' +
    IntToStr(Random(1000000)) + '.gguf';
  SavedPath := GetTempDir(false) + 'cai_tok_gguf_pre_saved_' +
    IntToStr(Random(1000000)) + '.gguf';
  try
    for NameCnt := 0 to High(csGroups) do
    begin
      Group := TJSONObject(Root).Objects[csGroups[NameCnt]];
      Cases := Group.Arrays['cases'];
      Src := TNeuralHFTokenizer.Create();
      Gguf := TNeuralHFTokenizer.Create();
      try
        Src.LoadFromFile(FixturePath(Group.Get('tokenizer', '')));
        WriteTokenizerGGUFFromJSON(FixturePath(Group.Get('tokenizer', '')),
          GGUFPath, 'gpt2', csLoadPre[NameCnt], Src.BosId, Src.EosId,
          Src.UnkId);
        Gguf.LoadFromGGUF(GGUFPath);
        for CaseCnt := 0 to Cases.Count - 1 do
        begin
          Text := Cases.Objects[CaseCnt].Get('text', '');
          Context := 'pre "' + csLoadPre[NameCnt] + '" case ' +
            IntToStr(CaseCnt);
          IdsSrc := Src.Encode(Text);
          IdsG := Gguf.Encode(Text);
          AssertEquals(Context + ': id count', Length(IdsSrc), Length(IdsG));
          for K := 0 to High(IdsSrc) do
            AssertEquals(Context + ': id[' + IntToStr(K) + ']',
              IdsSrc[K], IdsG[K]);
          AssertEquals(Context + ': decode', Src.Decode(IdsSrc, true),
            Gguf.Decode(IdsG, true));
        end;
        SaveTokenizerGGUFFile(Src, SavedPath);
        Reader := TNNetGGUFReader.Create(SavedPath);
        try
          AssertEquals('saved pre for ' + csGroups[NameCnt],
            csSavedPre[NameCnt],
            Reader.GetMetaString('tokenizer.ggml.pre', ''));
        finally
          Reader.Free;
        end;
      finally
        Gguf.Free;
        Src.Free;
      end;
    end;
    // The qwen2 and digits fixtures merge no digit pair, so the loop above
    // cannot tell their splits from cl100k's; the cl100k vocabulary merges
    // "12", which only the qwen2 and smollm splits break into two ids.
    for NameCnt := 0 to High(csDigitPre) do
    begin
      WriteTokenizerGGUFFromJSON(
        FixturePath('tiny_bpe_split_cl100k_tokenizer.json'), GGUFPath, 'gpt2',
        csDigitPre[NameCnt], {bos=}-1, {eos=}0, {unk=}-1);
      Gguf := TNeuralHFTokenizer.Create();
      try
        Gguf.LoadFromGGUF(GGUFPath);
        AssertEquals('pre "' + csDigitPre[NameCnt] + '": ids of "12"',
          csDigitIds[NameCnt], Length(Gguf.Encode('12')));
      finally
        Gguf.Free;
      end;
    end;
  finally
    Root.Free;
    DeleteFile(GGUFPath);
    DeleteFile(SavedPath);
  end;
end;

procedure TTestNeuralHFTokenizer.TestLoadFromGGUFUnknownPreTokRaises;
var
  Gguf: TNeuralHFTokenizer;
  GGUFPath, Message: string;
begin
  GGUFPath := GetTempDir(false) + 'cai_tok_gguf_badpre_' +
    IntToStr(Random(1000000)) + '.gguf';
  WriteTokenizerGGUFFromJSON(
    FixturePath('tiny_bpe_split_cl100k_tokenizer.json'), GGUFPath, 'gpt2',
    'no-such-pre', {bos=}-1, {eos=}0, {unk=}-1);
  Gguf := TNeuralHFTokenizer.Create();
  Message := '';
  try
    try
      Gguf.LoadFromGGUF(GGUFPath);
    except
      on E: EHFTokenizerError do Message := E.Message;
    end;
    AssertTrue('unknown tokenizer.ggml.pre raises naming it: "' + Message +
      '"', Pos('"no-such-pre"', Message) > 0);
  finally
    Gguf.Free;
    DeleteFile(GGUFPath);
  end;
end;

procedure TTestNeuralHFTokenizer.TestLoadFromGGUFUserDefinedTokenNotSpecial;
var
  Gguf, Saved: TNeuralHFTokenizer;
  Writer: TNNetGGUFWriter;
  Reader: TNNetGGUFReader;
  Dummy: TNNetVolume;
  GGUFPath, SavedPath: string;
  Ids: TNeuralIntegerArray;
begin
  GGUFPath := GetTempDir(false) + 'cai_tok_gguf_userdef_' +
    IntToStr(Random(1000000)) + '.gguf';
  SavedPath := GetTempDir(false) + 'cai_tok_gguf_userdef_saved_' +
    IntToStr(Random(1000000)) + '.gguf';
  Writer := TNNetGGUFWriter.Create(GGUFPath);
  Dummy := TNNetVolume.Create(4, 1, 1);
  try
    Writer.AddMetaString('general.architecture', 'qwen2');
    Writer.AddMetaString('tokenizer.ggml.model', 'gpt2');
    Writer.AddMetaString('tokenizer.ggml.pre', 'qwen2');
    Writer.AddMetaStringArray('tokenizer.ggml.tokens',
      ['<|endoftext|>', '<think>', 'a', 'b']);
    Writer.AddMetaFloat32Array('tokenizer.ggml.scores', [0, 0, 0, 0]);
    Writer.AddMetaInt32Array('tokenizer.ggml.token_type', [3, 4, 1, 1]);
    Writer.AddMetaUInt32('tokenizer.ggml.eos_token_id', 0);
    Dummy.Fill(0);
    Writer.AddTensorFlat('token_embd.weight', [1, 4], Dummy, gwF32);
    Writer.SaveToFile;
  finally
    Dummy.Free;
    Writer.Free;
  end;

  Gguf := TNeuralHFTokenizer.Create();
  Saved := TNeuralHFTokenizer.Create();
  try
    Gguf.LoadFromGGUF(GGUFPath);
    Ids := Gguf.Encode('<think>');
    AssertEquals('<think> is one added token', 1, Length(Ids));
    AssertEquals('<think> id', 1, Ids[0]);
    AssertEquals('skip-special decode keeps USER_DEFINED, drops CONTROL',
      '<think>', Gguf.Decode([0, 1], true));

    SaveTokenizerGGUFFile(Gguf, SavedPath);
    Reader := TNNetGGUFReader.Create(SavedPath);
    try
      AssertEquals('saved CONTROL type', 3, Round(
        Reader.GetMetaArrayNumber('tokenizer.ggml.token_type', 0)));
      AssertEquals('saved USER_DEFINED type', 4, Round(
        Reader.GetMetaArrayNumber('tokenizer.ggml.token_type', 1)));
    finally
      Reader.Free;
    end;
    Saved.LoadFromGGUF(SavedPath);
    AssertEquals('reloaded skip-special decode', '<think>',
      Saved.Decode([0, 1], true));
  finally
    Saved.Free;
    Gguf.Free;
    DeleteFile(GGUFPath);
    DeleteFile(SavedPath);
  end;
end;

// Token-healing follow-up (a): byte-level-BPE vocab prefix scan. The tiny
// GPT-2 byte-level fixture holds 'he'(257),'hells'(289) and 'Ġhe'(372).
// PrefixScanVocab('he') must return EXACTLY {257,289}; ' he' (leading
// space) only matches after the space->U+0120('Ġ') byte-alphabet mapping,
// so it must return {372} and NOT match the bare 'he' tokens. The
// surface-mapping helper FragmentToSurface is checked directly too.
procedure TTestNeuralHFTokenizer.TestByteLevelHealingPrefixScan;
var
  Tok: TNeuralHFTokenizer;
  Ids: TNeuralIntegerArray;

  function SetHas(const A: TNeuralIntegerArray; Id: integer): boolean;
  var K: integer;
  begin
    Result := false;
    for K := 0 to High(A) do if A[K] = Id then Exit(true);
  end;

begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    AssertTrue('fixture is byte-level', Tok.IsByteLevel);

    // 'he' -> exactly {257,289}.
    Ids := Tok.PrefixScanVocab('he');
    AssertEquals('he prefix scan count', 2, Length(Ids));
    AssertTrue('he scan has 257 (he)', SetHas(Ids, 257));
    AssertTrue('he scan has 289 (hells)', SetHas(Ids, 289));
    // Every returned id must really extend the fragment in surface space.
    AssertTrue('he scan id 257 starts with surface',
      Copy(Tok.IdToToken(Ids[0]), 1, 2) = Tok.FragmentToSurface('he'));

    // ' he' (leading space) only matches via the byte alphabet: space byte
    // 0x20 maps to U+0120 'Ġ' (a multi-byte UTF-8 surface), so the scan
    // must return {372} ('Ġhe') and NOT the bare 'he'/'hells' tokens.
    AssertEquals('space surface is metaspace-Ġ', #$C4#$A0 + 'he',
      Tok.FragmentToSurface(' he'));
    Ids := Tok.PrefixScanVocab(' he');
    AssertEquals(' he prefix scan count', 1, Length(Ids));
    AssertTrue(' he scan has 372 (Ġhe)', SetHas(Ids, 372));
    AssertTrue(' he scan excludes bare he(257)', not SetHas(Ids, 257));

    // Empty fragment -> empty result.
    AssertEquals('empty fragment scan empty', 0,
      Length(Tok.PrefixScanVocab('')));
  finally
    Tok.Free;
  end;
end;

// Token-healing follow-up (b): guidance-style multi-token rollback over the
// byte-level-BPE tokenizer. The prompt ends in the two ids 'Ġse'(270) and
// 'as'(272). Single-token rollback drops only 'as' (surface 'as'); the only
// vocab entry with that prefix is 'as' itself (no STRICT extension), so v1
// healing is provably a no-op -> PrepareTokenHealing returns nil. A 2-token
// rollback rebuilds the fragment ' seas' (surface 'Ġseas'), which IS
// strictly extended by 'Ġseashells'(316) -> healing applies, allows exactly
// {291('Ġseas'),316('Ġseashells')}, trims PromptLen by 2 and reports the
// first dropped id (270).
procedure TTestNeuralHFTokenizer.TestByteLevelHealingMultiTokenRollback;
var
  Tok: TNeuralHFTokenizer;
  Toks: TNeuralIntegerArray;
  C: TNNetTokenHealingConstraint;
  PromptLen, Dropped: integer;
begin
  Tok := TNeuralHFTokenizer.Create();
  C := nil;
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_bytelevel_tokenizer.json'));
    // Prompt: a leading id then 'Ġse','as' as the trailing boundary.
    SetLength(Toks, 3);
    Toks[0] := 327;  // 'The'
    Toks[1] := 270;  // 'Ġse'
    Toks[2] := 272;  // 'as'

    // Default single-token rollback: 'as' has no strict extension -> skipped.
    PromptLen := 3;
    C := PrepareTokenHealing(Tok, Toks, PromptLen, Dropped);
    AssertTrue('single-token rollback is a no-op here', C = nil);
    AssertEquals('single-token leaves PromptLen', 3, PromptLen);

    // Two-token rollback heals the spanned boundary.
    PromptLen := 3;
    C := PrepareTokenHealing(Tok, Toks, PromptLen, Dropped, 2);
    AssertTrue('two-token rollback heals', C <> nil);
    AssertEquals('PromptLen trimmed by two', 1, PromptLen);
    AssertEquals('first dropped id is Ġse(270)', 270, Dropped);
    AssertTrue('allows Ġseas(291)', C.TokenAllowed(291));
    AssertTrue('allows Ġseashells(316)', C.TokenAllowed(316));
    AssertTrue('disallows unrelated dog(311)', not C.TokenAllowed(311));
    AssertTrue('disallows bare as(272)', not C.TokenAllowed(272));
  finally
    C.Free;
    Tok.Free;
  end;
end;

{ ---------------------------------------------------------------- }
{ TTestNeuralChat                                                   }
{ ---------------------------------------------------------------- }

function TTestNeuralChat.FixturePath(const FileName: string): string;
begin
  Result := 'fixtures' + DirectorySeparator + FileName;
  if not FileExists(Result) then
    Result := 'tests' + DirectorySeparator + 'fixtures' + DirectorySeparator +
      FileName;
  if not FileExists(Result) then
    Fail('Fixture not found: ' + FileName +
      ' (run python3 tools/chat_template_fixture.py from the repo root).');
end;

// Renders every pinned conversation of FormatName with ApplyChatTemplate
// and asserts byte-exact parity with the Jinja ground truth (or that the
// pinned raise cases raise ENeuralChatError).
procedure TTestNeuralChat.RunChatBattery(const FormatName: string);
var
  Root: TJSONData;
  Group, CaseObj, MsgObj: TJSONObject;
  Cases, MsgArr: TJSONArray;
  Messages: TChatMessages;
  ChatFormat: TNeuralChatFormat;
  Effort: TChatReasoningEffort;
  CaseCnt, MsgCnt: integer;
  Context, Rendered: string;
  Raised: boolean;
begin
  ChatFormat := ChatFormatFromName(FormatName);
  AssertTrue('format name recognized: ' + FormatName,
    ChatFormat <> cfUnknown);
  // Raw-bytes load: chat content and the expected rendered output carry
  // non-ASCII bytes (DeepSeek U+FF5C / U+2581, etc.).
  Root := LoadFixtureJSON(FixturePath('chat_template_cases.json'));
  try
    Group := TJSONObject(Root).Objects[FormatName];
    Cases := Group.Arrays['cases'];
    AssertTrue(FormatName + ': no cases pinned', Cases.Count >= 5);
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      CaseObj := Cases.Objects[CaseCnt];
      Context := FormatName + ' case ' + IntToStr(CaseCnt);
      MsgArr := CaseObj.Arrays['messages'];
      SetLength(Messages, MsgArr.Count);
      for MsgCnt := 0 to MsgArr.Count - 1 do
      begin
        MsgObj := MsgArr.Objects[MsgCnt];
        Messages[MsgCnt] := ChatMessage(MsgObj.Get('role', ''),
          MsgObj.Get('content', ''));
      end;
      // Cases without a pinned reasoning_effort are the template default.
      AssertTrue(Context + ': reasoning effort name',
        ReasoningEffortFromName(CaseObj.Get('reasoning_effort', 'xhigh'),
          Effort));
      if CaseObj.Get('raises', false) then
      begin
        Raised := false;
        try
          ApplyChatTemplate(ChatFormat, Messages, ChatTemplateOptions(
            CaseObj.Get('add_generation_prompt', true),
            {ContinueFinalMessage=}false, Effort));
        except
          on E: ENeuralChatError do Raised := true;
        end;
        AssertTrue(Context + ': must raise ENeuralChatError', Raised);
      end
      else
      begin
        Rendered := ApplyChatTemplate(ChatFormat, Messages,
          ChatTemplateOptions(CaseObj.Get('add_generation_prompt', true),
            {ContinueFinalMessage=}false, Effort));
        AssertEquals(Context, CaseObj.Get('expected', ''), Rendered);
      end;
    end;
  finally
    Root.Free;
  end;
end;

procedure TTestNeuralChat.TestChatMLParityWithJinja;
begin
  RunChatBattery('chatml');
end;

procedure TTestNeuralChat.TestLlama2ParityWithJinja;
begin
  RunChatBattery('llama2');
end;

procedure TTestNeuralChat.TestLlama3ParityWithJinja;
begin
  RunChatBattery('llama3');
end;

procedure TTestNeuralChat.TestZephyrParityWithJinja;
begin
  RunChatBattery('zephyr');
end;

procedure TTestNeuralChat.TestGemmaParityWithJinja;
begin
  RunChatBattery('gemma');
end;

procedure TTestNeuralChat.TestPhi3ParityWithJinja;
begin
  RunChatBattery('phi3');
end;

procedure TTestNeuralChat.TestMistralParityWithJinja;
begin
  RunChatBattery('mistral');
end;

procedure TTestNeuralChat.TestDeepSeekParityWithJinja;
begin
  RunChatBattery('deepseek');
end;

// Qwen3.5/Qwen3.6: ChatML framing with |trim'ed contents, the '<think>\n'
// generation-prompt suffix and assistant-history think-stripping, pinned
// byte for byte against the authentic Qwen3.6 chat_template.jinja render
// (incl. the extra think-handling cases the generator appends).
procedure TTestNeuralChat.TestQwen3_5ParityWithJinja;
begin
  RunChatBattery('qwen3_5');
end;

// Qwen3.8: the Qwen3.6 frame plus the reasoning-effort system header, an
// EMPTY <think> block on every assistant turn and no content-side <think>
// split, pinned byte for byte against the authentic Qwen3.8-27B
// chat_template.jinja render.
procedure TTestNeuralChat.TestQwen3_8ParityWithJinja;
begin
  RunChatBattery('qwen3_8');
end;

procedure TTestNeuralChat.TestPhi4MiniParityWithJinja;
begin
  RunChatBattery('phi4mini');
end;

// DetectChatFormat fingerprints the DeepSeek begin-of-sentence token (the
// fullwidth pipe U+FF5C + block U+2581) and tells the no-newline Phi-4-mini
// ChatML apart from the newline-tagged cfPhi3.
procedure TTestNeuralChat.TestDetectDeepSeekAndPhi4Mini;
const
  // Authentic published chat_template strings (delimiter substrings).
  DeepSeekTpl =
    '{{ bos_token }}{% for message in messages %}'
    + '{% if message[''role''] == ''user'' %}'
    + '{{ ''User: '' + message[''content''] }}'
    + '{% elif message[''role''] == ''assistant'' %}'
    + '{{ ''Assistant: '' + message[''content''] + eos_token }}{% endif %}'
    + '{% endfor %}'
    // bos_token resolves to the DeepSeek begin-of-sentence token: the
    // fullwidth pipe U+FF5C ($EF$BD$9C) and the one-eighth block U+2581
    // ($E2$96$81), which is what DetectChatFormat fingerprints on.
    + '<' + #$EF#$BD#$9C + 'begin' + #$E2#$96#$81 + 'of' + #$E2#$96#$81
    + 'sentence' + #$EF#$BD#$9C + '>';
  Phi4MiniTpl =
    '{% for message in messages %}'
    + '{% if message[''role''] == ''system'' %}'
    + '{{''<|system|>'' + message[''content''] + ''<|end|>''}}'
    + '{% elif message[''role''] == ''user'' %}'
    + '{{''<|user|>'' + message[''content''] + ''<|end|>''}}'
    + '{% elif message[''role''] == ''assistant'' %}'
    + '{{''<|assistant|>'' + message[''content''] + ''<|end|>''}}'
    + '{% endif %}{% endfor %}'
    + '{% if add_generation_prompt %}{{''<|assistant|>''}}{% endif %}';
begin
  AssertTrue('deepseek template detected',
    DetectChatFormat(DeepSeekTpl) = cfDeepSeek);
  AssertTrue('phi4mini template detected',
    DetectChatFormat(Phi4MiniTpl) = cfPhi4Mini);
  // The phi4mini fingerprint must NOT swallow the newline-tagged cfPhi3.
  AssertTrue('phi3 newline-tagged stays cfPhi3',
    DetectChatFormat('{{''<|user|>' + #10 + ''' + content + ''<|end|>''}}')
      = cfPhi3);
  // Phi-3-mini-4k-instruct before July 2024 (and its .gguf files) appends
  // the newline as a separate literal.
  AssertTrue('phi3 newline as a separate literal stays cfPhi3',
    DetectChatFormat('{{''<|user|>'' + ''' + #10 + ''' + message[''content''] ' +
      '+ ''<|end|>''}}') = cfPhi3);
end;

// chat_template.jinja sibling fallback: when tokenizer_config.json lacks a
// chat_template field, the template is read from chat_template.jinja in the
// same directory and the SAME fingerprint detection runs on it.
procedure TTestNeuralChat.TestLoadChatTemplateFromSiblingJinja;
var
  Dir, ConfigFile, JinjaFile, Template: string;
  SL: TStringList;
begin
  Dir := GetTempDir(true) + 'chat_jinja_sibling' + DirectorySeparator;
  ForceDirectories(Dir);
  ConfigFile := Dir + 'tokenizer_config.json';
  JinjaFile := Dir + 'chat_template.jinja';
  SL := TStringList.Create();
  try
    // tokenizer_config.json WITHOUT a chat_template field.
    SL.Text := '{"eos_token": "<|im_end|>", "bos_token": "<s>"}';
    SL.SaveToFile(ConfigFile);
    // sibling chat_template.jinja with a known (ChatML) template.
    SL.Text := '{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}';
    SL.SaveToFile(JinjaFile);

    Template := LoadChatTemplateString(ConfigFile);
    AssertTrue('sibling .jinja read', Pos('<|im_start|>', Template) > 0);
    AssertTrue('sibling .jinja detected as chatml',
      DetectChatFormatFromConfigFile(ConfigFile) = cfChatML);

    // When tokenizer_config.json HAS a chat_template, it wins over the
    // sibling .jinja (no fallback).
    SL.Text := '{"chat_template": "x<start_of_turn>y"}';
    SL.SaveToFile(ConfigFile);
    AssertEquals('embedded chat_template wins over sibling',
      'x<start_of_turn>y', LoadChatTemplateString(ConfigFile));

    DeleteFile(JinjaFile);
    DeleteFile(ConfigFile);
    // No chat_template anywhere -> empty / cfUnknown.
    SL.Text := '{"eos_token": "</s>"}';
    SL.SaveToFile(ConfigFile);
    AssertEquals('no template anywhere -> empty',
      '', LoadChatTemplateString(ConfigFile));
  finally
    SL.Free;
    DeleteFile(JinjaFile);
    DeleteFile(ConfigFile);
    RemoveDir(Dir);
  end;
end;

// DetectChatFormat must recognize each AUTHENTIC published template
// string (pinned in the fixture next to its cases) as its own format --
// this is the auto-detection path for tokenizer_config.json templates.
procedure TTestNeuralChat.TestDetectFormatOnAuthenticTemplates;
var
  Root: TJSONData;
  RootObj: TJSONObject;
  Cnt: integer;
  FormatName, Template, Qwen35Template: string;
begin
  Qwen35Template := '';
  // Raw-bytes load: some authentic templates embed non-ASCII bytes
  // (e.g. DeepSeek U+FF5C / U+2581) that drive format detection.
  Root := LoadFixtureJSON(FixturePath('chat_template_cases.json'));
  try
    RootObj := TJSONObject(Root);
    AssertTrue('formats pinned', RootObj.Count >= 7);
    for Cnt := 0 to RootObj.Count - 1 do
    begin
      FormatName := RootObj.Names[Cnt];
      Template := RootObj.Objects[FormatName].Get('template', '');
      AssertTrue(FormatName + ': template pinned', Template <> '');
      AssertEquals('detect ' + FormatName, FormatName,
        ChatFormatName(DetectChatFormat(Template)));
      if FormatName = 'qwen3_5' then Qwen35Template := Template;
    end;
  finally
    Root.Free;
  end;
  // The Qwen/Qwen3.5-0.8B release template has the same history line
  // without the 'preserve_thinking' clause.
  Qwen35Template := StringReplace(Qwen35Template,
    '(preserve_thinking is defined and preserve_thinking is true) or ' +
    '(loop.index0 > ns.last_query_index)', 'loop.index0 > ns.last_query_index',
    []);
  AssertTrue('qwen3_5 template without preserve_thinking built',
    (Qwen35Template <> '') and (Pos('preserve_thinking', Qwen35Template) = 0));
  AssertEquals('detect qwen3_5 without preserve_thinking', 'qwen3_5',
    ChatFormatName(DetectChatFormat(Qwen35Template)));
  AssertTrue('garbage detects as unknown',
    DetectChatFormat('hello world') = cfUnknown);
end;

// cfGemma4 against the google/medgemma-2-E4B-it chat_template.jinja rendered
// by transformers (render_jinja_template, enable_thinking default false).
procedure TTestNeuralChat.TestRenderGemma4;
var
  M: TChatMessages;
begin
  AssertTrue('detected by <|turn>', DetectChatFormat(
    '{{- bos_token -}}{{- ''<|turn>system\n'' -}}') = cfGemma4);
  SetLength(M, 2);
  M[0] := ChatMessage('system', '  You are a doctor. ');
  M[1] := ChatMessage('user', ' Hi' + #10);
  AssertEquals('system + user + generation prompt',
    '<bos><|turn>system'#10'You are a doctor.<turn|>'#10 +
    '<|turn>user'#10'Hi<turn|>'#10'<|turn>model'#10,
    ApplyChatTemplate(cfGemma4, M, true));
  SetLength(M, 3);
  M[0] := ChatMessage('user', 'Q1');
  M[1] := ChatMessage('assistant', '<|channel>thought'#10'hmm<channel|> A1 ');
  M[2] := ChatMessage('user', 'Q2');
  AssertEquals('thinking stripped from model history',
    '<bos><|turn>user'#10'Q1<turn|>'#10'<|turn>model'#10'A1<turn|>'#10 +
    '<|turn>user'#10'Q2<turn|>'#10'<|turn>model'#10,
    ApplyChatTemplate(cfGemma4, M, true));
  M[0] := ChatMessage('user', 'Q');
  M[1] := ChatMessage('assistant', 'A');
  M[2] := ChatMessage('assistant', 'B');
  AssertEquals('consecutive assistant messages share one model turn',
    '<bos><|turn>user'#10'Q<turn|>'#10'<|turn>model'#10'AB<turn|>'#10,
    ApplyChatTemplate(cfGemma4, M, false));
  SetLength(M, 0);
  AssertEquals('empty conversation', '<bos><|turn>model'#10,
    ApplyChatTemplate(cfGemma4, M, true));
  // enable_thinking=True (same template and renderer, transformers'
  // trim_blocks/lstrip_blocks): '<|think|>' opens the system turn, which
  // exists even without a system message. reDefault is the HF default, off.
  SetLength(M, 1);
  M[0] := ChatMessage('user', 'Hi there');
  AssertEquals('thinking on, no system message',
    '<bos><|turn>system'#10'<|think|>'#10'<turn|>'#10 +
    '<|turn>user'#10'Hi there<turn|>'#10'<|turn>model'#10,
    ApplyChatTemplate(cfGemma4, M,
      ChatTemplateOptions(true, false, reXHigh)));
  AssertEquals('reLow thinks like reXHigh',
    ApplyChatTemplate(cfGemma4, M, ChatTemplateOptions(true, false, reXHigh)),
    ApplyChatTemplate(cfGemma4, M, ChatTemplateOptions(true, false, reLow)));
  AssertEquals('default effort: no thinking',
    '<bos><|turn>user'#10'Hi there<turn|>'#10'<|turn>model'#10,
    ApplyChatTemplate(cfGemma4, M, ChatTemplateOptions(true, false)));
  AssertEquals('reOff: no thinking',
    ApplyChatTemplate(cfGemma4, M, ChatTemplateOptions(true, false)),
    ApplyChatTemplate(cfGemma4, M, ChatTemplateOptions(true, false, reOff)));
  SetLength(M, 2);
  M[0] := ChatMessage('system', '  Be brief.  ');
  M[1] := ChatMessage('user', 'Hi');
  AssertEquals('thinking on, system message after <|think|>',
    '<bos><|turn>system'#10'<|think|>'#10'Be brief.<turn|>'#10 +
    '<|turn>user'#10'Hi<turn|>'#10'<|turn>model'#10,
    ApplyChatTemplate(cfGemma4, M,
      ChatTemplateOptions(true, false, reMedium)));
  SetLength(M, 3);
  M[0] := ChatMessage('user', '2+2?');
  M[1] := ChatMessage('assistant',
    '<|channel>thought'#10'add them<channel|>4');
  M[2] := ChatMessage('user', 'and 3+3?');
  AssertEquals('thinking on, earlier thought stripped',
    '<bos><|turn>system'#10'<|think|>'#10'<turn|>'#10 +
    '<|turn>user'#10'2+2?<turn|>'#10'<|turn>model'#10'4<turn|>'#10 +
    '<|turn>user'#10'and 3+3?<turn|>'#10'<|turn>model'#10,
    ApplyChatTemplate(cfGemma4, M,
      ChatTemplateOptions(true, false, reXHigh)));
  AssertTrue('Gemma 4 has a reasoning control',
    FormatHasReasoningControl(cfGemma4));
  AssertTrue('reDefault resolves per format',
    (ResolveReasoningEffort(cfGemma4, reDefault) = reOff) and
    (ResolveReasoningEffort(cfQwen3_8, reDefault) = reXHigh) and
    (ResolveReasoningEffort(cfGemma4, reMedium) = reMedium));
end;

procedure TTestNeuralChat.TestFormatNameRoundTrip;
var
  ChatFormat: TNeuralChatFormat;
begin
  for ChatFormat := cfChatML to cfGemma4 do
    AssertTrue('round trip ' + ChatFormatName(ChatFormat),
      ChatFormatFromName(ChatFormatName(ChatFormat)) = ChatFormat);
  AssertTrue('unknown name', ChatFormatFromName('vicuna') = cfUnknown);
end;

// The rendered template embeds <s>/</s> as TEXT; the metaspace fixture
// tokenizer must map them to single added-token ids (1 and 2) -- the
// HF-fast behavior EncodeChat relies on.
procedure TTestNeuralChat.TestEncodeChatLlama2SpecialTokens;
var
  Tok: TNeuralHFTokenizer;
  Ids: TNeuralIntegerArray;
  Direct: TNeuralIntegerArray;
  Messages: TChatMessages;
  Cnt, EosCount: integer;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_metaspace_tokenizer.json'));
    SetLength(Messages, 2);
    Messages[0] := ChatMessage('user', 'hello');
    Messages[1] := ChatMessage('assistant', 'the cat');
    Ids := EncodeChat(Tok, cfLlama2, Messages, true);
    AssertTrue('ids produced', Length(Ids) > 2);
    AssertEquals('first id is BOS (<s> matched as one added token)',
      Tok.BosId, Ids[0]);
    EosCount := 0;
    for Cnt := 0 to High(Ids) do
      if Ids[Cnt] = Tok.EosId then Inc(EosCount);
    AssertEquals('one EOS for the closed assistant turn', 1, EosCount);
    // EncodeChat is exactly template -> Encode
    Direct := Tok.Encode(ApplyChatTemplate(cfLlama2, Messages, true));
    AssertEquals('same id count as direct Encode',
      Length(Direct), Length(Ids));
    for Cnt := 0 to High(Ids) do
      AssertEquals('id[' + IntToStr(Cnt) + ']', Direct[Cnt], Ids[Cnt]);
  finally
    Tok.Free;
  end;
end;

// ChatML control tokens are matched through the added-tokens mechanism:
// the Qwen2-style fixture has <|im_end|> as added token id 1, so a single
// user turn + generation prompt must contain id 1 exactly once.
procedure TTestNeuralChat.TestEncodeChatChatMLAddedToken;
var
  Tok: TNeuralHFTokenizer;
  Ids: TNeuralIntegerArray;
  Messages: TChatMessages;
  Cnt, ImEndId, ImEndCount: integer;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_split_qwen2_tokenizer.json'));
    ImEndId := Tok.TokenToId('<|im_end|>');
    AssertEquals('<|im_end|> is an added token', 1, ImEndId);
    SetLength(Messages, 1);
    Messages[0] := ChatMessage('user', 'the cat');
    Ids := EncodeChat(Tok, cfChatML, Messages, true);
    ImEndCount := 0;
    for Cnt := 0 to High(Ids) do
      if Ids[Cnt] = ImEndId then Inc(ImEndCount);
    AssertEquals('exactly one <|im_end|> id', 1, ImEndCount);
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralChat.CheckPlainTextContent(Tok: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat; const Control: string);
var
  Messages, Harmless: TChatMessages;
  Options: TChatTemplateOptions;
  Rendered, Name: string;
  Ids, Again, Prefix, Direct: TNeuralIntegerArray;
  ControlId, Cnt: integer;

  function CountId(const Within: TNeuralIntegerArray): integer;
  var
    IdPos: integer;
  begin
    Result := 0;
    for IdPos := 0 to High(Within) do
      if Within[IdPos] = ControlId then Inc(Result);
  end;

begin
  Name := ChatFormatName(ChatFormat) + ' ' + Control + ': ';
  Direct := Tok.Encode(Control);
  AssertEquals(Name + 'one control token', 1, Length(Direct));
  ControlId := Direct[0];
  SetLength(Messages, 3);
  Messages[0] := ChatMessage('user', 'the ' + Control + ' cat');
  Messages[1] := ChatMessage('assistant', Control + 'the dog');
  Messages[2] := ChatMessage('user', 'the cat' + Control);
  Harmless := Copy(Messages);
  for Cnt := 0 to High(Harmless) do
    Harmless[Cnt].Content := StringReplace(Harmless[Cnt].Content, Control, '',
      [rfReplaceAll]);
  Options := ChatTemplateOptions();
  Rendered := ApplyChatTemplate(ChatFormat, Messages, Options);
  Ids := EncodeChat(Tok, ChatFormat, Messages, Options);
  Direct := Tok.Encode(Rendered);
  AssertEquals(Name + 'off: id count', Length(Direct), Length(Ids));
  for Cnt := 0 to High(Ids) do
    AssertEquals(Name + 'off: id', Direct[Cnt], Ids[Cnt]);

  Options.PlainTextContent := true;
  Direct := EncodeChat(Tok, ChatFormat, Harmless, Options);
  Again := EncodeChat(Tok, ChatFormat, Harmless, ChatTemplateOptions());
  AssertEquals(Name + 'harmless contents: id count', Length(Again),
    Length(Direct));
  for Cnt := 0 to High(Direct) do
    AssertEquals(Name + 'harmless contents: id', Again[Cnt], Direct[Cnt]);
  AssertTrue(Name + 'the markup is a control token', CountId(Direct) > 0);
  Ids := EncodeChat(Tok, ChatFormat, Messages, Options);
  AssertEquals(Name + 'on: only the markup is a control token',
    CountId(Direct), CountId(Ids));
  AssertTrue(Name + 'more than one piece each',
    Length(Ids) >= Length(Direct) + 2 * Length(Messages));

  // The next step of a session starts with the ids of this one.
  Again := EncodeChat(Tok, ChatFormat, Messages, Options);
  AssertEquals(Name + 'stable token count', Length(Ids), Length(Again));
  Options.AddGenerationPrompt := false;
  Prefix := EncodeChat(Tok, ChatFormat, Messages[0..0], Options);
  for Cnt := 0 to High(Prefix) do
    AssertEquals(Name + 'message prefix id', Prefix[Cnt], Ids[Cnt]);

  Ids := Tok.EncodeWithPlainSpans(Messages[0].Content,
    [ChatSpan(1, Length(Messages[0].Content))], []);
  AssertEquals(Name + 'decodes to the text', Messages[0].Content,
    Tok.Decode(Ids));
end;

procedure TTestNeuralChat.TestPlainTextContentChatML;
var
  Tok: TNeuralHFTokenizer;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_split_qwen2_tokenizer.json'));
    CheckPlainTextContent(Tok, cfChatML, '<|im_end|>');
    // Not flagged special, but a mark of the template.
    Tok.AddToken('<|im_start|>');
    CheckPlainTextContent(Tok, cfChatML, '<|im_start|>');
    CheckPlainTextContent(Tok, cfQwen, '<|im_start|>');
    AssertEquals('every mark is a control token', '',
      OrdinaryTextMarkup(Tok, cfChatML));
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralChat.TestPlainTextContentLlama2;
var
  Tok: TNeuralHFTokenizer;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_metaspace_tokenizer.json'));
    CheckPlainTextContent(Tok, cfLlama2, '</s>');
    CheckPlainTextContent(Tok, cfLlama2, '<s>');
    CheckPlainTextContent(Tok, cfMistral, '</s>');
    CheckPlainTextContent(Tok, cfZephyr, '</s>');
    AssertEquals('marks without a control token', '[INST] [/INST]',
      OrdinaryTextMarkup(Tok, cfMistral));
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralChat.TestPlainTextContentQwen35;
var
  Tok: TNeuralHFTokenizer;
  Messages: TChatMessages;
  Ids: TNeuralIntegerArray;
  ImagePadId, Cnt: integer;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_qwen3_5_vl_tokenizer.json'));
    CheckPlainTextContent(Tok, cfQwen3_5, '<|im_start|>');
    CheckPlainTextContent(Tok, cfQwen3_8, '<|im_end|>');
    ImagePadId := Tok.Encode('<|image_pad|>')[0];
    SetLength(Messages, 1);
    Messages[0] := ChatMessage('user', 'the <|image_pad|> cat');
    Ids := EncodeChat(Tok, cfQwen3_5, Messages, ChatTemplateOptions(true,
      false, reDefault, {PlainTextContent=}true));
    for Cnt := 0 to High(Ids) do
      AssertTrue('no image placeholder', Ids[Cnt] <> ImagePadId);
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralChat.TestPlainTextContentUnigram;
var
  Tok: TNeuralHFTokenizer;
  Text: string;
  Ids: TNeuralIntegerArray;
  Cnt: integer;
begin
  Text := 'the</s> cat';
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_spm_bytefallback.model'));
    AssertTrue('Unigram fixture', Tok.IsUnigram);
    Ids := Tok.EncodeWithPlainSpans(Text, [ChatSpan(1, Length(Text))], []);
    for Cnt := 0 to High(Ids) do
      AssertTrue('no control token', Ids[Cnt] <> Tok.EosId);
    AssertEquals('decodes to the text', Text, Tok.Decode(Ids));
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralChat.TestPlainTextContentMergedControlPiece;
var
  Tok: TNeuralHFTokenizer;
  ControlId, Cnt: integer;
  Ids: TNeuralIntegerArray;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_metaspace_tokenizer.json'));
    // A control piece that the merges of the vocabulary spell.
    ControlId := Tok.AddSpecialToken('seash');
    AssertEquals('matched', ControlId, Tok.Encode('seash')[0]);
    Ids := Tok.EncodeWithPlainSpans('seash', [ChatSpan(1, 5)], []);
    for Cnt := 0 to High(Ids) do
      AssertTrue('not merged into the control piece', Ids[Cnt] <> ControlId);
    AssertEquals('decodes to the text', 'seash', Tok.Decode(Ids));
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralChat.TestPlainTextContentAllFormats;
var
  Tok: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat;
  Messages: TChatMessages;
  Options: TChatTemplateOptions;
  Ids: TNeuralIntegerArray;
  ProbeId, Cnt: integer;
begin
  SetLength(Messages, 3);
  Messages[0] := ChatMessage('user', 'the <|probe|> cat');
  Messages[1] := ChatMessage('assistant', '<|probe|>');
  Messages[2] := ChatMessage('user', 'the dog <|probe|>');
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_split_qwen2_tokenizer.json'));
    ProbeId := Tok.AddToken('<|probe|>');
    for ChatFormat := Succ(cfUnknown) to High(TNeuralChatFormat) do
    begin
      Options := ChatTemplateOptions();
      // A token that is neither special nor a mark of the template is text.
      Options.PlainTextContent := true;
      Ids := EncodeChat(Tok, ChatFormat, Messages, Options);
      Cnt := 0;
      while (Cnt <= High(Ids)) and (Ids[Cnt] <> ProbeId) do Inc(Cnt);
      AssertTrue(ChatFormatName(ChatFormat) + ' keeps other added tokens',
        Cnt <= High(Ids));
    end;
  finally
    Tok.Free;
  end;
  for Cnt := 0 to High(Messages) do
    Messages[Cnt].Content := StringReplace(Messages[Cnt].Content, '<|probe|>',
      '<|endoftext|>', []);
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_split_qwen2_tokenizer.json'));
    ProbeId := Tok.TokenToId('<|endoftext|>');
    for ChatFormat := Succ(cfUnknown) to High(TNeuralChatFormat) do
    begin
      Ids := EncodeChat(Tok, ChatFormat, Messages, Options);
      for Cnt := 0 to High(Ids) do
        AssertTrue(ChatFormatName(ChatFormat) + ' content is text',
          Ids[Cnt] <> ProbeId);
    end;
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralChat.TestPlainTextContentLeadingTokens;
const
  csMarker = '<|picture|>';
var
  Tok: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat;
  Messages, InContent: TChatMessages;
  Options: TChatTemplateOptions;
  Ids, Expected: TNeuralIntegerArray;
  MarkerId: integer;

  function MarkerCount(): integer;
  var
    Id: integer;
  begin
    Result := 0;
    for Id in Ids do
      if Id = MarkerId then Inc(Result);
  end;

  procedure CheckSameIds(const What: string; Count: integer);
  var
    IdPos: integer;
  begin
    for IdPos := 0 to Count - 1 do
      AssertEquals(ChatFormatName(ChatFormat) + What + IntToStr(IdPos),
        Expected[IdPos], Ids[IdPos]);
  end;

begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_split_qwen2_tokenizer.json'));
    MarkerId := Tok.AddToken(csMarker); // not flagged special
    for ChatFormat := Succ(cfUnknown) to High(TNeuralChatFormat) do
    begin
      Messages := [ChatMessage('user', '  the cat '),
        ChatMessage('assistant', 'the dog'), ChatMessage('user', 'the cat')];
      if not (ChatFormat in [cfGemma, cfMistral]) then
        Messages := Concat([ChatMessage('system', 'the')], Messages);
      InContent := Copy(Messages);
      InContent[High(Messages) - 2].Content := csMarker + csMarker +
        Messages[High(Messages) - 2].Content;
      InContent[High(Messages)].Content := csMarker + 'the cat';
      Messages[High(Messages) - 2].LeadingTokens := [csMarker, csMarker];
      Messages[High(Messages)].LeadingTokens := [csMarker];
      Options := ChatTemplateOptions();
      Expected := EncodeChat(Tok, ChatFormat, InContent, Options);
      Ids := EncodeChat(Tok, ChatFormat, Messages, Options);
      AssertEquals('off: id count', Length(Expected), Length(Ids));
      CheckSameIds(' off: id ', Length(Ids));
      Options.PlainTextContent := true;
      Ids := EncodeChat(Tok, ChatFormat, Messages, Options);
      AssertEquals('on: id count', Length(Expected), Length(Ids));
      CheckSameIds(' on: id ', Length(Ids));

      Messages[High(Messages)].Content := 'the ' + csMarker + ' cat';
      Messages[High(Messages) - 1].Content := csMarker;
      Ids := EncodeChat(Tok, ChatFormat, Messages, Options);
      AssertEquals(ChatFormatName(ChatFormat) + ' markers', 3, MarkerCount());
      AssertEquals('Jinja', csMarker + csMarker + '  the cat |' + csMarker +
        '|' + csMarker + 'the ' + csMarker + ' cat|', RenderChatTemplate(
        '{% for m in messages %}{{ m[''content''] }}|{% endfor %}',
        Messages[High(Messages) - 2..High(Messages)], false));
      // The prefix that a chat engine matches its cache with.
      if ChatFormat = cfPhi3 then continue; // ends in <|endoftext|>
      Expected := EncodeChat(Tok, ChatFormat,
        Messages[0..High(Messages) - 2], ChatTemplateOptions(false, false,
        reDefault, {PlainTextContent=}true));
      CheckSameIds(' prefix id ', Length(Expected));
    end;
  finally
    Tok.Free;
  end;
end;

procedure TTestNeuralChat.TestInstructedChatMessages;
var
  ChatFormat: TNeuralChatFormat;
  Rendered: string;
begin
  // Every format renders the instructions before the text, none refuses them.
  for ChatFormat := Succ(cfUnknown) to High(TNeuralChatFormat) do
  begin
    Rendered := ApplyChatTemplate(ChatFormat, InstructedChatMessages(ChatFormat,
      'Read it.', 'The cat.'), true);
    AssertTrue(ChatFormatName(ChatFormat) + ': ' + Rendered,
      (Pos('Read it.', Rendered) > 0) and
      (Pos('The cat.', Rendered) > Pos('Read it.', Rendered)));
  end;
end;

procedure TTestNeuralChat.TestPlainTextContentEveryMark;
var
  Tok, NoTokens: TNeuralHFTokenizer;
  ChatFormat: TNeuralChatFormat;
  Marks: TStringArray;
  Mark, Name: string;
  MarkIds, Expected: TNeuralIntegerArray;
  ContinueFinal: boolean;

  // System (where the format has one), user and, unless ContinueFinal,
  // assistant message, with Text at both ends of the contents.
  function Encoded(const Text: string; Plain: boolean): TNeuralIntegerArray;
  var
    Messages: TChatMessages;
  begin
    Messages := nil;
    if not (ChatFormat in [cfGemma, cfMistral]) then
      Messages := [ChatMessage('system', StringOfChar(' ', 20) + Text +
        'the' + Text)];
    Messages := Concat(Messages, [ChatMessage('user', Text + 'cat' + Text)]);
    if not ContinueFinal then
      Messages := Concat(Messages, [ChatMessage('assistant', Text + 'the' +
        Text + '</think>' + Text + 'dog' + Text)]);
    Result := EncodeChat(Tok, ChatFormat, Messages, ChatTemplateOptions(true,
      ContinueFinal, reDefault, Plain));
  end;

  function OnlyMarks(const Ids: TNeuralIntegerArray): string;
  var
    Id, MarkId: integer;
  begin
    Result := '';
    for Id in Ids do
      for MarkId in MarkIds do
        if Id = MarkId then Result := Result + ' ' + IntToStr(Id);
  end;

  function AllIds(const Ids: TNeuralIntegerArray): string;
  var
    Id: integer;
  begin
    Result := '';
    for Id in Ids do Result := Result + ' ' + IntToStr(Id);
  end;

begin
  NoTokens := TNeuralHFTokenizer.Create();
  try
    for ChatFormat := Succ(cfUnknown) to High(TNeuralChatFormat) do
    begin
      Marks := OrdinaryTextMarkup(NoTokens, ChatFormat).Split([' ']);
      Tok := TNeuralHFTokenizer.Create();
      try
        Tok.LoadFromFile(FixturePath('tiny_bpe_split_qwen2_tokenizer.json'));
        MarkIds := nil;
        for Mark in Marks do
        begin
          if not Tok.HasAddedToken(Mark) then Tok.AddToken(Mark);
          MarkIds := Concat(MarkIds, [Tok.Encode(Mark)[0]]);
        end;
        for ContinueFinal := false to true do
        begin
          Name := ChatFormatName(ChatFormat) + ' continue ' +
            BoolToStr(ContinueFinal, true) + ' ';
          Expected := Encoded('', {Plain=}true);
          AssertTrue(Name + 'has marks', OnlyMarks(Expected) <> '');
          if ChatFormat <> cfQwen3_8 then // </think> is a mark in the content
            AssertEquals(Name + 'harmless contents keep their ids',
              AllIds(Encoded('', {Plain=}false)), AllIds(Expected));
          for Mark in Marks do
            AssertEquals(Name + Mark, OnlyMarks(Expected),
              OnlyMarks(Encoded(Mark, {Plain=}true)));
        end;
      finally
        Tok.Free;
      end;
    end;
  finally
    NoTokens.Free;
  end;
end;

// chat_template auto-detection from tokenizer_config.json: both the
// plain-string form and the newer list-of-named-templates form.
procedure TTestNeuralChat.TestLoadChatTemplateFromTokenizerConfig;
var
  TempFile, Template: string;
  SL: TStringList;
begin
  TempFile := GetTempDir(true) + 'chat_tokenizer_config.json';
  SL := TStringList.Create();
  try
    SL.Text := '{"eos_token": "<|im_end|>", "chat_template":'
      + ' "{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}"}';
    SL.SaveToFile(TempFile);
    Template := LoadChatTemplateString(TempFile);
    AssertTrue('template loaded', Pos('<|im_start|>', Template) > 0);
    AssertTrue('detected as chatml',
      DetectChatFormatFromConfigFile(TempFile) = cfChatML);

    SL.Text := '{"chat_template": [{"name": "tool_use", "template":'
      + ' "irrelevant"}, {"name": "default", "template":'
      + ' "x<start_of_turn>y"}]}';
    SL.SaveToFile(TempFile);
    AssertEquals('default entry of the list form wins',
      'x<start_of_turn>y', LoadChatTemplateString(TempFile));
    AssertTrue('list form detected as gemma',
      DetectChatFormatFromConfigFile(TempFile) = cfGemma);

    SL.Text := '{"eos_token": "</s>"}';
    SL.SaveToFile(TempFile);
    AssertEquals('no chat_template -> empty string',
      '', LoadChatTemplateString(TempFile));
    AssertTrue('no chat_template -> cfUnknown',
      DetectChatFormatFromConfigFile(TempFile) = cfUnknown);
  finally
    SL.Free;
    DeleteFile(TempFile);
  end;
end;

procedure TTestNeuralChat.TestUnknownFormatRaises;
var
  Messages: TChatMessages;
  Raised: boolean;
begin
  SetLength(Messages, 1);
  Messages[0] := ChatMessage('user', 'hi');
  Raised := false;
  try
    ApplyChatTemplate(cfUnknown, Messages, true);
  except
    on E: ENeuralChatError do Raised := true;
  end;
  AssertTrue('cfUnknown must raise ENeuralChatError', Raised);
end;

// ===================================================================
// Mini-Jinja interpreter (chat templates v2) parity battery.
// ===================================================================

// DeepSeek special tokens: fullwidth pipe U+FF5C + one-eighth block U+2581.
const
  csDsBos =
    '<' + #$EF#$BD#$9C + 'begin' + #$E2#$96#$81 + 'of' + #$E2#$96#$81 +
    'sentence' + #$EF#$BD#$9C + '>';
  csDsEos =
    '<' + #$EF#$BD#$9C + 'end' + #$E2#$96#$81 + 'of' + #$E2#$96#$81 +
    'sentence' + #$EF#$BD#$9C + '>';

// Feeds the AUTHENTIC published chat_template string (pinned in the fixture
// next to its cases) to RenderChatTemplate -- the mini-Jinja interpreter --
// and asserts byte-exact parity with the ground-truth output (and that the
// pinned raise cases raise EChatTemplateError, exactly where HF raises).
procedure TTestNeuralChat.RunInterpreterBattery(
  const FormatName, Bos, Eos: string);
var
  Root: TJSONData;
  Group, CaseObj, MsgObj: TJSONObject;
  Cases, MsgArr: TJSONArray;
  Messages: TChatMessages;
  Template, Context, Rendered: string;
  CaseCnt, MsgCnt: integer;
  Raised: boolean;
begin
  // Raw-bytes load so the DeepSeek non-ASCII bytes in 'expected' survive
  // verbatim (see fpjson trap notes / project memory).
  Root := LoadFixtureJSON(FixturePath('chat_template_cases.json'));
  try
    Group := TJSONObject(Root).Objects[FormatName];
    Template := Group.Get('template', '');
    AssertTrue(FormatName + ': template pinned', Template <> '');
    Cases := Group.Arrays['cases'];
    AssertTrue(FormatName + ': no cases pinned', Cases.Count >= 5);
    for CaseCnt := 0 to Cases.Count - 1 do
    begin
      CaseObj := Cases.Objects[CaseCnt];
      Context := 'interp ' + FormatName + ' case ' + IntToStr(CaseCnt);
      MsgArr := CaseObj.Arrays['messages'];
      SetLength(Messages, MsgArr.Count);
      for MsgCnt := 0 to MsgArr.Count - 1 do
      begin
        MsgObj := MsgArr.Objects[MsgCnt];
        Messages[MsgCnt] := ChatMessage(MsgObj.Get('role', ''),
          MsgObj.Get('content', ''));
      end;
      if CaseObj.Get('raises', false) then
      begin
        Raised := false;
        try
          RenderChatTemplate(Template, Messages,
            CaseObj.Get('add_generation_prompt', true), Bos, Eos);
        except
          on E: EChatTemplateError do Raised := true;
        end;
        AssertTrue(Context + ': must raise EChatTemplateError', Raised);
      end
      else
      begin
        Rendered := RenderChatTemplate(Template, Messages,
          CaseObj.Get('add_generation_prompt', true), Bos, Eos);
        AssertEquals(Context, CaseObj.Get('expected', ''), Rendered);
      end;
    end;
  finally
    Root.Free;
  end;
end;

procedure TTestNeuralChat.TestInterpreterChatMLParity;
begin
  RunInterpreterBattery('chatml', '', '');
end;

procedure TTestNeuralChat.TestInterpreterLlama3Parity;
begin
  RunInterpreterBattery('llama3', '<|begin_of_text|>', '');
end;

procedure TTestNeuralChat.TestInterpreterDeepSeekParity;
begin
  RunInterpreterBattery('deepseek', csDsBos, csDsEos);
end;

procedure TTestNeuralChat.TestInterpreterPhi4MiniParity;
begin
  RunInterpreterBattery('phi4mini', '', '');
end;

// zephyr's authentic template is littered with literal newlines between its
// block tags; only the implicit trim_blocks + lstrip_blocks transformers
// uses makes it render correctly. This pins that behavior end to end.
procedure TTestNeuralChat.TestInterpreterZephyrWhitespaceControl;
begin
  RunInterpreterBattery('zephyr', '', '</s>');
end;

// Every bundled family's authentic template, end to end, with the bos/eos
// the family's tokens resolve to. This is the headline acceptance criterion:
// the interpreter reproduces the byte-pinned ground truth for ALL of them.
procedure TTestNeuralChat.TestInterpreterAllBundledTemplatesParity;
begin
  RunInterpreterBattery('chatml', '', '');
  RunInterpreterBattery('llama2', '<s>', '</s>');
  RunInterpreterBattery('llama3', '<|begin_of_text|>', '');
  RunInterpreterBattery('zephyr', '', '</s>');
  RunInterpreterBattery('gemma', '<bos>', '');
  RunInterpreterBattery('phi3', '', '<|endoftext|>');
  RunInterpreterBattery('mistral', '<s>', '</s>');
  RunInterpreterBattery('deepseek', csDsBos, csDsEos);
  RunInterpreterBattery('phi4mini', '', '');
end;

// Unsupported constructs must raise cleanly, never emit garbage.
procedure TTestNeuralChat.TestInterpreterUnsupportedConstructRaises;
var
  Messages: TChatMessages;

  function Raises(const Template: string): boolean;
  begin
    Result := false;
    try
      RenderChatTemplate(Template, Messages, true, '', '');
    except
      on E: EChatTemplateError do Result := true;
    end;
  end;

begin
  SetLength(Messages, 1);
  Messages[0] := ChatMessage('user', 'hi');
  AssertTrue('unknown filter raises',
    Raises('{{ messages[0][''content''] | upper }}'));
  AssertTrue('unknown statement raises',
    Raises('{% macro foo %}x{% endmacro %}'));
  AssertTrue('unknown method raises',
    Raises('{{ messages[0][''content''].title() }}'));
  AssertTrue('unterminated tag raises', Raises('{{ messages '));
  AssertTrue('missing endfor raises',
    Raises('{% for m in messages %}x'));
  AssertTrue('unknown message key raises',
    Raises('{{ messages[0][''bogus''] }}'));
end;

// {%- / -%} whitespace control and the default trim_blocks/lstrip_blocks.
procedure TTestNeuralChat.TestInterpreterWhitespaceControlTrimming;
var
  Messages: TChatMessages;
begin
  SetLength(Messages, 0);
  // {%- strips ALL preceding whitespace (incl. the newline).
  AssertEquals('left trim marker',
    'ab', RenderChatTemplate('a   ' + #10 + '{%- if true %}b{% endif %}',
      Messages, true, '', ''));
  // -%} strips ALL following whitespace.
  AssertEquals('right trim marker', '   bx',
    RenderChatTemplate('{% if true %}   b{% endif -%}   ' + #10 + 'x',
      Messages, true, '', ''));
  // trim_blocks default: the newline right after a block tag is swallowed.
  AssertEquals('trim_blocks swallows newline', 'b',
    RenderChatTemplate('{% if true %}' + #10 + 'b{% endif %}',
      Messages, true, '', ''));
  // lstrip_blocks default: leading spaces up to a block tag are stripped.
  AssertEquals('lstrip_blocks strips indent', 'X',
    RenderChatTemplate('   {% if true %}X{% endif %}',
      Messages, true, '', ''));
  // a {{ output }} tag does NOT trigger trim_blocks (newline kept).
  AssertEquals('output tag keeps newline', 'x' + #10,
    RenderChatTemplate('{{ ''x'' }}' + #10, Messages, true, '', ''));
end;

// ApplyChatTemplateString: recognized family -> hardcoded renderer;
// unrecognized but renderable -> the interpreter fallback; empty -> raise.
procedure TTestNeuralChat.TestApplyChatTemplateStringFallback;
var
  Messages: TChatMessages;
  ChatMLTpl, CustomTpl: string;
  Raised: boolean;
begin
  SetLength(Messages, 1);
  Messages[0] := ChatMessage('user', 'hi');
  ChatMLTpl :=
    '{% for message in messages %}{{''<|im_start|>'' + message[''role''] '
    + '+ ''' + #10 + ''' + message[''content''] + ''<|im_end|>'' + ''' + #10
    + '''}}{% endfor %}{% if add_generation_prompt %}'
    + '{{ ''<|im_start|>assistant' + #10 + ''' }}{% endif %}';
  // ChatML is a recognized family: routes to the hardcoded renderer, so the
  // result equals ApplyChatTemplate(cfChatML, ...).
  AssertEquals('recognized family routes to hardcoded',
    ApplyChatTemplate(cfChatML, Messages, true),
    ApplyChatTemplateString(ChatMLTpl, Messages, true, '<s>', '</s>'));

  // An unrecognized custom template falls back to the interpreter.
  CustomTpl :=
    '{% for m in messages %}[{{ m.role }}] {{ m[''content''] }}' + #10
    + '{% endfor %}{% if add_generation_prompt %}[bot] {% endif %}';
  AssertEquals('unrecognized falls back to interpreter',
    '[user] hi' + #10 + '[bot] ',
    ApplyChatTemplateString(CustomTpl, Messages, true, '', ''));

  // Empty template -> clean raise.
  Raised := false;
  try
    ApplyChatTemplateString('', Messages, true, '', '');
  except
    on E: EChatTemplateError do Raised := true;
  end;
  AssertTrue('empty template raises EChatTemplateError', Raised);
end;

// cfQwen reproduces Qwen2.5/Qwen-Instruct's default-system injection: a
// conversation with NO leading system message gets a default
// '<|im_start|>system\nYou are Qwen...<|im_end|>\n' header prepended; a
// conversation WITH a system message is rendered like plain ChatML (the
// supplied system is NOT duplicated). Ground truth: jinja2 render of the
// authentic Qwen2.5-Instruct chat_template (default-system + ChatML loop +
// loop.first system guard) through the transformers environment
// (trim_blocks + lstrip_blocks), generated with /home/bpsa/x/bin/python.
procedure TTestNeuralChat.TestQwenDefaultSystemInjection;
const
  QwenDefSys =
    '<|im_start|>system' + #10 +
    'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' +
    '<|im_end|>' + #10;
var
  Messages: TChatMessages;
  Rendered: string;
begin
  // NO system message -> default system header is injected first.
  SetLength(Messages, 3);
  Messages[0] := ChatMessage('user', 'Hi!');
  Messages[1] := ChatMessage('assistant', 'Hello.');
  Messages[2] := ChatMessage('user', 'Bye');
  Rendered := ApplyChatTemplate(cfQwen, Messages, true);
  AssertEquals('qwen default-system injected (no sys)',
    QwenDefSys +
    '<|im_start|>user' + #10 + 'Hi!<|im_end|>' + #10 +
    '<|im_start|>assistant' + #10 + 'Hello.<|im_end|>' + #10 +
    '<|im_start|>user' + #10 + 'Bye<|im_end|>' + #10 +
    '<|im_start|>assistant' + #10,
    Rendered);

  // WITH a system message -> NO default, NO duplication.
  SetLength(Messages, 2);
  Messages[0] := ChatMessage('system', 'Be brief.');
  Messages[1] := ChatMessage('user', 'Hi!');
  Rendered := ApplyChatTemplate(cfQwen, Messages, true);
  AssertEquals('qwen does not duplicate explicit system',
    '<|im_start|>system' + #10 + 'Be brief.<|im_end|>' + #10 +
    '<|im_start|>user' + #10 + 'Hi!<|im_end|>' + #10 +
    '<|im_start|>assistant' + #10,
    Rendered);
  AssertEquals('explicit-system render has no Qwen default text',
    0, Pos('You are Qwen', Rendered));

  // plain cfChatML must NOT inject the default system (no regression).
  SetLength(Messages, 1);
  Messages[0] := ChatMessage('user', 'Hi!');
  AssertEquals('cfChatML stays default-system-free',
    '<|im_start|>user' + #10 + 'Hi!<|im_end|>' + #10 +
    '<|im_start|>assistant' + #10,
    ApplyChatTemplate(cfChatML, Messages, true));

  // round-trip + fingerprint detection of the authentic Qwen template.
  AssertTrue('qwen name round-trips',
    ChatFormatFromName(ChatFormatName(cfQwen)) = cfQwen);
  AssertTrue('authentic qwen template detected as cfQwen',
    DetectChatFormat(
      '{%- if messages[0].role == ''system'' %}...{%- else %}' +
      '<|im_start|>system' + #10 +
      'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' +
      '<|im_end|>{%- endif %}') = cfQwen);
end;

// cfLlava reproduces the LLaVA-1.5 (vicuna v1) multimodal conv_template: a
// system preamble (the supplied system turn, else the llava_v1 default) then
// space-separated " USER: <content>" / " ASSISTANT: <content></s>" turns,
// ending with " ASSISTANT:" when a generation prompt is requested. The user
// turn carries the "<image>\n" placeholder verbatim (the LLaVA demo splices
// the projected visual tokens at that position).
procedure TTestNeuralChat.TestLlavaMultimodalTemplate;
const
  DefSys =
    'A chat between a curious human and an artificial intelligence ' +
    'assistant. The assistant gives helpful, detailed, and polite answers ' +
    'to the human''s questions.';
var
  Messages: TChatMessages;
  Rendered: string;
begin
  // NO system -> the default llava_v1 preamble; user turn carries <image>\n.
  SetLength(Messages, 1);
  Messages[0] := ChatMessage('user', '<image>' + #10 + 'What is in the image?');
  Rendered := ApplyChatTemplate(cfLlava, Messages, true);
  AssertEquals('llava default preamble + USER + gen prompt',
    DefSys + ' USER: <image>' + #10 + 'What is in the image?' +
    ' ASSISTANT:',
    Rendered);

  // explicit system + a completed assistant turn (</s> closer, no gen prompt).
  SetLength(Messages, 3);
  Messages[0] := ChatMessage('system', 'Be concise.');
  Messages[1] := ChatMessage('user', '<image>' + #10 + 'Caption.');
  Messages[2] := ChatMessage('assistant', 'A cat.');
  Rendered := ApplyChatTemplate(cfLlava, Messages, false);
  AssertEquals('llava explicit system + assistant turn',
    'Be concise. USER: <image>' + #10 + 'Caption. ASSISTANT: A cat.</s>',
    Rendered);
  AssertEquals('explicit system suppresses the default preamble',
    0, Pos('curious human', Rendered));

  // name round-trips.
  AssertTrue('llava name round-trips',
    ChatFormatFromName(ChatFormatName(cfLlava)) = cfLlava);
end;

// continue_final_message: the final (assistant) message is a PREFIX to be
// continued, so NO end-of-turn token / generation prompt is appended after
// it. Ground truth: HF apply_chat_template(continue_final_message=True)
// renders with add_generation_prompt forced off, tags the final content,
// truncates at the tag and rstrips -- reproduced here. Derivation verified
// against jinja2 + the HF render_jinja_template algorithm with
// /home/bpsa/x/bin/python.
procedure TTestNeuralChat.TestContinueFinalMessage;
var
  Messages: TChatMessages;
  Opt: TChatTemplateOptions;
  Cont, Normal: string;
begin
  SetLength(Messages, 2);
  Messages[0] := ChatMessage('user', 'Hi!');
  Messages[1] := ChatMessage('assistant', 'Hello, how can');

  // ChatML continue: ends exactly at the assistant prefix, no <|im_end|> and
  // no trailing generation prompt.
  Opt := ChatTemplateOptions({AddGenerationPrompt=}false,
    {ContinueFinalMessage=}true);
  Cont := ApplyChatTemplate(cfChatML, Messages, Opt);
  AssertEquals('chatml continue_final_message',
    '<|im_start|>user' + #10 + 'Hi!<|im_end|>' + #10 +
    '<|im_start|>assistant' + #10 + 'Hello, how can',
    Cont);

  // The normal (add_generation_prompt) render appends <|im_end|> + a fresh
  // assistant prompt -- continue must omit both.
  Normal := ApplyChatTemplate(cfChatML, Messages, true);
  AssertTrue('continue is a strict prefix of nothing-extra',
    Pos('<|im_end|>' + #10 + '<|im_start|>assistant' + #10, Normal) > 0);
  AssertEquals('continue has no end-of-turn after the prefix',
    0, Pos('Hello, how can<|im_end|>', Cont));

  // Qwen continue: default-system header still present, assistant prefix kept.
  Opt := ChatTemplateOptions(false, true);
  Cont := ApplyChatTemplate(cfQwen, Messages, Opt);
  AssertEquals('qwen continue_final_message',
    '<|im_start|>system' + #10 +
    'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' +
    '<|im_end|>' + #10 +
    '<|im_start|>user' + #10 + 'Hi!<|im_end|>' + #10 +
    '<|im_start|>assistant' + #10 + 'Hello, how can',
    Cont);

  // The default options overload is backward-compatible with the v1 boolean.
  AssertEquals('options overload == boolean overload (default)',
    ApplyChatTemplate(cfChatML, Messages, true),
    ApplyChatTemplate(cfChatML, Messages, ChatTemplateOptions(true, false)));
end;

// return_assistant_tokens_mask: EncodeChatWithMask returns a parallel 0/1
// mask flagging the token span of every assistant message's CONTENT (the
// {% generation %} span in HF). Pins a 2-turn ChatML conversation on the
// Qwen2-style fixture tokenizer and asserts the mask covers exactly the
// assistant-content tokens (and that those tokens decode back to the
// assistant content).
procedure TTestNeuralChat.TestReturnAssistantTokensMask;
var
  Tok: TNeuralHFTokenizer;
  Ids, Mask: TNeuralIntegerArray;
  Messages: TChatMessages;
  Cnt, MaskOnes: integer;
  AsstText, Decoded: string;
begin
  Tok := TNeuralHFTokenizer.Create();
  try
    Tok.LoadFromFile(FixturePath('tiny_bpe_split_qwen2_tokenizer.json'));
    SetLength(Messages, 4);
    Messages[0] := ChatMessage('user', 'the cat');
    Messages[1] := ChatMessage('assistant', 'the dog');
    Messages[2] := ChatMessage('user', 'a fish');
    Messages[3] := ChatMessage('assistant', 'a bird');

    Ids := EncodeChatWithMask(Tok, cfChatML, Messages, false, Mask);
    AssertTrue('ids produced', Length(Ids) > 0);
    AssertEquals('mask is parallel to ids', Length(Ids), Length(Mask));

    // The mask must flag at least one token and exclude the role/control
    // tokens -- the very first token (<|im_start|> or its text) is never
    // assistant content.
    MaskOnes := 0;
    for Cnt := 0 to High(Mask) do
      if Mask[Cnt] = 1 then Inc(MaskOnes);
    AssertTrue('some assistant tokens flagged', MaskOnes > 0);
    AssertEquals('first token (control) not flagged', 0, Mask[0]);

    // Every flagged token must decode to text that belongs to one of the
    // assistant contents; reconstruct the flagged run and check it equals
    // the concatenation of assistant contents (token order preserved).
    AsstText := 'the dog' + 'a bird';
    Decoded := '';
    for Cnt := 0 to High(Ids) do
      if Mask[Cnt] = 1 then
        Decoded := Decoded + Tok.Decode([Ids[Cnt]]);
    // Decoded may carry the tokenizer's metaspace/leading-space artifacts;
    // compare after stripping ASCII spaces so the assertion is robust to the
    // BPE space-prefix convention while still proving content coverage.
    AssertEquals('flagged tokens decode to the assistant contents',
      StringReplace(AsstText, ' ', '', [rfReplaceAll]),
      StringReplace(Decoded, ' ', '', [rfReplaceAll]));
  finally
    Tok.Free;
  end;
end;

initialization
  RegisterTest(TTestNeuralHFTokenizer);
  RegisterTest(TTestNeuralChat);
end.
