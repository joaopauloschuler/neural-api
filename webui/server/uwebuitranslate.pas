unit uwebuitranslate;

(*
uwebuitranslate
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

// uwebuitranslate -- the Translate feature of WebUIServer:
//   POST /api/translate  {"text", "model"?} -> the job
// The HTTP thread checks the request; a TWebUITranslateJob (a TWebUIGenerateJob
// of kind "translation") loads the catalogue entry of task "translate" (family
// "marian", one language pair) into a kept TWebUITranslator when needed and
// translates the text sentence by sentence into a .txt file, the line breaks
// kept. The languages are the entry's "defaults".

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralpretrained,
  neuralhftokenizer, neuraldecode, uwebuioptions, uwebuijobs, uwebuihttp,
  uwebuicheckpoints, uwebuioutputs;

const
  csWebUITranslatePath = '/api/translate';
  // The most characters of a request's text. Text of combining marks alone
  // takes the tokenizer a time that grows with the square of its length.
  csWebUITranslateMaxTextChars = 5000;
  // The most tokens of a sentence, its end token included; a longer sentence
  // is split at a space.
  csWebUITranslateMaxSourceTokens = 256;
  // The files of a marian entry (its one source).
  csWebUIMarianConfigFile = 'config.json';
  csWebUIMarianWeightsFile = 'pytorch_model.bin';
  csWebUIMarianSourceSpmFile = 'source.spm';
  csWebUIMarianVocabFile = 'vocab.json';

type
  // A loaded Marian translation model of one language pair, on the CPU. A net
  // has one source length: FEncoder and FDecoder own the weights, a second pair
  // that borrows them has the length of the last sentence.
  TWebUITranslator = class(TObject)
  private
    FConfig: TMarianConfig;
    FTokenizer: TNeuralMarianTokenizer;
    FWeightsFileName, FConfigFileName: string;
    FEncoder, FDecoder, FLengthEncoder, FLengthDecoder: TNNet;
    FLengthTokenCount: integer;   // the source length of the second pair; 0: none
    procedure FreeLengthPair();
    procedure BuildPair(out EncoderNet, DecoderNet: TNNet;
      SourceTokenCount: integer);
  public
    // Loads the files of Folder; raises when they are something else.
    constructor Create(const Folder: string);
    destructor Destroy; override;
    // The tokens of Text, the end token included.
    function Encode(const Text: string): TNeuralIntegerArray;
    // The most tokens Translate takes.
    function MaxSourceTokenCount(): integer;
    // The translation of SourceIds (from Encode). TokenCount: its tokens, without
    // the end token; IsCut: the token limit came before the end token.
    function Translate(const SourceIds: TNeuralIntegerArray;
      OnToken: TNNetSeq2SeqTokenEvent; out TokenCount: integer;
      out IsCut: boolean): string;
  end;

  // A loaded Translate checkpoint: owns its translator.
  TWebUIMarianCheckpoint = specialize TWebUISessionCheckpoint<TWebUITranslator>;

  // A part of the text: one sentence, or (SourceIds nil) text to copy.
  TWebUITranslatePart = record
    Text: string;
    SourceIds: TNeuralIntegerArray;
  end;
  TWebUITranslateParts = array of TWebUITranslatePart;

  // Translates Settings.text into a text file.
  TWebUITranslateJob = class(TWebUIGenerateJob)
  private
    FSentencePos, FSentenceCount: integer;
    // The source tokens of the sentence, of those before it and of the text.
    FSentenceTokens, FDoneTokens, FAllTokens: integer;
    // The decoder's token event: progress within the sentence, Stop.
    procedure TokenStep(TokenId, TokenCount: integer);
  protected
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
  end;

  // POST /api/translate. The catalogue and the store are not owned.
  TWebUITranslateFeature = class(TWebUIGenerateFeature)
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore);
  end;

// The sentences of one line, without the spaces between them. A sentence ends
// at .!?… before a space, but not after an initial, a short number or an
// abbreviation.
function SplitIntoSentences(const Line: string): TStringArray;
// Text as sentences of at most Translator.MaxSourceTokenCount tokens and the
// text between them (spaces, line breaks, list marks, lines without a letter
// or digit).
function SplitForTranslation(Translator: TWebUITranslator;
  const Text: string): TWebUITranslateParts;

implementation

uses
  Math;

const
  csNoBreakSpace = #$C2#$A0;
  csNarrowNoBreakSpace = #$E2#$80#$AF;
  csEllipsis = '…';
  csClosingGuillemet = '»';
  // What may stand between the end of a sentence and the space after it.
  csSentenceClosers: array[0..9] of string = ('"', '''', ')', ']', '”', '“',
    '’', '‘', csClosingGuillemet, '«');
  // What may stand right before an abbreviation; IsAbbreviationDot itself stops
  // at the ASCII ones.
  csWordOpeners: array[0..9] of string = ('„', '“', '”', '‚', '‘', '«',
    csClosingGuillemet, '¿', '¡', '—');
  // English, German, French and Spanish, in lower case and without the dot.
  csAbbreviations: array[0..66] of string = ('mr', 'mrs', 'ms', 'dr', 'prof',
    'st', 'vs', 'approx', 'dept', 'gen', 'col', 'sgt', 'capt', 'lt', 'rev',
    'hon', 'sr', 'fig', 'vol', 'pp', 'jan', 'feb', 'aug', 'sept', 'oct', 'nov',
    'dec', 'nr', 'hr', 'fr', 'ca', 'bzw', 'vgl', 'str', 'evtl', 'ggf', 'inkl',
    'exkl', 'zzgl', 'bspw', 'sog', 'allg', 'geb', 'abs', 'abb', 'bd', 'tel',
    'dipl', 'ing', 'mio', 'mrd', 'mme', 'mlle', 'mm', 'env', 'av', 'dra', 'sra',
    'srta', 'ud', 'uds', 'pág', 'págs', 'núm', 'aprox', 'gral', 'lic');
  // These also end sentences: no end before a small letter or a digit.
  csEndingAbbreviations: array[0..11] of string = ('etc', 'usw', 'inc', 'ltd',
    'co', 'corp', 'jr', 'no', 'nos', 'art', 'max', 'min');

// The length of the end mark at BytePos, 0 when there is none.
function EndMarkLength(const Line: string; BytePos: integer): integer;
begin
  Result := 0;
  if BytePos > Length(Line) then exit;
  if Line[BytePos] in ['.', '!', '?'] then Result := 1
  else if (Line[BytePos] = csEllipsis[1]) and
    (Copy(Line, BytePos, Length(csEllipsis)) = csEllipsis) then
    Result := Length(csEllipsis);
end;

// The position after the closing quotes and brackets that start at BytePos.
function PosAfterClosers(const Line: string; BytePos: integer): integer;
var
  CloserPos: integer;
  HasCloser: boolean;
begin
  Result := BytePos;
  repeat
    HasCloser := false;
    for CloserPos := 0 to High(csSentenceClosers) do
      if Copy(Line, Result, Length(csSentenceClosers[CloserPos])) =
        csSentenceClosers[CloserPos] then
      begin
        Inc(Result, Length(csSentenceClosers[CloserPos]));
        HasCloser := true;
        Break;
      end;
  until not HasCloser;
  // French puts a space before the closing mark; German opens with that mark,
  // but then the text follows it at once.
  if Copy(Line + ' ', Result, Length(csClosingGuillemet) + 2) =
    ' ' + csClosingGuillemet + ' ' then
    Inc(Result, Length(csClosingGuillemet) + 1);
end;

function StartsWithSmallLetter(const Line: string; BytePos: integer): boolean;
begin
  // The two-byte range is U+00DF to U+00FF, "ß" to "ÿ".
  Result := (Line[BytePos] in ['a'..'z']) or ((Line[BytePos] = #$C3) and
    (BytePos < Length(Line)) and (Line[BytePos + 1] in [#$9F..#$BF]));
end;

// True when the dot at DotPos belongs to the word before it; NextPos is the
// start of the next word.
function IsAbbreviationDot(const Line: string; DotPos, NextPos: integer): boolean;
var
  WordStart, CharPos, OpenerPos: integer;
  Word: string;
  IsNumber: boolean;
begin
  WordStart := DotPos;
  while (WordStart > 1) and not (Line[WordStart - 1] in [' ', '.', '(', '[',
    '"', '''', '/', '-']) do
    Dec(WordStart);
  Word := LowerCase(Copy(Line, WordStart, DotPos - WordStart));
  for OpenerPos := 0 to High(csWordOpeners) do
    if Pos(csWordOpeners[OpenerPos], Word) = 1 then
    begin
      Delete(Word, 1, Length(csWordOpeners[OpenerPos]));
      Break;
    end;
  if Word = '' then Exit(false);
  IsNumber := true;
  for CharPos := 1 to Length(Word) do
    if not (Word[CharPos] in ['0'..'9']) then IsNumber := false;
  // "5. Mai", "1. Open the door".
  if IsNumber then Exit(Length(Word) <= 2);
  Result := (CodePointCount(Word) = 1) or
    IsStringInList(Word, csAbbreviations) or
    (IsStringInList(Word, csEndingAbbreviations) and
    (StartsWithSmallLetter(Line, NextPos) or (Line[NextPos] in ['0'..'9'])));
end;

function SplitIntoSentences(const Line: string): TStringArray;
var
  Spaced: string;
  SentenceStart, BytePos, MarkStart, MarkLen, EndPos, NextPos, LineLen: integer;
  IsEllipsis, IsEnd: boolean;

  procedure AddSentence(AfterPos: integer);
  begin
    SetLength(Result, Length(Result) + 1);
    Result[High(Result)] := Trim(Copy(Spaced, SentenceStart,
      AfterPos - SentenceStart));
  end;

begin
  Result := nil;
  // The tokenizer turns these into spaces too.
  Spaced := StringReplace(StringReplace(StringReplace(Line, csNoBreakSpace, ' ',
    [rfReplaceAll]), csNarrowNoBreakSpace, ' ', [rfReplaceAll]), #9, ' ',
    [rfReplaceAll]);
  Spaced := Trim(Spaced);
  if Spaced = '' then exit;
  LineLen := Length(Spaced);
  SentenceStart := 1;
  BytePos := 1;
  while BytePos <= LineLen do
  begin
    MarkLen := EndMarkLength(Spaced, BytePos);
    if MarkLen = 0 then
    begin
      Inc(BytePos);
      continue;
    end;
    MarkStart := BytePos;
    repeat
      Inc(BytePos, MarkLen);
      MarkLen := EndMarkLength(Spaced, BytePos);
    until MarkLen = 0;
    EndPos := PosAfterClosers(Spaced, BytePos);
    NextPos := EndPos;
    while (NextPos <= LineLen) and (Spaced[NextPos] = ' ') do Inc(NextPos);
    if NextPos > LineLen then Break;
    if NextPos > EndPos then
    begin
      IsEllipsis := (Copy(Spaced, MarkStart, BytePos - MarkStart) = '...') or
        (Copy(Spaced, MarkStart, BytePos - MarkStart) = csEllipsis);
      if StartsWithSmallLetter(Spaced, NextPos) and (IsEllipsis or
        (EndPos > BytePos)) then
        IsEnd := false   // 'Well... maybe', '"Really?" he asked.'
      else
        IsEnd := not ((Spaced[MarkStart] = '.') and (EndPos = MarkStart + 1) and
          IsAbbreviationDot(Spaced, MarkStart, NextPos));
      if IsEnd then
      begin
        AddSentence(EndPos);
        SentenceStart := NextPos;
      end;
    end;
    BytePos := NextPos;
  end;
  AddSentence(LineLen + 1);
end;

// True when Text has a letter or a digit. A model answers a line of other
// characters ("😀", "———") with invented text.
function HasWords(const Text: string): boolean;
var
  BytePos: integer;
  CodePoint: cardinal;
begin
  BytePos := 1;
  while BytePos <= Length(Text) do
  begin
    CodePoint := NextCodePoint(Text, BytePos);
    if ((CodePoint >= Ord('0')) and (CodePoint <= Ord('9'))) or
      IsLetterCP(CodePoint) then Exit(true);
  end;
  Result := false;
end;

// The length of what stands before the text of Line: spaces, and list, heading
// and quote marks with a space after them. A model may answer "# Title" with
// invented text.
function LinePrefixLength(const Line: string): integer;
var
  CharPos: integer;
begin
  Result := 0;
  for CharPos := 1 to Length(Line) do
  begin
    if not (Line[CharPos] in [' ', #9, '#', '*', '-', '+', '>']) then exit;
    if Line[CharPos] in [' ', #9] then Result := CharPos;
  end;
end;

// Where to split Text (trimmed): the space nearest to its middle, else the
// character there; the second part starts at the result, 1 when Text is one
// character.
function MiddleBreakPos(const Text: string): integer;
var
  Middle, Distance: integer;
begin
  Middle := Length(Text) div 2 + 1;
  for Distance := 0 to Middle - 1 do
  begin
    if Text[Middle - Distance] = ' ' then Exit(Middle - Distance);
    if (Middle + Distance <= Length(Text)) and
      (Text[Middle + Distance] = ' ') then Exit(Middle + Distance);
  end;
  Result := Middle;
  while (Result > 1) and ((Ord(Text[Result]) and $C0) = $80) do Dec(Result);
end;

function SplitForTranslation(Translator: TWebUITranslator;
  const Text: string): TWebUITranslateParts;
var
  PartCount, MaxTokenCount: integer;

  procedure AddPart(const PartText: string; const SourceIds: TNeuralIntegerArray);
  begin
    if PartCount = Length(Result) then SetLength(Result, 2 * PartCount + 16);
    Result[PartCount].Text := PartText;
    Result[PartCount].SourceIds := SourceIds;
    Inc(PartCount);
  end;

  procedure AddSentence(const Sentence: string);
  var
    SourceIds: TNeuralIntegerArray;
    BreakPos: integer;
  begin
    if not HasWords(Sentence) then
    begin
      AddPart(Sentence, nil);
      exit;
    end;
    SourceIds := Translator.Encode(Sentence);
    BreakPos := 1;
    if Length(SourceIds) > MaxTokenCount then
      BreakPos := MiddleBreakPos(Sentence);
    if BreakPos = 1 then
    begin
      AddPart(Sentence, SourceIds);
      exit;
    end;
    AddSentence(Trim(Copy(Sentence, 1, BreakPos - 1)));
    if Sentence[BreakPos] = ' ' then AddPart(' ', nil);
    AddSentence(Trim(Copy(Sentence, BreakPos, Length(Sentence))));
  end;

var
  Lines, Sentences: TStringArray;
  LinePos, SentencePos, PrefixLen: integer;
begin
  Result := nil;
  PartCount := 0;
  MaxTokenCount := Translator.MaxSourceTokenCount();
  // AdjustLineBreaks leaves a text whose only line breaks are #13 as it is.
  Lines := StringReplace(StringReplace(Text, #13#10, #10, [rfReplaceAll]), #13,
    #10, [rfReplaceAll]).Split([#10]);
  for LinePos := 0 to High(Lines) do
  begin
    if LinePos > 0 then AddPart(#10, nil);
    if not HasWords(Lines[LinePos]) then
    begin
      AddPart(Lines[LinePos], nil);
      continue;
    end;
    PrefixLen := LinePrefixLength(Lines[LinePos]);
    if PrefixLen > 0 then AddPart(Copy(Lines[LinePos], 1, PrefixLen), nil);
    Sentences := SplitIntoSentences(Copy(Lines[LinePos], PrefixLen + 1,
      Length(Lines[LinePos])));
    for SentencePos := 0 to High(Sentences) do
    begin
      if SentencePos > 0 then AddPart(' ', nil);
      AddSentence(Sentences[SentencePos]);
    end;
  end;
  SetLength(Result, PartCount);
end;

{ TWebUITranslator }

constructor TWebUITranslator.Create(const Folder: string);
begin
  inherited Create;
  FWeightsFileName := Folder + csWebUIMarianWeightsFile;
  FConfigFileName := Folder + csWebUIMarianConfigFile;
  FTokenizer := TNeuralMarianTokenizer.Create();
  FTokenizer.LoadFromFiles(Folder + csWebUIMarianSourceSpmFile,
    Folder + csWebUIMarianVocabFile);
  BuildPair(FEncoder, FDecoder, 1);
  if FTokenizer.GetVocabSize() > FConfig.VocabSize then
    raise EPretrainedImportError.CreateFmt('%s has %d tokens, the model only %d',
      [csWebUIMarianVocabFile, FTokenizer.GetVocabSize(), FConfig.VocabSize]);
end;

destructor TWebUITranslator.Destroy;
begin
  FreeLengthPair();   // borrows the weights of the first pair
  FDecoder.Free;
  FEncoder.Free;
  FTokenizer.Free;
  inherited Destroy;
end;

procedure TWebUITranslator.FreeLengthPair();
begin
  FLengthTokenCount := 0;
  FreeAndNil(FLengthDecoder);
  FreeAndNil(FLengthEncoder);
end;

procedure TWebUITranslator.BuildPair(out EncoderNet, DecoderNet: TNNet;
  SourceTokenCount: integer);
begin
  BuildMarianFromSafeTensors(FWeightsFileName, EncoderNet, DecoderNet, FConfig,
    SourceTokenCount, {DecSeqLen=}1, {pTrainable=}false, FConfigFileName,
    {pQuantizeInt8=}false, {pFullPositionTables=}true, FEncoder, FDecoder);
end;

function TWebUITranslator.Encode(const Text: string): TNeuralIntegerArray;
begin
  Result := FTokenizer.Encode(Text);
end;

function TWebUITranslator.MaxSourceTokenCount(): integer;
begin
  Result := Min(csWebUITranslateMaxSourceTokens, FConfig.MaxPositionEmbeddings);
end;

function TWebUITranslator.Translate(const SourceIds: TNeuralIntegerArray;
  OnToken: TNNetSeq2SeqTokenEvent; out TokenCount: integer;
  out IsCut: boolean): string;
var
  SourceTokenCount, TokenPos: integer;
  Source: TNNetVolume;
  TokenIds: TNeuralIntegerArray;
begin
  SourceTokenCount := Length(SourceIds);
  if FLengthTokenCount <> SourceTokenCount then
  begin
    FreeLengthPair();
    BuildPair(FLengthEncoder, FLengthDecoder, SourceTokenCount);
    FLengthTokenCount := SourceTokenCount;
  end;
  Source := TNNetVolume.Create(SourceTokenCount, 1, 1);
  try
    for TokenPos := 0 to SourceTokenCount - 1 do
      Source.FData[TokenPos] := SourceIds[TokenPos];
    FLengthEncoder.Compute(Source);
  finally
    Source.Free;
  end;
  TokenIds := DecodeSeq2SeqForcedPrefixCached(FLengthDecoder,
    FLengthEncoder.GetLastLayer().Output, [FConfig.DecoderStartTokenId],
    FTokenizer.EosId, Min(FConfig.MaxPositionEmbeddings - 1,
    3 * SourceTokenCount + 20), FConfig.PadTokenId, OnToken);
  TokenCount := Length(TokenIds);
  IsCut := (TokenCount = 0) or (TokenIds[TokenCount - 1] <> FTokenizer.EosId);
  if not IsCut then Dec(TokenCount);
  Result := FTokenizer.Decode(TokenIds);
end;

{ TWebUITranslateJob }

constructor TWebUITranslateJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(csWebUITranslationKind, ATitle, ACatalogue, ASlot, AStore,
    AEntry, ASettings, 'txt', AStepDelayMs);
  FDoingText := 'translating the text';
  FSmallerText := 'Close other programs to free some memory, then try again.';
end;

function TWebUITranslateJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
var
  Loaded: TWebUIMarianCheckpoint;
begin
  Loaded := TWebUIMarianCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  try
    Loaded.Session := TWebUITranslator.Create(IncludeTrailingPathDelimiter(
      Local.SourceDirs[0]));
  except
    Loaded.Free;
    raise;
  end;
  Result := Loaded;
end;

procedure TWebUITranslateJob.TokenStep(TokenId, TokenCount: integer);
begin
  // A translation has about as many tokens as its source.
  ReportStep((FDoneTokens + Min(TokenCount, FSentenceTokens)) / FAllTokens,
    FSentencePos, FSentenceCount, Format('Sentence %d of %d',
    [FSentencePos + 1, FSentenceCount]));
end;

procedure TWebUITranslateJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Translator: TWebUITranslator;
  Parts: TWebUITranslateParts;
  PartPos, TokenCount, AllTokenCount, CutCount: integer;
  IsCut: boolean;
  Translation: string;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  Translator := (Loaded as TWebUIMarianCheckpoint).Session;
  AddPhase('Translating the text');
  ReportProgress(-1, 0, 0, 'Reading the text');
  Parts := SplitForTranslation(Translator, Settings.Get('text', ''));
  CheckCancelled();
  FSentencePos := 0;
  FSentenceCount := 0;
  FDoneTokens := 0;
  FAllTokens := 0;
  for PartPos := 0 to High(Parts) do
    if Parts[PartPos].SourceIds <> nil then
    begin
      Inc(FSentenceCount);
      Inc(FAllTokens, Length(Parts[PartPos].SourceIds));
    end;
  RestartGeneratingClock();
  Translation := '';
  AllTokenCount := 0;
  CutCount := 0;
  for PartPos := 0 to High(Parts) do
  begin
    if Parts[PartPos].SourceIds = nil then
    begin
      Translation := Translation + Parts[PartPos].Text;
      continue;
    end;
    FSentenceTokens := Length(Parts[PartPos].SourceIds);
    // Also shows the sentence while the encoder runs.
    TokenStep(-1, 0);
    Translation := Translation + Translator.Translate(Parts[PartPos].SourceIds,
      @TokenStep, TokenCount, IsCut);
    Inc(AllTokenCount, TokenCount);
    if IsCut then Inc(CutCount);
    Inc(FDoneTokens, FSentenceTokens);
    Inc(FSentencePos);
  end;
  if Trim(Translation) = '' then
    raise EWebUIOutputError.Create('The model gave no translation of this' +
      ' text. Change the text and try again.');
  SaveTextFile(FileName, Translation);
  Info.Add('translation', Translation);
  Info.Add('sentence_count', FSentenceCount);
  Info.Add('cut_sentence_count', CutCount);
  Info.Add('token_count', AllTokenCount);
  Info.Add('elapsed_seconds', RoundedNumberJSON((GetTickCount64() -
    StartTick) / 1000, 3));
end;

function TWebUITranslateJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The text could not be translated (' + Reason + '). Change the' +
    ' text, then press Translate again.';
end;

{ TWebUITranslateFeature }

constructor TWebUITranslateFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore);
begin
  inherited Create(ACatalogue, AStore, csWebUITranslatePath);
end;

function TWebUITranslateFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Text: string;
begin
  Settings := nil;
  Result := FindGenerateEntry(FCatalogue, RequestObject, csWebUITranslateTask,
    'translation model', Entry, Status, ErrorCode, ErrorText) and
    CheckRequestPrompt(RequestObject, 'text', 'There is no text to translate.' +
    ' Type the text, then press Translate.', 'The text has %d characters; a' +
    ' translation takes at most %d in one go. Shorten the text and press' +
    ' Translate again.', csWebUITranslateMaxTextChars, Text, Status, ErrorCode,
    ErrorText);
  if not Result then exit;
  Settings := TJSONObject.Create(['text', Text]);
  if Entry.Defaults <> nil then
  begin
    Settings.Add('source_language', Entry.Defaults.Get('source_language', ''));
    Settings.Add('target_language', Entry.Defaults.Get('target_language', ''));
  end;
end;

function TWebUITranslateFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
begin
  Result := TWebUITranslateJob.Create(WebUIJobTitle('Translate',
    Settings.Get('text', '')), FCatalogue, Handler.JobSystem.CheckpointSlot,
    FStore, Entry, Settings, Handler.Options.TestStepDelayMs);
end;

function TranslateLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
begin
  Result := TJSONObject.Create(['max_text_chars', csWebUITranslateMaxTextChars]);
end;

initialization
  RegisterWebUIEntryLimits(csWebUIMarianFamily, @TranslateLimitsJSON);
end.
