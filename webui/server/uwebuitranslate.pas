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
//   POST /api/translate  {"text", "transcript": "<id>" or "subtitles": {"name"?,
//                         "cues"}, "model"?} -> the job
//   GET, POST /api/translate/<id>/text: the translation beside its original, and
//   its correction (TWebUIOutputStore.ReplaceItemFiles)
// The HTTP thread checks the request; a TWebUITranslateJob (a TWebUIGenerateJob
// of kind "translation") loads the catalogue entry of task "translate" (family
// "marian", one language pair) into a kept TWebUITranslator when needed and
// translates the text sentence by sentence into a .txt file, the line breaks
// kept. The languages are the entry's "defaults". A transcript or a subtitle file
// is translated with its times: the cues of a sentence together (GroupCuesBySentence), its
// words then shared over them (ShareTextOverCues), into .txt, .srt and .vtt; the
// untranslated cues stay beside them in .source.vtt.

{$mode objfpc}{$H+}

interface

uses
  Types, Classes, SysUtils, fpjson, fphttpserver, neuralvolume, neuralnetwork, neuralpretrained,
  neuralhftokenizer, neuraldecode, uwebuioptions, uwebuijobs, uwebuihttp,
  uwebuicheckpoints, uwebuioutputs, uwebuitranscribe;

const
  csWebUITranslatePath = '/api/translate';
  // The most characters of a request's text. Text of combining marks alone
  // takes the tokenizer a time that grows with the square of its length.
  csWebUITranslateMaxTextChars = 5000;
  // The most characters of a transcript or a subtitle file, whose cues bound each
  // tokenizer call (csWebUITranscriptLineMaxChars each).
  csWebUITranslateMaxTranscriptChars = 20000;
  // The most characters of a corrected translation of a typed text.
  csWebUITranslationMaxChars = 20000;
  // The companion with the untranslated cues; an older translation has none.
  csWebUITranslationSourceName = 'source_vtt';
  csWebUITranslationSourceExtension = 'source.vtt';
  // The times of a subtitle file end before this: 100 hours.
  csWebUITranslateMaxCueMilliseconds = 100 * 3600 * 1000 - 1;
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

  // Translates Settings.text into a text file, that of a
  // transcript or a subtitle file also into subtitles.
  TWebUITranslateJob = class(TWebUIGenerateJob)
  private
    // The one-line cues of a transcript or a subtitle file and the white space
    // before them; nil for a typed text.
    FCues: TWebUITimedTexts;
    FSeparators: TStringArray;
    FSourceVtt: string;   // the .vtt text of FCues before their translation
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
    // Takes "subtitles", the .vtt text of the cues, out of ASettings.
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
  end;

  // POST /api/translate and /api/translate/<id>/text. The catalogue and the store
  // are not owned.
  TWebUITranslateFeature = class(TWebUIGenerateFeature)
  private
    // The settings of a translation of the transcript Id: its text and .vtt text
    // as they are now, and its source; false with the refusal.
    function ReadTranscript(const Id: string; Entry: TWebUICheckpointEntry;
      out Settings: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
    // The same settings of the cues of a subtitle file, the request's "subtitles".
    function ReadSubtitles(Node: TJSONData; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean;
    procedure HandleGetText(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleSaveText(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // The TWebUISaveCorrection of a translation.
    function SaveText(const Id: string; RequestObject: TJSONObject;
      out Item: TJSONObject; out IsKeepLimitReached: boolean; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

// The sentences of one line, without the spaces between them. A sentence ends
// at .!?… before a space, but not after an initial, a short number or an
// abbreviation.
function SplitIntoSentences(const Line: string): TStringArray;
// Where to split Text (trimmed): the space nearest to its middle, else the
// character there; the second part starts at the result, 1 when Text is one
// character.
function MiddleBreakPos(const Text: string): integer;
// Text as sentences of at most Translator.MaxSourceTokenCount tokens and the
// text between them (spaces, line breaks, list marks, lines without a letter
// or digit).
function SplitForTranslation(Translator: TWebUITranslator;
  const Text: string): TWebUITranslateParts;
// The first cue of each group of one-line Cues to translate together. A group ends
// at a sentence end, a cue without words, 2 seconds of silence, 8 cues or a cue
// shown together with another one.
function GroupCuesBySentence(const Cues: TWebUITimedTexts;
  const Separators: TStringArray): TIntegerDynArray;
// Gives the words of Text to the cues FirstPos..LastPos in the shares of their old
// texts. A cue that gets none is empty, its time added to a neighbour.
procedure ShareTextOverCues(const Text: string; var Cues: TWebUITimedTexts;
  FirstPos, LastPos: integer);
// For each of Lines the texts of the SourceCues that start within its time. A cue
// goes to one line: of several the latest start, then the nearest end, then the order.
function OriginalsOfLines(const Lines, SourceCues: TWebUITimedTexts;
  const SourceSeparators: TStringArray): TStringArray;

implementation

uses
  Math, StrUtils, neuralchathttp, uwebuitextlists, uwebuiuploads;

const
  csNoBreakSpace = #$C2#$A0;
  csMaxCuesPerGroup = 8;
  csGroupSilenceMilliseconds = 2000;
  csNarrowNoBreakSpace = #$E2#$80#$AF;
  csEllipsis = '…';
  csTypographicApostrophe = '’';
  csClosingGuillemet = '»';
  // What may stand between the end of a sentence and the space after it.
  csSentenceClosers: array[0..9] of string = ('"', '''', ')', ']', '”', '“',
    '’', '‘', csClosingGuillemet, '«');
  // What may stand right before an abbreviation; IsAbbreviationDot itself handles
  // the ASCII ones.
  csWordOpeners: array[0..9] of string = ('„', '“', '”', '‚', '‘', '«',
    csClosingGuillemet, '¿', '¡', '—');
  // English, German, French, Spanish, Italian and Dutch, in lower case and
  // without the dot. They apply to a text of any language.
  csAbbreviations: array[0..80] of string = ('mr', 'mrs', 'ms', 'dr', 'prof',
    'st', 'vs', 'approx', 'dept', 'gen', 'col', 'sgt', 'capt', 'lt', 'rev',
    'hon', 'sr', 'fig', 'pp', 'feb', 'aug', 'oct', 'nov', 'dec', 'nr', 'hr',
    'fr', 'ca', 'bzw', 'vgl', 'str', 'evtl', 'ggf', 'inkl', 'exkl', 'zzgl',
    'bspw', 'sog', 'allg', 'geb', 'abb', 'bd', 'dipl', 'ing', 'mio', 'mrd',
    'mme', 'mlle', 'mm', 'env', 'av', 'dra', 'sra', 'srta', 'ud', 'uds', 'pág',
    'págs', 'núm', 'aprox', 'gral', 'lic', 'sig', 'sigg', 'dott', 'avv', 'geom',
    'cfr', 'pag', 'pagg', 'dhr', 'mevr', 'mw', 'bijv', 'blz', 'drs', 'resp',
    'incl', 'excl', 'mln', 'mld');
  // These also end sentences, some as ordinary words (French "vol", Dutch
  // "Jan"): no end before a small letter or a digit.
  csEndingAbbreviations: array[0..18] of string = ('etc', 'usw', 'inc', 'ltd',
    'co', 'corp', 'jr', 'no', 'nos', 'art', 'max', 'min', 'ecc', 'enz', 'vol',
    'jan', 'sept', 'abs', 'tel');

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
  WordStart, CharPos, OpenerPos, ApostrophePos: integer;
  Word: string;
  IsNumber: boolean;
begin
  WordStart := DotPos;
  while (WordStart > 1) and not (Line[WordStart - 1] in [' ', '.', '(', '[',
    '"', '/', '-']) do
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
  // "l'avv. Rossi", "'J. Smith'"; a small letter after a word and an apostrophe
  // is no initial: "I don't. He does."
  Word := StringReplace(Word, csTypographicApostrophe, '''', [rfReplaceAll]);
  ApostrophePos := RPos('''', Word);
  Delete(Word, 1, ApostrophePos);
  if CodePointCount(Word) = 1 then
    Exit((ApostrophePos <= 1) or
      not StartsWithSmallLetter(Line, DotPos - Length(Word)));
  // German "5 Mio. Euro", but Italian "Il libro è mio. Grazie."
  if Word = 'mio' then Exit(Line[DotPos - Length(Word)] = 'M');
  Result := IsStringInList(Word, csAbbreviations) or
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

// True when a sentence ends between two texts that a space parts.
function IsSentenceEndBetween(const TextBefore, TextAfter: string): boolean;
var
  Sentence: string;
  CharsLeft: integer;

  function CountWithoutSpaces(const Text: string): integer;
  begin
    Result := Length(StringReplace(Text, ' ', '', [rfReplaceAll]));
  end;

begin
  CharsLeft := 0;
  for Sentence in SplitIntoSentences(TextBefore) do
    Inc(CharsLeft, CountWithoutSpaces(Sentence));
  for Sentence in SplitIntoSentences(TextBefore + ' ' + TextAfter) do
  begin
    Dec(CharsLeft, CountWithoutSpaces(Sentence));
    if CharsLeft <= 0 then break;
  end;
  Result := CharsLeft = 0;
end;

function GroupCuesBySentence(const Cues: TWebUITimedTexts;
  const Separators: TStringArray): TIntegerDynArray;
var
  CuePos: integer;
  LatestEnd: double;   // of the cues before CuePos

  // True when the cue at CuePos is no continuation of the one before it: that one
  // is shown together with it, or was shown inside an earlier cue that is over.
  function IsOtherText(): boolean;
  begin
    Result := (Cues[CuePos].StartSeconds <= Cues[CuePos - 1].StartSeconds) or
      (Cues[CuePos].EndSeconds <= Cues[CuePos - 1].EndSeconds) or
      ((Cues[CuePos - 1].EndSeconds < LatestEnd) and
      (Cues[CuePos].StartSeconds >= LatestEnd));
  end;

begin
  Result := nil;
  LatestEnd := 0;
  for CuePos := 0 to High(Cues) do
  begin
    if (CuePos = 0) or IsOtherText() or
      (CuePos - Result[High(Result)] >= csMaxCuesPerGroup) or
      (Round((Cues[CuePos].StartSeconds - Cues[CuePos - 1].EndSeconds) * 1000) >=
      csGroupSilenceMilliseconds) or not HasWords(Cues[CuePos - 1].Text) or
      not HasWords(Cues[CuePos].Text) or ((Separators[CuePos] <> '') and
      IsSentenceEndBetween(Cues[CuePos - 1].Text, Cues[CuePos].Text)) then
      Insert(CuePos, Result, Length(Result));
    LatestEnd := Max(LatestEnd, Cues[CuePos].EndSeconds);
  end;
end;

procedure ShareTextOverCues(const Text: string; var Cues: TWebUITimedTexts;
  FirstPos, LastPos: integer);
var
  Words: TStringArray;
  // For each cue, the characters of the old texts up to its end; one more per
  // cue, as per word below, for the space after it.
  CueEnds: array of int64;
  CuePos, WordPos, WordLength, KeptPos: integer;
  WordStart, TextLength: int64;
begin
  SetLength(CueEnds, LastPos + 1);
  TextLength := 0;
  for CuePos := FirstPos to LastPos do
  begin
    Inc(TextLength, CodePointCount(Cues[CuePos].Text) + 1);
    CueEnds[CuePos] := TextLength;
    Cues[CuePos].Text := '';
  end;
  Words := WebUIOneLineStart(Text, MaxInt).Split([' '],
    TStringSplitOptions.ExcludeEmpty);
  TextLength := 0;
  for WordPos := 0 to High(Words) do
    Inc(TextLength, CodePointCount(Words[WordPos]) + 1);
  WordStart := 0;
  CuePos := FirstPos;
  for WordPos := 0 to High(Words) do
  begin
    WordLength := CodePointCount(Words[WordPos]);
    // French writes a space before these marks: they stay with their word.
    // A mark right before letters opens a word, as in the German »Ja«.
    if (WordPos = 0) or HasWords(Words[WordPos]) or not ((Words[WordPos][1] in
      ['!', '?', ':', ';']) or (Pos(csClosingGuillemet, Words[WordPos]) = 1)) then
      while (CuePos < LastPos) and ((2 * WordStart + WordLength) *
        CueEnds[LastPos] >= 2 * CueEnds[CuePos] * TextLength) do Inc(CuePos);
    if Cues[CuePos].Text <> '' then Cues[CuePos].Text := Cues[CuePos].Text + ' ';
    Cues[CuePos].Text := Cues[CuePos].Text + Words[WordPos];
    Inc(WordStart, WordLength + 1);
  end;
  KeptPos := -1;
  for CuePos := FirstPos to LastPos do
    if Cues[CuePos].Text <> '' then
    begin
      if KeptPos < 0 then
        Cues[CuePos].StartSeconds := Cues[FirstPos].StartSeconds;
      KeptPos := CuePos;
    end
    else if KeptPos >= 0 then
      Cues[KeptPos].EndSeconds := Max(Cues[KeptPos].EndSeconds,
        Cues[CuePos].EndSeconds);
end;

function OriginalsOfLines(const Lines, SourceCues: TWebUITimedTexts;
  const SourceSeparators: TStringArray): TStringArray;
var
  SourcePos, LinePos, LastStartedPos, BestPos: integer;
  EndDistance, BestDistance: double;
begin
  Result := nil;
  SetLength(Result, Length(Lines));
  LastStartedPos := -1;
  for SourcePos := 0 to High(SourceCues) do
  begin
    if SourceCues[SourcePos].Text = '' then continue;
    while (LastStartedPos < High(Lines)) and (Lines[LastStartedPos + 1].StartSeconds <=
      SourceCues[SourcePos].StartSeconds) do Inc(LastStartedPos);
    BestPos := -1;
    BestDistance := 0;
    for LinePos := LastStartedPos downto 0 do
    begin
      if (BestPos >= 0) and
        (Lines[LinePos].StartSeconds < Lines[BestPos].StartSeconds) then break;
      if (Lines[LinePos].EndSeconds <= SourceCues[SourcePos].StartSeconds) and
        (Lines[LinePos].StartSeconds < SourceCues[SourcePos].StartSeconds) then
        continue;
      EndDistance := Abs(Lines[LinePos].EndSeconds - SourceCues[SourcePos].EndSeconds);
      // Of lines with the same times the first one without an original.
      if (BestPos < 0) or (EndDistance < BestDistance) or
        ((EndDistance = BestDistance) and
        ((Result[LinePos] = '') or (Result[BestPos] <> ''))) then
      begin
        BestPos := LinePos;
        BestDistance := EndDistance;
      end;
    end;
    // The user removed the line of this cue.
    if BestPos < 0 then continue;
    if (Result[BestPos] <> '') and (SourceSeparators[SourcePos] <> '') then
      Result[BestPos] := Result[BestPos] + ' ';
    Result[BestPos] := Result[BestPos] + SourceCues[SourcePos].Text;
  end;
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
  if ASettings.Find('subtitles') <> nil then
  begin
    FSourceVtt := ASettings.Get('subtitles', '');
    SplitTranscriptAtCues(ASettings.Get('text', ''), FSourceVtt, FCues,
      FSeparators);
    ASettings.Delete('subtitles');
  end;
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
  // The parts of each group of cues; a typed text is one group.
  Groups: array of TWebUITranslateParts;
  GroupStarts: TIntegerDynArray;
  GroupPos, PartPos, CuePos, AllTokenCount, CutCount: integer;
  Translation: string;
  StartTick: QWord;

  // The first cue after the group GroupPos.
  function GroupEnd(): integer;
  begin
    if GroupPos < High(GroupStarts) then Result := GroupStarts[GroupPos + 1]
    else Result := Length(FCues);
  end;

  // The cues of the group GroupPos as one line.
  function GroupLine(): string;
  var
    CuePos: integer;
  begin
    Result := FCues[GroupStarts[GroupPos]].Text;
    for CuePos := GroupStarts[GroupPos] + 1 to GroupEnd() - 1 do
    begin
      if FSeparators[CuePos] <> '' then Result := Result + ' ';
      Result := Result + FCues[CuePos].Text;
    end;
  end;

  function TranslateParts(const Parts: TWebUITranslateParts): string;
  var
    PartPos, TokenCount: integer;
    IsCut: boolean;
  begin
    Result := '';
    for PartPos := 0 to High(Parts) do
    begin
      if Parts[PartPos].SourceIds = nil then
      begin
        Result := Result + Parts[PartPos].Text;
        continue;
      end;
      FSentenceTokens := Length(Parts[PartPos].SourceIds);
      // Also shows the sentence while the encoder runs.
      TokenStep(-1, 0);
      Result := Result + Translator.Translate(Parts[PartPos].SourceIds,
        @TokenStep, TokenCount, IsCut);
      Inc(AllTokenCount, TokenCount);
      if IsCut then Inc(CutCount);
      Inc(FDoneTokens, FSentenceTokens);
      Inc(FSentencePos);
    end;
  end;

begin
  StartTick := GetTickCount64();
  Translator := (Loaded as TWebUIMarianCheckpoint).Session;
  AddPhase('Translating the text');
  ReportProgress(-1, 0, 0, 'Reading the text');
  GroupStarts := nil;
  if FCues = nil then
  begin
    SetLength(Groups, 1);
    Groups[0] := SplitForTranslation(Translator, Settings.Get('text', ''));
  end
  else
  begin
    GroupStarts := GroupCuesBySentence(FCues, FSeparators);
    SetLength(Groups, Length(GroupStarts));
    for GroupPos := 0 to High(Groups) do
    begin
      Groups[GroupPos] := SplitForTranslation(Translator, GroupLine());
      CheckCancelled();
    end;
  end;
  CheckCancelled();
  FSentencePos := 0;
  FSentenceCount := 0;
  FDoneTokens := 0;
  FAllTokens := 0;
  for GroupPos := 0 to High(Groups) do
    for PartPos := 0 to High(Groups[GroupPos]) do
      if Groups[GroupPos][PartPos].SourceIds <> nil then
      begin
        Inc(FSentenceCount);
        Inc(FAllTokens, Length(Groups[GroupPos][PartPos].SourceIds));
      end;
  RestartGeneratingClock();
  AllTokenCount := 0;
  CutCount := 0;
  if FCues = nil then Translation := TranslateParts(Groups[0])
  else
  begin
    for GroupPos := 0 to High(Groups) do
      ShareTextOverCues(TranslateParts(Groups[GroupPos]), FCues,
        GroupStarts[GroupPos], GroupEnd() - 1);
    // Whole words are in the cues now, also where a word was split over two.
    for CuePos := 1 to High(FCues) do
      if FSeparators[CuePos] = '' then FSeparators[CuePos] := ' ';
    Translation := JoinCueLines(FCues, FSeparators);
  end;
  if Trim(Translation) = '' then
    raise EWebUIOutputError.Create('The model gave no translation of this' +
      ' text. Change the text and try again.');
  SaveTextFile(FileName, Translation);
  if FCues <> nil then
  begin
    SaveSubtitleFiles(CompanionTempName('srt'), CompanionTempName('vtt'), FCues);
    AddCompanion('srt', 'srt');
    AddCompanion('vtt', 'vtt');
    SaveTextFile(CompanionTempName(csWebUITranslationSourceExtension), FSourceVtt);
    AddCompanion(csWebUITranslationSourceName, csWebUITranslationSourceExtension);
  end;
  Info.Add('translation', Translation);
  Info.Add('sentence_count', FSentenceCount);
  Info.Add('cut_sentence_count', CutCount);
  Info.Add('token_count', AllTokenCount);
  if FCues <> nil then Info.Add('cue_count', Length(FCues));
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

function TWebUITranslateFeature.ReadTranscript(const Id: string;
  Entry: TWebUICheckpointEntry; out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Item, ItemSettings, Source: TJSONObject;
  Text, SubtitleText, TextLanguage, ModelLanguage, Name: string;
  Cues: TWebUITimedTexts;
  Separators: TStringArray;

  function LanguageName(const Code: string): string;
  var
    LanguagePos: integer;
  begin
    LanguagePos := FindWebUIWhisperLanguage(Code);
    if LanguagePos < 0 then Exit(Code);
    Result := csWebUIWhisperLanguages[LanguagePos].Name;
  end;

begin
  Settings := nil;
  Item := FStore.ItemWithTexts('transcript', Id, 'vtt', Text, SubtitleText);
  if Item = nil then Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  try
    if not SplitTranscriptAtCues(Text, SubtitleText, Cues, Separators) then
      Exit(WebUIRefuse(409, 'transcript_without_subtitles', 'This text has no' +
        ' subtitles to translate. Transcribe the sound again.', Status,
        ErrorCode, ErrorText));
    TextLanguage := TranscriptTextLanguage(Item);
    ModelLanguage := '';
    if Entry.Defaults <> nil then
      ModelLanguage := Entry.Defaults.Get('source_language', '');
    if (TextLanguage <> '') and (ModelLanguage <> '') and
      (TextLanguage <> ModelLanguage) then
      Exit(WebUIRefuse(400, 'language_mismatch', Format('This text is in %s,' +
        ' and %s translates from %s. Choose another model.',
        [LanguageName(TextLanguage), Entry.Name, LanguageName(ModelLanguage)]),
        Status, ErrorCode, ErrorText));
    if CodePointCount(Text) > csWebUITranslateMaxTranscriptChars then
      Exit(WebUIRefuse(400, 'text_too_long', Format('The text has %d' +
        ' characters; a translation with subtitles takes at most %d in one go.' +
        ' Transcribe a shorter part of the sound, then translate that text.',
        [CodePointCount(Text), csWebUITranslateMaxTranscriptChars]), Status,
        ErrorCode, ErrorText));
    ItemSettings := nil;
    if Item.Find('settings') is TJSONObject then
      ItemSettings := Item.Objects['settings'];
    Name := Item.Get(csWebUINameByUserField, '');
    if (Name = '') and (ItemSettings <> nil) and
      (ItemSettings.Find('source') is TJSONObject) then
      Name := ItemSettings.Objects['source'].Get('name', '');
    Source := TJSONObject.Create(['kind', 'transcript', 'id', Id]);
    if Name <> '' then Source.Add('name', Name);
    Settings := TJSONObject.Create(['text', Text, 'subtitles', SubtitleText,
      'source', Source]);
    if (ItemSettings <> nil) and
      (ItemSettings.Find('part_start_seconds') is TJSONNumber) then
      Settings.Add('part_start_seconds',
        ItemSettings.Find('part_start_seconds').Clone);
  finally
    Item.Free;
  end;
  Result := true;
end;

function TWebUITranslateFeature.ReadSubtitles(Node: TJSONData;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  NameNode, CuesNode, StartNode, EndNode, TextNode: TJSONData;
  CueObject, Source: TJSONObject;
  Cues: TWebUITimedTexts;
  Separators: TStringArray;
  Text: string;
  CuePos, CharCount: integer;

  function RefuseSubtitles(const Problem: string): boolean;
  begin
    Result := WebUIRefuse(400, 'subtitles_invalid', Problem, Status, ErrorCode,
      ErrorText);
  end;

  function RefuseCue(const Problem: string): boolean;
  begin
    Result := RefuseSubtitles(Format('Subtitle %d %s', [CuePos + 1, Problem]));
  end;

  function IsCueTime(TimeNode: TJSONData): boolean;
  begin
    Result := IsWebUINumberIn(TimeNode, 0, csWebUITranslateMaxCueMilliseconds,
      true);
  end;

begin
  Settings := nil;
  CuesNode := nil;
  NameNode := nil;
  if Node is TJSONObject then
  begin
    CuesNode := TJSONObject(Node).Find('cues');
    NameNode := FindRequestValue(TJSONObject(Node), 'name');
  end;
  if not (CuesNode is TJSONArray) or (CuesNode.Count = 0) then
    Exit(RefuseSubtitles('There are no subtitles to translate. Choose another' +
      ' file.'));
  if (NameNode <> nil) and not ((NameNode is TJSONString) and
    IsWebUIDisplayText(NameNode.AsString, csWebUISourceMaxNameChars)) then
    Exit(WebUIRefuse(400, 'name_invalid', Format('"name" must be the name of' +
      ' the subtitle file: 1 to %d characters, with no line breaks, control' +
      ' characters or text-direction marks. Rename the file, then choose it' +
      ' again.', [csWebUISourceMaxNameChars]), Status, ErrorCode, ErrorText));
  SetLength(Cues, CuesNode.Count);
  SetLength(Separators, CuesNode.Count);
  for CuePos := 0 to High(Cues) do
  begin
    if not (CuesNode.Items[CuePos] is TJSONObject) then
      Exit(RefuseCue('must be an object with "start_ms", "end_ms" and "text".'));
    CueObject := TJSONObject(CuesNode.Items[CuePos]);
    StartNode := CueObject.Find('start_ms');
    EndNode := CueObject.Find('end_ms');
    TextNode := CueObject.Find('text');
    if not IsCueTime(StartNode) or not IsCueTime(EndNode) then
      Exit(RefuseCue('needs a start and an end in whole milliseconds, both' +
        ' before 100 hours.'));
    if EndNode.AsInteger <= StartNode.AsInteger then
      Exit(RefuseCue('must end after its start.'));
    Cues[CuePos].StartSeconds := StartNode.AsInteger / 1000;
    Cues[CuePos].EndSeconds := EndNode.AsInteger / 1000;
    if (CuePos > 0) and
      (Cues[CuePos].StartSeconds < Cues[CuePos - 1].StartSeconds) then
      Exit(RefuseCue('starts before the one above it. Sort the subtitles by' +
        ' their start.'));
    if TextNode is TJSONString then
      Cues[CuePos].Text := WebUIOneLineStart(TextNode.AsString, MaxInt);
    if Cues[CuePos].Text = '' then Exit(RefuseCue('has no text. Leave it out.'));
    CharCount := CodePointCount(Cues[CuePos].Text);
    if CharCount > csWebUITranscriptLineMaxChars then
      Exit(RefuseCue(Format('has %s characters; the limit is %d. Split it into' +
        ' shorter ones.', [CountText(CharCount), csWebUITranscriptLineMaxChars])));
    Separators[CuePos] := #10;
  end;
  Text := JoinCueLines(Cues, Separators);
  CharCount := CodePointCount(Text);
  if CharCount > csWebUITranslateMaxTranscriptChars then
    Exit(WebUIRefuse(400, 'text_too_long', Format('The subtitles have %s' +
      ' characters; the limit is %s. Split the file into smaller parts.',
      [CountText(CharCount), CountText(csWebUITranslateMaxTranscriptChars)]),
      Status, ErrorCode, ErrorText));
  Source := TJSONObject.Create(['kind', 'upload']);
  if NameNode <> nil then Source.Add('name', Trim(NameNode.AsString));
  Settings := TJSONObject.Create(['text', Text, 'subtitles', VttText(Cues),
    'source', Source]);
  Result := true;
end;

function TWebUITranslateFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Text: string;
  TranscriptNode, SubtitlesNode: TJSONData;
begin
  Settings := nil;
  Entry := nil;
  TranscriptNode := FindRequestValue(RequestObject, 'transcript');
  SubtitlesNode := FindRequestValue(RequestObject, 'subtitles');
  if ((TranscriptNode <> nil) and not (TranscriptNode is TJSONString)) or
    (Ord(FindRequestValue(RequestObject, 'text') <> nil) +
    Ord(TranscriptNode <> nil) + Ord(SubtitlesNode <> nil) > 1) then
    Exit(WebUIRefuse(400, 'source_invalid', 'Send only one of "text",' +
      ' "transcript" and "subtitles".', Status, ErrorCode, ErrorText));
  // Before the model: later code could raise the pending error.
  if (SubtitlesNode <> nil) and HasPendingMathError() then
    Exit(WebUIRefuse(400, 'subtitles_invalid', 'A time of the subtitles is too' +
      ' large.', Status, ErrorCode, ErrorText));
  if not FindGenerateEntry(FCatalogue, RequestObject, csWebUITranslateTask,
    'translation model', Entry, Status, ErrorCode, ErrorText) then Exit(false);
  if TranscriptNode <> nil then
    Result := ReadTranscript(TranscriptNode.AsString, Entry, Settings, Status,
      ErrorCode, ErrorText)
  else if SubtitlesNode <> nil then
    Result := ReadSubtitles(SubtitlesNode, Settings, Status, ErrorCode, ErrorText)
  else
  begin
    Result := CheckRequestPrompt(RequestObject, 'text', 'There is no text to' +
      ' translate. Type the text, then press Translate.', 'The text has %d' +
      ' characters; a translation takes at most %d in one go. Shorten the text' +
      ' and press Translate again.', csWebUITranslateMaxTextChars, Text, Status,
      ErrorCode, ErrorText);
    if Result then Settings := TJSONObject.Create(['text', Text]);
  end;
  if Result and (Entry.Defaults <> nil) then
  begin
    Settings.Add('source_language', Entry.Defaults.Get('source_language', ''));
    Settings.Add('target_language', Entry.Defaults.Get('target_language', ''));
  end;
end;

function TWebUITranslateFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
var
  TitleText: string;
begin
  TitleText := Settings.Get('text', '');
  if Settings.Find('source') <> nil then
    TitleText := Settings.Objects['source'].Get('name', TitleText);
  Result := TWebUITranslateJob.Create(WebUIJobTitle('Translate', TitleText),
    FCatalogue, Handler.JobSystem.CheckpointSlot, FStore, Entry, Settings,
    Handler.Options.TestStepDelayMs);
end;

procedure TWebUITranslateFeature.RegisterRoutes();
begin
  inherited RegisterRoutes();
  Handler.AddRoute('GET', csWebUITranslatePath + '/', @HandleGetText);
  Handler.AddRoute('POST', csWebUITranslatePath + '/', @HandleSaveText);
end;

// Whether the translation Item has times: that of a typed text has none.
function HasSubtitles(Item: TJSONObject): boolean;
var
  Companions: TJSONObject;
begin
  Companions := Item.Get('companions', TJSONObject(nil));
  Result := (Companions <> nil) and (Companions.Find('vtt') <> nil);
end;

// The lines of a translation, from its text and its .vtt file; false with the refusal.
function FindTranslationLines(const Text, SubtitleText: string;
  out Cues: TWebUITimedTexts; out Separators: TStringArray; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Result := SplitTranscriptAtCues(Text, SubtitleText, Cues, Separators);
  if not Result then
    WebUIRefuse(409, 'translation_not_editable', 'The subtitles of this' +
      ' translation do not match its text, so it cannot be corrected here.' +
      ' Translate again, or save the text and correct it in another program.',
      Status, ErrorCode, ErrorText);
end;

procedure TWebUITranslateFeature.HandleGetText(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Id, Text, SourceText, ErrorCode, ErrorText: string;
  CompanionTexts, Separators, SourceSeparators, Originals: TStringArray;
  Item, ItemSettings, Reply, Line: TJSONObject;
  Lines: TJSONArray;
  Cues, SourceCues: TWebUITimedTexts;
  Status, Revision, CuePos: integer;
  IsCorrected, HasTimes, HasOriginals: boolean;
begin
  if not ParseOutputPartPath(ARequest, AResponse, PathRest, 'text', Id) then exit;
  Item := FStore.ItemWithTexts(csWebUITranslationKind, Id,
    ['vtt', csWebUITranslationSourceName], Text, CompanionTexts);
  if Item = nil then
  begin
    RefuseUnknownOutput(Status, ErrorCode, ErrorText);
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  Revision := OutputRevision(Item, IsCorrected);
  HasTimes := HasSubtitles(Item);
  SourceText := '';
  ItemSettings := Item.Get('settings', TJSONObject(nil));
  if ItemSettings <> nil then SourceText := ItemSettings.Get('text', '');
  Item.Free;
  if HasTimes and not FindTranslationLines(Text, CompanionTexts[0], Cues,
    Separators, Status, ErrorCode, ErrorText) then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'revision', Revision,
    'is_corrected', IsCorrected, 'original_text', SourceText]);
  if not HasTimes then Reply.Add('text', Text)
  else
  begin
    HasOriginals := SplitTranscriptAtCues(SourceText, CompanionTexts[1],
      SourceCues, SourceSeparators);
    if HasOriginals then
      Originals := OriginalsOfLines(Cues, SourceCues, SourceSeparators);
    Lines := TJSONArray.Create;
    Reply.Add('lines', Lines);
    for CuePos := 0 to High(Cues) do
    begin
      Line := TJSONObject.Create(['start_seconds', Cues[CuePos].StartSeconds,
        'text', Cues[CuePos].Text]);
      Lines.Add(Line);
      if HasOriginals then Line.Add('original', Originals[CuePos])
      else Line.Add('original', TJSONNull.Create());
    end;
  end;
  SendJSON(AResponse, 200, Reply);
end;

// Takes the request's "text" as the corrected translation of a typed text, its
// line breaks as LF; false with the refusal.
function TakeCorrectedText(RequestObject: TJSONObject; out Text: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  CharCount: integer;

  function RefuseText(const Problem: string): boolean;
  begin
    Result := WebUIRefuse(400, 'text_invalid', Problem, Status, ErrorCode,
      ErrorText);
  end;

begin
  Text := '';
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Node := FindRequestValue(RequestObject, 'text');
  if not (Node is TJSONString) then
    Exit(RefuseText('"text" must be the corrected translation, a text.'));
  Text := StringsReplace(Node.AsString, [#13#10, #13], [#10, #10], [rfReplaceAll]);
  CharCount := CodePointCount(Text);
  if CharCount > csWebUITranslationMaxChars then
    Exit(RefuseText(Format('The translation has %s characters; the limit is %s.' +
      ' Shorten it, then save again.', [CountText(CharCount),
      CountText(csWebUITranslationMaxChars)])));
  Result := true;
end;

function TWebUITranslateFeature.SaveText(const Id: string;
  RequestObject: TJSONObject; out Item: TJSONObject;
  out IsKeepLimitReached: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
const
  csStaleText = 'This translation was corrected somewhere else since it was' +
    ' read. Read it again, then make your corrections.';
var
  Text: string;
  CompanionTexts, Separators: TStringArray;
  Revision: integer;
  Cues: TWebUITimedTexts;
  Files: TWebUICorrectedFiles;
  InfoFields: TJSONObject;
  IsCorrected, IsStale, HasTimes: boolean;
begin
  Item := nil;
  IsKeepLimitReached := false;
  Files := nil;
  Cues := nil;
  // First: later code could raise the pending error.
  if not ReadCorrectionRevision(RequestObject, csWebUITranslatePath + '/<id>/text',
    Revision, Status, ErrorCode, ErrorText) then Exit(false);
  Item := FStore.ItemWithTexts(csWebUITranslationKind, Id,
    ['vtt', csWebUITranslationSourceName], Text, CompanionTexts);
  if Item = nil then Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  // Before the lines: those of another revision may differ in number.
  IsStale := OutputRevision(Item, IsCorrected) <> Revision;
  HasTimes := HasSubtitles(Item);
  FreeAndNil(Item);
  if IsStale then
    Exit(WebUIRefuse(409, 'translation_changed', csStaleText, Status, ErrorCode,
      ErrorText));
  if not IsRestoreRequest(RequestObject) then
  begin
    if HasTimes then
    begin
      if not FindTranslationLines(Text, CompanionTexts[0], Cues, Separators,
        Status, ErrorCode, ErrorText) or not TakeCorrectedLines(RequestObject,
        csWebUITranslationKind, true, Cues, Status, ErrorCode, ErrorText) then
        Exit(false);
      Text := JoinCueLines(Cues, Separators);
    end
    else if not TakeCorrectedText(RequestObject, Text, Status, ErrorCode,
      ErrorText) then Exit(false);
    if Trim(Text) = '' then
      Exit(WebUIRefuse(400, 'text_empty', 'The translation is empty. Keep some' +
        ' text, or delete the translation.', Status, ErrorCode, ErrorText));
    AddCorrectedFile(Files, '', 'txt', Text);
    if HasTimes then AddCorrectedSubtitles(Files, Cues);
    if CompanionTexts[1] <> '' then
      AddCorrectedFile(Files, csWebUITranslationSourceName,
        csWebUITranslationSourceExtension, CompanionTexts[1]);
  end;
  // A restore takes only the names: it brings the original values back.
  InfoFields := TJSONObject.Create(['translation', Text]);
  if HasTimes then InfoFields.Add('cue_count', Length(Cues));
  try
    Result := SaveCorrection(FStore, csWebUITranslationKind, Id, Revision, Files,
      InfoFields, csStaleText, Item, IsKeepLimitReached, Status, ErrorCode,
      ErrorText);
  finally
    InfoFields.Free;
  end;
end;

procedure TWebUITranslateFeature.HandleSaveText(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  HandleCorrection(ARequest, AResponse, PathRest, 'text', @SaveText);
end;

function TranslateLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
begin
  Result := TJSONObject.Create(['max_text_chars', csWebUITranslateMaxTextChars,
    'max_transcript_chars', csWebUITranslateMaxTranscriptChars]);
end;

initialization
  RegisterWebUIEntryLimits(csWebUIMarianFamily, @TranslateLimitsJSON);
end.
