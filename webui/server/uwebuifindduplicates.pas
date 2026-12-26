unit uwebuifindduplicates;

(*
uwebuifindduplicates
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

// uwebuifindduplicates -- the routes of Find Duplicates: a compute job finds the
// rows of a table whose texts in one column are the same or nearly the same,
// and saves the table with the groups. Nearly the same means that two texts
// share many of their trigrams, the runs of three characters, and for "near"
// have the same numbers; MinHash finds the pairs to compare. No model is
// needed. Match Two Tables (uwebuimatchtables) uses the finder, the checks of a
// table and the job that counts rows too.
//   POST /api/find-duplicates  {"name", "columns", "rows", "column", "match"}
//   GET  /api/find-duplicates  the limits of a request

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Types, Generics.Collections, fpjson, fphttpserver,
  neuralminhash, uwebuihttp, uwebuijobs, uwebuioutputs, uwebuismallnetworks;

const
  csWebUIFindDuplicatesPath = '/api/find-duplicates';
  csWebUIFindDuplicatesKind = 'find_duplicates';
  csWebUIDuplicatesMinRows = 2;
  csWebUIDuplicatesMaxRows = 20000;
  csWebUIDuplicatesMaxColumns = 50;
  csWebUIDuplicatesMaxCells = 500000;
  csWebUIDuplicatesMaxTextChars = 2000;        // of a compared text
  csWebUIDuplicatesMaxTotalChars = 2000000;    // of the compared texts
  csWebUIDuplicatesMaxSourceChars = 5000000;   // of the names and the cells
  csWebUIDuplicatesMaxBodyBytes = 16 * 1024 * 1024;

type
  TWebUIDuplicateMatch = (wdmSame, wdmNear, wdmLoose);

  // wdkNone: FindRow found no row.
  TWebUIDuplicateKind = (wdkBlank, wdkFirst, wdkSame, wdkNear, wdkNone);

  // Every row that is not blank is the first of a group or belongs to one;
  // most groups have one row.
  TWebUIDuplicateRow = record
    Kind: TWebUIDuplicateKind;
    FirstRow: integer;        // of its group, from 0; -1: FindRow found none
    Similarity: double;       // to the first row, 0 to 1
  end;

  // Trigrams of a text: 21 bits per character, sorted, each one once.
  TWebUITrigrams = array of UInt64;

  // Takes the texts of up to AMaxRowCount rows in their order: AddRow groups
  // them, IndexRow makes each different text one that FindRow can find.
  // Coded by Claude (AI).
  TWebUIDuplicateFinder = class(TObject)
  private
    FMatch: TWebUIDuplicateMatch;
    FOnSignatures: TThreadMethod;
    FHasher: TNeuralMinHasher;
    FRowCount, FNewSignatureCount: integer;
    FRows: array of TWebUIDuplicateRow;
    FTrigrams: array of TWebUITrigrams;      // of the first rows only
    FNumbers: TStringArray;                  // NumbersToCompare, likewise
    FComparedFor: TIntegerDynArray;          // the last search that compared each
    FSearchCount: integer;
    FRowOfText: specialize TDictionary<string, integer>;
    FSignatures: specialize TDictionary<UInt64, TNeuralMinHashSignature>;
    FBuckets: specialize TDictionary<UInt64, TIntegerDynArray>;
    function GetRow(RowPos: integer): TWebUIDuplicateRow;
    function SignatureOfTrigram(Trigram: UInt64): TNeuralMinHashSignature;
    function BandKeys(const Signature: TNeuralMinHashSignature;
      const Numbers: string): TWebUITrigrams;
    function ComparableOf(const Text: string; out IsOnlyEqual: boolean): string;
    function NumbersToCompare(const Comparable: string): string;
    function MostSimilarRow(const Trigrams, Keys: TWebUITrigrams;
      const Numbers: string): TWebUIDuplicateRow;
    procedure EnterBuckets(RowPos: integer; const Keys: TWebUITrigrams);
    procedure PlaceRow(const Text: string; JoinsSimilar: boolean);
  public
    // AOnSignatures (nil: none) is called after every 256 new signatures; it may
    // raise to end the work.
    constructor Create(AMatch: TWebUIDuplicateMatch; AMaxRowCount: integer;
      AOnSignatures: TThreadMethod);
    destructor Destroy; override;
    // Joins the row to the group of an equal or similar text, or starts a group.
    procedure AddRow(const Text: string);
    // As AddRow, but only an equal text joins a group.
    procedure IndexRow(const Text: string);
    // The row equal to Text, else the most similar one, the earliest of equally
    // similar ones: wdkSame, wdkNear, wdkNone or wdkBlank. Adds no row.
    function FindRow(const Text: string): TWebUIDuplicateRow;
    // The smallest value at each position over the signatures of Trigrams.
    function SignatureOf(const Trigrams: TWebUITrigrams): TNeuralMinHashSignature;
    property Hasher: TNeuralMinHasher read FHasher;
    property RowCount: integer read FRowCount;
    property Rows[RowPos: integer]: TWebUIDuplicateRow read GetRow;
  end;

  TWebUIDuplicatesTable = record
    SourceName: string;
    Columns: TStringArray;
    Column: integer;                         // the compared one, from 0
    SourceChars: integer;                    // of the names and the cells
    Texts: TStringArray;                     // its cells, as they were sent
    // The JSON of "rows". As text, because its nodes take many times the memory
    // while the job waits.
    RowsText: string;
  end;

  // What a route takes as its table, and the words of the refusals.
  TWebUITableRule = record
    ToolName: string;                        // 'Find Duplicates'
    Purpose: string;                         // of the column: 'to compare'
    MinRows, MaxTextChars, MaxTotalChars: integer;
  end;

  // A job that gives FRowCount rows to a finder and reports the row at work.
  // Coded by Claude (AI).
  TWebUIDuplicateRowsJob = class(TWebUIOutputJob)
  protected
    FRowNumber: integer;                     // the row at work, from 1
    FRowCount: integer;
    procedure ReportRow();
    procedure BeginRow();
    procedure EndRow();
  end;

  // Finds the groups and saves the table with them.
  // Coded by Claude (AI).
  TWebUIFindDuplicatesJob = class(TWebUIDuplicateRowsJob)
  private
    FTable: TWebUIDuplicatesTable;
    FMatch: TWebUIDuplicateMatch;
    procedure SaveGroups(const FileName: string; Finder: TWebUIDuplicateFinder;
      Info: TJSONObject);
  protected
    procedure Finished(); override;
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore;
      const ATable: TWebUIDuplicatesTable; AMatch: TWebUIDuplicateMatch;
      AStepDelayMs: integer);
  end;

  // The routes of Find Duplicates.
  TWebUIFindDuplicatesFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleFind(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

const
  csWebUIDuplicateMatchNames: array[TWebUIDuplicateMatch] of string =
    ('same', 'near', 'loose');
  csWebUIDuplicateKindNames: array[TWebUIDuplicateKind] of string =
    ('blank', 'first', 'same', 'near', 'none');

function IsSpaceCodePoint(CodePoint: cardinal): boolean;
// Text composed (NFC) and in lower case, each run of white space as one space
// and none at the ends. Without KeepsPunctuation, punctuation is white space.
function ComparableText(const Text: string; KeepsPunctuation: boolean): string;
function TrigramsOf(const Text: string): TWebUITrigrams;
// The runs of digits of Text by value, joined by a space: '12 5' for "012.5".
// ASCII, full-width, Arabic-Indic and Devanagari digits count.
function NumbersOf(const Text: string): string;
// The trigrams both have / those at least one has.
function TrigramSimilarity(const First, Second: TWebUITrigrams): double;
// The name of a column, "Column 2" without one.
function ColumnTitle(const Table: TWebUIDuplicatesTable; ColumnPos: integer):
  string;
// ColumnTitle of the compared column.
function ComparedColumnTitle(const Table: TWebUIDuplicatesTable): string;
// The rule of a table whose texts the finder compares.
function DuplicatesTableRule(const ToolName: string; MinRows: integer):
  TWebUITableRule;
// The limits of a table for a GET route.
function TableLimitsJSON(const Rule: TWebUITableRule): TJSONObject;
// Reads "name", "columns", "column" and "rows" of TableObject into Table; false
// with the refusal. HasMathError: HasPendingMathError was true.
function CheckComparedTable(TableObject: TJSONObject;
  const Fields: array of string; HasMathError: boolean;
  const Rule: TWebUITableRule; out Table: TWebUIDuplicatesTable; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// Reads "match"; false with the refusal.
function CheckDuplicateMatch(RequestObject: TJSONObject;
  out Match: TWebUIDuplicateMatch; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;

implementation

uses
  StrUtils, Math, LazUTF8, neuralhftokenizer, uwebuicheckpoints,
  uwebuisavedtables, uwebuitextlists;

const
  csRequestFields: array[0..4] of string = ('name', 'columns', 'rows', 'column',
    'match');
  // A shorter text has too few trigrams to tell a typing error from another
  // word ("Maria" and "Marie" share half of theirs), so it must be equal.
  csMinSimilarChars = 8;
  csHashCount = 128;
  // The bands find nearly every pair above the least similarity, in percent.
  csBands: array[TWebUIDuplicateMatch] of integer = (32, 32, 64);
  csLeastPercents: array[TWebUIDuplicateMatch] of integer = (100, 70, 50);
  csMaxBucketRows = 100;
  // Each takes 1 KB; a table of random characters has up to 2,000,000 trigrams.
  csMaxKeptSignatures = 100000;
  csReportSignatures = 256;
  csReportRows = 64;
  csCodePointBits = 21;
  csMaxColumnNameBytes = 200;                // in the settings and the title

function IsSpaceCodePoint(CodePoint: cardinal): boolean;
begin
  Result := (CodePoint <= 32) or IsWhitespaceCP(CodePoint) or
    (CodePoint = $200B) or (CodePoint = $FEFF);
end;

// The punctuation of ASCII, Latin-1, Arabic, Hindi, Chinese and Japanese, and
// the general one.
function IsPunctuationCodePoint(CodePoint: cardinal): boolean;
begin
  case CodePoint of
    0..127: Result := not (Chr(CodePoint) in ['a'..'z', '0'..'9']);
    $A1, $AB, $B7, $BB, $BF, $60C, $61B, $61F, $6D4, $964, $965,
    $2000..$206F, $3000..$3004, $3008..$3020, $3030, $30FB,
    $FF01..$FF0F, $FF1A..$FF20, $FF3B..$FF40, $FF5B..$FF65: Result := true;
    else Result := false;
  end;
end;

function ComparableText(const Text: string; KeepsPunctuation: boolean): string;
var
  LowerText: string;
  Position, StartPos: integer;
  CodePoint: cardinal;
  IsSpace, HasSpace: boolean;
begin
  Result := '';
  // In capitals, the two forms of the Greek small sigma are one letter.
  LowerText := StringReplace(UTF8LowerCase(UnicodeNormalize(Text, true)),
    #$CF#$82, #$CF#$83, [rfReplaceAll]);
  HasSpace := false;
  Position := 1;
  while Position <= Length(LowerText) do
  begin
    StartPos := Position;
    CodePoint := NextCodePoint(LowerText, Position);
    IsSpace := IsSpaceCodePoint(CodePoint) or
      (not KeepsPunctuation and IsPunctuationCodePoint(CodePoint));
    if IsSpace then HasSpace := true
    else
    begin
      if HasSpace and (Result <> '') then Result := Result + ' ';
      HasSpace := false;
      Result := Result + Copy(LowerText, StartPos, Position - StartPos);
    end;
  end;
end;

function TrigramsOf(const Text: string): TWebUITrigrams;
const
  csTrigramMask = (UInt64(1) shl (3 * csCodePointBits)) - 1;
var
  Position, CharCount, TrigramCount, TrigramPos: integer;
  Trigram: UInt64;
begin
  Result := nil;
  SetLength(Result, Length(Text));
  TrigramCount := 0;
  CharCount := 0;
  Trigram := 0;
  Position := 1;
  while Position <= Length(Text) do
  begin
    Trigram := ((Trigram shl csCodePointBits) or NextCodePoint(Text, Position))
      and csTrigramMask;
    Inc(CharCount);
    if CharCount < 3 then continue;
    Result[TrigramCount] := Trigram;
    Inc(TrigramCount);
  end;
  SetLength(Result, TrigramCount);
  if TrigramCount = 0 then exit;
  specialize TArrayHelper<UInt64>.Sort(Result);
  TrigramCount := 1;
  for TrigramPos := 1 to High(Result) do
    if Result[TrigramPos] <> Result[TrigramCount - 1] then
    begin
      Result[TrigramCount] := Result[TrigramPos];
      Inc(TrigramCount);
    end;
  SetLength(Result, TrigramCount);
end;

// 0 to 9, or -1 when CodePoint is no digit that NumbersOf reads.
function DigitValue(CodePoint: cardinal): integer;
begin
  case CodePoint of
    $30..$39: Result := CodePoint - $30;
    $660..$669: Result := CodePoint - $660;
    $6F0..$6F9: Result := CodePoint - $6F0;
    $966..$96F: Result := CodePoint - $966;
    $FF10..$FF19: Result := CodePoint - $FF10;
    else Result := -1;
  end;
end;

function NumbersOf(const Text: string): string;
var
  Position, Digit: integer;
  Digits: string;                            // of the open run; '0' while all are 0

  procedure CloseRun();
  begin
    if Digits = '' then exit;
    if Result <> '' then Result := Result + ' ';
    Result := Result + Digits;
    Digits := '';
  end;

begin
  Result := '';
  Digits := '';
  Position := 1;
  while Position <= Length(Text) do
  begin
    Digit := DigitValue(NextCodePoint(Text, Position));
    if Digit < 0 then CloseRun()
    else if Digits = '0' then Digits := IntToStr(Digit)
    else Digits := Digits + IntToStr(Digit);
  end;
  CloseRun();
end;

function SharedTrigramCount(const First, Second: TWebUITrigrams): integer;
var
  FirstPos, SecondPos: integer;
begin
  Result := 0;
  FirstPos := 0;
  SecondPos := 0;
  while (FirstPos < Length(First)) and (SecondPos < Length(Second)) do
    if First[FirstPos] < Second[SecondPos] then Inc(FirstPos)
    else if First[FirstPos] > Second[SecondPos] then Inc(SecondPos)
    else
    begin
      Inc(Result);
      Inc(FirstPos);
      Inc(SecondPos);
    end;
end;

function TrigramSimilarity(const First, Second: TWebUITrigrams): double;
var
  SharedCount: integer;
begin
  SharedCount := SharedTrigramCount(First, Second);
  Result := SharedCount / Max(1, Length(First) + Length(Second) - SharedCount);
end;

{ TWebUIDuplicateFinder }

constructor TWebUIDuplicateFinder.Create(AMatch: TWebUIDuplicateMatch;
  AMaxRowCount: integer; AOnSignatures: TThreadMethod);
begin
  inherited Create();
  FMatch := AMatch;
  FOnSignatures := AOnSignatures;
  FHasher := TNeuralMinHasher.Create(csHashCount, 1);
  FHasher.Bands := csBands[AMatch];
  SetLength(FRows, AMaxRowCount);
  SetLength(FTrigrams, AMaxRowCount);
  SetLength(FNumbers, AMaxRowCount);
  SetLength(FComparedFor, AMaxRowCount);
  FRowOfText := specialize TDictionary<string, integer>.Create();
  FSignatures := specialize TDictionary<UInt64, TNeuralMinHashSignature>.Create();
  FBuckets := specialize TDictionary<UInt64, TIntegerDynArray>.Create();
end;

destructor TWebUIDuplicateFinder.Destroy;
begin
  FBuckets.Free;
  FSignatures.Free;
  FRowOfText.Free;
  FHasher.Free;
  inherited Destroy;
end;

function TWebUIDuplicateFinder.GetRow(RowPos: integer): TWebUIDuplicateRow;
begin
  Result := FRows[RowPos];
end;

function TWebUIDuplicateFinder.SignatureOfTrigram(Trigram: UInt64):
  TNeuralMinHashSignature;
const
  csCodePointMask = (1 shl csCodePointBits) - 1;
var
  CharPos: integer;
  CodePoint: cardinal;
  Shingle: string;
begin
  if FSignatures.TryGetValue(Trigram, Result) then exit;
  Shingle := '';
  for CharPos := 2 downto 0 do
  begin
    CodePoint := (Trigram shr (CharPos * csCodePointBits)) and csCodePointMask;
    // ComputeSignature would split the trigram at a space.
    if CodePoint = 32 then CodePoint := Ord('_');
    Shingle := Shingle + CodePointToUTF8(CodePoint);
  end;
  Result := FHasher.ComputeSignature(Shingle);
  if FSignatures.Count < csMaxKeptSignatures then FSignatures.Add(Trigram, Result);
  Inc(FNewSignatureCount);
  if (FNewSignatureCount mod csReportSignatures = 0) and
    Assigned(FOnSignatures) then FOnSignatures();
end;

function TWebUIDuplicateFinder.SignatureOf(const Trigrams: TWebUITrigrams):
  TNeuralMinHashSignature;
var
  HashPos: integer;
  Trigram: UInt64;
  Signature: TNeuralMinHashSignature;
begin
  Result := nil;
  SetLength(Result, csHashCount);
  for HashPos := 0 to csHashCount - 1 do Result[HashPos] := High(UInt64);
  for Trigram in Trigrams do
  begin
    Signature := SignatureOfTrigram(Trigram);
    for HashPos := 0 to csHashCount - 1 do
      if Signature[HashPos] < Result[HashPos] then
        Result[HashPos] := Signature[HashPos];
  end;
end;

// Rows with other Numbers share no key, so look-alike codes fill no bucket. The
// products wrap around by design; a key shared by chance costs a comparison.
{$PUSH}
{$Q-}{$R-}
function TWebUIDuplicateFinder.BandKeys(const Signature: TNeuralMinHashSignature;
  const Numbers: string): TWebUITrigrams;
const
  csKeyPrime: UInt64 = 1099511628211;
var
  BandPos, HashPos: integer;
  Key, NumbersHash: UInt64;
begin
  Result := nil;
  SetLength(Result, FHasher.Bands);
  NumbersHash := FNV1a64(Numbers);
  for BandPos := 0 to FHasher.Bands - 1 do
  begin
    Key := NumbersHash xor UInt64(BandPos + 1);
    for HashPos := BandPos * FHasher.Rows to (BandPos + 1) * FHasher.Rows - 1 do
    begin
      Key := (Key xor Signature[HashPos]) * csKeyPrime;
      Key := Key xor (Key shr 32);
    end;
    Result[BandPos] := Key;
  end;
end;
{$POP}

// The form of Text that equal texts share, '' for a blank one. IsOnlyEqual:
// similar texts do not match it.
function TWebUIDuplicateFinder.ComparableOf(const Text: string;
  out IsOnlyEqual: boolean): string;
var
  IsShort: boolean;
begin
  Result := ComparableText(Text, false);
  IsShort := CodePointCount(Result) < csMinSimilarChars;
  // Else "C++" would equal "C#".
  if IsShort then Result := ComparableText(Text, true);
  IsOnlyEqual := IsShort or (FMatch = wdmSame);
end;

// The numbers that similar texts must share; '' where a digit can be the typing
// error.
function TWebUIDuplicateFinder.NumbersToCompare(const Comparable: string): string;
begin
  if FMatch = wdmNear then Result := NumbersOf(Comparable) else Result := '';
end;

// The most similar row that shares a bucket of Keys, the band keys of Trigrams,
// and has the same Numbers; wdkNone when none is similar enough.
function TWebUIDuplicateFinder.MostSimilarRow(const Trigrams,
  Keys: TWebUITrigrams; const Numbers: string): TWebUIDuplicateRow;
var
  Key: UInt64;
  Bucket: TIntegerDynArray;
  FirstRow, TrigramCount, FirstCount, SharedCount, UnionCount: integer;
  BestShared, BestUnion: integer;
  Difference: int64;
begin
  Result.Kind := wdkNone;
  Result.FirstRow := -1;
  TrigramCount := Length(Trigrams);
  BestShared := 0;
  BestUnion := 1;
  Inc(FSearchCount);
  for Key in Keys do
  begin
    if not FBuckets.TryGetValue(Key, Bucket) then continue;
    for FirstRow in Bucket do
    begin
      if FComparedFor[FirstRow] = FSearchCount then continue;
      FComparedFor[FirstRow] := FSearchCount;
      if FNumbers[FirstRow] <> Numbers then continue;
      FirstCount := Length(FTrigrams[FirstRow]);
      // Texts of very different lengths cannot be similar enough.
      if Min(TrigramCount, FirstCount) * 100 < csLeastPercents[FMatch] *
        Max(TrigramCount, FirstCount) then continue;
      SharedCount := SharedTrigramCount(Trigrams, FTrigrams[FirstRow]);
      UnionCount := TrigramCount + FirstCount - SharedCount;
      if SharedCount * 100 < csLeastPercents[FMatch] * UnionCount then continue;
      Difference := int64(SharedCount) * BestUnion - int64(BestShared) * UnionCount;
      if (Difference > 0) or ((Difference = 0) and (FirstRow < Result.FirstRow)) then
      begin
        Result.Kind := wdkNear;
        Result.FirstRow := FirstRow;
        BestShared := SharedCount;
        BestUnion := UnionCount;
      end;
    end;
  end;
  Result.Similarity := BestShared / BestUnion;
end;

// Lets later searches find row RowPos.
procedure TWebUIDuplicateFinder.EnterBuckets(RowPos: integer;
  const Keys: TWebUITrigrams);
var
  Key: UInt64;
  Bucket: TIntegerDynArray;
begin
  for Key in Keys do
  begin
    if not FBuckets.TryGetValue(Key, Bucket) then Bucket := nil;
    if Length(Bucket) >= csMaxBucketRows then continue;
    Insert(RowPos, Bucket, Length(Bucket));
    FBuckets.AddOrSetValue(Key, Bucket);
  end;
end;

procedure TWebUIDuplicateFinder.PlaceRow(const Text: string;
  JoinsSimilar: boolean);
var
  RowPos, EqualRow: integer;
  Comparable, Numbers: string;
  IsOnlyEqual: boolean;
  Trigrams, Keys: TWebUITrigrams;
  Similar: TWebUIDuplicateRow;
begin
  RowPos := FRowCount;
  Inc(FRowCount);
  FRows[RowPos].Kind := wdkBlank;
  FRows[RowPos].FirstRow := RowPos;
  FRows[RowPos].Similarity := 1;
  Comparable := ComparableOf(Text, IsOnlyEqual);
  if Comparable = '' then exit;
  if FRowOfText.TryGetValue(Comparable, EqualRow) then
  begin
    FRows[RowPos] := FRows[EqualRow];
    if FRows[EqualRow].Kind = wdkFirst then FRows[RowPos].Kind := wdkSame;
    exit;
  end;
  FRowOfText.Add(Comparable, RowPos);
  FRows[RowPos].Kind := wdkFirst;
  if IsOnlyEqual then exit;
  Trigrams := TrigramsOf(Comparable);
  Numbers := NumbersToCompare(Comparable);
  Keys := BandKeys(SignatureOf(Trigrams), Numbers);
  if JoinsSimilar then
  begin
    Similar := MostSimilarRow(Trigrams, Keys, Numbers);
    if Similar.Kind = wdkNear then
    begin
      FRows[RowPos] := Similar;
      exit;
    end;
  end;
  FTrigrams[RowPos] := Trigrams;
  FNumbers[RowPos] := Numbers;
  EnterBuckets(RowPos, Keys);
end;

procedure TWebUIDuplicateFinder.AddRow(const Text: string);
begin
  PlaceRow(Text, true);
end;

procedure TWebUIDuplicateFinder.IndexRow(const Text: string);
begin
  PlaceRow(Text, false);
end;

function TWebUIDuplicateFinder.FindRow(const Text: string): TWebUIDuplicateRow;
var
  Comparable, Numbers: string;
  IsOnlyEqual: boolean;
  Trigrams: TWebUITrigrams;
begin
  Result.Kind := wdkNone;
  Result.FirstRow := -1;
  Result.Similarity := 0;
  Comparable := ComparableOf(Text, IsOnlyEqual);
  if Comparable = '' then Result.Kind := wdkBlank
  else if FRowOfText.TryGetValue(Comparable, Result.FirstRow) then
  begin
    Result.Kind := wdkSame;
    Result.Similarity := 1;
  end
  else if IsOnlyEqual then Result.FirstRow := -1
  else
  begin
    Trigrams := TrigramsOf(Comparable);
    Numbers := NumbersToCompare(Comparable);
    Result := MostSimilarRow(Trigrams, BandKeys(SignatureOf(Trigrams), Numbers),
      Numbers);
  end;
end;

{ TWebUIDuplicateRowsJob }

procedure TWebUIDuplicateRowsJob.ReportRow();
begin
  ReportStep(FRowNumber / FRowCount, FRowNumber, FRowCount, Format('Row %s of %s',
    [CountText(FRowNumber), CountText(FRowCount)]));
end;

procedure TWebUIDuplicateRowsJob.BeginRow();
begin
  Inc(FRowNumber);
end;

procedure TWebUIDuplicateRowsJob.EndRow();
begin
  if FRowNumber mod csReportRows = 0 then ReportRow();
end;

{ TWebUIFindDuplicatesJob }

function ColumnTitle(const Table: TWebUIDuplicatesTable; ColumnPos: integer):
  string;
begin
  Result := WebUIOneLineStart(Table.Columns[ColumnPos], csMaxColumnNameBytes);
  if Result = '' then Result := Format('Column %d', [ColumnPos + 1]);
end;

function ComparedColumnTitle(const Table: TWebUIDuplicatesTable): string;
begin
  Result := ColumnTitle(Table, Table.Column);
end;

constructor TWebUIFindDuplicatesJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUIDuplicatesTable; AMatch: TWebUIDuplicateMatch;
  AStepDelayMs: integer);
begin
  inherited Create(csWebUIFindDuplicatesKind, WebUIJobTitle('Duplicates',
    ComparedColumnTitle(ATable)), AStore, TJSONObject.Create(['column',
    ComparedColumnTitle(ATable), 'match', csWebUIDuplicateMatchNames[
    AMatch], 'source', TJSONObject.Create(['kind', 'upload', 'name',
    ATable.SourceName])]), csWebUISavedTableExtension, AStepDelayMs);
  FTable := ATable;
  FMatch := AMatch;
  FRowCount := Length(ATable.Texts);
  FDoingText := 'finding the duplicates';
  FSmallerText := 'Use fewer rows or columns.';
end;

function TWebUIFindDuplicatesJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The duplicates were not found (' + Reason + '). Use fewer rows or' +
    ' another column, then try again.';
end;

procedure TWebUIFindDuplicatesJob.SaveGroups(const FileName: string;
  Finder: TWebUIDuplicateFinder; Info: TJSONObject);
var
  Table: TJSONObject;
  Groups: TJSONArray;
  GroupRows: array of TJSONArray;    // by first row; nil: a group of one row
  MemberCounts: TIntegerDynArray;
  RowPos, FirstRow, RepeatCount: integer;
begin
  GroupRows := nil;
  MemberCounts := nil;
  SetLength(GroupRows, Finder.RowCount);
  SetLength(MemberCounts, Finder.RowCount);
  for RowPos := 0 to Finder.RowCount - 1 do
    Inc(MemberCounts[Finder.Rows[RowPos].FirstRow]);
  RepeatCount := 0;
  Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'name',
    FTable.SourceName, 'columns', StringArrayJSON(FTable.Columns), 'column',
    FTable.Column, 'match', csWebUIDuplicateMatchNames[FMatch]]);
  try
    Groups := TJSONArray.Create;
    Table.Add('groups', Groups);
    for RowPos := 0 to Finder.RowCount - 1 do
    begin
      FirstRow := Finder.Rows[RowPos].FirstRow;
      if MemberCounts[FirstRow] < 2 then continue;
      if RowPos = FirstRow then
      begin
        GroupRows[RowPos] := TJSONArray.Create;
        Groups.Add(TJSONObject.Create(['rows', GroupRows[RowPos]]));
      end
      else Inc(RepeatCount);
      GroupRows[FirstRow].Add(TJSONObject.Create(['row', RowPos, 'kind',
        csWebUIDuplicateKindNames[Finder.Rows[RowPos].Kind], 'similarity',
        TWebUIPlainNumber.Create(RoundTo(Finder.Rows[RowPos].Similarity, -4))]));
    end;
    Info.Add('row_count', Finder.RowCount);
    Info.Add('group_count', Groups.Count);
    Info.Add('repeat_count', RepeatCount);
    Info.Add('preview', ComparedColumnTitle(FTable));
    Table.Add('rows', GetJSON(FTable.RowsText));
    CheckCancelled();
    SaveTextFile(FileName, Table.AsJSON);
  finally
    Table.Free;
  end;
end;

procedure TWebUIFindDuplicatesJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Finder: TWebUIDuplicateFinder;
  Text: string;
begin
  Finder := TWebUIDuplicateFinder.Create(FMatch, FRowCount, @ReportRow);
  try
    for Text in FTable.Texts do
    begin
      BeginRow();
      Finder.AddRow(Text);
      EndRow();
    end;
    ReportProgress(-1, 0, 0, 'Saving the table');
    SaveGroups(FileName, Finder, Info);
  finally
    Finder.Free;
  end;
end;

procedure TWebUIFindDuplicatesJob.Finished();
begin
  // The job list keeps finished jobs.
  FTable := Default(TWebUIDuplicatesTable);
  inherited Finished();
end;

{ The request }

// Reads "columns" and counts their characters; '' or what to correct.
function ColumnsProblem(Node: TJSONData; var Table: TWebUIDuplicatesTable): string;
var
  ColumnPos: integer;
begin
  if not (Node is TJSONArray) or (Node.Count = 0) or
    (Node.Count > csWebUIDuplicatesMaxColumns) then
    Exit(Format('"columns" must be a list of 1 to %d names.',
      [csWebUIDuplicatesMaxColumns]));
  if not CountTextItems(Node, Table.SourceChars) then
    Exit('Each name in "columns" must be a text.');
  SetLength(Table.Columns, Node.Count);
  for ColumnPos := 0 to Node.Count - 1 do
    Table.Columns[ColumnPos] := Node.Items[ColumnPos].AsString;
  Result := '';
end;

// Reads "rows" after the columns; '' or what to correct.
function RowsProblem(Node: TJSONData; const Rule: TWebUITableRule;
  var Table: TWebUIDuplicatesTable): string;
var
  RowPos, ColumnCount, CharCount, TotalChars: integer;
begin
  if not (Node is TJSONArray) then
    Exit('"rows" must be a list of rows.');
  if (Node.Count < Rule.MinRows) or (Node.Count > csWebUIDuplicatesMaxRows) then
    Exit(Format('%s needs %d to %s rows; this table has %s.', [Rule.ToolName,
      Rule.MinRows, CountText(csWebUIDuplicatesMaxRows), CountText(Node.Count)]));
  ColumnCount := Length(Table.Columns);
  if Node.Count * ColumnCount > csWebUIDuplicatesMaxCells then
    Exit(Format('The table has %s cells; the limit is %s. Leave out columns or' +
      ' rows.', [CountText(Node.Count * ColumnCount),
      CountText(csWebUIDuplicatesMaxCells)]));
  SetLength(Table.Texts, Node.Count);
  TotalChars := 0;
  for RowPos := 0 to Node.Count - 1 do
  begin
    if not (Node.Items[RowPos] is TJSONArray) or
      (Node.Items[RowPos].Count <> ColumnCount) or
      not CountTextItems(Node.Items[RowPos], Table.SourceChars) then
      Exit(Format('Row %d must be a list of %d texts, one per column.',
        [RowPos + 1, ColumnCount]));
    Table.Texts[RowPos] := Node.Items[RowPos].Items[Table.Column].AsString;
    CharCount := CodePointCount(Table.Texts[RowPos]);
    if CharCount > Rule.MaxTextChars then
      Exit(Format('Row %d: the text %s is longer than %s characters.' +
        ' Shorten it, or choose another column.', [RowPos + 1, Rule.Purpose,
        CountText(Rule.MaxTextChars)]));
    Inc(TotalChars, CharCount);
  end;
  if TotalChars > Rule.MaxTotalChars then
    Exit(Format('The texts %s have %s characters together; the limit is %s.' +
      ' Leave out rows, or choose another column.', [Rule.Purpose,
      CountText(TotalChars), CountText(Rule.MaxTotalChars)]));
  if Table.SourceChars > csWebUIDuplicatesMaxSourceChars then
    Exit(Format('The table has %s characters; the limit is %s. Leave out columns' +
      ' or rows.', [CountText(Table.SourceChars),
      CountText(csWebUIDuplicatesMaxSourceChars)]));
  Table.RowsText := Node.AsJSON;
  Result := '';
end;

function DuplicatesTableRule(const ToolName: string; MinRows: integer):
  TWebUITableRule;
begin
  Result.ToolName := ToolName;
  Result.Purpose := 'to compare';
  Result.MinRows := MinRows;
  Result.MaxTextChars := csWebUIDuplicatesMaxTextChars;
  Result.MaxTotalChars := csWebUIDuplicatesMaxTotalChars;
end;

function CheckComparedTable(TableObject: TJSONObject;
  const Fields: array of string; HasMathError: boolean;
  const Rule: TWebUITableRule; out Table: TWebUIDuplicatesTable; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  DecimalMark: char;
  Problem: string;

  function Refuse(const Code, Text: string): boolean;
  begin
    Result := WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

begin
  Table := Default(TWebUIDuplicatesTable);
  // "decimal" is no field here, so DecimalMark has no use.
  if not CheckTableFields(TableObject, Fields, Table.SourceName, DecimalMark,
    Status, ErrorCode, ErrorText) then Exit(false);
  Problem := ColumnsProblem(FindRequestValue(TableObject, 'columns'), Table);
  if Problem <> '' then Exit(Refuse('columns_invalid', Problem));
  Node := FindRequestValue(TableObject, 'column');
  if HasMathError or not IsWebUINumberIn(Node, 0, High(Table.Columns), true) then
    Exit(Refuse('column_invalid', Format('"column" must be the position of the' +
      ' column %s, 0 to %d.', [Rule.Purpose, High(Table.Columns)])));
  Table.Column := Node.AsInteger;
  Problem := RowsProblem(FindRequestValue(TableObject, 'rows'), Rule, Table);
  Result := (Problem = '') or Refuse('rows_invalid', Problem);
end;

function CheckDuplicateMatch(RequestObject: TJSONObject;
  out Match: TWebUIDuplicateMatch; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  MatchPos: integer;
begin
  Match := wdmSame;
  Node := FindRequestValue(RequestObject, 'match');
  MatchPos := -1;
  if Node is TJSONString then
    MatchPos := IndexStr(Node.AsString, csWebUIDuplicateMatchNames);
  if MatchPos < 0 then
    Exit(WebUIRefuse(400, 'match_invalid', '"match" must be "same", "near" or' +
      ' "loose".', Status, ErrorCode, ErrorText));
  Match := TWebUIDuplicateMatch(MatchPos);
  Result := true;
end;

function TableLimitsJSON(const Rule: TWebUITableRule): TJSONObject;
begin
  // The shared names are those of AddListLimits.
  Result := TJSONObject.Create([
    'min_texts', Rule.MinRows,
    'max_texts', csWebUIDuplicatesMaxRows,
    'max_text_chars', Rule.MaxTextChars,
    'max_total_chars', Rule.MaxTotalChars,
    'max_source_columns', csWebUIDuplicatesMaxColumns,
    'max_source_rows', csWebUIDuplicatesMaxRows,
    'max_source_cells', csWebUIDuplicatesMaxCells,
    'max_source_chars', csWebUIDuplicatesMaxSourceChars,
    'max_body_bytes', csWebUIDuplicatesMaxBodyBytes]);
end;

{ TWebUIFindDuplicatesFeature }

constructor TWebUIFindDuplicatesFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIFindDuplicatesKind, 'duplicates_jobs_busy',
    'Duplicates are being searched in another table. Wait until that is done,' +
    ' or stop it, then try again.');
end;

procedure TWebUIFindDuplicatesFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUIFindDuplicatesPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUIFindDuplicatesPath, @HandleFind,
    TableBodyRule(csWebUIDuplicatesMaxBodyBytes, 'Leave out columns or rows'));
end;

procedure TWebUIFindDuplicatesFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'limits', TableLimitsJSON(
    DuplicatesTableRule('Find Duplicates', csWebUIDuplicatesMinRows)));
end;

procedure TWebUIFindDuplicatesFeature.HandleFind(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Table: TWebUIDuplicatesTable;
  Match: TWebUIDuplicateMatch;
  Status: integer;
  ErrorCode, ErrorText: string;
  HasMathError: boolean;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Job := nil;
  try
    // First: later code could raise the pending error.
    HasMathError := HasPendingMathError();
    if CheckComparedTable(RequestObject, csRequestFields, HasMathError,
      DuplicatesTableRule('Find Duplicates', csWebUIDuplicatesMinRows), Table,
      Status, ErrorCode, ErrorText) and CheckDuplicateMatch(RequestObject, Match,
      Status, ErrorCode, ErrorText) then
      Job := TWebUIFindDuplicatesJob.Create(FStore, Table, Match,
        Handler.Options.TestStepDelayMs);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
