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
// share many of their trigrams, the runs of three characters; MinHash finds the
// pairs to compare. No model is needed.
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

  TWebUIDuplicateKind = (wdkBlank, wdkFirst, wdkSame, wdkNear);

  // Every row that is not blank is the first of a group or belongs to one;
  // most groups have one row.
  TWebUIDuplicateRow = record
    Kind: TWebUIDuplicateKind;
    FirstRow: integer;        // of its group, from 0
    Similarity: double;       // to the first row, 0 to 1
  end;

  // Trigrams of a text: 21 bits per character, sorted, each one once.
  TWebUITrigrams = array of UInt64;

  // Groups the texts of up to RowCount rows, which AddRow takes in their order.
  // Coded by Claude (AI).
  TWebUIDuplicateFinder = class(TObject)
  private
    FMatch: TWebUIDuplicateMatch;
    FOnSignatures: TThreadMethod;
    FHasher: TNeuralMinHasher;
    FRowCount, FNewSignatureCount: integer;
    FRows: array of TWebUIDuplicateRow;
    FTrigrams: array of TWebUITrigrams;      // of the first rows only
    FComparedFor: TIntegerDynArray;          // the last row each was compared with
    FRowOfText: specialize TDictionary<string, integer>;
    FSignatures: specialize TDictionary<UInt64, TNeuralMinHashSignature>;
    FBuckets: specialize TDictionary<UInt64, TIntegerDynArray>;
    function GetRow(RowPos: integer): TWebUIDuplicateRow;
    function SignatureOfTrigram(Trigram: UInt64): TNeuralMinHashSignature;
    function BandKeys(const Signature: TNeuralMinHashSignature): TWebUITrigrams;
    procedure PlaceRow(RowPos: integer);
  public
    // AOnSignatures (nil: none) is called after every 256 new signatures; it may
    // raise to end the work.
    constructor Create(AMatch: TWebUIDuplicateMatch; AMaxRowCount: integer;
      AOnSignatures: TThreadMethod);
    destructor Destroy; override;
    procedure AddRow(const Text: string);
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
    Match: TWebUIDuplicateMatch;
    Texts: TStringArray;                     // its cells, as they were sent
    // The JSON of "rows". As text, because its nodes take many times the memory
    // while the job waits.
    RowsText: string;
  end;

  // Finds the groups and saves the table with them.
  // Coded by Claude (AI).
  TWebUIFindDuplicatesJob = class(TWebUIOutputJob)
  private
    FTable: TWebUIDuplicatesTable;
    FRowNumber: integer;                     // the row at work, from 1
    procedure ReportRow();
    procedure SaveGroups(const FileName: string; Finder: TWebUIDuplicateFinder;
      Info: TJSONObject);
  protected
    procedure Finished(); override;
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore;
      const ATable: TWebUIDuplicatesTable; AStepDelayMs: integer);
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
    ('blank', 'first', 'same', 'near');

// Text composed (NFC) and in lower case, each run of white space as one space
// and none at the ends. Without KeepsPunctuation, punctuation is white space.
function ComparableText(const Text: string; KeepsPunctuation: boolean): string;
function TrigramsOf(const Text: string): TWebUITrigrams;
// The trigrams both have / those at least one has.
function TrigramSimilarity(const First, Second: TWebUITrigrams): double;
// Reads a request into Table; false with the refusal.
function CheckDuplicatesRequest(RequestObject: TJSONObject;
  out Table: TWebUIDuplicatesTable; out Status: integer;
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

// The products wrap around by design. Two bands with one key by chance only
// cost a comparison.
{$PUSH}
{$Q-}{$R-}
function TWebUIDuplicateFinder.BandKeys(const Signature: TNeuralMinHashSignature):
  TWebUITrigrams;
const
  csKeyPrime: UInt64 = 1099511628211;
var
  BandPos, HashPos: integer;
  Key: UInt64;
begin
  Result := nil;
  SetLength(Result, FHasher.Bands);
  for BandPos := 0 to FHasher.Bands - 1 do
  begin
    Key := BandPos + 1;
    for HashPos := BandPos * FHasher.Rows to (BandPos + 1) * FHasher.Rows - 1 do
    begin
      Key := (Key xor Signature[HashPos]) * csKeyPrime;
      Key := Key xor (Key shr 32);
    end;
    Result[BandPos] := Key;
  end;
end;
{$POP}

// Joins row RowPos to the most similar first row, or makes it a first row that
// later rows can find.
procedure TWebUIDuplicateFinder.PlaceRow(RowPos: integer);
var
  Keys: TWebUITrigrams;
  Key: UInt64;
  Bucket: TIntegerDynArray;
  FirstRow, TrigramCount, FirstCount, SharedCount, UnionCount: integer;
  BestRow, BestShared, BestUnion: integer;
  Difference: int64;
begin
  TrigramCount := Length(FTrigrams[RowPos]);
  Keys := BandKeys(SignatureOf(FTrigrams[RowPos]));
  BestRow := -1;
  BestShared := 0;
  BestUnion := 1;
  for Key in Keys do
  begin
    if not FBuckets.TryGetValue(Key, Bucket) then continue;
    for FirstRow in Bucket do
    begin
      if FComparedFor[FirstRow] = RowPos then continue;
      FComparedFor[FirstRow] := RowPos;
      FirstCount := Length(FTrigrams[FirstRow]);
      // Texts of very different lengths cannot be similar enough.
      if Min(TrigramCount, FirstCount) * 100 < csLeastPercents[FMatch] *
        Max(TrigramCount, FirstCount) then continue;
      SharedCount := SharedTrigramCount(FTrigrams[RowPos], FTrigrams[FirstRow]);
      UnionCount := TrigramCount + FirstCount - SharedCount;
      if SharedCount * 100 < csLeastPercents[FMatch] * UnionCount then continue;
      Difference := int64(SharedCount) * BestUnion - int64(BestShared) * UnionCount;
      if (Difference > 0) or ((Difference = 0) and (FirstRow < BestRow)) then
      begin
        BestRow := FirstRow;
        BestShared := SharedCount;
        BestUnion := UnionCount;
      end;
    end;
  end;
  if BestRow >= 0 then
  begin
    FRows[RowPos].Kind := wdkNear;
    FRows[RowPos].FirstRow := BestRow;
    FRows[RowPos].Similarity := BestShared / BestUnion;
    FTrigrams[RowPos] := nil;
    exit;
  end;
  for Key in Keys do
  begin
    if not FBuckets.TryGetValue(Key, Bucket) then Bucket := nil;
    if Length(Bucket) >= csMaxBucketRows then continue;
    Insert(RowPos, Bucket, Length(Bucket));
    FBuckets.AddOrSetValue(Key, Bucket);
  end;
end;

procedure TWebUIDuplicateFinder.AddRow(const Text: string);
var
  RowPos, EqualRow: integer;
  Comparable: string;
  IsShort: boolean;
begin
  RowPos := FRowCount;
  Inc(FRowCount);
  FRows[RowPos].Kind := wdkBlank;
  FRows[RowPos].FirstRow := RowPos;
  FRows[RowPos].Similarity := 1;
  Comparable := ComparableText(Text, false);
  IsShort := CodePointCount(Comparable) < csMinSimilarChars;
  // Else "C++" would equal "C#".
  if IsShort then Comparable := ComparableText(Text, true);
  if Comparable = '' then exit;
  if FRowOfText.TryGetValue(Comparable, EqualRow) then
  begin
    FRows[RowPos] := FRows[EqualRow];
    if FRows[EqualRow].Kind = wdkFirst then FRows[RowPos].Kind := wdkSame;
    exit;
  end;
  FRowOfText.Add(Comparable, RowPos);
  FRows[RowPos].Kind := wdkFirst;
  if IsShort or (FMatch = wdmSame) then exit;
  FTrigrams[RowPos] := TrigramsOf(Comparable);
  PlaceRow(RowPos);
end;

{ TWebUIFindDuplicatesJob }

function ComparedColumnTitle(const Table: TWebUIDuplicatesTable): string;
begin
  Result := WebUIOneLineStart(Table.Columns[Table.Column], csMaxColumnNameBytes);
  if Result = '' then Result := Format('Column %d', [Table.Column + 1]);
end;

constructor TWebUIFindDuplicatesJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUIDuplicatesTable; AStepDelayMs: integer);
begin
  inherited Create(csWebUIFindDuplicatesKind, WebUIJobTitle('Duplicates',
    ComparedColumnTitle(ATable)), AStore, TJSONObject.Create(['column',
    ComparedColumnTitle(ATable), 'match', csWebUIDuplicateMatchNames[
    ATable.Match], 'source', TJSONObject.Create(['kind', 'upload', 'name',
    ATable.SourceName])]), csWebUISavedTableExtension, AStepDelayMs);
  FTable := ATable;
  FDoingText := 'finding the duplicates';
  FSmallerText := 'Use fewer rows or columns.';
end;

function TWebUIFindDuplicatesJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The duplicates were not found (' + Reason + '). Use fewer rows or' +
    ' another column, then try again.';
end;

procedure TWebUIFindDuplicatesJob.ReportRow();
var
  RowCount: integer;
begin
  RowCount := Length(FTable.Texts);
  ReportStep(FRowNumber / RowCount, FRowNumber, RowCount, Format('Row %s of %s',
    [CountText(FRowNumber), CountText(RowCount)]));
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
    FTable.Column, 'match', csWebUIDuplicateMatchNames[FTable.Match]]);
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
  RowPos: integer;
begin
  Finder := TWebUIDuplicateFinder.Create(FTable.Match, Length(FTable.Texts),
    @ReportRow);
  try
    for RowPos := 0 to High(FTable.Texts) do
    begin
      FRowNumber := RowPos + 1;
      Finder.AddRow(FTable.Texts[RowPos]);
      if FRowNumber mod csReportRows = 0 then ReportRow();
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
function ColumnsProblem(Node: TJSONData; var Table: TWebUIDuplicatesTable;
  var SourceChars: integer): string;
var
  ColumnPos: integer;
begin
  if not (Node is TJSONArray) or (Node.Count = 0) or
    (Node.Count > csWebUIDuplicatesMaxColumns) then
    Exit(Format('"columns" must be a list of 1 to %d names.',
      [csWebUIDuplicatesMaxColumns]));
  if not CountTextItems(Node, SourceChars) then
    Exit('Each name in "columns" must be a text.');
  SetLength(Table.Columns, Node.Count);
  for ColumnPos := 0 to Node.Count - 1 do
    Table.Columns[ColumnPos] := Node.Items[ColumnPos].AsString;
  Result := '';
end;

// Reads "rows", of which SourceChars has the characters of the names; '' or
// what to correct.
function RowsProblem(Node: TJSONData; var Table: TWebUIDuplicatesTable;
  SourceChars: integer): string;
var
  RowPos, ColumnCount, CharCount, TotalChars: integer;
begin
  if not (Node is TJSONArray) then
    Exit('"rows" must be a list of rows.');
  if (Node.Count < csWebUIDuplicatesMinRows) or
    (Node.Count > csWebUIDuplicatesMaxRows) then
    Exit(Format('Find Duplicates needs %d to %s rows; this table has %s.',
      [csWebUIDuplicatesMinRows, CountText(csWebUIDuplicatesMaxRows),
      CountText(Node.Count)]));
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
      not CountTextItems(Node.Items[RowPos], SourceChars) then
      Exit(Format('Row %d must be a list of %d texts, one per column.',
        [RowPos + 1, ColumnCount]));
    Table.Texts[RowPos] := Node.Items[RowPos].Items[Table.Column].AsString;
    CharCount := CodePointCount(Table.Texts[RowPos]);
    if CharCount > csWebUIDuplicatesMaxTextChars then
      Exit(Format('Row %d: the text to compare is longer than %s characters.' +
        ' Shorten it, or choose another column.', [RowPos + 1,
        CountText(csWebUIDuplicatesMaxTextChars)]));
    Inc(TotalChars, CharCount);
  end;
  if TotalChars > csWebUIDuplicatesMaxTotalChars then
    Exit(Format('The texts to compare have %s characters together; the limit is' +
      ' %s. Leave out rows, or choose another column.', [CountText(TotalChars),
      CountText(csWebUIDuplicatesMaxTotalChars)]));
  if SourceChars > csWebUIDuplicatesMaxSourceChars then
    Exit(Format('The table has %s characters; the limit is %s. Leave out columns' +
      ' or rows.', [CountText(SourceChars),
      CountText(csWebUIDuplicatesMaxSourceChars)]));
  Table.RowsText := Node.AsJSON;
  Result := '';
end;

function CheckDuplicatesRequest(RequestObject: TJSONObject;
  out Table: TWebUIDuplicatesTable; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  DecimalMark: char;
  Problem: string;
  MatchPos, SourceChars: integer;
  HasMathError: boolean;

  function Refuse(const Code, Text: string): boolean;
  begin
    Result := WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

begin
  Table := Default(TWebUIDuplicatesTable);
  HasMathError := HasPendingMathError();
  // "decimal" is no field here, so DecimalMark has no use.
  if not CheckTableFields(RequestObject, csRequestFields, Table.SourceName,
    DecimalMark, Status, ErrorCode, ErrorText) then Exit(false);
  SourceChars := 0;
  Problem := ColumnsProblem(FindRequestValue(RequestObject, 'columns'), Table,
    SourceChars);
  if Problem <> '' then Exit(Refuse('columns_invalid', Problem));
  Node := FindRequestValue(RequestObject, 'column');
  if HasMathError or not IsWebUINumberIn(Node, 0, High(Table.Columns), true) then
    Exit(Refuse('column_invalid', Format('"column" must be the position of the' +
      ' column to compare, 0 to %d.', [High(Table.Columns)])));
  Table.Column := Node.AsInteger;
  Node := FindRequestValue(RequestObject, 'match');
  MatchPos := -1;
  if Node is TJSONString then
    MatchPos := IndexStr(Node.AsString, csWebUIDuplicateMatchNames);
  if MatchPos < 0 then
    Exit(Refuse('match_invalid', '"match" must be "same", "near" or "loose".'));
  Table.Match := TWebUIDuplicateMatch(MatchPos);
  Problem := RowsProblem(FindRequestValue(RequestObject, 'rows'), Table,
    SourceChars);
  Result := (Problem = '') or Refuse('rows_invalid', Problem);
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
  // The shared names are those of AddListLimits.
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'min_texts', csWebUIDuplicatesMinRows,
    'max_texts', csWebUIDuplicatesMaxRows,
    'max_text_chars', csWebUIDuplicatesMaxTextChars,
    'max_total_chars', csWebUIDuplicatesMaxTotalChars,
    'max_source_columns', csWebUIDuplicatesMaxColumns,
    'max_source_rows', csWebUIDuplicatesMaxRows,
    'max_source_cells', csWebUIDuplicatesMaxCells,
    'max_source_chars', csWebUIDuplicatesMaxSourceChars,
    'max_body_bytes', csWebUIDuplicatesMaxBodyBytes]));
end;

procedure TWebUIFindDuplicatesFeature.HandleFind(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Table: TWebUIDuplicatesTable;
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Job := nil;
  try
    if CheckDuplicatesRequest(RequestObject, Table, Status, ErrorCode,
      ErrorText) then
      Job := TWebUIFindDuplicatesJob.Create(FStore, Table,
        Handler.Options.TestStepDelayMs);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
