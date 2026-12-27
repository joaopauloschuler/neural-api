unit uwebuitablecolumns;

(*
uwebuitablecolumns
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

// uwebuitablecolumns -- tables whose columns have a type, number, category or
// ignore: the checks of a request that sends one, and the encoding of the rows
// as inputs of a network or of a distance.

{$mode objfpc}{$H+}

interface

uses
  SysUtils, Types, fpjson, neuralvolume;

const
  csWebUITypedTableMaxColumns = 50;
  csWebUITypedTableMaxCells = 500000;
  csWebUITypedTableMaxCellChars = 1000;
  csWebUITypedTableMaxNameChars = 200;   // of a column
  // The most values of a category with an input of their own.
  csWebUIMaxCategoryInputs = 50;

type
  TWebUITypedColumnType = (wtyNumber, wtyCategory, wtyIgnore);

  TWebUITypedColumn = record
    Name: string;
    ColumnType: TWebUITypedColumnType;
  end;

  // The cells are trimmed texts; an empty one is missing. An object, so that a
  // tool can add its own fields.
  TWebUITypedTable = object
    SourceName: string;
    DecimalMark: char;
    Columns: array of TWebUITypedColumn;
    Rows: array of TStringArray;
  end;

  TWebUIValueCount = record
    Text: string;
    RowCount: integer;
  end;
  TWebUIValueCounts = array of TWebUIValueCount;

  // The one input a column of a row sets; InputPos < 0: none.
  TWebUIEncodedCell = record
    InputPos: integer;
    Value: TNeuralFloat;
  end;
  TWebUIEncodedRow = array of TWebUIEncodedCell;
  TWebUIEncodedRows = array of TWebUIEncodedRow;

  // How one column that is read becomes inputs. A number has an input for its
  // standardised value, a category one for each of Values, then one for any
  // other value; the last input is for a missing cell.
  TWebUIColumnEncoding = record
    Name: string;
    ColumnType: TWebUITypedColumnType;     // never wtyIgnore
    Mean, Scale: double;                   // wtyNumber
    Values: TStringArray;                  // wtyCategory: the most frequent first
    // Whether a learned row used the input; one that none used stays 0.
    HasOther, HasMissing: boolean;
    FirstInput: integer;
  end;
  TWebUIColumnEncodings = array of TWebUIColumnEncoding;

  // Encodes the rows of a table; the columns are found by name.
  // Coded by Claude (AI).
  TWebUIColumnEncoder = class(TObject)
  private
    FEncodings: TWebUIColumnEncodings;
    FInputCount: integer;
    procedure PlaceInputs();
  public
    // Learns every used column but LeftOutColumn (-1: none) from the rows
    // RowPositions. MissingSetsInput false: a missing cell sets no input.
    // IsRobustScale: see LearnColumnScale.
    constructor CreateFromRows(const Table: TWebUITypedTable;
      const RowPositions: TIntegerDynArray; LeftOutColumn: integer;
      MissingSetsInput: boolean = true; IsRobustScale: boolean = false);
    // From what EncodingsJSON gave; raises when damaged.
    constructor CreateFromJSON(EncodingNodes: TJSONArray);
    // The caller owns the result.
    function EncodingsJSON(): TJSONArray;
    // One encoded row per position, with one cell per encoding.
    function EncodeRows(const Table: TWebUITypedTable;
      const RowPositions: TIntegerDynArray): TWebUIEncodedRows;
    // Gives Volume the size InputCount and the inputs of Row.
    procedure FillInput(const Row: TWebUIEncodedRow; Volume: TNNetVolume);
    property Encodings: TWebUIColumnEncodings read FEncodings;
    property InputCount: integer read FInputCount;
  end;

const
  // The "type" of a column.
  csWebUITypedColumnTypeNames: array[TWebUITypedColumnType] of string =
    ('number', 'category', 'ignore');

// The different texts of Cells that are not empty by frequency, the most
// frequent first and equals in text order; at most MaxValues of them.
function CountValues(const Cells: TStringArray; MaxValues: integer):
  TWebUIValueCounts;
// The cells of a column in the rows RowPositions.
function ColumnCells(const Table: TWebUITypedTable; ColumnPos: integer;
  const RowPositions: TIntegerDynArray): TStringArray;
// The number of a filled cell; raises when it is not one.
function CellNumber(const Table: TWebUITypedTable;
  RowPos, ColumnPos: integer): double;
// The most decimals of a number cell of the column in the rows RowPositions.
function ColumnDecimals(const Table: TWebUITypedTable; ColumnPos: integer;
  const RowPositions: TIntegerDynArray): integer;
// The rows with a filled cell in a column that is not ignored.
function RowsWithUsedCell(const Table: TWebUITypedTable): TIntegerDynArray;
// Whether Count of the rows RowPositions differ in a column that is not ignored.
function HasDifferentRows(const Table: TWebUITypedTable;
  const RowPositions: TIntegerDynArray; Count: integer): boolean;
// The position of the column Name, -1 for none.
function FindColumn(const Table: TWebUITypedTable; const Name: string): integer;
// The "columns" of a table; the caller owns the result.
function TypedColumnsJSON(const Table: TWebUITypedTable): TJSONArray;

// The name and type of a column and, of a number, its mean and scale in the rows
// RowPositions; IsRobust: from its middle half, so that a huge one hides no other.
function LearnColumnScale(const Table: TWebUITypedTable; ColumnPos: integer;
  const RowPositions: TIntegerDynArray; IsRobust: boolean = false):
  TWebUIColumnEncoding;
// The last input of a column, for a missing cell.
function MissingInput(const Encoding: TWebUIColumnEncoding): integer;
// Value on the scale of a number column; an outlier is cut at 10 scales.
function StandardisedNumber(Value: double;
  const Encoding: TWebUIColumnEncoding): TNeuralFloat;
// The caller owns the result.
function ColumnEncodingJSON(const Encoding: TWebUIColumnEncoding): TJSONObject;
// Raises when a field is missing.
function ReadColumnEncoding(Node: TJSONObject): TWebUIColumnEncoding;

// Whether Node is a list of Minimum to csWebUITypedTableMaxColumns items.
function IsColumnCount(Node: TJSONData; Minimum: integer): boolean;
// Adds a column named NameNode to Table; '' or what to correct.
function AddTypedColumnProblem(NameNode: TJSONData;
  AColumnType: TWebUITypedColumnType; var Table: TWebUITypedTable): string;
// Reads "columns" of a request into Table; '' or what to correct.
function TypedColumnsProblem(Node: TJSONData; MinColumnCount: integer;
  var Table: TWebUITypedTable): string;
// Reads "rows" with a trimmed cell for each of the first ColumnCount columns
// and an empty one for the others; false with the refusal.
function CheckTypedRows(Node: TJSONData; ColumnCount, MaxRowCount: integer;
  var Table: TWebUITypedTable; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// The most inputs an encoder of Table without LeftOutColumn (-1: none) can have.
function MaxInputCount(const Table: TWebUITypedTable;
  LeftOutColumn: integer): integer;
// The checks of a tool that uses every column but the ignored ones; false with
// the refusal. "columns" of a request, of which one must be used, into Table.
function CheckUsedColumns(Node: TJSONData; var Table: TWebUITypedTable;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// Whether MinRowCount rows have a used cell; UsedRows: those rows.
function CheckUsedRowCount(const Table: TWebUITypedTable; MinRowCount: integer;
  out UsedRows: TIntegerDynArray; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// Whether a row needs at most InputLimit inputs.
function CheckInputCount(const Table: TWebUITypedTable; InputLimit: integer;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;

implementation

uses
  Classes, Math, StrUtils, Generics.Collections,
  neuralhftokenizer, uwebuihttp, uwebuicheckpoints,
  uwebuidatasets, uwebuijobs, uwebuioutputs, uwebuismallnetworks;

const
  csColumnFields: array[0..1] of string = ('name', 'type');
  csRowsInvalid = 'rows_invalid';
  // An outlier must not decide the training or a distance alone.
  csMaxStandardised = 10;
  // The middle half of normally distributed numbers is so many standard
  // deviations wide.
  csNormalMiddleHalf = 1.349;
  csLeastRobustScale = 1e-100;         // (1e30 divided by it) squared is a double

function CountValues(const Cells: TStringArray; MaxValues: integer):
  TWebUIValueCounts;
var
  Sorted: TStringList;
  Cell: string;
  CellPos, RunStart, Place: integer;
  Found: TWebUIValueCount;
begin
  Result := nil;
  Sorted := TStringList.Create;
  try
    Sorted.CaseSensitive := true;
    Sorted.UseLocale := false;
    for Cell in Cells do
      if Cell <> '' then Sorted.Add(Cell);
    Sorted.Sort();
    RunStart := 0;
    for CellPos := 1 to Sorted.Count do
    begin
      if (CellPos < Sorted.Count) and (Sorted[CellPos] = Sorted[RunStart]) then
        continue;
      Found.Text := Sorted[RunStart];
      Found.RowCount := CellPos - RunStart;
      RunStart := CellPos;
      Place := Length(Result);
      while (Place > 0) and (Result[Place - 1].RowCount < Found.RowCount) do
        Dec(Place);
      if Place >= MaxValues then continue;
      Insert(Found, Result, Place);
      if Length(Result) > MaxValues then SetLength(Result, MaxValues);
    end;
  finally
    Sorted.Free;
  end;
end;

function ColumnCells(const Table: TWebUITypedTable; ColumnPos: integer;
  const RowPositions: TIntegerDynArray): TStringArray;
var
  CellPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(RowPositions));
  for CellPos := 0 to High(Result) do
    Result[CellPos] := Table.Rows[RowPositions[CellPos]][ColumnPos];
end;

function CellNumber(const Table: TWebUITypedTable;
  RowPos, ColumnPos: integer): double;
begin
  // The request check read every number column.
  if not ParsePredictNumber(Table.Rows[RowPos][ColumnPos], Table.DecimalMark,
    Result) then
    raise Exception.CreateFmt('row %d has no number', [RowPos + 1]);
end;

function ColumnDecimals(const Table: TWebUITypedTable; ColumnPos: integer;
  const RowPositions: TIntegerDynArray): integer;
var
  RowPos: integer;
begin
  Result := 0;
  for RowPos in RowPositions do
    if Table.Rows[RowPos][ColumnPos] <> '' then
      Result := Max(Result, DecimalsOf(Table.Rows[RowPos][ColumnPos],
        Table.DecimalMark));
end;

function RowsWithUsedCell(const Table: TWebUITypedTable): TIntegerDynArray;
var
  RowPos, ColumnPos, RowCount: integer;
begin
  Result := nil;
  SetLength(Result, Length(Table.Rows));
  RowCount := 0;
  for RowPos := 0 to High(Table.Rows) do
    for ColumnPos := 0 to High(Table.Columns) do
      if (Table.Columns[ColumnPos].ColumnType <> wtyIgnore) and
        (Table.Rows[RowPos][ColumnPos] <> '') then
      begin
        Result[RowCount] := RowPos;
        Inc(RowCount);
        break;
      end;
  SetLength(Result, RowCount);
end;

function HasDifferentRows(const Table: TWebUITypedTable;
  const RowPositions: TIntegerDynArray; Count: integer): boolean;
var
  Different: TIntegerDynArray;
  RowPos, OtherRow: integer;
  IsNew: boolean;

  function IsEqualRow(): boolean;
  var
    ColumnPos: integer;
  begin
    for ColumnPos := 0 to High(Table.Columns) do
      if (Table.Columns[ColumnPos].ColumnType <> wtyIgnore) and
        (Table.Rows[RowPos][ColumnPos] <> Table.Rows[OtherRow][ColumnPos]) then
        Exit(false);
    Result := true;
  end;

begin
  Different := nil;
  for RowPos in RowPositions do
  begin
    IsNew := true;
    for OtherRow in Different do
      if IsEqualRow() then
      begin
        IsNew := false;
        break;
      end;
    if IsNew then Insert(RowPos, Different, Length(Different));
    if Length(Different) >= Count then Exit(true);
  end;
  Result := false;
end;

function FindColumn(const Table: TWebUITypedTable; const Name: string): integer;
begin
  Result := High(Table.Columns);
  while (Result >= 0) and (Table.Columns[Result].Name <> Name) do Dec(Result);
end;

function TypedColumnsJSON(const Table: TWebUITypedTable): TJSONArray;
var
  Column: TWebUITypedColumn;
begin
  Result := TJSONArray.Create;
  for Column in Table.Columns do
    Result.Add(TJSONObject.Create(['name', Column.Name, 'type',
      csWebUITypedColumnTypeNames[Column.ColumnType]]));
end;

// Learns the mean and the scale of the filled cells of a number column; the
// scale of equal numbers is exactly 0, which a rounded mean would not give.
procedure LearnNumbers(const Table: TWebUITypedTable; ColumnPos: integer;
  const RowPositions: TIntegerDynArray; var Encoding: TWebUIColumnEncoding);
var
  RowPos, FilledCount: integer;
  Value, Lowest, Highest, Sum, SquareSum: double;
begin
  Lowest := csWebUIMaxTableNumber;
  Highest := -csWebUIMaxTableNumber;
  Sum := 0;
  SquareSum := 0;
  FilledCount := 0;
  for RowPos in RowPositions do
    if Table.Rows[RowPos][ColumnPos] <> '' then
    begin
      Value := CellNumber(Table, RowPos, ColumnPos);
      Lowest := Min(Lowest, Value);
      Highest := Max(Highest, Value);
      Sum := Sum + Value;
      Inc(FilledCount);
    end;
  Encoding.Scale := 0;
  if Lowest = Highest then Encoding.Mean := Lowest
  else Encoding.Mean := Sum / Max(1, FilledCount);
  if Lowest >= Highest then exit;
  for RowPos in RowPositions do
    if Table.Rows[RowPos][ColumnPos] <> '' then
      SquareSum := SquareSum + Sqr(CellNumber(Table, RowPos, ColumnPos) -
        Encoding.Mean);
  Encoding.Scale := Sqrt(SquareSum / Max(1, FilledCount));
end;

// Replaces the mean and the scale by those of the middle half of the numbers; a
// middle half of equal numbers keeps the learned ones, but no tiny scale.
procedure LearnMiddleHalf(const Table: TWebUITypedTable; ColumnPos: integer;
  const RowPositions: TIntegerDynArray; var Encoding: TWebUIColumnEncoding);
var
  Numbers: array of double;
  RowPos, FilledCount: integer;
  MiddleHalf: double;
begin
  Numbers := nil;
  SetLength(Numbers, Length(RowPositions));
  FilledCount := 0;
  for RowPos in RowPositions do
    if Table.Rows[RowPos][ColumnPos] <> '' then
    begin
      Numbers[FilledCount] := CellNumber(Table, RowPos, ColumnPos);
      Inc(FilledCount);
    end;
  if FilledCount = 0 then exit;
  SetLength(Numbers, FilledCount);
  specialize TArrayHelper<double>.Sort(Numbers);
  MiddleHalf := Numbers[FilledCount - 1 - FilledCount div 4] -
    Numbers[FilledCount div 4];
  if MiddleHalf / csNormalMiddleHalf < csLeastRobustScale then
  begin
    if Numbers[0] < Numbers[FilledCount - 1] then
      Encoding.Scale := Max(Encoding.Scale, csLeastRobustScale);
    exit;
  end;
  Encoding.Mean := (Numbers[(FilledCount - 1) div 2] +
    Numbers[FilledCount div 2]) / 2;
  Encoding.Scale := MiddleHalf / csNormalMiddleHalf;
end;

function LearnColumnScale(const Table: TWebUITypedTable; ColumnPos: integer;
  const RowPositions: TIntegerDynArray; IsRobust: boolean): TWebUIColumnEncoding;
begin
  Result := Default(TWebUIColumnEncoding);
  Result.Name := Table.Columns[ColumnPos].Name;
  Result.ColumnType := Table.Columns[ColumnPos].ColumnType;
  if Result.ColumnType = wtyNumber then
  begin
    LearnNumbers(Table, ColumnPos, RowPositions, Result);
    if IsRobust then LearnMiddleHalf(Table, ColumnPos, RowPositions, Result);
  end;
end;

function StandardisedNumber(Value: double; const Encoding: TWebUIColumnEncoding):
  TNeuralFloat;
begin
  Result := 0;
  if Encoding.Scale > 0 then
    Result := EnsureRange((Value - Encoding.Mean) / Encoding.Scale,
      -csMaxStandardised, csMaxStandardised);
end;

function ColumnEncodingJSON(const Encoding: TWebUIColumnEncoding): TJSONObject;
begin
  Result := TJSONObject.Create(['name', Encoding.Name, 'type',
    csWebUITypedColumnTypeNames[Encoding.ColumnType]]);
  if Encoding.ColumnType = wtyNumber then
  begin
    Result.Add('mean', Encoding.Mean);
    Result.Add('scale', Encoding.Scale);
  end
  else
  begin
    Result.Add('values', StringArrayJSON(Encoding.Values));
    Result.Add('has_other', Encoding.HasOther);
  end;
  Result.Add('has_missing', Encoding.HasMissing);
end;

function ReadColumnEncoding(Node: TJSONObject): TWebUIColumnEncoding;
var
  ValuePos: integer;
  Values: TJSONArray;
begin
  Result := Default(TWebUIColumnEncoding);
  Result.Name := Node.Strings['name'];
  Result.HasMissing := Node.Booleans['has_missing'];
  if Node.Strings['type'] = csWebUITypedColumnTypeNames[wtyNumber] then
  begin
    Result.ColumnType := wtyNumber;
    Result.Mean := Node.Floats['mean'];
    Result.Scale := Node.Floats['scale'];
    exit;
  end;
  Result.ColumnType := wtyCategory;
  Result.HasOther := Node.Booleans['has_other'];
  Values := Node.Arrays['values'];
  SetLength(Result.Values, Values.Count);
  for ValuePos := 0 to Values.Count - 1 do
    Result.Values[ValuePos] := Values.Strings[ValuePos];
end;

{ TWebUIColumnEncoder }

function MissingInput(const Encoding: TWebUIColumnEncoding): integer;
begin
  Result := Encoding.FirstInput + 1;
  if Encoding.ColumnType = wtyCategory then
    Inc(Result, Length(Encoding.Values));
end;

procedure TWebUIColumnEncoder.PlaceInputs();
var
  ColumnPos: integer;
begin
  FInputCount := 0;
  for ColumnPos := 0 to High(FEncodings) do
  begin
    FEncodings[ColumnPos].FirstInput := FInputCount;
    FInputCount := MissingInput(FEncodings[ColumnPos]) + 1;
  end;
end;

constructor TWebUIColumnEncoder.CreateFromRows(const Table: TWebUITypedTable;
  const RowPositions: TIntegerDynArray; LeftOutColumn: integer;
  MissingSetsInput, IsRobustScale: boolean);
var
  ColumnPos, ValuePos, FilledCount, RowPos: integer;
  Encoding: TWebUIColumnEncoding;
  Values: TWebUIValueCounts;
begin
  inherited Create;
  for ColumnPos := 0 to High(Table.Columns) do
  begin
    if (ColumnPos = LeftOutColumn) or
      (Table.Columns[ColumnPos].ColumnType = wtyIgnore) then continue;
    Encoding := LearnColumnScale(Table, ColumnPos, RowPositions, IsRobustScale);
    FilledCount := 0;
    for RowPos in RowPositions do
      if Table.Rows[RowPos][ColumnPos] <> '' then Inc(FilledCount);
    Encoding.HasMissing := MissingSetsInput and
      (FilledCount < Length(RowPositions));
    if Encoding.ColumnType = wtyCategory then
    begin
      Values := CountValues(ColumnCells(Table, ColumnPos, RowPositions),
        csWebUIMaxCategoryInputs);
      SetLength(Encoding.Values, Length(Values));
      for ValuePos := 0 to High(Values) do
      begin
        Encoding.Values[ValuePos] := Values[ValuePos].Text;
        Dec(FilledCount, Values[ValuePos].RowCount);
      end;
      Encoding.HasOther := FilledCount > 0;
    end;
    Insert(Encoding, FEncodings, Length(FEncodings));
  end;
  PlaceInputs();
end;

constructor TWebUIColumnEncoder.CreateFromJSON(EncodingNodes: TJSONArray);
var
  EncodingPos: integer;
begin
  inherited Create;
  if EncodingNodes.Count = 0 then raise Exception.Create('no inputs');
  SetLength(FEncodings, EncodingNodes.Count);
  for EncodingPos := 0 to EncodingNodes.Count - 1 do
    FEncodings[EncodingPos] := ReadColumnEncoding(
      EncodingNodes.Objects[EncodingPos]);
  PlaceInputs();
end;

function TWebUIColumnEncoder.EncodingsJSON(): TJSONArray;
var
  Encoding: TWebUIColumnEncoding;
begin
  Result := TJSONArray.Create;
  for Encoding in FEncodings do Result.Add(ColumnEncodingJSON(Encoding));
end;

function TWebUIColumnEncoder.EncodeRows(const Table: TWebUITypedTable;
  const RowPositions: TIntegerDynArray): TWebUIEncodedRows;
var
  EncodingPos, RowPos, ColumnPos, ValuePos: integer;
  ValueInputs: TStringList;   // value -> position, sorted
  Cell: string;
  Encoded: TWebUIEncodedCell;
begin
  Result := nil;
  SetLength(Result, Length(RowPositions), Length(FEncodings));
  ValueInputs := TStringList.Create;
  try
    ValueInputs.CaseSensitive := true;
    ValueInputs.UseLocale := false;
    ValueInputs.Sorted := true;
    for EncodingPos := 0 to High(FEncodings) do
    begin
      ColumnPos := FindColumn(Table, FEncodings[EncodingPos].Name);
      ValueInputs.Clear();
      for ValuePos := 0 to High(FEncodings[EncodingPos].Values) do
        ValueInputs.AddObject(FEncodings[EncodingPos].Values[ValuePos],
          TObject(PtrUInt(ValuePos)));
      for RowPos := 0 to High(Result) do
      begin
        Cell := Table.Rows[RowPositions[RowPos]][ColumnPos];
        Encoded.InputPos := -1;
        Encoded.Value := 1;
        if Cell = '' then
        begin
          if FEncodings[EncodingPos].HasMissing then
            Encoded.InputPos := MissingInput(FEncodings[EncodingPos]);
        end
        else if FEncodings[EncodingPos].ColumnType = wtyNumber then
        begin
          Encoded.InputPos := FEncodings[EncodingPos].FirstInput;
          Encoded.Value := StandardisedNumber(CellNumber(Table,
            RowPositions[RowPos], ColumnPos), FEncodings[EncodingPos]);
        end
        else if ValueInputs.Find(Cell, ValuePos) then
          Encoded.InputPos := FEncodings[EncodingPos].FirstInput +
            integer(PtrUInt(ValueInputs.Objects[ValuePos]))
        else if FEncodings[EncodingPos].HasOther then
          Encoded.InputPos := FEncodings[EncodingPos].FirstInput +
            Length(FEncodings[EncodingPos].Values);
        Result[RowPos][EncodingPos] := Encoded;
      end;
    end;
  finally
    ValueInputs.Free;
  end;
end;

procedure TWebUIColumnEncoder.FillInput(const Row: TWebUIEncodedRow;
  Volume: TNNetVolume);
var
  Cell: TWebUIEncodedCell;
begin
  Volume.ReSize(InputCount, 1, 1);
  Volume.Fill(0);
  for Cell in Row do
    if Cell.InputPos >= 0 then Volume.FData[Cell.InputPos] := Cell.Value;
end;

function AddTypedColumnProblem(NameNode: TJSONData;
  AColumnType: TWebUITypedColumnType; var Table: TWebUITypedTable): string;
var
  Column: TWebUITypedColumn;
  ColumnNumber: integer;
begin
  ColumnNumber := Length(Table.Columns) + 1;
  Column.Name := '';
  Column.ColumnType := AColumnType;
  if NameNode is TJSONString then Column.Name := Trim(NameNode.AsString);
  if Column.Name = '' then
    Exit(Format('Column %d has no name. Give it one.', [ColumnNumber]));
  if not IsWebUIDisplayText(Column.Name, csWebUITypedTableMaxNameChars) then
    Exit(Format('The name of column %d is longer than %d characters or has a' +
      ' line break, a control character or a text-direction mark. Give it' +
      ' another name.', [ColumnNumber, csWebUITypedTableMaxNameChars]));
  if FindColumn(Table, Column.Name) >= 0 then
    Exit(Format('Two columns have the name "%s". Give each column its own name.',
      [Column.Name]));
  Insert(Column, Table.Columns, Length(Table.Columns));
  Result := '';
end;

function IsColumnCount(Node: TJSONData; Minimum: integer): boolean;
begin
  Result := (Node is TJSONArray) and (Node.Count >= Minimum) and
    (Node.Count <= csWebUITypedTableMaxColumns);
end;

function TypedColumnsProblem(Node: TJSONData; MinColumnCount: integer;
  var Table: TWebUITypedTable): string;
var
  ColumnObject: TJSONObject;
  TypeNode: TJSONData;
  ColumnPos, TypePos: integer;
  UnknownField: string;
begin
  if not IsColumnCount(Node, MinColumnCount) then
    Exit(Format('A table needs %d to %d columns.', [MinColumnCount,
      csWebUITypedTableMaxColumns]));
  for ColumnPos := 0 to Node.Count - 1 do
  begin
    if not (Node.Items[ColumnPos] is TJSONObject) then
      Exit(Format('Column %d must be an object with "name" and "type".',
        [ColumnPos + 1]));
    ColumnObject := TJSONObject(Node.Items[ColumnPos]);
    UnknownField := FirstUnknownField(ColumnObject, csColumnFields);
    if UnknownField <> '' then
      Exit(Format('"%s" is not a field of column %d. Leave it out.',
        [UnknownField, ColumnPos + 1]));
    TypeNode := FindRequestValue(ColumnObject, 'type');
    TypePos := -1;
    if TypeNode is TJSONString then
      TypePos := IndexStr(TypeNode.AsString, csWebUITypedColumnTypeNames);
    if TypePos < 0 then
      Exit(Format('The "type" of column %d must be "number", "category" or' +
        ' "ignore".', [ColumnPos + 1]));
    Result := AddTypedColumnProblem(FindRequestValue(ColumnObject, 'name'),
      TWebUITypedColumnType(TypePos), Table);
    if Result <> '' then exit;
  end;
  Result := '';
end;

function CheckTypedRows(Node: TJSONData; ColumnCount, MaxRowCount: integer;
  var Table: TWebUITypedTable; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  RowPos, ColumnPos: integer;
  Row: TJSONArray;
  Cell: string;
  Value: double;

  function RefuseRows(const Text: string): boolean;
  begin
    Result := WebUIRefuse(400, csRowsInvalid, Text, Status, ErrorCode, ErrorText);
  end;

begin
  if not (Node is TJSONArray) or (Node.Count = 0) or
    (Node.Count > MaxRowCount) then
  begin
    if MaxRowCount = 1 then Exit(RefuseRows('"rows" must have exactly one row.'));
    Exit(RefuseRows(Format('A table needs 1 to %d rows.', [MaxRowCount])));
  end;
  if Node.Count * ColumnCount > csWebUITypedTableMaxCells then
    Exit(RefuseRows(Format('The table has %d cells; the limit is %d. Leave out' +
      ' columns or rows.', [Node.Count * ColumnCount, csWebUITypedTableMaxCells])));
  SetLength(Table.Rows, Node.Count);
  for RowPos := 0 to Node.Count - 1 do
  begin
    if not (Node.Items[RowPos] is TJSONArray) or
      (Node.Items[RowPos].Count <> ColumnCount) then
      Exit(RefuseRows(Format('Row %d must be a list of %d cells, one per column.',
        [RowPos + 1, ColumnCount])));
    Row := TJSONArray(Node.Items[RowPos]);
    SetLength(Table.Rows[RowPos], Length(Table.Columns));
    for ColumnPos := 0 to ColumnCount - 1 do
    begin
      if not (Row.Items[ColumnPos] is TJSONString) then
        Exit(RefuseRows(Format('Row %d, column "%s": the cell must be a text.',
          [RowPos + 1, Table.Columns[ColumnPos].Name])));
      Cell := Trim(Row.Items[ColumnPos].AsString);
      if (Length(Cell) > csWebUITypedTableMaxCellChars) and
        (CodePointCount(Cell) > csWebUITypedTableMaxCellChars) then
        Exit(RefuseRows(Format('Row %d, column "%s": the cell is longer than %d' +
          ' characters. Shorten it, or leave out the column.', [RowPos + 1,
          Table.Columns[ColumnPos].Name, csWebUITypedTableMaxCellChars])));
      if (Table.Columns[ColumnPos].ColumnType = wtyNumber) and (Cell <> '') and
        not ParsePredictNumber(Cell, Table.DecimalMark, Value) then
        Exit(WebUIRefuse(400, 'number_invalid', Format('Row %d, column "%s":' +
          ' "%s" is not a number with "%s" as its decimal mark. Correct or empty' +
          ' the cell, or give the column another type.', [RowPos + 1,
          Table.Columns[ColumnPos].Name, WebUIOneLineStart(Cell, 40),
          Table.DecimalMark]), Status, ErrorCode, ErrorText));
      Table.Rows[RowPos][ColumnPos] := Cell;
    end;
  end;
  Result := true;
end;

function MaxInputCount(const Table: TWebUITypedTable;
  LeftOutColumn: integer): integer;
var
  ColumnPos, RowPos: integer;
  AllRows: TIntegerDynArray;
begin
  Result := 0;
  AllRows := nil;
  SetLength(AllRows, Length(Table.Rows));
  for RowPos := 0 to High(AllRows) do AllRows[RowPos] := RowPos;
  for ColumnPos := 0 to High(Table.Columns) do
  begin
    if ColumnPos = LeftOutColumn then continue;
    if Table.Columns[ColumnPos].ColumnType = wtyNumber then Inc(Result, 2)
    else if Table.Columns[ColumnPos].ColumnType = wtyCategory then
      Inc(Result, Length(CountValues(ColumnCells(Table, ColumnPos,
        AllRows), csWebUIMaxCategoryInputs)) + 2);
  end;
end;

function CheckUsedColumns(Node: TJSONData; var Table: TWebUITypedTable;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Column: TWebUITypedColumn;
  Problem: string;
  UsedColumnCount: integer;
begin
  Problem := TypedColumnsProblem(Node, 1, Table);
  UsedColumnCount := 0;
  for Column in Table.Columns do
    if Column.ColumnType <> wtyIgnore then Inc(UsedColumnCount);
  if (Problem = '') and (UsedColumnCount = 0) then
    Problem := 'Every column is left out. Use at least one column as a number or' +
      ' a category.';
  Result := (Problem = '') or WebUIRefuse(400, 'columns_invalid', Problem,
    Status, ErrorCode, ErrorText);
end;

function CheckUsedRowCount(const Table: TWebUITypedTable; MinRowCount: integer;
  out UsedRows: TIntegerDynArray; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  UsedRows := RowsWithUsedCell(Table);
  Result := (Length(UsedRows) >= MinRowCount) or WebUIRefuse(400, 'too_few_rows',
    Format('Only %d rows have a filled cell in the columns that count; at least' +
    ' %d are needed.', [Length(UsedRows), MinRowCount]), Status, ErrorCode,
    ErrorText);
end;

function CheckInputCount(const Table: TWebUITypedTable; InputLimit: integer;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  InputCount: integer;
begin
  InputCount := MaxInputCount(Table, -1);
  Result := (InputCount <= InputLimit) or WebUIRefuse(400, 'too_many_inputs',
    Format('The categories have too many different values together: a row would' +
    ' need %d inputs, and the limit is %d. Leave out a column with many values.',
    [InputCount, InputLimit]), Status, ErrorCode, ErrorText);
end;

end.
