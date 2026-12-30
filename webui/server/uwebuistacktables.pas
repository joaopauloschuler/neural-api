unit uwebuistacktables;

(*
uwebuistacktables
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

// uwebuistacktables -- the routes of Put Tables Together: a compute job writes
// the rows of several tables below each other. The request says which cell of
// each table goes into which column of the result, and which columns have
// numbers: these get the decimal mark of the result, every other text stays.
//   POST /api/stack-tables  {"columns", "file_column", "decimal", "tables"}, each
//                           table with {"name", "decimal", "columns", "rows"}
//   GET  /api/stack-tables  the limits of a request

{$mode objfpc}{$H+}

interface

uses
  SysUtils, fpjson, fphttpserver, uwebuihttp, uwebuijobs, uwebuioutputs,
  uwebuismallnetworks, uwebuifindduplicates;

const
  csWebUIStackTablesPath = '/api/stack-tables';
  csWebUIStackTablesKind = 'stack_tables';
  csWebUIStackTablesMinTables = 2;
  csWebUIStackTablesMaxTables = 20;

type
  // Where one table has the cells of a column of the result.
  TWebUIStackedColumn = record
    CellPos: integer;                        // in its rows, from 0; -1: missing
    HasNumbers: boolean;
  end;

  TWebUITableToStack = record
    Name: string;                            // "Table 3" when it was sent without
    DecimalMark: char;
    Columns: array of TWebUIStackedColumn;   // one per column of the result
    RowCount: integer;
    // The JSON of "rows". As text, because its nodes take many times the memory
    // while the job waits.
    RowsText: string;
  end;

  TWebUITablesToStack = record
    DecimalMark: char;                       // of the result
    FileColumn: string;                      // '': no column with the file names
    Columns: TStringArray;                   // without FileColumn
    Tables: array of TWebUITableToStack;
    RowCount: integer;                       // of all tables
  end;

  // Puts the rows below each other and saves the table.
  // Coded by Claude (AI).
  TWebUIStackTablesJob = class(TWebUIDuplicateRowsJob)
  private
    FRequest: TWebUITablesToStack;
    // Adds the rows of Table to SavedRows; returns the count of converted cells.
    function AddRowsOf(const Table: TWebUITableToStack;
      SavedRows: TJSONArray): integer;
  protected
    procedure Finished(); override;
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore;
      const ARequest: TWebUITablesToStack; AStepDelayMs: integer);
  end;

  // The routes of Put Tables Together.
  // Coded by Claude (AI).
  TWebUIStackTablesFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleStack(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

// Cell with ToMark and no thousands separators when it is a number with FromMark
// that ToMark would not read as the same number; every other cell unchanged.
function CellWithDecimalMark(const Cell: string; FromMark, ToMark: char): string;
// Reads a request into Request; false with the refusal.
function CheckStackTablesRequest(RequestObject: TJSONObject;
  out Request: TWebUITablesToStack; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;

implementation

uses
  LazUTF8, neuralhftokenizer, uwebuicheckpoints, uwebuisavedtables,
  uwebuitablecolumns, uwebuitextlists;

const
  csRequestFields: array[0..3] of string = ('columns', 'file_column', 'decimal',
    'tables');
  csTableFields: array[0..3] of string = ('name', 'decimal', 'columns', 'rows');
  csColumnFields: array[0..1] of string = ('from', 'numbers');
  // Longer than a file name can be, so that no name in the file column is cut.
  csMaxTableNameBytes = csWebUITypedTableMaxCellChars;

// Whether Text is a network address such as 192.168.100.200, which with a decimal
// comma also reads as a number with thousands separators.
function IsNetworkAddress(const Text: string): boolean;
var
  Parts: TStringArray;
  Part: string;
begin
  Parts := Text.Split(['.']);
  Result := Length(Parts) = 4;
  for Part in Parts do
    Result := Result and (Length(Part) in [1..3]) and (Part[1] in ['0'..'9']) and
      (StrToIntDef(Part, 256) <= 255);
end;

function CellWithDecimalMark(const Cell: string; FromMark, ToMark: char): string;
var
  Number, Converted: string;
  Value, ValueWithToMark: double;
  Character: char;
begin
  Result := Cell;
  if FromMark = ToMark then exit;
  Number := Trim(Cell);
  if not ParsePredictNumber(Number, FromMark, Value) or
    IsNetworkAddress(Number) then exit;
  // Such as 12, or 555 123, which may be a code.
  if ParsePredictNumber(Number, ToMark, ValueWithToMark) and
    (Value = ValueWithToMark) then exit;
  Converted := '';
  for Character in Number do
    if Character = FromMark then Converted := Converted + ToMark
    else if Character in ['0'..'9', '+', '-', 'e', 'E'] then
      Converted := Converted + Character;
  Result := StringReplace(Cell, Number, Converted, []);
end;

{ TWebUIStackTablesJob }

// The names of the tables, such as "jan.csv, feb.csv and mar.csv".
function TableNamesText(const Request: TWebUITablesToStack): string;
var
  Names: TStringArray;
  TablePos: integer;
begin
  Names := nil;
  SetLength(Names, Length(Request.Tables));
  for TablePos := 0 to High(Names) do
    Names[TablePos] := Request.Tables[TablePos].Name;
  Result := WebUIOneLineStart(WebUIListText(Names, false, ' and '),
    csWebUISavedTablePreviewBytes);
end;

constructor TWebUIStackTablesJob.Create(AStore: TWebUIOutputStore;
  const ARequest: TWebUITablesToStack; AStepDelayMs: integer);
var
  FileColumnJSON: TJSONData;
begin
  if ARequest.FileColumn = '' then FileColumnJSON := TJSONNull.Create()
  else FileColumnJSON := TJSONString.Create(ARequest.FileColumn);
  inherited Create(csWebUIStackTablesKind, WebUIJobTitle('Put together',
    TableNamesText(ARequest)), AStore, TJSONObject.Create(['decimal',
    string(ARequest.DecimalMark), 'file_column', FileColumnJSON, 'source',
    TJSONObject.Create(['kind', 'upload', 'name', WebUIOneLineStart(
    ARequest.Tables[0].Name, csWebUISavedTablePreviewBytes)])]),
    csWebUISavedTableExtension, AStepDelayMs);
  FRequest := ARequest;
  FRowCount := ARequest.RowCount;
  FDoingText := 'putting the tables together';
  FSmallerText := 'Use fewer rows or columns.';
end;

function TWebUIStackTablesJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The tables were not put together (' + Reason + '). Use fewer rows' +
    ' or columns, then try again.';
end;

function TWebUIStackTablesJob.AddRowsOf(const Table: TWebUITableToStack;
  SavedRows: TJSONArray): integer;
var
  Rows, SavedRow: TJSONArray;
  Column: TWebUIStackedColumn;
  RowPos: integer;
  Cell, SavedCell: string;
begin
  Result := 0;
  Rows := TJSONArray(GetJSON(Table.RowsText));
  try
    for RowPos := 0 to Rows.Count - 1 do
    begin
      BeginRow();
      SavedRow := TJSONArray.Create();
      SavedRows.Add(SavedRow);
      if FRequest.FileColumn <> '' then SavedRow.Add(Table.Name);
      for Column in Table.Columns do
      begin
        Cell := '';
        if Column.CellPos >= 0 then
          Cell := Rows.Arrays[RowPos].Strings[Column.CellPos];
        SavedCell := Cell;
        if Column.HasNumbers then
          SavedCell := CellWithDecimalMark(Cell, Table.DecimalMark,
            FRequest.DecimalMark);
        if SavedCell <> Cell then Inc(Result);
        SavedRow.Add(SavedCell);
      end;
      EndRow();
    end;
  finally
    Rows.Free;
  end;
end;

procedure TWebUIStackTablesJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  SavedTable: TJSONObject;
  SavedColumns, SavedRows, SavedTables, Missing: TJSONArray;
  Table: TWebUITableToStack;
  ColumnPos, ConvertedCount, TotalConverted, MissingTableCount: integer;
begin
  SavedColumns := StringArrayJSON(FRequest.Columns);
  SavedRows := TJSONArray.Create();
  SavedTables := TJSONArray.Create();
  SavedTable := TJSONObject.Create(['version', csWebUISavedTableVersion,
    'decimal', string(FRequest.DecimalMark), 'file_column',
    Settings.Find('file_column').Clone, 'columns', SavedColumns, 'rows',
    SavedRows, 'tables', SavedTables]);
  try
    if FRequest.FileColumn <> '' then
      SavedColumns.Insert(0, FRequest.FileColumn);
    TotalConverted := 0;
    MissingTableCount := 0;
    for Table in FRequest.Tables do
    begin
      ConvertedCount := AddRowsOf(Table, SavedRows);
      Inc(TotalConverted, ConvertedCount);
      Missing := TJSONArray.Create();
      for ColumnPos := 0 to High(Table.Columns) do
        if Table.Columns[ColumnPos].CellPos < 0 then
          Missing.Add(FRequest.Columns[ColumnPos]);
      if Missing.Count > 0 then Inc(MissingTableCount);
      SavedTables.Add(TJSONObject.Create(['name', Table.Name, 'row_count',
        Table.RowCount, 'missing', Missing, 'converted_count',
        ConvertedCount]));
    end;
    Info.Add('row_count', SavedRows.Count);
    Info.Add('column_count', SavedColumns.Count);
    Info.Add('table_count', SavedTables.Count);
    Info.Add('missing_table_count', MissingTableCount);
    Info.Add('converted_count', TotalConverted);
    Info.Add('preview', TableNamesText(FRequest));
    ReportProgress(-1, 0, 0, 'Saving the table');
    CheckCancelled();
    SaveTextFile(FileName, SavedTable.AsJSON);
  finally
    SavedTable.Free;
  end;
end;

procedure TWebUIStackTablesJob.Finished();
begin
  // The job list keeps finished jobs.
  FRequest := Default(TWebUITablesToStack);
  inherited Finished();
end;

{ The request }

// Reads "columns" and "file_column"; '' or what to correct.
function ResultColumnsProblem(RequestObject: TJSONObject;
  var Request: TWebUITablesToStack): string;
var
  Node, FileNode: TJSONData;
  ComparedNames: TStringArray;           // in lower case
  ColumnPos, MaxCount: integer;

  // Reads the name NameNode; Title starts the text of its refusal.
  function NameProblem(NameNode: TJSONData; const Title: string;
    out Name: string): string;
  var
    ComparedName: string;
  begin
    Name := '';
    if NameNode is TJSONString then Name := Trim(NameNode.AsString);
    if Name = '' then Exit(Title + ' has no name. Give it one.');
    if not IsWebUIDisplayText(Name, csWebUITypedTableMaxNameChars) then
      Exit(Format('%s: the name is longer than %d characters or has a line' +
        ' break, a control character or a text-direction mark. Give it another' +
        ' name.', [Title, csWebUITypedTableMaxNameChars]));
    ComparedName := UTF8LowerCase(Name);
    if IsStringInList(ComparedName, ComparedNames) then
      Exit(Format('Two columns have the name "%s"; upper and lower case count as' +
        ' equal. Give each column its own name.', [Name]));
    Insert(ComparedName, ComparedNames, Length(ComparedNames));
    Result := '';
  end;

begin
  ComparedNames := nil;
  Node := FindRequestValue(RequestObject, 'columns');
  FileNode := FindRequestValue(RequestObject, 'file_column');
  MaxCount := csWebUITypedTableMaxColumns - Ord(FileNode <> nil);
  if not IsColumnCount(Node, 1) or (Node.Count > MaxCount) then
    Exit(Format('"columns" must be a list of 1 to %d names%s.', [MaxCount,
      BoolToStr(FileNode <> nil, ' beside the file column', '')]));
  SetLength(Request.Columns, Node.Count);
  for ColumnPos := 0 to Node.Count - 1 do
  begin
    Result := NameProblem(Node.Items[ColumnPos], Format('Column %d', [ColumnPos +
      1]), Request.Columns[ColumnPos]);
    if Result <> '' then exit;
  end;
  Result := '';
  if FileNode <> nil then
    Result := NameProblem(FileNode, 'The file column', Request.FileColumn);
end;

// Reads "columns" of a table; '' or what to correct. The rows have exactly the
// cells that a column takes, so that no cell gets lost.
function TableColumnsProblem(Node: TJSONData; const Request: TWebUITablesToStack;
  var Table: TWebUITableToStack; out CellCount: integer): string;
var
  Item: TJSONEnum;
  FromNode, NumbersNode: TJSONData;
  ColumnPos, OtherPos: integer;
  Title, UnknownField: string;
begin
  CellCount := 0;
  if not (Node is TJSONArray) or (Node.Count <> Length(Request.Columns)) then
    Exit(Format('"columns" must be a list of %d objects, one per column of the' +
      ' result.', [Length(Request.Columns)]));
  for Item in Node do
    if (Item.Value is TJSONObject) and (FindRequestValue(TJSONObject(Item.Value),
      'from') <> nil) then Inc(CellCount);
  SetLength(Table.Columns, Node.Count);
  for ColumnPos := 0 to Node.Count - 1 do
  begin
    Title := Format('Column "%s"', [Request.Columns[ColumnPos]]);
    if not (Node.Items[ColumnPos] is TJSONObject) then
      Exit(Title + ' must be an object with "from".');
    UnknownField := FirstUnknownField(TJSONObject(Node.Items[ColumnPos]),
      csColumnFields);
    if UnknownField <> '' then
      Exit(Format('%s: "%s" is not a field of a column. Leave it out.', [Title,
        UnknownField]));
    NumbersNode := FindRequestValue(TJSONObject(Node.Items[ColumnPos]),
      'numbers');
    if (NumbersNode <> nil) and not (NumbersNode is TJSONBoolean) then
      Exit(Title + ': "numbers" must be true or false.');
    Table.Columns[ColumnPos].HasNumbers := (NumbersNode <> nil) and
      NumbersNode.AsBoolean;
    Table.Columns[ColumnPos].CellPos := -1;
    FromNode := TJSONObject(Node.Items[ColumnPos]).Find('from');
    if FromNode is TJSONNull then continue;
    if not IsWebUINumberIn(FromNode, 0, CellCount - 1, true) then
      Exit(Format('%s: "from" must be null or the position of a cell, from 0.' +
        ' Send only the cells that a column uses.', [Title]));
    Table.Columns[ColumnPos].CellPos := FromNode.AsInteger;
    for OtherPos := 0 to ColumnPos - 1 do
      if Table.Columns[OtherPos].CellPos = Table.Columns[ColumnPos].CellPos then
        Exit(Format('The columns "%s" and "%s" have the same "from".',
          [Request.Columns[OtherPos], Request.Columns[ColumnPos]]));
  end;
  Result := '';
end;

// Reads "rows" after the columns and counts their characters; '' or what to
// correct.
function RowsProblem(Node: TJSONData; const Request: TWebUITablesToStack;
  CellCount: integer; var Table: TWebUITableToStack;
  var CharCount: integer): string;
var
  RowPos, ColumnPos, RowChars: integer;
  Row: TJSONData;
begin
  if not (Node is TJSONArray) then Exit('"rows" must be a list of rows.');
  for RowPos := 0 to Node.Count - 1 do
  begin
    Row := Node.Items[RowPos];
    RowChars := 0;
    if not (Row is TJSONArray) or (Row.Count <> CellCount) or
      not CountTextItems(Row, RowChars) then
      Exit(Format('Row %d must be a list of %d texts, one per column that the' +
        ' table has.', [RowPos + 1, CellCount]));
    Inc(CharCount, RowChars);
    if RowChars <= csWebUITypedTableMaxCellChars then continue;
    for ColumnPos := 0 to High(Table.Columns) do
      if (Table.Columns[ColumnPos].CellPos >= 0) and (CodePointCount(Row.Items[
        Table.Columns[ColumnPos].CellPos].AsString) >
        csWebUITypedTableMaxCellChars) then
        Exit(Format('Row %d, column "%s": the cell is longer than %s characters.' +
          ' Shorten it, or leave out the column.', [RowPos + 1,
          Request.Columns[ColumnPos], CountText(csWebUITypedTableMaxCellChars)]));
  end;
  Table.RowCount := Node.Count;
  Table.RowsText := Node.AsJSON;
  Result := '';
end;

function CheckStackTablesRequest(RequestObject: TJSONObject;
  out Request: TWebUITablesToStack; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Tables, NameNode: TJSONData;
  TablePos, ColumnCount, CharCount: integer;
  Problem, NoName: string;

  function Refuse(const Code, Text: string): boolean;
  begin
    Result := WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

  function CheckTable(TableObject: TJSONObject;
    var Table: TWebUITableToStack): boolean;
  var
    CellCount: integer;
  begin
    if not CheckTableFields(TableObject, csTableFields, Table.Name,
      Table.DecimalMark, Status, ErrorCode, ErrorText) then Exit(false);
    Problem := TableColumnsProblem(FindRequestValue(TableObject, 'columns'),
      Request, Table, CellCount);
    if Problem <> '' then Exit(Refuse('columns_invalid', Problem));
    Problem := RowsProblem(FindRequestValue(TableObject, 'rows'), Request,
      CellCount, Table, CharCount);
    Result := (Problem = '') or Refuse('rows_invalid', Problem);
  end;

  // "Table 3 (mar.csv): ", without the name when there is none.
  function TableTitle(): string;
  begin
    Result := Format('Table %d', [TablePos + 1]);
    if Request.Tables[TablePos].Name <> '' then
      Result := Format('%s (%s)', [Result, Request.Tables[TablePos].Name]);
    Result := Result + ': ';
  end;

begin
  Request := Default(TWebUITablesToStack);
  // First: later code could raise the pending error. It names no table.
  if HasPendingMathError() then
    Exit(Refuse('columns_invalid', 'A number of the request is too large.'));
  // "name" is no field here, so NoName has no use.
  if not CheckTableFields(RequestObject, csRequestFields, NoName,
    Request.DecimalMark, Status, ErrorCode, ErrorText) then Exit(false);
  Problem := ResultColumnsProblem(RequestObject, Request);
  if Problem <> '' then Exit(Refuse('columns_invalid', Problem));
  Tables := FindRequestValue(RequestObject, 'tables');
  if not (Tables is TJSONArray) or (Tables.Count < csWebUIStackTablesMinTables) or
    (Tables.Count > csWebUIStackTablesMaxTables) then
    Exit(Refuse('tables_invalid', Format('"tables" must be a list of %d to %d' +
      ' tables.', [csWebUIStackTablesMinTables, csWebUIStackTablesMaxTables])));
  CharCount := 0;
  SetLength(Request.Tables, Tables.Count);
  for TablePos := 0 to Tables.Count - 1 do
  begin
    if not (Tables.Items[TablePos] is TJSONObject) then
      Exit(Refuse('tables_invalid', TableTitle() + 'it must be an object with' +
        ' "columns" and "rows".'));
    if not CheckTable(TJSONObject(Tables.Items[TablePos]),
      Request.Tables[TablePos]) then
    begin
      ErrorText := TableTitle() + ErrorText;
      Exit(false);
    end;
    // CheckTableFields cuts a long name.
    NameNode := FindRequestValue(TJSONObject(Tables.Items[TablePos]), 'name');
    if Request.Tables[TablePos].Name = '' then
      Request.Tables[TablePos].Name := Format('Table %d', [TablePos + 1])
    else Request.Tables[TablePos].Name := WebUIOneLineStart(NameNode.AsString,
      csMaxTableNameBytes);
    Inc(Request.RowCount, Request.Tables[TablePos].RowCount);
    if Request.FileColumn <> '' then
      Inc(CharCount, Request.Tables[TablePos].RowCount * CodePointCount(
        Request.Tables[TablePos].Name));
  end;
  if (Request.RowCount = 0) or (Request.RowCount > csWebUIDuplicatesMaxRows) then
    Exit(Refuse('rows_invalid', Format('The tables need 1 to %s rows together;' +
      ' they have %s. Leave out rows or tables.', [CountText(
      csWebUIDuplicatesMaxRows), CountText(Request.RowCount)])));
  ColumnCount := Length(Request.Columns) + Ord(Request.FileColumn <> '');
  if Request.RowCount * ColumnCount > csWebUITypedTableMaxCells then
    Exit(Refuse('rows_invalid', Format('The result has %s cells; the limit is' +
      ' %s. Leave out columns, rows or tables.', [CountText(Request.RowCount *
      ColumnCount), CountText(csWebUITypedTableMaxCells)])));
  Result := (CharCount <= csWebUIDuplicatesMaxSourceChars) or
    Refuse('rows_invalid', Format('The result has %s characters; the limit is' +
      ' %s. Leave out columns, rows or tables.', [CountText(CharCount),
      CountText(csWebUIDuplicatesMaxSourceChars)]));
end;

{ TWebUIStackTablesFeature }

constructor TWebUIStackTablesFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIStackTablesKind, 'stack_jobs_busy',
    'Other tables are being put together. Wait until that is done, or stop it,' +
    ' then try again.');
end;

procedure TWebUIStackTablesFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUIStackTablesPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUIStackTablesPath, @HandleStack,
    TableBodyRule(csWebUIDuplicatesMaxBodyBytes,
    'Leave out columns, rows or tables', 'The tables are together'));
end;

procedure TWebUIStackTablesFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  // The names of TableLimitsJSON, which the client's table files read.
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'min_tables', csWebUIStackTablesMinTables,
    'max_tables', csWebUIStackTablesMaxTables,
    'max_source_columns', csWebUITypedTableMaxColumns,
    'max_source_rows', csWebUIDuplicatesMaxRows,
    'max_source_cells', csWebUITypedTableMaxCells,
    'max_source_chars', csWebUIDuplicatesMaxSourceChars,
    'max_text_chars', csWebUITypedTableMaxCellChars,
    'max_name_chars', csWebUITypedTableMaxNameChars,
    'max_body_bytes', csWebUIDuplicatesMaxBodyBytes]));
end;

procedure TWebUIStackTablesFeature.HandleStack(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Request: TWebUITablesToStack;
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Job := nil;
  try
    if CheckStackTablesRequest(RequestObject, Request, Status, ErrorCode,
      ErrorText) then
      Job := TWebUIStackTablesJob.Create(FStore, Request,
        Handler.Options.TestStepDelayMs);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
