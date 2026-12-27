unit uwebuitabletotals;

(*
uwebuitabletotals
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
// uwebuitabletotals -- the routes of Totals of a Table: a compute job counts the
// rows, or adds up or averages a column, for each value or period of another
// column. No model is needed.
//   POST /api/table-totals  {"name", "decimal", "by", "measure", "group_column",
//                            "value_column", "rows"}
//   GET  /api/table-totals  the limits of a request

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver, uwebuihttp, uwebuijobs,
  uwebuioutputs, uwebuismallnetworks, uwebuitablecolumns;

const
  csWebUITableTotalsPath = '/api/table-totals';
  csWebUITableTotalsKind = 'table_totals';
  csWebUITableTotalsMaxRows = 100000;
  csWebUITableTotalsMaxBodyBytes = 16 * 1024 * 1024;

type
  // What makes the rows of one group: an equal text, or a period.
  TWebUITotalsBy = (wtbValue, wtbDay, wtbMonth, wtbYear);
  TWebUITotalsMeasure = (wtmCount, wtmSum, wtmAverage);

  // The first column has the groups, the second one (not of a count) the numbers.
  TWebUITotalsTable = object(TWebUITypedTable)
    By: TWebUITotalsBy;
    Measure: TWebUITotalsMeasure;
    function ValueColumnJSON(): TJSONData;     // null for a count
    // Such as "Sum of Amount by month".
    function Description(): string;
  end;

  TWebUITableTotal = record
    GroupText: string;
    RowCount, NumberCount: integer;
    // The sum is Sum + LostPart, what the additions to Sum rounded away.
    Sum, LostPart: double;
    ResultText: string;                        // '' without a number
    ShownResult: double;                       // the number of ResultText
  end;
  TWebUITableTotals = array of TWebUITableTotal;

  // Makes the totals and saves the table with them.
  // Coded by Claude (AI).
  TWebUITableTotalsJob = class(TWebUIOutputJob)
  private
    FTable: TWebUITotalsTable;
    // The totals in the order of their first row, without ResultText. Decimals: the
    // most of a number. Adds the counts of the left-out rows and cells to Info.
    function AddUpRows(Info: TJSONObject; out Decimals: integer):
      TWebUITableTotals;
    // Fills ResultText and ShownResult; raises for a sum that is too large.
    procedure WriteResult(var Total: TWebUITableTotal; Decimals: integer);
  protected
    procedure Finished(); override;
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore;
      const ATable: TWebUITotalsTable; AStepDelayMs: integer);
  end;

  // The routes of Totals of a Table.
  TWebUITableTotalsFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleTotals(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // The job of a request, nil with the refusal.
    function CreateTotalsJob(RequestObject: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): TWebUIJob;
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

implementation

uses
  Math, StrUtils, Generics.Collections, Generics.Defaults,
  uwebuidatasets, uwebuisavedtables, uwebuitextlists;

const
  csRequestFields: array[0..6] of string = ('name', 'decimal', 'by', 'measure',
    'group_column', 'value_column', 'rows');
  csByNames: array[TWebUITotalsBy] of string = ('value', 'day', 'month', 'year');
  csMeasureNames: array[TWebUITotalsMeasure] of string = ('count', 'sum',
    'average');
  csPeriodForms: array[wtbDay..wtbYear] of string = ('YYYY-MM-DD', 'YYYY-MM',
    'YYYY');
  csGroupColumn = 0;
  csValueColumn = 1;
  csMaxDigits = 15;                    // of a result; a double has no more
  csAverageDecimals = 2;               // more than its numbers have
  csReportedRows = 1000;               // from one progress report to the next
  csMaxExamples = 3;                   // of cells that are not numbers
  csMaxExampleChars = 40;

{ TWebUITotalsTable }

function TWebUITotalsTable.ValueColumnJSON(): TJSONData;
begin
  if Measure = wtmCount then Result := TJSONNull.Create()
  else Result := TJSONString.Create(Columns[csValueColumn].Name);
end;

function TWebUITotalsTable.Description(): string;
begin
  case Measure of
    wtmSum: Result := 'Sum of ' + Columns[csValueColumn].Name;
    wtmAverage: Result := 'Average of ' + Columns[csValueColumn].Name;
    else Result := 'Rows';
  end;
  if By = wtbValue then Result := Result + ' by ' + Columns[csGroupColumn].Name
  else Result := Result + ' by ' + csByNames[By];
end;

// Whether Text is a period of the calendar, written as csPeriodForms[By].
function IsPeriodKey(const Text: string; By: TWebUITotalsBy): boolean;
var
  CharPos: integer;
  Day: TDateTime;
begin
  if Length(Text) <> Length(csPeriodForms[By]) then Exit(false);
  for CharPos := 1 to Length(Text) do
    if csPeriodForms[By][CharPos] = '-' then
    begin
      if Text[CharPos] <> '-' then Exit(false);
    end
    else if not (Text[CharPos] in ['0'..'9']) then Exit(false);
  Result := TryEncodeDate(StrToInt(Copy(Text, 1, 4)), StrToIntDef(Copy(Text, 6,
    2), 1), StrToIntDef(Copy(Text, 9, 2), 1), Day);
end;

// Adds Value and keeps what the rounding lost (Neumaier's sum).
procedure AddToSum(var Total: TWebUITableTotal; Value: double);
var
  NewSum: double;
begin
  NewSum := Total.Sum + Value;
  if Abs(Total.Sum) >= Abs(Value) then
    Total.LostPart := Total.LostPart + ((Total.Sum - NewSum) + Value)
  else Total.LostPart := Total.LostPart + ((Value - NewSum) + Total.Sum);
  Total.Sum := NewSum;
end;

// Two groups never have the same text, so the order is always the same.
function CompareByText(constref Left, Right: TWebUITableTotal): integer;
begin
  Result := CompareStr(Left.GroupText, Right.GroupText);
end;

function CompareByResult(constref Left, Right: TWebUITableTotal): integer;
begin
  Result := Ord(Left.ResultText = '') - Ord(Right.ResultText = '');
  if Result = 0 then
    Result := CompareValue(Right.ShownResult, Left.ShownResult);
  if Result = 0 then Result := CompareByText(Left, Right);
end;

{ TWebUITableTotalsJob }

constructor TWebUITableTotalsJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUITotalsTable; AStepDelayMs: integer);
var
  TitleText: string;
begin
  TitleText := ATable.SourceName;
  if TitleText = '' then
    TitleText := Format('%s rows', [CountText(Length(ATable.Rows))]);
  inherited Create(csWebUITableTotalsKind, WebUIJobTitle('Totals', TitleText),
    AStore, TJSONObject.Create(['by', csByNames[ATable.By], 'measure',
    csMeasureNames[ATable.Measure], 'group_column',
    ATable.Columns[csGroupColumn].Name, 'value_column', ATable.ValueColumnJSON(),
    'source', TJSONObject.Create(['kind', 'upload', 'name',
    ATable.SourceName])]), csWebUISavedTableExtension, AStepDelayMs);
  FTable := ATable;
  FDoingText := 'making the totals';
  FSmallerText := 'Use fewer rows.';
end;

function TWebUITableTotalsJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The totals were not made (' + Reason + '). Use other columns or' +
    ' rows, then try again.';
end;

function TWebUITableTotalsJob.AddUpRows(Info: TJSONObject;
  out Decimals: integer): TWebUITableTotals;
var
  GroupPositions: specialize TDictionary<string, integer>;
  Examples: TStringArray;
  GroupText, Cell: string;
  RowPos, GroupPos, GroupCount, NoGroupCount, EmptyCount, NotNumberCount: integer;
  Value: double;
begin
  Result := nil;
  Examples := nil;
  Decimals := 0;
  GroupCount := 0;
  NoGroupCount := 0;
  EmptyCount := 0;
  NotNumberCount := 0;
  GroupPositions := specialize TDictionary<string, integer>.Create();
  try
    SetLength(Result, Length(FTable.Rows));
    for RowPos := 0 to High(FTable.Rows) do
    begin
      if (RowPos > 0) and (RowPos mod csReportedRows = 0) then
        ReportStep(RowPos / Length(FTable.Rows), RowPos, Length(FTable.Rows),
          Format('Row %s of %s', [CountText(RowPos), CountText(Length(
          FTable.Rows))]));
      GroupText := FTable.Rows[RowPos][csGroupColumn];
      if GroupText = '' then
      begin
        Inc(NoGroupCount);
        continue;
      end;
      if not GroupPositions.TryGetValue(GroupText, GroupPos) then
      begin
        GroupPos := GroupCount;
        GroupPositions.Add(GroupText, GroupPos);
        Result[GroupPos] := Default(TWebUITableTotal);
        Result[GroupPos].GroupText := GroupText;
        Inc(GroupCount);
      end;
      Inc(Result[GroupPos].RowCount);
      if FTable.Measure = wtmCount then continue;
      Cell := FTable.Rows[RowPos][csValueColumn];
      if Cell = '' then Inc(EmptyCount)
      else if ParsePredictNumber(Cell, FTable.DecimalMark, Value) then
      begin
        Inc(Result[GroupPos].NumberCount);
        AddToSum(Result[GroupPos], Value);
        Decimals := Max(Decimals, DecimalsOf(Cell, FTable.DecimalMark));
      end
      else
      begin
        Inc(NotNumberCount);
        Cell := CutToChars(WebUIOneLineStart(Cell, Length(Cell)),
          csMaxExampleChars);
        if (Length(Examples) < csMaxExamples) and
          not IsStringInList(Cell, Examples) then
          Insert(Cell, Examples, Length(Examples));
      end;
    end;
    SetLength(Result, GroupCount);
  finally
    GroupPositions.Free;
  end;
  Info.Add('row_count', Length(FTable.Rows));
  Info.Add('group_count', GroupCount);
  Info.Add('no_group_count', NoGroupCount);
  Info.Add('empty_count', EmptyCount);
  Info.Add('not_number_count', NotNumberCount);
  Info.Add('not_number_examples', StringArrayJSON(Examples));
end;

procedure TWebUITableTotalsJob.WriteResult(var Total: TWebUITableTotal;
  Decimals: integer);
var
  Value: double;
begin
  if FTable.Measure = wtmCount then
  begin
    Total.ResultText := IntToStr(Total.RowCount);
    Total.ShownResult := Total.RowCount;
    exit;
  end;
  if Total.NumberCount = 0 then exit;
  Value := Total.Sum + Total.LostPart;
  if FTable.Measure = wtmAverage then
  begin
    // The rounding of the sum must not carry it beyond its numbers.
    Value := EnsureRange(Value / Total.NumberCount, -csWebUIMaxTableNumber,
      csWebUIMaxTableNumber);
    Inc(Decimals, csAverageDecimals);
  end;
  // Further decimals would show what the double rounded.
  Decimals := EnsureRange(csMaxDigits - 1 - Floor(Log10(Max(1, Abs(Value)))), 0,
    Decimals);
  Total.ResultText := FormatTableNumber(Value, Decimals, FTable.DecimalMark);
  // Read back: results that look the same are equal, and a table can hold them.
  if not ParsePredictNumber(Total.ResultText, FTable.DecimalMark,
    Total.ShownResult) then
    raise EWebUIOutputError.CreateFmt('The sum of "%s" for "%s" is beyond' +
      ' 1e30, the largest number of a table. Correct the numbers, or choose the' +
      ' average.', [FTable.Columns[csValueColumn].Name, WebUIOneLineStart(
      Total.GroupText, csMaxExampleChars)]);
end;

procedure TWebUITableTotalsJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Totals: TWebUITableTotals;
  Total: TWebUITableTotal;
  TotalPos, Decimals: integer;
  SavedTable: TJSONObject;
  SavedRows: TJSONArray;
begin
  Totals := AddUpRows(Info, Decimals);
  CheckCancelled();
  for TotalPos := 0 to High(Totals) do WriteResult(Totals[TotalPos], Decimals);
  // Periods of one form are in time order when they are in text order.
  if FTable.By = wtbValue then
    specialize TArrayHelper<TWebUITableTotal>.Sort(Totals,
      specialize TComparer<TWebUITableTotal>.Construct(@CompareByResult))
  else
    specialize TArrayHelper<TWebUITableTotal>.Sort(Totals,
      specialize TComparer<TWebUITableTotal>.Construct(@CompareByText));
  Info.Add('preview', WebUIOneLineStart(FTable.Description(),
    csWebUISavedTablePreviewBytes));
  SavedRows := TJSONArray.Create();
  SavedTable := TJSONObject.Create(['version', csWebUISavedTableVersion, 'decimal',
    string(FTable.DecimalMark), 'by', csByNames[FTable.By], 'measure',
    csMeasureNames[FTable.Measure], 'group_column',
    FTable.Columns[csGroupColumn].Name, 'value_column', FTable.ValueColumnJSON(),
    'rows', SavedRows]);
  try
    CheckCancelled();
    for Total in Totals do
      SavedRows.Add(TJSONObject.Create(['group', Total.GroupText, 'value',
        Total.ResultText, 'rows', Total.RowCount, 'numbers',
        Total.NumberCount]));
    SaveTextFile(FileName, SavedTable.AsJSON);
  finally
    SavedTable.Free;
  end;
end;

procedure TWebUITableTotalsJob.Finished();
begin
  // The job list keeps finished jobs.
  FTable := Default(TWebUITotalsTable);
  inherited Finished();
end;

{ TWebUITableTotalsFeature }

constructor TWebUITableTotalsFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUITableTotalsKind, 'totals_jobs_busy',
    'The totals of another table are being made. Wait until that is done, or' +
    ' stop it, then try again.');
end;

procedure TWebUITableTotalsFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUITableTotalsPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUITableTotalsPath, @HandleTotals,
    TableBodyRule(csWebUITableTotalsMaxBodyBytes, 'Leave out rows'));
end;

procedure TWebUITableTotalsFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'max_source_columns', csWebUITypedTableMaxColumns,
    'max_source_rows', csWebUITableTotalsMaxRows,
    'max_text_chars', csWebUITypedTableMaxCellChars,
    'max_name_chars', csWebUITypedTableMaxNameChars,
    'max_body_bytes', csWebUITableTotalsMaxBodyBytes]));
end;

// '' or what to correct in the periods of the group column.
function PeriodsProblem(const Table: TWebUITotalsTable): string;
var
  RowPos: integer;
  Cell: string;
begin
  Result := '';
  if Table.By = wtbValue then exit;
  for RowPos := 0 to High(Table.Rows) do
  begin
    Cell := Table.Rows[RowPos][csGroupColumn];
    if (Cell <> '') and not IsPeriodKey(Cell, Table.By) then
      Exit(Format('Row %d, column "%s": "%s" is not a %s of the calendar written' +
        ' as %s. Correct or empty the cell.', [RowPos + 1,
        Table.Columns[csGroupColumn].Name, WebUIOneLineStart(Cell,
        csMaxExampleChars), csByNames[Table.By], csPeriodForms[Table.By]]));
  end;
end;

// Whether a row has a group and, when NeedsNumber, also a number.
function HasUsableRow(const Table: TWebUITotalsTable;
  NeedsNumber: boolean): boolean;
var
  RowPos: integer;
  Value: double;
begin
  for RowPos := 0 to High(Table.Rows) do
    if (Table.Rows[RowPos][csGroupColumn] <> '') and (not NeedsNumber or
      ParsePredictNumber(Table.Rows[RowPos][csValueColumn], Table.DecimalMark,
      Value)) then Exit(true);
  Result := false;
end;

function TWebUITableTotalsFeature.CreateTotalsJob(RequestObject: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): TWebUIJob;
var
  Table: TWebUITotalsTable;
  ValueNode: TJSONData;
  ByPos, MeasurePos: integer;
  Problem: string;

  // Whether Text is not empty; then it is the refusal.
  function IsRefused(const Code, Text: string): boolean;
  begin
    Result := Text <> '';
    if Result then
      WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

  // The position of the text Field in Names, -1 for another value.
  function ChoiceOf(const Field: string; const Names: array of string): integer;
  var
    Node: TJSONData;
  begin
    Result := -1;
    Node := FindRequestValue(RequestObject, Field);
    if Node is TJSONString then Result := IndexStr(Node.AsString, Names);
  end;

begin
  Result := nil;
  Table := Default(TWebUITotalsTable);
  // Clears it: later code could raise the error of a number like 1e999.
  HasPendingMathError();
  if not CheckTableFields(RequestObject, csRequestFields, Table.SourceName,
    Table.DecimalMark, Status, ErrorCode, ErrorText) then exit;
  ByPos := ChoiceOf('by', csByNames);
  if (ByPos < 0) and IsRefused('by_invalid', '"by" must be "value", "day",' +
    ' "month" or "year".') then exit;
  Table.By := TWebUITotalsBy(ByPos);
  MeasurePos := ChoiceOf('measure', csMeasureNames);
  if (MeasurePos < 0) and IsRefused('measure_invalid', '"measure" must be' +
    ' "count", "sum" or "average".') then exit;
  Table.Measure := TWebUITotalsMeasure(MeasurePos);
  // Categories, because a cell of the second column may be no number.
  Problem := AddTypedColumnProblem(FindRequestValue(RequestObject,
    'group_column'), wtyCategory, Table);
  ValueNode := FindRequestValue(RequestObject, 'value_column');
  if (Problem = '') and (Table.Measure <> wtmCount) then
    Problem := AddTypedColumnProblem(ValueNode, wtyCategory, Table)
  else if (Problem = '') and (ValueNode <> nil) then
    Problem := 'A count reads no numbers. Leave out "value_column".';
  if IsRefused('column_invalid', Problem) then exit;
  if not CheckTypedRows(FindRequestValue(RequestObject, 'rows'),
    Length(Table.Columns), csWebUITableTotalsMaxRows, Table, Status, ErrorCode,
    ErrorText) then exit;
  if IsRefused('period_invalid', PeriodsProblem(Table)) then exit;
  if not HasUsableRow(Table, false) and IsRefused('no_groups', Format('Every cell' +
    ' of the column "%s" is empty. Choose another column.',
    [Table.Columns[csGroupColumn].Name])) then exit;
  if (Table.Measure <> wtmCount) and not HasUsableRow(Table, true) and
    IsRefused('no_numbers', Format('The column "%s" has no number with "%s" as' +
    ' its decimal mark in a row with a filled cell in "%s". Choose another' +
    ' column or decimal mark.', [Table.Columns[csValueColumn].Name,
    Table.DecimalMark, Table.Columns[csGroupColumn].Name])) then exit;
  Result := TWebUITableTotalsJob.Create(FStore, Table,
    Handler.Options.TestStepDelayMs);
end;

procedure TWebUITableTotalsFeature.HandleTotals(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    Job := CreateTotalsJob(RequestObject, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
