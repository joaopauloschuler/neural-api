unit uwebuigrouprows;

(*
uwebuigrouprows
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
// uwebuigrouprows -- the routes of Group Rows: a compute job puts the rows of a
// table into groups of similar rows with k-means (TNNetKMeans), describes each
// group and saves the table with them. No model is needed.
//   POST /api/group-rows             {"name", "decimal", "columns", "rows", "groups"}
//   GET  /api/group-rows             the limits of a request
//   POST /api/group-rows/<id>/names  {"revision", "names"}: the user's names

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Types, fpjson, fphttpserver, neuralvolume, uwebuihttp,
  uwebuijobs, uwebuioutputs, uwebuismallnetworks, uwebuitablecolumns;

const
  csWebUIGroupRowsPath = '/api/group-rows';
  csWebUIGroupRowsKind = 'group_rows';
  csWebUIGroupRowsMinRows = 10;        // with a filled cell in a used column
  csWebUIGroupRowsMaxRows = 20000;
  csWebUIGroupRowsMaxInputs = 500;     // of a row; the rows are kept dense
  csWebUIGroupRowsMinGroups = 2;
  csWebUIGroupRowsMaxGroups = 12;
  csWebUIGroupRowsTryCount = 8;
  csWebUIGroupRowsMaxNameChars = 60;   // of a group
  csWebUIGroupRowsMaxBodyBytes = 16 * 1024 * 1024;

type
  // Groups encoded rows by k-means: each try begins at other rows, and the
  // grouping with the least total distance stays. The same rows give the same.
  // Coded by Claude (AI).
  TWebUIRowGrouper = class(TObject)
  private
    FMeans: TNNetKMeans;
    FOnStep: TThreadMethod;
    FDrawCount: UInt64;
    FHasGroups: boolean;                   // a try is done
    FGroupOfRow: TIntegerDynArray;
    FGroupCount: integer;
    FTotalDistance, FTableDistance: double;
    // The next number of a private generator, from 0 to below 1.
    function NextFraction(): double;
    // k-means++; true when every row is equal to the centre of a cluster.
    function PlaceStartClusters(): boolean;
    // Moves each empty cluster to the row farthest from its centre; whether one
    // moved.
    function MoveEmptyClusters(): boolean;
    procedure MoveClusters();
    function DistanceToCluster(RowPos: integer): double;
    procedure KeepGroups();
  public
    // OnStep (nil: none) is called before every step; it may raise to end the
    // work.
    constructor Create(Encoder: TWebUIColumnEncoder;
      const Rows: TWebUIEncodedRows; MaxGroupCount: integer;
      OnStep: TThreadMethod);
    destructor Destroy; override;
    // One grouping from new start rows; it stays when it is the best so far.
    procedure RunTry();
    // From 0, the largest group first, equals by their first row.
    property GroupOfRow: TIntegerDynArray read FGroupOfRow;
    // Fewer than MaxGroupCount when fewer different rows exist.
    property GroupCount: integer read FGroupCount;
    // The sum of the squared distances of the rows to the centres of their groups.
    property TotalDistance: double read FTotalDistance;
    // The same for the centre of all rows.
    property TableDistance: double read FTableDistance;
  end;

  // Finds the groups and saves the table with them.
  // Coded by Claude (AI).
  TWebUIGroupRowsJob = class(TWebUIOutputJob)
  private
    FTable: TWebUITypedTable;
    FMaxGroupCount: integer;
  protected
    procedure Finished(); override;
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore; const ATable: TWebUITypedTable;
      AMaxGroupCount, AStepDelayMs: integer);
  end;

  // The routes of Group Rows.
  TWebUIGroupRowsFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleGroup(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleNames(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // The job of a request, nil with the refusal.
    function CreateGroupJob(RequestObject: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): TWebUIJob;
    // Stores the user's names of the groups of output Id. True with the output,
    // which the caller frees, else false with the refusal.
    function NameGroups(const Id: string; RequestObject: TJSONObject;
      out Item: TJSONObject; out IsKeepLimitReached: boolean;
      out Status: integer; out ErrorCode, ErrorText: string): boolean;
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

// The rows with a filled cell in a column that is not ignored.
function RowsToGroup(const Table: TWebUITypedTable): TIntegerDynArray;
// Describes the groups; GroupOfRow has -1 for a row without one. OnStep (nil:
// none) is called for each column. The caller owns the result.
function GroupedTableJSON(const Table: TWebUITypedTable;
  const GroupOfRow: TIntegerDynArray; GroupCount: integer;
  OnStep: TThreadMethod): TJSONObject;

implementation

uses
  Math, Generics.Collections, neuralchathttp, uwebuicheckpoints, uwebuisavedtables,
  uwebuitextlists;

const
  csRequestFields: array[0..4] of string = ('name', 'decimal', 'columns',
    'rows', 'groups');
  csNamesFields: array[0..1] of string = ('revision', 'names');
  csColumnsInvalid = 'columns_invalid';
  csNamesInvalid = 'names_invalid';
  csMaxSteps = 100;                    // of one try
  csShownValues = 3;                   // of a category, per group

function RowsToGroup(const Table: TWebUITypedTable): TIntegerDynArray;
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

{ TWebUIRowGrouper }

constructor TWebUIRowGrouper.Create(Encoder: TWebUIColumnEncoder;
  const Rows: TWebUIEncodedRows; MaxGroupCount: integer; OnStep: TThreadMethod);
var
  RowPos: integer;
  RowInputs, Centre: TNNetVolume;
begin
  inherited Create;
  FOnStep := OnStep;
  FMeans := TNNetKMeans.Create(MaxGroupCount, Encoder.InputCount, 1, 1, false);
  Centre := TNNetVolume.Create(Encoder.InputCount, 1, 1);
  try
    Centre.Fill(0);
    for RowPos := 0 to High(Rows) do
    begin
      RowInputs := TNNetVolume.Create();
      FMeans.AddSample(RowInputs);     // It owns the volume now.
      Encoder.FillInput(Rows[RowPos], RowInputs);
      Centre.Add(RowInputs);
    end;
    Centre.Divi(Max(1, Length(Rows)));
    for RowPos := 0 to High(Rows) do
      FTableDistance := FTableDistance +
        FMeans.Sample[RowPos].GetDistanceSqr(Centre);
  finally
    Centre.Free;
  end;
end;

destructor TWebUIRowGrouper.Destroy;
begin
  FMeans.Free;
  inherited Destroy;
end;

function TWebUIRowGrouper.NextFraction(): double;
begin
  // Not Random: the threads of other requests draw from it too.
  Inc(FDrawCount);
  Result := (SplitMix64(SplitMix64(csWebUISmallNetworkSeed) xor FDrawCount)
    shr 11) / (UInt64(1) shl 53);
end;

function TWebUIRowGrouper.PlaceStartClusters(): boolean;
var
  ClusterPos, RowPos, ChosenRow: integer;
  Distances: array of double;          // to the closest centre so far
  Total, Remaining: double;
begin
  Result := false;
  Distances := nil;
  SetLength(Distances, FMeans.Sample.Count);
  ChosenRow := Trunc(NextFraction() * Length(Distances));
  for ClusterPos := 0 to FMeans.Clusters.Count - 1 do
  begin
    // Without a different row left, it is equal to an earlier one.
    FMeans.Clusters[ClusterPos].Copy(FMeans.Sample[ChosenRow]);
    if Result then continue;
    Total := 0;
    for RowPos := 0 to High(Distances) do
    begin
      if (ClusterPos = 0) or (Distances[RowPos] > 0) then
      begin
        Remaining := FMeans.Sample[RowPos].GetDistanceSqr(
          FMeans.Clusters[ClusterPos]);
        if (ClusterPos = 0) or (Remaining < Distances[RowPos]) then
          Distances[RowPos] := Remaining;
      end;
      Total := Total + Distances[RowPos];
    end;
    Result := Total <= 0;
    if Result then continue;
    // A row is chosen with a chance in proportion to its distance.
    Remaining := NextFraction() * Total;
    for RowPos := 0 to High(Distances) do
    begin
      if Distances[RowPos] <= 0 then continue;
      ChosenRow := RowPos;
      Remaining := Remaining - Distances[RowPos];
      if Remaining < 0 then break;
    end;
  end;
end;

function TWebUIRowGrouper.DistanceToCluster(RowPos: integer): double;
var
  Row: TNNetVolume;
begin
  Row := FMeans.Sample[RowPos];
  Result := Row.GetDistanceSqr(FMeans.Clusters[Row.Tag]);
end;

function TWebUIRowGrouper.MoveEmptyClusters(): boolean;
var
  ClusterPos, RowPos, FarthestRow: integer;
  Distance, FarthestDistance: double;
begin
  Result := false;
  for ClusterPos := 0 to FMeans.Clusters.Count - 1 do
  begin
    if FMeans.Clusters[ClusterPos].Tag > 0 then continue;
    FarthestRow := -1;
    FarthestDistance := 0;
    for RowPos := 0 to FMeans.Sample.Count - 1 do
    begin
      Distance := DistanceToCluster(RowPos);
      if Distance <= FarthestDistance then continue;
      FarthestRow := RowPos;
      FarthestDistance := Distance;
    end;
    if FarthestRow < 0 then exit;
    FMeans.Clusters[ClusterPos].Copy(FMeans.Sample[FarthestRow]);
    // So that the next empty cluster takes another row.
    FMeans.Sample[FarthestRow].Tag := ClusterPos;
    Result := true;
  end;
end;

// Repeats the steps of k-means until no row changes its cluster.
procedure TWebUIRowGrouper.MoveClusters();
var
  StepNumber, RowPos: integer;
  ClusterOfRow: TIntegerDynArray;      // after the step before
  IsChanged: boolean;
begin
  ClusterOfRow := nil;
  SetLength(ClusterOfRow, FMeans.Sample.Count);
  for RowPos := 0 to High(ClusterOfRow) do ClusterOfRow[RowPos] := -1;
  for StepNumber := 1 to csMaxSteps do
  begin
    if Assigned(FOnStep) then FOnStep();
    FMeans.RunStep();
    IsChanged := MoveEmptyClusters();
    for RowPos := 0 to High(ClusterOfRow) do
    begin
      if FMeans.Sample[RowPos].Tag = ClusterOfRow[RowPos] then continue;
      ClusterOfRow[RowPos] := FMeans.Sample[RowPos].Tag;
      IsChanged := true;
    end;
    if not IsChanged then exit;
  end;
  // RunStep gives the rows their clusters before it moves the centres.
  FMeans.RunStep(false);
end;

// Numbers the clusters that have rows and takes them as the groups.
procedure TWebUIRowGrouper.KeepGroups();
var
  RowPos, ClusterPos, OtherPos: integer;
  RowCounts, FirstRows, GroupOfCluster: TIntegerDynArray;
begin
  RowCounts := nil;
  FirstRows := nil;
  GroupOfCluster := nil;
  SetLength(RowCounts, FMeans.Clusters.Count);
  SetLength(FirstRows, FMeans.Clusters.Count);
  SetLength(GroupOfCluster, FMeans.Clusters.Count);
  SetLength(FGroupOfRow, FMeans.Sample.Count);
  for RowPos := High(FGroupOfRow) downto 0 do
  begin
    ClusterPos := FMeans.Sample[RowPos].Tag;
    Inc(RowCounts[ClusterPos]);
    FirstRows[ClusterPos] := RowPos;
  end;
  FGroupCount := 0;
  for ClusterPos := 0 to High(RowCounts) do
  begin
    if RowCounts[ClusterPos] > 0 then Inc(FGroupCount);
    for OtherPos := 0 to High(RowCounts) do
      if (RowCounts[OtherPos] > RowCounts[ClusterPos]) or
        ((RowCounts[OtherPos] = RowCounts[ClusterPos]) and
        (FirstRows[OtherPos] < FirstRows[ClusterPos])) then
        Inc(GroupOfCluster[ClusterPos]);
  end;
  for RowPos := 0 to High(FGroupOfRow) do
    FGroupOfRow[RowPos] := GroupOfCluster[FMeans.Sample[RowPos].Tag];
end;

procedure TWebUIRowGrouper.RunTry();
var
  RowPos: integer;
  Distance: double;
begin
  if PlaceStartClusters() then FMeans.RunStep(false) else MoveClusters();
  Distance := 0;
  // Not LastDistance, which is that of the last row only.
  for RowPos := 0 to FMeans.Sample.Count - 1 do
    Distance := Distance + DistanceToCluster(RowPos);
  if FHasGroups and (Distance >= FTotalDistance) then exit;
  FHasGroups := true;
  FTotalDistance := Distance;
  KeepGroups();
end;

{ The groups in words }

type
  TRowLists = array of TIntegerDynArray;

// Median of the filled cells of a number column as a text of the table.
function MedianText(const Numbers: array of double; Decimals: integer;
  DecimalMark: char): string;
var
  Sorted: array of double;
  NumberPos: integer;
begin
  Result := '';
  if Length(Numbers) = 0 then exit;
  Sorted := nil;
  SetLength(Sorted, Length(Numbers));
  for NumberPos := 0 to High(Sorted) do Sorted[NumberPos] := Numbers[NumberPos];
  specialize TArrayHelper<double>.Sort(Sorted);
  Result := FormatTableNumber((Sorted[High(Sorted) div 2] +
    Sorted[Length(Sorted) div 2]) / 2, Decimals, DecimalMark);
end;

// The summary of a number column for each of RowLists. Differences: how far the
// mean of the list is from that of the first list, in scales of the column.
procedure DescribeNumbers(const Table: TWebUITypedTable; ColumnPos: integer;
  const RowLists: TRowLists; var Summaries: array of TJSONObject;
  var Differences: array of double);
var
  Encoding: TWebUIColumnEncoding;
  ListPos, RowPos, FilledCount, Decimals: integer;
  Numbers: array of double;
begin
  Encoding := LearnColumnScale(Table, ColumnPos, RowLists[0]);
  Decimals := 0;
  for RowPos in RowLists[0] do
    if Table.Rows[RowPos][ColumnPos] <> '' then
      Decimals := Max(Decimals, DecimalsOf(Table.Rows[RowPos][ColumnPos],
        Table.DecimalMark));
  Decimals := LimitedDecimals(Decimals, 0);
  for ListPos := 0 to High(RowLists) do
  begin
    Numbers := nil;
    SetLength(Numbers, Length(RowLists[ListPos]));
    FilledCount := 0;
    for RowPos in RowLists[ListPos] do
      if Table.Rows[RowPos][ColumnPos] <> '' then
      begin
        Numbers[FilledCount] := CellNumber(Table, RowPos, ColumnPos);
        Inc(FilledCount);
      end;
    SetLength(Numbers, FilledCount);
    Summaries[ListPos] := TJSONObject.Create(['median', MedianText(Numbers,
      Decimals, Table.DecimalMark), 'filled', FilledCount]);
    if FilledCount = 0 then Differences[ListPos] := -1
    else if Encoding.Scale > 0 then
      Differences[ListPos] := Abs(Sum(Numbers) / FilledCount - Encoding.Mean) /
        Encoding.Scale;
  end;
end;

// As DescribeNumbers for a category. Differences: the largest one between the
// share of a value in the list and in the first list, of the filled cells.
procedure DescribeCategories(const Table: TWebUITypedTable; ColumnPos: integer;
  const RowLists: TRowLists; var Summaries: array of TJSONObject;
  var Differences: array of double);
var
  ValuePositions: specialize TDictionary<string, integer>;
  RowCounts, WholeRowCounts: TIntegerDynArray;       // by value
  ListPos, RowPos, ValuePos, FilledCount, WholeFilledCount: integer;
  Cell: string;
  Value: TWebUIValueCount;
  ValueNode: TJSONObject;
  Values: TJSONArray;
begin
  WholeRowCounts := nil;
  WholeFilledCount := 0;
  ValuePositions := specialize TDictionary<string, integer>.Create();
  try
    for ListPos := 0 to High(RowLists) do
    begin
      RowCounts := nil;
      // The first list has every value.
      SetLength(RowCounts, IfThen(ListPos = 0, Length(RowLists[0]),
        ValuePositions.Count));
      FilledCount := 0;
      for RowPos in RowLists[ListPos] do
      begin
        Cell := Table.Rows[RowPos][ColumnPos];
        if Cell = '' then continue;
        if not ValuePositions.TryGetValue(Cell, ValuePos) then
        begin
          ValuePos := ValuePositions.Count;
          ValuePositions.Add(Cell, ValuePos);
        end;
        Inc(RowCounts[ValuePos]);
        Inc(FilledCount);
      end;
      if ListPos = 0 then
      begin
        WholeRowCounts := RowCounts;
        WholeFilledCount := FilledCount;
      end;
      Values := TJSONArray.Create;
      Summaries[ListPos] := TJSONObject.Create(['values', Values, 'filled',
        FilledCount]);
      for Value in CountValues(ColumnCells(Table, ColumnPos, RowLists[ListPos]),
        csShownValues) do
      begin
        ValueNode := TJSONObject.Create(['text', Value.Text, 'rows',
          Value.RowCount]);
        Values.Add(ValueNode);
        if ListPos > 0 then
          ValueNode.Add('whole_rows', WholeRowCounts[ValuePositions[Value.Text]]);
      end;
      if FilledCount = 0 then Differences[ListPos] := -1
      else
        for ValuePos := 0 to ValuePositions.Count - 1 do
          Differences[ListPos] := Max(Differences[ListPos], Abs(
            RowCounts[ValuePos] / FilledCount - WholeRowCounts[ValuePos] /
            WholeFilledCount));
    end;
  finally
    ValuePositions.Free;
  end;
end;

function GroupedTableJSON(const Table: TWebUITypedTable;
  const GroupOfRow: TIntegerDynArray; GroupCount: integer;
  OnStep: TThreadMethod): TJSONObject;
var
  RowLists: TRowLists;        // of the whole table, then of each group
  RowCounts, Order: TIntegerDynArray;
  Summaries: array of TJSONObject;     // by list, of one column
  Differences: array of array of double;  // by column and list
  ColumnLists: array of TJSONArray;
  Groups, OrderNode, Rows, RowGroups: TJSONArray;
  ListPos, RowPos, ColumnPos, Place: integer;
begin
  RowLists := nil;
  RowCounts := nil;
  Summaries := nil;
  Differences := nil;
  ColumnLists := nil;
  SetLength(RowLists, GroupCount + 1, Length(Table.Rows));
  SetLength(RowCounts, GroupCount + 1);
  SetLength(Summaries, GroupCount + 1);
  SetLength(ColumnLists, GroupCount + 1);
  SetLength(Differences, Length(Table.Columns), GroupCount + 1);
  for RowPos := 0 to High(Table.Rows) do
  begin
    RowLists[0][RowPos] := RowPos;
    ListPos := GroupOfRow[RowPos] + 1;
    if ListPos = 0 then continue;
    RowLists[ListPos][RowCounts[ListPos]] := RowPos;
    Inc(RowCounts[ListPos]);
  end;
  for ListPos := 1 to GroupCount do
    SetLength(RowLists[ListPos], RowCounts[ListPos]);
  Result := TJSONObject.Create(['version', csWebUISavedTableVersion, 'decimal',
    string(Table.DecimalMark), 'columns', TypedColumnsJSON(Table)]);
  try
    Rows := TJSONArray.Create;
    Result.Add('rows', Rows);
    for RowPos := 0 to High(Table.Rows) do
      Rows.Add(StringArrayJSON(Table.Rows[RowPos]));
    RowGroups := TJSONArray.Create;
    Result.Add('row_groups', RowGroups);
    for RowPos := 0 to High(Table.Rows) do RowGroups.Add(GroupOfRow[RowPos]);
    ColumnLists[0] := TJSONArray.Create;
    Result.Add('whole', ColumnLists[0]);
    Groups := TJSONArray.Create;
    Result.Add('groups', Groups);
    for ListPos := 1 to GroupCount do
    begin
      ColumnLists[ListPos] := TJSONArray.Create;
      Groups.Add(TJSONObject.Create(['name', '', 'rows', RowCounts[ListPos],
        'columns', ColumnLists[ListPos]]));
    end;
    for ColumnPos := 0 to High(Table.Columns) do
    begin
      if Assigned(OnStep) then OnStep();
      if Table.Columns[ColumnPos].ColumnType = wtyIgnore then
      begin
        for ListPos := 0 to GroupCount do ColumnLists[ListPos].Add(TJSONNull.Create);
        continue;
      end;
      if Table.Columns[ColumnPos].ColumnType = wtyNumber then
        DescribeNumbers(Table, ColumnPos, RowLists, Summaries,
          Differences[ColumnPos])
      else
        DescribeCategories(Table, ColumnPos, RowLists, Summaries,
          Differences[ColumnPos]);
      for ListPos := 0 to GroupCount do
        ColumnLists[ListPos].Add(Summaries[ListPos]);
    end;
    for ListPos := 1 to GroupCount do
    begin
      Order := nil;
      for ColumnPos := 0 to High(Table.Columns) do
      begin
        if Table.Columns[ColumnPos].ColumnType = wtyIgnore then continue;
        Place := Length(Order);
        while (Place > 0) and (Differences[Order[Place - 1]][ListPos] <
          Differences[ColumnPos][ListPos]) do Dec(Place);
        Insert(ColumnPos, Order, Place);
      end;
      OrderNode := TJSONArray.Create;
      Groups.Objects[ListPos - 1].Add('order', OrderNode);
      for ColumnPos in Order do OrderNode.Add(ColumnPos);
    end;
  except
    Result.Free;
    raise;
  end;
end;

{ TWebUIGroupRowsJob }

constructor TWebUIGroupRowsJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUITypedTable; AMaxGroupCount, AStepDelayMs: integer);
var
  TitleText: string;
begin
  TitleText := ATable.SourceName;
  if TitleText = '' then
    TitleText := Format('%s rows', [CountText(Length(ATable.Rows))]);
  inherited Create(csWebUIGroupRowsKind, WebUIJobTitle('Groups', TitleText),
    AStore, TJSONObject.Create(['columns', TypedColumnsJSON(ATable), 'groups',
    AMaxGroupCount, 'source', TJSONObject.Create(['kind', 'upload', 'name',
    ATable.SourceName])]), csWebUISavedTableExtension, AStepDelayMs);
  FTable := ATable;
  FMaxGroupCount := AMaxGroupCount;
  FDoingText := 'grouping the rows';
  FSmallerText := 'Use fewer rows or columns.';
end;

function TWebUIGroupRowsJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The rows were not grouped (' + Reason + '). Leave out a column or' +
    ' use other rows, then try again.';
end;

procedure TWebUIGroupRowsJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Encoder: TWebUIColumnEncoder;
  Grouper: TWebUIRowGrouper;
  GroupedTable: TJSONObject;
  UsedRows, GroupOfRow: TIntegerDynArray;
  UsedNames: TStringArray;
  Column: TWebUITypedColumn;
  TryNumber, RowPos: integer;
  ExplainedShare: double;
begin
  UsedRows := RowsToGroup(FTable);
  UsedNames := nil;
  for Column in FTable.Columns do
    if Column.ColumnType <> wtyIgnore then
      Insert(Column.Name, UsedNames, Length(UsedNames));
  Grouper := nil;
  // A missing cell sets no input, so that empty cells do not make a group.
  Encoder := TWebUIColumnEncoder.CreateFromRows(FTable, UsedRows, -1, false);
  try
    Grouper := TWebUIRowGrouper.Create(Encoder, Encoder.EncodeRows(FTable,
      UsedRows), FMaxGroupCount, @CheckCancelled);
    for TryNumber := 1 to csWebUIGroupRowsTryCount do
    begin
      ReportStep((TryNumber - 1) / csWebUIGroupRowsTryCount, TryNumber,
        csWebUIGroupRowsTryCount, Format('Try %d of %d', [TryNumber,
        csWebUIGroupRowsTryCount]));
      Grouper.RunTry();
    end;
    ReportProgress(-1, 0, 0, 'Describing the groups');
    GroupOfRow := nil;
    SetLength(GroupOfRow, Length(FTable.Rows));
    for RowPos := 0 to High(GroupOfRow) do GroupOfRow[RowPos] := -1;
    for RowPos := 0 to High(UsedRows) do
      GroupOfRow[UsedRows[RowPos]] := Grouper.GroupOfRow[RowPos];
    ExplainedShare := 0;
    if Grouper.TableDistance > 0 then
      ExplainedShare := EnsureRange(1 - Grouper.TotalDistance /
        Grouper.TableDistance, 0, 1);
    Info.Add('row_count', Length(FTable.Rows));
    Info.Add('group_count', Grouper.GroupCount);
    Info.Add('no_group_count', Length(FTable.Rows) - Length(UsedRows));
    Info.Add('explained_share', RoundedNumberJSON(ExplainedShare, 4));
    Info.Add('preview', WebUIOneLineStart(string.Join(', ', UsedNames),
      csWebUISavedTablePreviewBytes));
    GroupedTable := GroupedTableJSON(FTable, GroupOfRow, Grouper.GroupCount,
      @CheckCancelled);
    try
      CheckCancelled();
      SaveTextFile(FileName, GroupedTable.AsJSON);
    finally
      GroupedTable.Free;
    end;
  finally
    Grouper.Free;
    Encoder.Free;
  end;
end;

procedure TWebUIGroupRowsJob.Finished();
begin
  // The job list keeps finished jobs.
  FTable := Default(TWebUITypedTable);
  inherited Finished();
end;

{ TWebUIGroupRowsFeature }

constructor TWebUIGroupRowsFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIGroupRowsKind, 'group_jobs_busy',
    'The rows of another table are being grouped. Wait until that is done, or' +
    ' stop it, then try again.');
end;

procedure TWebUIGroupRowsFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUIGroupRowsPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUIGroupRowsPath, @HandleGroup,
    TableBodyRule(csWebUIGroupRowsMaxBodyBytes, 'Leave out columns or rows'));
  Handler.AddRoute('POST', csWebUIGroupRowsPath + '/', @HandleNames);
end;

procedure TWebUIGroupRowsFeature.HandleLimits(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'min_rows', csWebUIGroupRowsMinRows,
    'max_rows', csWebUIGroupRowsMaxRows,
    'min_columns', 1,
    'max_columns', csWebUITypedTableMaxColumns,
    'max_cells', csWebUITypedTableMaxCells,
    'max_cell_chars', csWebUITypedTableMaxCellChars,
    'max_name_chars', csWebUITypedTableMaxNameChars,
    'max_inputs', csWebUIGroupRowsMaxInputs,
    'min_groups', csWebUIGroupRowsMinGroups,
    'max_groups', csWebUIGroupRowsMaxGroups,
    'max_group_name_chars', csWebUIGroupRowsMaxNameChars,
    'max_body_bytes', csWebUIGroupRowsMaxBodyBytes]));
end;

// Whether Count of the rows RowPositions differ in a used column.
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

function TWebUIGroupRowsFeature.CreateGroupJob(RequestObject: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): TWebUIJob;
var
  Table: TWebUITypedTable;
  Column: TWebUITypedColumn;
  Node: TJSONData;
  UsedRows: TIntegerDynArray;
  Problem: string;
  GroupCount, UsedColumnCount, InputCount: integer;
  HasMathError: boolean;

  procedure Refuse(const Code, Text: string);
  begin
    WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

begin
  Result := nil;
  Table := Default(TWebUITypedTable);
  // First: later code could raise the pending error.
  HasMathError := HasPendingMathError();
  if not CheckTableFields(RequestObject, csRequestFields, Table.SourceName,
    Table.DecimalMark, Status, ErrorCode, ErrorText) then exit;
  Problem := TypedColumnsProblem(FindRequestValue(RequestObject, 'columns'), 1,
    Table);
  UsedColumnCount := 0;
  for Column in Table.Columns do
    if Column.ColumnType <> wtyIgnore then Inc(UsedColumnCount);
  if (Problem = '') and (UsedColumnCount = 0) then
    Problem := 'Every column is left out. Use at least one column as a number or' +
      ' a category.';
  if Problem <> '' then
  begin
    Refuse(csColumnsInvalid, Problem);
    exit;
  end;
  Node := FindRequestValue(RequestObject, 'groups');
  if HasMathError or not IsWebUINumberIn(Node, csWebUIGroupRowsMinGroups,
    csWebUIGroupRowsMaxGroups, true) then
  begin
    Refuse('groups_invalid', Format('"groups" must be a whole number from %d to' +
      ' %d.', [csWebUIGroupRowsMinGroups, csWebUIGroupRowsMaxGroups]));
    exit;
  end;
  GroupCount := Node.AsInteger;
  if not CheckTypedRows(FindRequestValue(RequestObject, 'rows'),
    Length(Table.Columns), csWebUIGroupRowsMaxRows, Table, Status, ErrorCode,
    ErrorText) then exit;
  UsedRows := RowsToGroup(Table);
  if Length(UsedRows) < csWebUIGroupRowsMinRows then
  begin
    Refuse('too_few_rows', Format('Only %d rows have a filled cell in the columns' +
      ' that count; at least %d are needed.', [Length(UsedRows),
      csWebUIGroupRowsMinRows]));
    exit;
  end;
  if not HasDifferentRows(Table, UsedRows, GroupCount) then
  begin
    Refuse('too_few_different_rows', Format('Fewer than %d rows differ in the' +
      ' columns that count, so they cannot make %d groups. Choose fewer groups,' +
      ' or use more columns.', [GroupCount, GroupCount]));
    exit;
  end;
  InputCount := MaxInputCount(Table, -1);
  if InputCount > csWebUIGroupRowsMaxInputs then
  begin
    Refuse('too_many_inputs', Format('The categories have too many different' +
      ' values together: a row would need %d inputs, and the limit is %d. Leave' +
      ' out a column with many values.', [InputCount, csWebUIGroupRowsMaxInputs]));
    exit;
  end;
  Result := TWebUIGroupRowsJob.Create(FStore, Table, GroupCount,
    Handler.Options.TestStepDelayMs);
end;

procedure TWebUIGroupRowsFeature.HandleGroup(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    Job := CreateGroupJob(RequestObject, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

// Gives Groups the names of Node; '' or what to correct. HasNames: whether one
// is not empty.
function GroupNamesProblem(Node: TJSONData; Groups: TJSONArray;
  out HasNames: boolean): string;
var
  GroupPos, OtherPos: integer;
  Name: string;
  ShownNames: TStringArray;            // "Group 2" for an empty name
begin
  HasNames := false;
  if not (Node is TJSONArray) or (Node.Count <> Groups.Count) then
    Exit(Format('"names" must be a list of %d texts, one per group.',
      [Groups.Count]));
  ShownNames := nil;
  SetLength(ShownNames, Groups.Count);
  for GroupPos := 0 to Groups.Count - 1 do
  begin
    if not (Node.Items[GroupPos] is TJSONString) then
      Exit(Format('The name of group %d must be a text.', [GroupPos + 1]));
    Name := Trim(Node.Items[GroupPos].AsString);
    if (Name <> '') and
      not IsWebUIDisplayText(Name, csWebUIGroupRowsMaxNameChars) then
      Exit(Format('The name of group %d can have at most %d characters, with no' +
        ' line breaks, control characters or text-direction marks. Type another' +
        ' name, or leave it empty.', [GroupPos + 1, csWebUIGroupRowsMaxNameChars]));
    Groups.Objects[GroupPos].Strings['name'] := Name;
    HasNames := HasNames or (Name <> '');
    if Name = '' then Name := Format('Group %d', [GroupPos + 1]);
    ShownNames[GroupPos] := Name;
  end;
  for GroupPos := 1 to High(ShownNames) do
    for OtherPos := 0 to GroupPos - 1 do
      if ShownNames[GroupPos] = ShownNames[OtherPos] then
        Exit(Format('Groups %d and %d both have the name "%s". Give each group' +
          ' its own name.', [OtherPos + 1, GroupPos + 1, ShownNames[GroupPos]]));
  Result := '';
end;

function TWebUIGroupRowsFeature.NameGroups(const Id: string;
  RequestObject: TJSONObject; out Item: TJSONObject;
  out IsKeepLimitReached: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Table, NamedTable: TJSONObject;
  Preview, Problem, UnknownField: string;
  Revision: integer;
  HasMathError, HasNames: boolean;
begin
  Item := nil;
  IsKeepLimitReached := false;
  // First: later code could raise the pending error.
  HasMathError := HasPendingMathError();
  UnknownField := FirstUnknownField(RequestObject, csNamesFields);
  if UnknownField <> '' then
    Exit(WebUIRefuse(400, 'unknown_field', Format('"%s" is not a field of this' +
      ' request. Leave it out.', [UnknownField]), Status, ErrorCode, ErrorText));
  if not ReadTableToChange(FStore, csWebUIGroupRowsKind, Id, RequestObject,
    HasMathError, 'change', Table, Revision, Preview, Status, ErrorCode,
    ErrorText) then Exit(false);
  try
    Problem := GroupNamesProblem(RequestObject.Find('names'),
      Table.Arrays['groups'], HasNames);
    if Problem <> '' then
      Exit(WebUIRefuse(400, csNamesInvalid, Problem, Status, ErrorCode,
        ErrorText));
    NamedTable := Table;
    if not HasNames then NamedTable := nil;
    Result := StoreChangedTable(FStore, csWebUIGroupRowsKind, Id, NamedTable,
      Revision, Preview, 'change', Item, IsKeepLimitReached, Status, ErrorCode,
      ErrorText);
  finally
    Table.Free;
  end;
end;

procedure TWebUIGroupRowsFeature.HandleNames(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject, Item, Reply: TJSONObject;
  Id, ErrorCode, ErrorText: string;
  Status: integer;
  IsSaved, IsKeepLimitReached: boolean;
begin
  if not ParseOutputPartPath(ARequest, AResponse, PathRest, 'names', Id) or
    not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    IsSaved := NameGroups(Id, RequestObject, Item, IsKeepLimitReached, Status,
      ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  if not IsSaved then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'output', Item]);
  if IsKeepLimitReached then Reply.Add('keep_limit_reached', true);
  SendJSON(AResponse, 200, Reply);
end;

end.
