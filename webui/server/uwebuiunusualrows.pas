unit uwebuiunusualrows;

(*
uwebuiunusualrows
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
// uwebuiunusualrows -- the routes of Find Unusual Rows: a compute job trains a
// small network to tell the hidden cells of a row from the others, hides each
// cell of the table once and ranks the rows by how far their cells are from what
// the network expects. No model is needed.
//   POST /api/unusual-rows   {"name", "decimal", "columns", "rows"}
//   GET  /api/unusual-rows   the limits of a request

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Types, fpjson, fphttpserver, neuralvolume, neuralnetwork,
  uwebuihttp, uwebuijobs, uwebuioutputs, uwebuismallnetworks,
  uwebuitablecolumns;

const
  csWebUIUnusualRowsPath = '/api/unusual-rows';
  csWebUIUnusualRowsKind = 'unusual_rows';
  csWebUIUnusualRowsMinRows = 20;      // with a filled cell in a used column
  csWebUIUnusualRowsMaxRows = 20000;
  csWebUIUnusualRowsMaxInputs = 500;   // of a row
  csWebUIUnusualRowsMaxBodyBytes = 16 * 1024 * 1024;

type
  // A cell that is far from what the other cells of its row let expect.
  TWebUIStandingOutCell = record
    ColumnPos: integer;
    Expected: string;
  end;
  TWebUIStandingOutCells = array of TWebUIStandingOutCell;

  // Finds how unusual each row is. The rows are split into parts, and a network
  // that did not learn from a part finds its distances: one that did knows a
  // wrong cell by heart and expects it.
  // Coded by Claude (AI).
  TWebUIUnusualRowScorer = class(TObject)
  private
    FTable: TWebUITypedTable;
    FRowPositions: TIntegerDynArray;
    FColumnPositions: TIntegerDynArray;  // of the used columns
    FEncoder: TWebUIColumnEncoder;
    FTrainingRows: TWebUIEncodedRows;
    FNetwork: TNNet;
    // By used column and row: how far the cell is from the expected one, in
    // scales or probability and then in typical distances, and the expected one.
    FDistances: array of TDoubleDynArray;
    FExpected: array of TStringArray;
    FDecimals: TIntegerDynArray;         // by used column
    FScores: TDoubleDynArray;
    function IsFilled(ColumnPos, RowPos: integer): boolean;
    // The rows of the table at Places, positions in FRowPositions.
    function TableRows(const Places: TIntegerDynArray): TIntegerDynArray;
    // Encodes the rows; an empty cell gets the input of a missing one.
    function EncodeRows(const Places: TIntegerDynArray): TWebUIEncodedRows;
    procedure HideCell(var Row: TWebUIEncodedRow; ColumnPos: integer);
    procedure CompareRow(RowPos: integer; const Row: TWebUIEncodedRow;
      Input, Output: TNNetVolume);
  public
    constructor Create(const ATable: TWebUITypedTable;
      const ARowPositions: TIntegerDynArray);
    destructor Destroy; override;
    // Takes the rows TrainingPlaces, positions in ARowPositions, for a new
    // network, which the caller builds and trains.
    procedure StartPart(const TrainingPlaces: TIntegerDynArray);
    procedure BuildNetwork();
    // Finds the distances of the rows Places with the trained network. OnStep
    // (nil: none) is called often; it may raise to end the work.
    procedure CompareRows(const Places: TIntegerDynArray; OnStep: TThreadMethod);
    // Computes Scores, once every row is compared.
    procedure ScoreRows();
    // By position in ARowPositions; 0 when each cell is the expected one.
    property Scores: TDoubleDynArray read FScores;
    // The cells of a row that stand out, at most 3, the strongest first.
    function StandingOut(RowPos: integer): TWebUIStandingOutCells;
    property Network: TNNet read FNetwork;
  end;

  // Ranks the rows and saves the table with the scores.
  // Coded by Claude (AI).
  TWebUIUnusualRowsJob = class(TWebUISmallNetworkJob)
  private
    FTable: TWebUITypedTable;
  protected
    procedure Finished(); override;
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore; const ATable: TWebUITypedTable;
      AStepDelayMs: integer);
  end;

  // The routes of Find Unusual Rows.
  TWebUIUnusualRowsFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleFind(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // The job of a request, nil with the refusal.
    function CreateFindJob(RequestObject: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): TWebUIJob;
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

implementation

uses
  Math, Generics.Collections, Generics.Defaults,
  uwebuicheckpoints, uwebuidatasets, uwebuisavedtables, uwebuitextlists;

const
  csRequestFields: array[0..3] of string = ('name', 'decimal', 'columns',
    'rows');
  csPartCount = 3;
  csNeuronCount = 64;
  // Fewer epochs for more rows.
  csTrainingSamples = 192000;
  csMinEpochs = 10;
  csMaxEpochs = 500;
  // A sample hides one column and each other one with a chance up to this.
  csMaxHiddenShare = 0.5;
  // The mean of the absolute values of normally distributed numbers, inverted:
  // times a mean distance it is a standard deviation.
  csDeviationOfMean = 1.2533;
  // In the typical distance of a column. A double, because Min of a double and a
  // whole number is computed as single.
  csMaxCountedDistance: double = 10;
  // In scales or, of a category, in probability: a column that the others tell
  // exactly must not make a rounding error unusual.
  csLeastTypicalDistance = 0.1;
  csMaxStandingOut = 3;                // of a row
  csLeastStandingOut = 3;              // in typical distances
  csCancelCheckRows = 256;
  // Another order than the one in which Train takes the samples.
  csPartSeed = csWebUISmallNetworkSeed - 1;

type
  // Shows the network rows with hidden cells and asks for these.
  // Coded by Claude (AI).
  TWebUIHiddenCellFit = class(TWebUISmallNetworkFit)
  private
    FScorer: TWebUIUnusualRowScorer;     // not owned
    FAsked: TNNetVolume;                 // 1 for the outputs of the hidden cells
    FDrawCount: UInt64;
    procedure KeepAskedErrors(pInput, pExpectedOutput, pFoundOutput,
      pOutputError: TNNetVolume; ThreadId: integer);
  protected
    procedure LoadTrainingSample(SamplePos: integer;
      pInput, pOutput: TNNetVolume); override;
    procedure LoadStoppingSample(SamplePos: integer;
      pInput, pOutput: TNNetVolume); override;
  public
    constructor Create(AScorer: TWebUIUnusualRowScorer); reintroduce;
    destructor Destroy; override;
  end;

  TRankedRow = record
    Place: integer;                      // in the scored rows
    Score: double;
  end;

function CompareRankedRows(constref Left, Right: TRankedRow): integer;
begin
  Result := CompareValue(Right.Score, Left.Score);
  if Result = 0 then Result := Left.Place - Right.Place;
end;

{ TWebUIHiddenCellFit }

constructor TWebUIHiddenCellFit.Create(AScorer: TWebUIUnusualRowScorer);
begin
  inherited Create();
  FScorer := AScorer;
  FAsked := TNNetVolume.Create(AScorer.FEncoder.InputCount, 1, 1);
  EnableSquaredError();
  OutputErrorFn := @KeepAskedErrors;
end;

destructor TWebUIHiddenCellFit.Destroy;
begin
  FAsked.Free;
  inherited Destroy;
end;

procedure TWebUIHiddenCellFit.KeepAskedErrors(pInput, pExpectedOutput,
  pFoundOutput, pOutputError: TNNetVolume; ThreadId: integer);
begin
  // The fit runs on one thread, so FAsked is that of this sample.
  pOutputError.Mul(FAsked);
end;

procedure TWebUIHiddenCellFit.LoadTrainingSample(SamplePos: integer;
  pInput, pOutput: TNNetVolume);
var
  Row: TWebUIEncodedRow;
  Encoding: TWebUIColumnEncoding;
  ColumnPos, ChosenPos, InputPos: integer;
  HiddenShare: double;
begin
  Row := Copy(FScorer.FTrainingRows[SamplePos]);
  FScorer.FEncoder.FillInput(Row, pOutput);
  FAsked.Fill(0);
  ChosenPos := Trunc(NextFraction(FDrawCount) * Length(Row));
  HiddenShare := NextFraction(FDrawCount) * csMaxHiddenShare;
  for ColumnPos := 0 to High(Row) do
  begin
    if (NextFraction(FDrawCount) >= HiddenShare) and (ColumnPos <> ChosenPos) then
      continue;
    Encoding := FScorer.FEncoder.Encodings[ColumnPos];
    // An empty cell has no answer to learn.
    if Row[ColumnPos].InputPos <> MissingInput(Encoding) then
      for InputPos := Encoding.FirstInput to MissingInput(Encoding) - 1 do
        FAsked.FData[InputPos] := 1;
    FScorer.HideCell(Row, ColumnPos);
  end;
  FScorer.FEncoder.FillInput(Row, pInput);
end;

procedure TWebUIHiddenCellFit.LoadStoppingSample(SamplePos: integer;
  pInput, pOutput: TNNetVolume);
begin
  raise Exception.Create('the training has no stopping samples');
end;

{ TWebUIUnusualRowScorer }

constructor TWebUIUnusualRowScorer.Create(const ATable: TWebUITypedTable;
  const ARowPositions: TIntegerDynArray);
var
  ColumnPos, UsedPos: integer;
begin
  inherited Create;
  FTable := ATable;
  FRowPositions := ARowPositions;
  for ColumnPos := 0 to High(FTable.Columns) do
    if FTable.Columns[ColumnPos].ColumnType <> wtyIgnore then
      Insert(ColumnPos, FColumnPositions, Length(FColumnPositions));
  SetLength(FDistances, Length(FColumnPositions), Length(FRowPositions));
  SetLength(FExpected, Length(FColumnPositions), Length(FRowPositions));
  SetLength(FDecimals, Length(FColumnPositions));
  for UsedPos := 0 to High(FDecimals) do
    if FTable.Columns[FColumnPositions[UsedPos]].ColumnType = wtyNumber then
      FDecimals[UsedPos] := ColumnDecimals(FTable, FColumnPositions[UsedPos],
        FRowPositions);
end;

destructor TWebUIUnusualRowScorer.Destroy;
begin
  FNetwork.Free;
  FEncoder.Free;
  inherited Destroy;
end;

function TWebUIUnusualRowScorer.IsFilled(ColumnPos, RowPos: integer): boolean;
begin
  Result := FTable.Rows[FRowPositions[RowPos]][FColumnPositions[ColumnPos]] <> '';
end;

procedure TWebUIUnusualRowScorer.HideCell(var Row: TWebUIEncodedRow;
  ColumnPos: integer);
begin
  Row[ColumnPos].InputPos := MissingInput(FEncoder.Encodings[ColumnPos]);
  Row[ColumnPos].Value := 1;
end;

function TWebUIUnusualRowScorer.TableRows(const Places: TIntegerDynArray):
  TIntegerDynArray;
var
  PlacePos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Places));
  for PlacePos := 0 to High(Places) do
    Result[PlacePos] := FRowPositions[Places[PlacePos]];
end;

function TWebUIUnusualRowScorer.EncodeRows(const Places: TIntegerDynArray):
  TWebUIEncodedRows;
var
  PlacePos, ColumnPos: integer;
begin
  Result := FEncoder.EncodeRows(FTable, TableRows(Places));
  // Hidden cells train this input, also when no training row has an empty one.
  for PlacePos := 0 to High(Places) do
    for ColumnPos := 0 to High(FColumnPositions) do
      if not IsFilled(ColumnPos, Places[PlacePos]) then
        HideCell(Result[PlacePos], ColumnPos);
end;

procedure TWebUIUnusualRowScorer.StartPart(const TrainingPlaces:
  TIntegerDynArray);
begin
  FreeAndNil(FEncoder);
  FEncoder := TWebUIColumnEncoder.CreateFromRows(FTable,
    TableRows(TrainingPlaces), -1, true, true);
  FTrainingRows := EncodeRows(TrainingPlaces);
end;

procedure TWebUIUnusualRowScorer.BuildNetwork();
begin
  FreeAndNil(FNetwork);
  FNetwork := TNNet.Create();
  FNetwork.AddLayer(TNNetInput.Create(FEncoder.InputCount));
  FNetwork.AddLayer(TNNetFullConnectReLU.Create(csNeuronCount));
  FNetwork.AddLayer(TNNetFullConnectLinear.Create(FEncoder.InputCount));
end;

procedure TWebUIUnusualRowScorer.CompareRow(RowPos: integer;
  const Row: TWebUIEncodedRow; Input, Output: TNNetVolume);
var
  Encoding: TWebUIColumnEncoding;
  ColumnPos, ValuePos, BestPos: integer;
  HiddenRow: TWebUIEncodedRow;
  Share: double;
begin
  for ColumnPos := 0 to High(Row) do
  begin
    Encoding := FEncoder.Encodings[ColumnPos];
    // Nothing to compare: an empty cell, or a column that taught nothing.
    if not IsFilled(ColumnPos, RowPos) or ((Encoding.ColumnType = wtyCategory)
      and (Encoding.Values = nil)) then continue;
    HiddenRow := Copy(Row);
    HideCell(HiddenRow, ColumnPos);
    FEncoder.FillInput(HiddenRow, Input);
    FNetwork.Compute(Input);
    FNetwork.GetOutput(Output);
    BestPos := Encoding.FirstInput;
    for ValuePos := 1 to High(Encoding.Values) do
      if Output.FData[Encoding.FirstInput + ValuePos] > Output.FData[BestPos] then
        BestPos := Encoding.FirstInput + ValuePos;
    if IsNan(Output.FData[BestPos]) or IsInfinite(Output.FData[BestPos]) then
      raise Exception.Create('the training did not lead to numbers');
    if Encoding.ColumnType = wtyCategory then
    begin
      // A value without an input of its own has the share of all of these, so
      // that the values of a column of unique texts are not unusual.
      Share := 0;
      if Row[ColumnPos].InputPos >= 0 then
        Share := EnsureRange(Output.FData[Row[ColumnPos].InputPos], 0, 1);
      FDistances[ColumnPos][RowPos] := Max(0, EnsureRange(
        Output.FData[BestPos], 0, 1) - Share);
      FExpected[ColumnPos][RowPos] := Encoding.Values[BestPos -
        Encoding.FirstInput];
      continue;
    end;
    // The input is cut at 10 scales, the distance is not. A column of equal
    // numbers has no scale: another number is as far as one can be.
    FDistances[ColumnPos][RowPos] := CellNumber(FTable, FRowPositions[RowPos],
      FColumnPositions[ColumnPos]) - Encoding.Mean;
    if Encoding.Scale > 0 then
      FDistances[ColumnPos][RowPos] := Abs(FDistances[ColumnPos][RowPos] /
        Encoding.Scale - Output.FData[BestPos])
    else if FDistances[ColumnPos][RowPos] <> 0 then
      FDistances[ColumnPos][RowPos] := csMaxCountedDistance;
    FExpected[ColumnPos][RowPos] := FormatTableNumber(Output.FData[BestPos] *
      Encoding.Scale + Encoding.Mean, LimitedDecimals(FDecimals[ColumnPos],
      Encoding.Scale), FTable.DecimalMark);
  end;
end;

procedure TWebUIUnusualRowScorer.CompareRows(const Places: TIntegerDynArray;
  OnStep: TThreadMethod);
var
  PlacePos: integer;
  Rows: TWebUIEncodedRows;
  Input, Output: TNNetVolume;
begin
  Rows := EncodeRows(Places);
  Input := TNNetVolume.Create();
  Output := TNNetVolume.Create();
  try
    for PlacePos := 0 to High(Places) do
    begin
      if (PlacePos mod csCancelCheckRows = 0) and Assigned(OnStep) then OnStep();
      CompareRow(Places[PlacePos], Rows[PlacePos], Input, Output);
    end;
  finally
    Input.Free;
    Output.Free;
  end;
end;

procedure TWebUIUnusualRowScorer.ScoreRows();
var
  RowPos, ColumnPos, FilledCount: integer;
  Typical: double;
begin
  FScores := nil;
  SetLength(FScores, Length(FRowPositions));
  for ColumnPos := 0 to High(FDistances) do
  begin
    Typical := 0;
    FilledCount := 0;
    for RowPos := 0 to High(FScores) do
      if IsFilled(ColumnPos, RowPos) then
      begin
        Typical := Typical + Min(FDistances[ColumnPos][RowPos],
          csMaxCountedDistance);
        Inc(FilledCount);
      end;
    Typical := Max(csLeastTypicalDistance, csDeviationOfMean * Typical /
      Max(1, FilledCount));
    for RowPos := 0 to High(FScores) do
    begin
      FDistances[ColumnPos][RowPos] := FDistances[ColumnPos][RowPos] / Typical;
      // The logarithm keeps the order of huge distances, but a column with many
      // far numbers does not hide the other columns.
      FScores[RowPos] := FScores[RowPos] + Sqr(Ln(1 + Sqr(
        FDistances[ColumnPos][RowPos])));
    end;
  end;
  for RowPos := 0 to High(FScores) do FScores[RowPos] := Sqrt(FScores[RowPos]);
end;

function TWebUIUnusualRowScorer.StandingOut(RowPos: integer):
  TWebUIStandingOutCells;
var
  ColumnPos, Place: integer;
  Order: TIntegerDynArray;
begin
  Order := nil;
  for ColumnPos := 0 to High(FDistances) do
  begin
    if FDistances[ColumnPos][RowPos] < csLeastStandingOut then continue;
    Place := Length(Order);
    while (Place > 0) and (FDistances[Order[Place - 1]][RowPos] <
      FDistances[ColumnPos][RowPos]) do Dec(Place);
    Insert(ColumnPos, Order, Place);
  end;
  Result := nil;
  SetLength(Result, Min(Length(Order), csMaxStandingOut));
  for Place := 0 to High(Result) do
  begin
    Result[Place].ColumnPos := FColumnPositions[Order[Place]];
    Result[Place].Expected := FExpected[Order[Place]][RowPos];
  end;
end;

{ TWebUIUnusualRowsJob }

constructor TWebUIUnusualRowsJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUITypedTable; AStepDelayMs: integer);
var
  TitleText: string;
begin
  TitleText := ATable.SourceName;
  if TitleText = '' then
    TitleText := Format('%s rows', [CountText(Length(ATable.Rows))]);
  inherited Create(csWebUIUnusualRowsKind, WebUIJobTitle('Unusual rows',
    TitleText), AStore, TJSONObject.Create(['columns', TypedColumnsJSON(ATable),
    'source', TJSONObject.Create(['kind', 'upload', 'name',
    ATable.SourceName])]), csWebUISavedTableExtension, AStepDelayMs);
  FTable := ATable;
  FDoingText := 'checking the rows';
  FSmallerText := 'Use fewer rows or columns.';
end;

function TWebUIUnusualRowsJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The rows were not checked (' + Reason + '). Leave out a column or' +
    ' use other rows, then try again.';
end;

procedure TWebUIUnusualRowsJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Scorer: TWebUIUnusualRowScorer;
  UsedRows: TIntegerDynArray;
  UsedNames: TStringArray;
  Column: TWebUITypedColumn;
  Order, TrainingPlaces, PartPlaces: TIntegerDynArray;
  RowPos, PartPos, FirstPlace, NextFirst: integer;
  Ranked: array of TRankedRow;
  Cell: TWebUIStandingOutCell;
  Table: TJSONObject;
  RowsNode, OrderNode, ScoresNode, StandingOutNode: TJSONArray;
begin
  ReportProgress(-1, 0, 0, 'Reading the table');
  UsedRows := RowsWithUsedCell(FTable);
  UsedNames := nil;
  for Column in FTable.Columns do
    if Column.ColumnType <> wtyIgnore then
      Insert(Column.Name, UsedNames, Length(UsedNames));
  Table := nil;
  Scorer := TWebUIUnusualRowScorer.Create(FTable, UsedRows);
  try
    Order := ShuffledPositions(Length(UsedRows), csPartSeed);
    for PartPos := 0 to csPartCount - 1 do
    begin
      FirstPlace := PartPos * Length(Order) div csPartCount;
      NextFirst := (PartPos + 1) * Length(Order) div csPartCount;
      PartPlaces := Copy(Order, FirstPlace, NextFirst - FirstPlace);
      TrainingPlaces := Concat(Copy(Order, 0, FirstPlace), Copy(Order,
        NextFirst, Length(Order)));
      Scorer.StartPart(TrainingPlaces);
      BuildWithFixedSeed(@Scorer.BuildNetwork);
      Train(TWebUIHiddenCellFit.Create(Scorer), Scorer.Network,
        Length(TrainingPlaces), 0, EnsureRange(csTrainingSamples div
        Length(TrainingPlaces), csMinEpochs, csMaxEpochs), 0, PartPos,
        csPartCount);
      Scorer.CompareRows(PartPlaces, @CheckCancelled);
    end;
    ReportProgress(-1, 0, 0, 'Ranking the rows');
    Scorer.ScoreRows();
    Ranked := nil;
    SetLength(Ranked, Length(UsedRows));
    for RowPos := 0 to High(Ranked) do
    begin
      Ranked[RowPos].Place := RowPos;
      Ranked[RowPos].Score := Scorer.Scores[RowPos];
    end;
    specialize TArrayHelper<TRankedRow>.Sort(Ranked,
      specialize TComparer<TRankedRow>.Construct(@CompareRankedRows));
    Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'decimal',
      string(FTable.DecimalMark), 'columns', TypedColumnsJSON(FTable)]);
    RowsNode := TJSONArray.Create;
    Table.Add('rows', RowsNode);
    OrderNode := TJSONArray.Create;
    Table.Add('order', OrderNode);
    ScoresNode := TJSONArray.Create;
    Table.Add('scores', ScoresNode);
    StandingOutNode := TJSONArray.Create;
    Table.Add('standing_out', StandingOutNode);
    for RowPos := 0 to High(FTable.Rows) do
    begin
      RowsNode.Add(StringArrayJSON(FTable.Rows[RowPos]));
      ScoresNode.Add(TJSONNull.Create);
      StandingOutNode.Add(TJSONArray.Create);
    end;
    for RowPos := 0 to High(Ranked) do
    begin
      OrderNode.Add(UsedRows[Ranked[RowPos].Place]);
      ScoresNode.Items[UsedRows[RowPos]] := RoundedNumberJSON(
        Scorer.Scores[RowPos], 4);
      for Cell in Scorer.StandingOut(RowPos) do
        StandingOutNode.Arrays[UsedRows[RowPos]].Add(TJSONObject.Create([
          'column', Cell.ColumnPos, 'expected', Cell.Expected]));
    end;
    CheckCancelled();
    SaveTextFile(FileName, Table.AsJSON);
  finally
    Table.Free;
    Scorer.Free;
  end;
  Info.Add('row_count', Length(FTable.Rows));
  Info.Add('scored_count', Length(UsedRows));
  Info.Add('preview', WebUIOneLineStart(string.Join(', ', UsedNames),
    csWebUISavedTablePreviewBytes));
end;

procedure TWebUIUnusualRowsJob.Finished();
begin
  // The job list keeps finished jobs.
  FTable := Default(TWebUITypedTable);
  inherited Finished();
end;

{ TWebUIUnusualRowsFeature }

constructor TWebUIUnusualRowsFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIUnusualRowsKind, 'unusual_jobs_busy',
    'The rows of another table are being checked. Wait until that is done, or' +
    ' stop it, then try again.');
end;

procedure TWebUIUnusualRowsFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUIUnusualRowsPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUIUnusualRowsPath, @HandleFind,
    TableBodyRule(csWebUIUnusualRowsMaxBodyBytes, 'Leave out columns or rows'));
end;

procedure TWebUIUnusualRowsFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'min_rows', csWebUIUnusualRowsMinRows,
    'max_rows', csWebUIUnusualRowsMaxRows,
    'min_columns', 1,
    'max_columns', csWebUITypedTableMaxColumns,
    'max_cells', csWebUITypedTableMaxCells,
    'max_cell_chars', csWebUITypedTableMaxCellChars,
    'max_name_chars', csWebUITypedTableMaxNameChars,
    'max_inputs', csWebUIUnusualRowsMaxInputs,
    'max_body_bytes', csWebUIUnusualRowsMaxBodyBytes]));
end;

function TWebUIUnusualRowsFeature.CreateFindJob(RequestObject: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): TWebUIJob;
var
  Table: TWebUITypedTable;
  UsedRows: TIntegerDynArray;
begin
  Result := nil;
  Table := Default(TWebUITypedTable);
  // Clears it: later code could raise the error of a number like 1e999.
  HasPendingMathError();
  if not CheckTableFields(RequestObject, csRequestFields, Table.SourceName,
    Table.DecimalMark, Status, ErrorCode, ErrorText) or
    not CheckUsedColumns(FindRequestValue(RequestObject, 'columns'), Table,
    Status, ErrorCode, ErrorText) or
    not CheckTypedRows(FindRequestValue(RequestObject, 'rows'),
    Length(Table.Columns), csWebUIUnusualRowsMaxRows, Table, Status, ErrorCode,
    ErrorText) or
    not CheckUsedRowCount(Table, csWebUIUnusualRowsMinRows, UsedRows, Status,
    ErrorCode, ErrorText) then exit;
  if not HasDifferentRows(Table, UsedRows, 2) then
  begin
    WebUIRefuse(400, 'too_few_different_rows', 'All rows are the same in the' +
      ' columns that count, so none is unusual. Use more columns.', Status,
      ErrorCode, ErrorText);
    exit;
  end;
  if not CheckInputCount(Table, csWebUIUnusualRowsMaxInputs, Status, ErrorCode,
    ErrorText) then exit;
  Result := TWebUIUnusualRowsJob.Create(FStore, Table,
    Handler.Options.TestStepDelayMs);
end;

procedure TWebUIUnusualRowsFeature.HandleFind(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    Job := CreateFindJob(RequestObject, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
