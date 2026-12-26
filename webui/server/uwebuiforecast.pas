unit uwebuiforecast;

(*
uwebuiforecast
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

// uwebuiforecast -- the routes of Forecast a Column: a compute job continues
// the numbers of one column, one per row, oldest first. A small network learns
// the next rows from the rows before them. On the newest rows, which it never
// saw, it is compared with repeating the last value and the last season; the
// best of them makes the forecast.
//   POST /api/forecast  {"name", "decimal", "column", "label_column", "values",
//                        "labels", "future_labels", "horizon", "season"}
//   GET  /api/forecast  the limits of a request

{$mode objfpc}{$H+}

interface

uses
  SysUtils, Types, fpjson, fphttpserver, neuralvolume, neuralnetwork,
  uwebuihttp, uwebuijobs, uwebuioutputs, uwebuismallnetworks;

const
  csWebUIForecastPath = '/api/forecast';
  csWebUIForecastKind = 'forecast';
  csWebUIForecastMinRows = 100;
  csWebUIForecastMaxRows = 20000;
  csWebUIForecastMaxHorizon = 200;
  csWebUIForecastRowsPerStep = 10;       // that each row to forecast needs
  csWebUIForecastMaxSeason = 366;
  csWebUIForecastSeasonRepeats = 4;      // of a season in the rows
  csWebUIForecastMaxGapRows = 3;
  csWebUIForecastMaxFilledPercent = 5;   // of the rows
  csWebUIForecastMaxCellChars = 1000;
  csWebUIForecastMaxNameChars = 200;     // of a column
  csWebUIForecastMaxBodyBytes = 4 * 1024 * 1024;

type
  // The cells are trimmed texts; an empty value is a gap.
  TWebUIForecastTable = record
    SourceName: string;
    DecimalMark: char;
    ColumnName, LabelColumnName: string;   // LabelColumnName '': none
    Values: TStringArray;
    Labels, FutureLabels: TStringArray;    // empty lists: none
    Horizon: integer;                      // rows to forecast
    Season: integer;                       // rows; 0: find it, 1: none
  end;

  TWebUIForecastMethod = (wfmNetwork, wfmLastValue, wfmSeason);

  TWebUIForecastErrors = record
    StartCount: integer;                   // held-out starts
    // The mean absolute error of each method, and those of the earlier and the
    // later half of the starts.
    Means: array[TWebUIForecastMethod] of double;
    HalfMeans: array[TWebUIForecastMethod, 0..1] of double;
    // By step: the errors at the starts whose target is no filled gap.
    ByStep: array[TWebUIForecastMethod] of array of TDoubleDynArray;
  end;

  // The numbers of a table, their parts by time, and the methods that continue
  // them. A start is the row of the first forecast step; every target of a start
  // lies inside the part of the start.
  // Coded by Claude (AI).
  TWebUIForecaster = class(TObject)
  private
    FNumbers: TDoubleDynArray;             // a gap has a straight line
    FIsFilled: array of boolean;
    FHorizon, FSeason, FWindowLength, FDecimals: integer;
    FFirstStoppingRow, FFirstHeldOutRow: integer;
    FInputScale, FTargetScale: double;     // 0: the training rows are equal
    FNetwork: TNNet;
    FInput, FOutput: TNNetVolume;
    function GetRowCount(): integer;
    function GetFilledCount(): integer;
    procedure ReadNumbers(const Table: TWebUIForecastTable);
    procedure SplitRows();
    function FindSeason(): integer;
    procedure LearnScales();
    procedure FillInput(Start: integer; Volume: TNNetVolume);
  public
    // Table must have passed the request check.
    constructor Create(const Table: TWebUIForecastTable);
    destructor Destroy; override;
    procedure BuildNetwork();
    // The starts of the training samples and of those that end the training.
    function TrainingStarts(): TIntegerDynArray;
    function StoppingStarts(): TIntegerDynArray;
    procedure LoadSample(Start: integer; pInput, pOutput: TNNetVolume);
    // The Horizon numbers from row Start on; Start may be the row after the last.
    function Forecast(Method: TWebUIForecastMethod; Start: integer):
      TDoubleDynArray;
    // Compares the methods on every held-out start; Job is asked for a Stop.
    function Measure(Job: TWebUIJob): TWebUIForecastErrors;
    property RowCount: integer read GetRowCount;
    property Season: integer read FSeason;   // 1: none
    property FirstHeldOutRow: integer read FFirstHeldOutRow;
    property InputScale: double read FInputScale;
    property TargetScale: double read FTargetScale;
    property Decimals: integer read FDecimals;   // of a forecast number
    property FilledCount: integer read GetFilledCount;
    property Network: TNNet read FNetwork;
  end;

  // Trains the network, measures the methods and saves the forecast.
  // Coded by Claude (AI).
  TWebUIForecastJob = class(TWebUISmallNetworkJob)
  private
    FTable: TWebUIForecastTable;
    procedure SaveForecast(const FileName: string;
      const Steps, Distances: TDoubleDynArray; Decimals: integer);
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore;
      const ATable: TWebUIForecastTable; AStepDelayMs: integer);
  end;

  // The routes of Forecast a Column.
  TWebUIForecastFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleForecast(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

const
  // The "method" of a forecast.
  csWebUIForecastMethodNames: array[TWebUIForecastMethod] of string =
    ('network', 'last_value', 'season');

// Reads a forecast request into Table; false with the refusal.
function CheckForecastRequest(RequestObject: TJSONObject;
  out Table: TWebUIForecastTable; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// Whether the network is clearly better than Simple, the best simple method.
function IsNetworkBetter(const Errors: TWebUIForecastErrors;
  Simple: TWebUIForecastMethod): boolean;
// For each step the distance that 80% of the errors do not exceed; it never
// falls from one step to the next.
function ForecastDistances(const ErrorsByStep: array of TDoubleDynArray):
  TDoubleDynArray;

implementation

uses
  Math, Generics.Collections, neuralhftokenizer, uwebuicheckpoints,
  uwebuisavedtables, uwebuitextlists;

const
  csRequestFields: array[0..8] of string = ('name', 'decimal', 'column',
    'label_column', 'values', 'labels', 'future_labels', 'horizon', 'season');
  csHeldOutShare = 0.2;
  csStoppingShare = 0.1;
  // The least starts of each part.
  csMinHeldOutStarts = 20;
  csMinStoppingStarts = 10;
  csMinWindow = 16;
  csHiddenNeurons = 32;
  csMaxTrainingStarts = 5000;
  csMaxEpochs = 100;
  // An outlier must not decide the training alone.
  csMaxScaled = 10;
  // A season needs a peak this high, and this many standard errors above the
  // correlation of unrelated numbers.
  csMinSeasonPeak = 0.3;
  csMinPeakStandardErrors = 3;
  // Changes that differ by less than this share of the numbers are equal: the
  // rest is rounding, which repeats too.
  csEqualChangesShare = 1e-14;
  // The multiples of a season have peaks as high as its own.
  csNearHighestPeak = 0.7;
  csBetterFactor = 0.95;
  csRangeShare = 0.8;
  csCancelCheckStarts = 64;

type
  // Coded by Claude (AI).
  TWebUIForecastFit = class(TWebUISmallNetworkFit)
  private
    FForecaster: TWebUIForecaster;   // not owned
    FTraining, FStopping: TIntegerDynArray;
  protected
    procedure LoadTrainingSample(SamplePos: integer;
      pInput, pOutput: TNNetVolume); override;
    procedure LoadStoppingSample(SamplePos: integer;
      pInput, pOutput: TNNetVolume); override;
  public
    constructor Create(AForecaster: TWebUIForecaster;
      const ATraining, AStopping: TIntegerDynArray); reintroduce;
  end;

// The most rows to forecast, and the longest season, of RowCount rows.
function MaxHorizon(RowCount: integer): integer;
begin
  Result := Min(csWebUIForecastMaxHorizon, RowCount div
    csWebUIForecastRowsPerStep);
end;

function MaxSeason(RowCount: integer): integer;
begin
  Result := Min(csWebUIForecastMaxSeason, RowCount div
    csWebUIForecastSeasonRepeats);
end;

// Value / Scale within +-csMaxScaled; 0 for a scale of 0.
function Scaled(Value, Scale: double): TNeuralFloat;
begin
  Result := 0;
  if Scale > 0 then
    Result := EnsureRange(Value / Scale, -csMaxScaled, csMaxScaled);
end;

// Value as the table shows it, so that what the user gets is measured.
function RoundedToDecimals(Value: double; Decimals: integer): double;
var
  Power: double;
begin
  Power := IntPower(10.0, Decimals);
  Result := Value;
  // A larger number has no digits to round, and Round would overflow.
  if Abs(Value * Power) < 1e15 then Result := Round(Value * Power) / Power;
end;

{ TWebUIForecaster }

constructor TWebUIForecaster.Create(const Table: TWebUIForecastTable);
begin
  inherited Create;
  FInput := TNNetVolume.Create();
  FOutput := TNNetVolume.Create();
  FHorizon := Table.Horizon;
  ReadNumbers(Table);
  SplitRows();
  FSeason := Table.Season;
  if FSeason = 0 then FSeason := FindSeason();
  FWindowLength := Max(csMinWindow, FSeason);
  LearnScales();
  FDecimals := LimitedDecimals(FDecimals, FTargetScale);
end;

destructor TWebUIForecaster.Destroy;
begin
  FNetwork.Free;
  FInput.Free;
  FOutput.Free;
  inherited Destroy;
end;

function TWebUIForecaster.GetRowCount(): integer;
begin
  Result := Length(FNumbers);
end;

function TWebUIForecaster.GetFilledCount(): integer;
var
  IsFilled: boolean;
begin
  Result := 0;
  for IsFilled in FIsFilled do Inc(Result, Ord(IsFilled));
end;

procedure TWebUIForecaster.ReadNumbers(const Table: TWebUIForecastTable);
var
  RowPos, KnownRow, GapPos: integer;
begin
  SetLength(FNumbers, Length(Table.Values));
  SetLength(FIsFilled, Length(Table.Values));
  FDecimals := 0;
  KnownRow := 0;
  for RowPos := 0 to High(FNumbers) do
  begin
    FIsFilled[RowPos] := Table.Values[RowPos] = '';
    if FIsFilled[RowPos] then continue;
    ParsePredictNumber(Table.Values[RowPos], Table.DecimalMark, FNumbers[RowPos]);
    FDecimals := Max(FDecimals, DecimalsOf(Table.Values[RowPos],
      Table.DecimalMark));
    for GapPos := KnownRow + 1 to RowPos - 1 do
      FNumbers[GapPos] := FNumbers[KnownRow] + (FNumbers[RowPos] -
        FNumbers[KnownRow]) * (GapPos - KnownRow) / (RowPos - KnownRow);
    KnownRow := RowPos;
  end;
end;

procedure TWebUIForecaster.SplitRows();

  // Row, or the start of a gap that Row would cut: its numbers come from both sides.
  function BeforeGap(Row: integer): integer;
  begin
    Result := Row;
    while FIsFilled[Result - 1] do Dec(Result);
  end;

begin
  FFirstHeldOutRow := BeforeGap(RowCount - Max(Round(RowCount * csHeldOutShare),
    FHorizon + csMinHeldOutStarts - 1));
  FFirstStoppingRow := BeforeGap(FFirstHeldOutRow - Max(Round(RowCount *
    csStoppingShare), FHorizon + csMinStoppingStarts - 1));
end;

// The lag at which the changes from row to row repeat, found by their
// autocorrelation in the rows before the held-out ones; 1: none.
function TWebUIForecaster.FindSeason(): integer;
var
  Changes, Correlations: TDoubleDynArray;
  ChangePos, Lag, MaxLag: integer;
  FirstLag: integer;
  Mean, Deviation, Highest, Largest: double;

  // Whether a correlation from FromLag to ToLag is not above 0, or not known.
  function HasDip(FromLag, ToLag: integer): boolean;
  var
    DipLag: integer;
  begin
    Result := ToLag > MaxLag + 1;
    for DipLag := FromLag to Min(ToLag, MaxLag + 1) do
      Result := Result or (Correlations[DipLag] <= 0);
  end;

  // Half a season away the numbers of a season move the other way, while
  // those of a smooth curve do not.
  function IsPeak(PeakLag: integer): boolean;
  begin
    Result := (Correlations[PeakLag] > Correlations[PeakLag - 1]) and
      (Correlations[PeakLag] >= Correlations[PeakLag + 1]) and
      (Correlations[PeakLag] >= Max(csMinSeasonPeak, csMinPeakStandardErrors /
      Sqrt(Length(Changes) - PeakLag))) and
      HasDip(PeakLag div 2, PeakLag - 1) and
      HasDip(PeakLag + 1, (3 * PeakLag + 1) div 2);
  end;

begin
  Result := 1;
  Changes := nil;
  Correlations := nil;
  SetLength(Changes, FFirstHeldOutRow - 1);
  for ChangePos := 0 to High(Changes) do
    Changes[ChangePos] := FNumbers[ChangePos + 1] - FNumbers[ChangePos];
  Mean := Math.Mean(Changes);
  Deviation := PopnStdDev(Changes);
  Largest := 0;
  for ChangePos := 0 to FFirstHeldOutRow - 1 do
    Largest := Max(Largest, Abs(FNumbers[ChangePos]));
  if Deviation <= csEqualChangesShare * Largest then exit;
  for ChangePos := 0 to High(Changes) do
    Changes[ChangePos] := Scaled(Changes[ChangePos] - Mean, Deviation);
  MaxLag := MaxSeason(RowCount);
  // One more on each side for the peaks.
  SetLength(Correlations, MaxLag + 2);
  for Lag := 1 to MaxLag + 1 do
  begin
    for ChangePos := Lag to High(Changes) do
      Correlations[Lag] := Correlations[Lag] + Changes[ChangePos] *
        Changes[ChangePos - Lag];
    Correlations[Lag] := Correlations[Lag] / (Length(Changes) - Lag);
  end;
  Highest := 0;
  for Lag := 2 to MaxLag do
    if IsPeak(Lag) then Highest := Max(Highest, Correlations[Lag]);
  FirstLag := 2;
  while (FirstLag <= MaxLag) and not (IsPeak(FirstLag) and
    (Correlations[FirstLag] >= csNearHighestPeak * Highest)) do Inc(FirstLag);
  if FirstLag > MaxLag then exit;
  // Noise makes small peaks beside the one of a smooth season.
  Result := FirstLag;
  for Lag := FirstLag + 1 to Min(MaxLag, (3 * FirstLag - 1) div 2) do
    if IsPeak(Lag) and (Correlations[Lag] > Correlations[Result]) then
      Result := Lag;
end;

function TWebUIForecaster.TrainingStarts(): TIntegerDynArray;
var
  StartPos, LastStart: integer;
begin
  Result := nil;
  LastStart := FFirstStoppingRow - FHorizon;
  SetLength(Result, Min(csMaxTrainingStarts, LastStart - FWindowLength + 1));
  for StartPos := 0 to High(Result) do
    Result[StartPos] := LastStart - High(Result) + StartPos;
end;

function TWebUIForecaster.StoppingStarts(): TIntegerDynArray;
var
  StartPos: integer;
begin
  Result := nil;
  SetLength(Result, FFirstHeldOutRow - FHorizon - FFirstStoppingRow + 1);
  for StartPos := 0 to High(Result) do
    Result[StartPos] := FFirstStoppingRow + StartPos;
end;

// The root mean square of the differences that the network reads and of those
// it answers, over the training starts.
procedure TWebUIForecaster.LearnScales();
var
  Starts: TIntegerDynArray;
  Start: integer;

  function ScaleOf(FirstOffset, OffsetCount: integer): double;
  var
    Offset: integer;
    SquareSum: double;
  begin
    SquareSum := 0;
    for Start in Starts do
      for Offset := FirstOffset to FirstOffset + OffsetCount - 1 do
        SquareSum := SquareSum + Sqr(FNumbers[Start + Offset] -
          FNumbers[Start - 1]);
    Result := Sqrt(SquareSum / OffsetCount / Length(Starts));
  end;

begin
  Starts := TrainingStarts();
  FInputScale := ScaleOf(-FWindowLength, FWindowLength);
  FTargetScale := ScaleOf(0, FHorizon);
end;

procedure TWebUIForecaster.BuildNetwork();
begin
  FreeAndNil(FNetwork);
  FNetwork := TNNet.Create();
  FNetwork.AddLayer(TNNetInput.Create(FWindowLength));
  FNetwork.AddLayer(TNNetFullConnectReLU.Create(csHiddenNeurons));
  FNetwork.AddLayer(TNNetFullConnectLinear.Create(FHorizon));
end;

procedure TWebUIForecaster.FillInput(Start: integer; Volume: TNNetVolume);
var
  InputPos: integer;
begin
  Volume.ReSize(FWindowLength, 1, 1);
  for InputPos := 0 to FWindowLength - 1 do
    Volume.FData[InputPos] := Scaled(FNumbers[Start - FWindowLength + InputPos] -
      FNumbers[Start - 1], FInputScale);
end;

procedure TWebUIForecaster.LoadSample(Start: integer;
  pInput, pOutput: TNNetVolume);
var
  StepPos: integer;
begin
  FillInput(Start, pInput);
  pOutput.ReSize(FHorizon, 1, 1);
  for StepPos := 0 to FHorizon - 1 do
    pOutput.FData[StepPos] := Scaled(FNumbers[Start + StepPos] -
      FNumbers[Start - 1], FTargetScale);
end;

function TWebUIForecaster.Forecast(Method: TWebUIForecastMethod;
  Start: integer): TDoubleDynArray;
var
  StepPos: integer;
begin
  Result := nil;
  SetLength(Result, FHorizon);
  if Method = wfmNetwork then
  begin
    FillInput(Start, FInput);
    FNetwork.Compute(FInput);
    FNetwork.GetOutput(FOutput);
  end;
  for StepPos := 0 to FHorizon - 1 do
  begin
    case Method of
      wfmLastValue: Result[StepPos] := FNumbers[Start - 1];
      wfmSeason: Result[StepPos] := FNumbers[Start - FSeason +
        StepPos mod FSeason];
      wfmNetwork:
      begin
        if IsNan(FOutput.FData[StepPos]) or IsInfinite(FOutput.FData[StepPos]) then
          raise Exception.Create('the training did not lead to numbers');
        Result[StepPos] := FNumbers[Start - 1] + FOutput.FData[StepPos] *
          FTargetScale;
      end;
    end;
    Result[StepPos] := RoundedToDecimals(Result[StepPos], FDecimals);
  end;
end;

function TWebUIForecaster.Measure(Job: TWebUIJob): TWebUIForecastErrors;
var
  Starts: TIntegerDynArray;
  Start, StartPos, StepPos, HalfPos, ErrorCount: integer;
  Method, LastMethod: TWebUIForecastMethod;
  Steps: TDoubleDynArray;
  Sums: array[0..1] of double;
  Counts: array[0..1] of integer;
  Distance: double;
begin
  Result := Default(TWebUIForecastErrors);
  Starts := nil;
  // A filled last row would tell the methods about the row after it.
  for Start := FFirstHeldOutRow to RowCount - FHorizon do
    if not FIsFilled[Start - 1] then Insert(Start, Starts, Length(Starts));
  Result.StartCount := Length(Starts);
  LastMethod := wfmSeason;
  if FSeason = 1 then LastMethod := wfmLastValue;
  for Method := wfmNetwork to LastMethod do
  begin
    SetLength(Result.ByStep[Method], FHorizon);
    for HalfPos := 0 to 1 do
    begin
      Sums[HalfPos] := 0;
      Counts[HalfPos] := 0;
    end;
    for StartPos := 0 to High(Starts) do
    begin
      if StartPos mod csCancelCheckStarts = 0 then Job.CheckCancelled();
      Steps := Forecast(Method, Starts[StartPos]);
      HalfPos := Ord(StartPos >= Length(Starts) div 2);
      for StepPos := 0 to FHorizon - 1 do
      begin
        if FIsFilled[Starts[StartPos] + StepPos] then continue;
        Distance := Abs(Steps[StepPos] - FNumbers[Starts[StartPos] + StepPos]);
        ErrorCount := Length(Result.ByStep[Method][StepPos]);
        SetLength(Result.ByStep[Method][StepPos], ErrorCount + 1);
        Result.ByStep[Method][StepPos][ErrorCount] := Distance;
        Sums[HalfPos] := Sums[HalfPos] + Distance;
        Inc(Counts[HalfPos]);
      end;
    end;
    for HalfPos := 0 to 1 do
      Result.HalfMeans[Method, HalfPos] := Sums[HalfPos] / Counts[HalfPos];
    Result.Means[Method] := (Sums[0] + Sums[1]) / (Counts[0] + Counts[1]);
  end;
end;

function IsNetworkBetter(const Errors: TWebUIForecastErrors;
  Simple: TWebUIForecastMethod): boolean;
var
  HalfPos: integer;
begin
  Result := (Errors.Means[Simple] > 0) and (Errors.Means[wfmNetwork] <=
    csBetterFactor * Errors.Means[Simple]);
  // The starts overlap, so their errors are not independent and a standard
  // error would promise too much.
  for HalfPos := 0 to 1 do
    Result := Result and (Errors.HalfMeans[wfmNetwork, HalfPos] <
      Errors.HalfMeans[Simple, HalfPos]);
end;

function ForecastDistances(const ErrorsByStep: array of TDoubleDynArray):
  TDoubleDynArray;
var
  StepPos, ErrorCount: integer;
  Sorted: TDoubleDynArray;
begin
  Result := nil;
  SetLength(Result, Length(ErrorsByStep));
  for StepPos := 0 to High(ErrorsByStep) do
  begin
    Sorted := Copy(ErrorsByStep[StepPos]);
    specialize TArrayHelper<double>.Sort(Sorted);
    ErrorCount := Length(Sorted);
    // The rank of a conformal range: one more error than was seen.
    if ErrorCount > 0 then
      Result[StepPos] := Sorted[Min(ErrorCount, Ceil((ErrorCount + 1) *
        csRangeShare)) - 1];
    if StepPos > 0 then
      Result[StepPos] := Max(Result[StepPos], Result[StepPos - 1]);
  end;
end;

{ TWebUIForecastFit }

constructor TWebUIForecastFit.Create(AForecaster: TWebUIForecaster;
  const ATraining, AStopping: TIntegerDynArray);
begin
  inherited Create();
  FForecaster := AForecaster;
  FTraining := ATraining;
  FStopping := AStopping;
  EnableSquaredError();
end;

procedure TWebUIForecastFit.LoadTrainingSample(SamplePos: integer;
  pInput, pOutput: TNNetVolume);
begin
  FForecaster.LoadSample(FTraining[SamplePos], pInput, pOutput);
end;

procedure TWebUIForecastFit.LoadStoppingSample(SamplePos: integer;
  pInput, pOutput: TNNetVolume);
begin
  FForecaster.LoadSample(FStopping[SamplePos], pInput, pOutput);
end;

{ TWebUIForecastJob }

function LabelColumnJSON(const Table: TWebUIForecastTable): TJSONData;
begin
  if Table.LabelColumnName = '' then Result := TJSONNull.Create
  else Result := TJSONString.Create(Table.LabelColumnName);
end;

constructor TWebUIForecastJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUIForecastTable; AStepDelayMs: integer);
begin
  inherited Create(csWebUIForecastKind, WebUIJobTitle('Forecast',
    ATable.ColumnName), AStore, TJSONObject.Create(['column', ATable.ColumnName,
    'label_column', LabelColumnJSON(ATable), 'horizon', ATable.Horizon, 'season',
    ATable.Season, 'source', TJSONObject.Create(['kind', 'upload', 'name',
    ATable.SourceName])]), csWebUISavedTableExtension, AStepDelayMs);
  FTable := ATable;
  FDoingText := 'making the forecast';
  FSmallerText := 'Use fewer rows, or forecast fewer.';
end;

function TWebUIForecastJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The forecast was not made (' + Reason + '). Use other rows or' +
    ' another column, then try again.';
end;

procedure TWebUIForecastJob.SaveForecast(const FileName: string;
  const Steps, Distances: TDoubleDynArray; Decimals: integer);
var
  Table: TJSONObject;

  // Steps moved by Distances times Direction, as cells of the table.
  procedure AddSteps(const Name: string; Direction: integer);
  var
    StepPos: integer;
    Cells: TJSONArray;
  begin
    Cells := TJSONArray.Create;
    Table.Add(Name, Cells);
    for StepPos := 0 to High(Steps) do
      Cells.Add(FormatTableNumber(Steps[StepPos] + Direction *
        Distances[StepPos], Decimals, FTable.DecimalMark));
  end;

begin
  Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'decimal',
    string(FTable.DecimalMark), 'column', FTable.ColumnName, 'label_column',
    LabelColumnJSON(FTable), 'labels', StringArrayJSON(FTable.Labels), 'values',
    StringArrayJSON(FTable.Values), 'future_labels', StringArrayJSON(
    FTable.FutureLabels)]);
  try
    AddSteps('forecast', 0);
    AddSteps('low', -1);
    AddSteps('high', 1);
    CheckCancelled();
    SaveTextFile(FileName, Table.AsJSON);
  finally
    Table.Free;
  end;
end;

procedure TWebUIForecastJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Forecaster: TWebUIForecaster;
  Training, Stopping: TIntegerDynArray;
  Errors: TWebUIForecastErrors;
  Method: TWebUIForecastMethod;
  IsBetter: boolean;
  SeasonSource: string;
begin
  ReportProgress(-1, 0, 0, 'Reading the numbers');
  Forecaster := TWebUIForecaster.Create(FTable);
  try
    Training := Forecaster.TrainingStarts();
    Stopping := Forecaster.StoppingStarts();
    BuildWithFixedSeed(@Forecaster.BuildNetwork);
    Train(TWebUIForecastFit.Create(Forecaster, Training, Stopping),
      Forecaster.Network, Length(Training), Length(Stopping), csMaxEpochs);
    ReportProgress(-1, 0, 0, 'Comparing on the newest rows');
    Errors := Forecaster.Measure(Self);
    Method := wfmLastValue;
    if (Forecaster.Season > 1) and (Errors.Means[wfmSeason] <
      Errors.Means[wfmLastValue]) then Method := wfmSeason;
    IsBetter := IsNetworkBetter(Errors, Method);
    if IsBetter then Method := wfmNetwork;
    SaveForecast(FileName, Forecaster.Forecast(Method, Forecaster.RowCount),
      ForecastDistances(Errors.ByStep[Method]), Forecaster.Decimals);
    if FTable.Season > 0 then SeasonSource := 'user'
    else if Forecaster.Season > 1 then SeasonSource := 'found'
    else SeasonSource := 'none';
    Info.Add('row_count', Forecaster.RowCount);
    Info.Add('horizon', FTable.Horizon);
    Info.Add('season', Forecaster.Season);
    Info.Add('season_source', SeasonSource);
    Info.Add('method', csWebUIForecastMethodNames[Method]);
    Info.Add('is_better', IsBetter);
    Info.Add('network_error', TWebUIPlainNumber.Create(Errors.Means[wfmNetwork]));
    Info.Add('last_value_error', TWebUIPlainNumber.Create(
      Errors.Means[wfmLastValue]));
    if Forecaster.Season > 1 then
      Info.Add('season_error', TWebUIPlainNumber.Create(Errors.Means[wfmSeason]))
    else Info.Add('season_error', TJSONNull.Create);
    Info.Add('held_out_rows', Forecaster.RowCount - Forecaster.FirstHeldOutRow);
    Info.Add('held_out_starts', Errors.StartCount);
    Info.Add('filled_gaps', Forecaster.FilledCount);
    Info.Add('preview', WebUIOneLineStart(FTable.ColumnName,
      csWebUISavedTablePreviewBytes));
  finally
    Forecaster.Free;
  end;
end;

{ The request }

// Reads the list Name of trimmed texts into Texts; '' or what to correct.
function CellsProblem(Node: TJSONData; const Name: string;
  out Texts: TStringArray): string;
var
  TextPos: integer;
begin
  Texts := nil;
  Result := '';
  if not (Node is TJSONArray) then
    Exit(Format('"%s" must be a list of texts.', [Name]));
  SetLength(Texts, Node.Count);
  for TextPos := 0 to Node.Count - 1 do
  begin
    if not (Node.Items[TextPos] is TJSONString) then
      Exit(Format('Row %d of "%s" must be a text.', [TextPos + 1, Name]));
    Texts[TextPos] := Trim(Node.Items[TextPos].AsString);
    if (Length(Texts[TextPos]) > csWebUIForecastMaxCellChars) and
      (CodePointCount(Texts[TextPos]) > csWebUIForecastMaxCellChars) then
      Exit(Format('Row %d of "%s" is longer than %s characters. Shorten it.',
        [TextPos + 1, Name, CountText(csWebUIForecastMaxCellChars)]));
  end;
end;

// The gaps of Values that a straight line may fill; '' or what to correct.
function GapsProblem(const Values: TStringArray): string;
var
  RowPos, GapStart, EmptyCount: integer;
begin
  Result := '';
  if (Values[0] = '') or (Values[High(Values)] = '') then
    Exit('The first and the last row need a number. Leave out the empty rows' +
      ' at both ends.');
  EmptyCount := 0;
  GapStart := -1;
  for RowPos := 0 to High(Values) do
    if Values[RowPos] = '' then
    begin
      Inc(EmptyCount);
      if GapStart < 0 then GapStart := RowPos;
    end
    else
    begin
      if (GapStart >= 0) and (RowPos - GapStart > csWebUIForecastMaxGapRows) then
        Exit(Format('Rows %d to %d have no number. Fill them in the file, or' +
          ' use a part of the file without gaps.', [GapStart + 1, RowPos]));
      GapStart := -1;
    end;
  if EmptyCount * 100 > csWebUIForecastMaxFilledPercent * Length(Values) then
    Result := Format('%s of the %s rows have no number, which is more than %d%%.' +
      ' Fill them in the file, or use a part of the file with fewer gaps.',
      [CountText(EmptyCount), CountText(Length(Values)),
      csWebUIForecastMaxFilledPercent]);
end;

function CheckForecastRequest(RequestObject: TJSONObject;
  out Table: TWebUIForecastTable; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;

  function Refuse(const Code, Text: string): boolean;
  begin
    Result := WebUIRefuse(400, Code, Text, Status, ErrorCode, ErrorText);
  end;

  function ReadColumnName(const Field: string; out Name: string): boolean;
  var
    Node: TJSONData;
  begin
    Name := '';
    Node := FindRequestValue(RequestObject, Field);
    if Node is TJSONString then Name := Trim(Node.AsString);
    Result := IsWebUIDisplayText(Name, csWebUIForecastMaxNameChars) or
      Refuse('column_invalid', Format('"%s" must be the name of a column, 1 to' +
      ' %d characters without a line break, a control character or a' +
      ' text-direction mark.', [Field, csWebUIForecastMaxNameChars]));
  end;

  function CheckValues(): boolean;
  var
    Problem: string;
    RowPos: integer;
    Value, FirstValue: double;
    IsSame: boolean;
  begin
    Problem := CellsProblem(FindRequestValue(RequestObject, 'values'), 'values',
      Table.Values);
    if (Problem = '') and ((Length(Table.Values) < csWebUIForecastMinRows) or
      (Length(Table.Values) > csWebUIForecastMaxRows)) then
      Problem := Format('A forecast needs %d to %s rows; this column has %s.',
        [csWebUIForecastMinRows, CountText(csWebUIForecastMaxRows), CountText(
        Length(Table.Values))]);
    if Problem <> '' then Exit(Refuse('rows_invalid', Problem));
    Problem := GapsProblem(Table.Values);
    if Problem <> '' then Exit(Refuse('gaps_invalid', Problem));
    IsSame := true;
    for RowPos := 0 to High(Table.Values) do
    begin
      if Table.Values[RowPos] = '' then continue;
      if not ParsePredictNumber(Table.Values[RowPos], Table.DecimalMark, Value) then
        Exit(Refuse('number_invalid', Format('Row %d: "%s" is not a number with' +
          ' "%s" as its decimal mark. Correct the cell, or choose another' +
          ' column.', [RowPos + 1, WebUIOneLineStart(Table.Values[RowPos], 40),
          Table.DecimalMark])));
      if RowPos = 0 then FirstValue := Value;
      IsSame := IsSame and (Value = FirstValue);
    end;
    Result := not IsSame or Refuse('same_values', Format('Every row has the' +
      ' same number in the column "%s", so there is nothing to forecast. Choose' +
      ' another column.', [Table.ColumnName]));
  end;

  function CheckLengths(): boolean;
  var
    Node: TJSONData;
    Limit: integer;
  begin
    Limit := MaxHorizon(Length(Table.Values));
    Node := FindRequestValue(RequestObject, 'horizon');
    if not IsWebUINumberIn(Node, 1, Limit, true) then
      Exit(Refuse('horizon_invalid', Format('With %s rows, 1 to %d rows can be' +
        ' forecast.', [CountText(Length(Table.Values)), Limit])));
    Table.Horizon := Node.AsInteger;
    Limit := MaxSeason(Length(Table.Values));
    Node := FindRequestValue(RequestObject, 'season');
    if (Node <> nil) and not IsWebUINumberIn(Node, 0, Limit, true) then
      Exit(Refuse('season_invalid', Format('With %s rows, a pattern can repeat' +
        ' every 2 to %d rows. 1 means no pattern, and 0 finds it.', [CountText(
        Length(Table.Values)), Limit])));
    if Node <> nil then Table.Season := Node.AsInteger;
    Result := true;
  end;

  // An absent list is an empty one.
  function ReadLabels(const Field: string; RowCount: integer;
    out Labels: TStringArray): boolean;
  var
    Node: TJSONData;
    Problem: string;
  begin
    Labels := nil;
    Node := FindRequestValue(RequestObject, Field);
    if Node = nil then Exit(true);
    Problem := CellsProblem(Node, Field, Labels);
    if (Problem = '') and (Labels <> nil) and (Length(Labels) <> RowCount) then
      Problem := Format('"%s" must have %d texts, one for each row, or none.',
        [Field, RowCount]);
    Result := (Problem = '') or Refuse('labels_invalid', Problem);
  end;

begin
  Table := Default(TWebUIForecastTable);
  Result := CheckTableFields(RequestObject, csRequestFields, Table.SourceName,
    Table.DecimalMark, Status, ErrorCode, ErrorText) and
    ReadColumnName('column', Table.ColumnName) and
    ((FindRequestValue(RequestObject, 'label_column') = nil) or
    ReadColumnName('label_column', Table.LabelColumnName)) and CheckValues() and
    CheckLengths() and ReadLabels('labels', Length(Table.Values), Table.Labels)
    and ReadLabels('future_labels', Table.Horizon, Table.FutureLabels);
end;

{ TWebUIForecastFeature }

constructor TWebUIForecastFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIForecastKind, 'forecast_jobs_busy',
    'Another forecast is being made or waiting. Wait until it is done, or stop' +
    ' it, then try again.');
end;

procedure TWebUIForecastFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUIForecastPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUIForecastPath, @HandleForecast, TableBodyRule(
    csWebUIForecastMaxBodyBytes, 'Leave out the oldest rows'));
end;

procedure TWebUIForecastFeature.HandleLimits(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'min_rows', csWebUIForecastMinRows,
    'max_rows', csWebUIForecastMaxRows,
    'max_horizon', csWebUIForecastMaxHorizon,
    'rows_per_step', csWebUIForecastRowsPerStep,
    'max_season', csWebUIForecastMaxSeason,
    'season_repeats', csWebUIForecastSeasonRepeats,
    'max_gap_rows', csWebUIForecastMaxGapRows,
    'max_filled_percent', csWebUIForecastMaxFilledPercent,
    'max_cell_chars', csWebUIForecastMaxCellChars,
    'max_name_chars', csWebUIForecastMaxNameChars,
    'max_body_bytes', csWebUIForecastMaxBodyBytes]));
end;

procedure TWebUIForecastFeature.HandleForecast(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Table: TWebUIForecastTable;
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Job := nil;
  try
    if CheckForecastRequest(RequestObject, Table, Status, ErrorCode, ErrorText) then
      Job := TWebUIForecastJob.Create(FStore, Table,
        Handler.Options.TestStepDelayMs);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

end.
