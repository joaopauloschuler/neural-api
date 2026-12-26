unit uwebuipredictcolumn;

(*
uwebuipredictcolumn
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

// uwebuipredictcolumn -- the routes of Predict a Column: a compute job trains a
// small network on the rows of a table whose target cell is filled, compares it
// with one constant answer on rows it never saw, and fills the empty target
// cells. The table, the network and its encoder become an output.
//   POST /api/predict-column            {"name", "decimal", "columns", "target", "rows"}
//   GET  /api/predict-column            the limits of a request
//   POST /api/predict-column/<id>/fill  {"name", "decimal", "columns", "rows"}
//   POST /api/predict-column/<id>/try   {"decimal", "columns", "rows"}: answers
//     one row at once, without a job or an output

{$mode objfpc}{$H+}

interface

uses
  SysUtils, Types, fpjson, fphttpserver, neuralvolume, neuralnetwork,
  uwebuihttp, uwebuijobs, uwebuioutputs, uwebuismallnetworks,
  uwebuitablecolumns;

const
  csWebUIPredictColumnPath = '/api/predict-column';
  csWebUIColumnPredictionKind = 'column_prediction';
  csWebUIPredictMinRows = 50;          // with the target filled
  csWebUIPredictMaxRows = 20000;
  csWebUIPredictMinColumns = 2;
  csWebUIPredictMaxInputs = 2000;      // of the network
  csWebUIPredictMaxValues = 50;        // of a category target
  csWebUIPredictMinValueRows = 5;      // rarer target values are left out
  csWebUIPredictMaxBodyBytes = 16 * 1024 * 1024;

type
  // Target: the position of the column to predict.
  TWebUIPredictTable = object(TWebUITypedTable)
    Target: integer;
  end;

  // Target: the class, or the standardised number.
  TWebUIEncodedSample = record
    Row: TWebUIEncodedRow;
    Target: TNeuralFloat;
  end;
  TWebUIEncodedSamples = array of TWebUIEncodedSample;

  // A network with the encoding of its columns.
  // Coded by Claude (AI).
  TWebUIColumnPredictor = class(TWebUIStoredPredictor)
  private
    FEncoder: TWebUIColumnEncoder;         // owned: of the other columns
    FTarget: TWebUIColumnEncoding;
    FTargetDecimals: integer;              // of a predicted number
    function GetInputCount(): integer;
  protected
    procedure AddLayers(IsTrainable: boolean); override;
    procedure ReadEncoder(const Text: string); override;
  public
    destructor Destroy; override;
    // Learns the encoding from TrainingRows; ClassValues: of a category target.
    procedure LearnEncoding(const Table: TWebUIPredictTable;
      const TrainingRows: TIntegerDynArray; const ClassValues: TStringArray);
    function EncoderText(): string; override;
    // The rows RowPositions of Table, its columns found by name.
    function EncodeRows(const Table: TWebUIPredictTable;
      const RowPositions: TIntegerDynArray): TWebUIEncodedSamples;
    // The answer with '.' as decimal mark; Confidence: 0..1, of a category.
    function Predict(const Row: TWebUIEncodedRow; out Confidence: double): string;
    // The answer as a cell of a table with DecimalMark; Confidence: rounded,
    // nil for a number, else the caller owns it.
    function PredictCell(const Row: TWebUIEncodedRow; DecimalMark: char;
      out Confidence: TJSONData): string;
    property InputCount: integer read GetInputCount;
    property Target: TWebUIColumnEncoding read FTarget;
  end;

  // The jobs of this unit: each fills the empty target cells of its table with
  // its predictor and saves the table.
  TWebUIColumnPredictionJob = class(TWebUISmallNetworkJob)
  protected
    FTable: TWebUIPredictTable;
    FPredictor: TWebUIColumnPredictor;   // owned
    // Fills the table, writes it to FileName and adds the counts to Info.
    procedure FillAndSave(const FileName: string; Info: TJSONObject);
    function GenerateFailureText(const Reason: string): string; override;
  public
    // Takes ownership of ASettings; its columns, target and source are added.
    constructor Create(AStore: TWebUIOutputStore; const ATable: TWebUIPredictTable;
      ASettings: TJSONObject; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // Trains and measures the predictor, and stores it beside the table.
  TWebUIColumnTrainingJob = class(TWebUIColumnPredictionJob)
  private
    FClassValues, FLeftOutValues: TStringArray;
    procedure Measure(const TrainingRows, HeldOutRows: TIntegerDynArray;
      Info: TJSONObject);
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
  public
    // AClassValues: the values of a category target to learn.
    constructor Create(AStore: TWebUIOutputStore; const ATable: TWebUIPredictTable;
      const AClassValues, ALeftOutValues: TStringArray; AStepDelayMs: integer);
  end;

  // Fills another table with a stored predictor.
  TWebUIColumnFillJob = class(TWebUIColumnPredictionJob)
  private
    FPredictorInfo: TJSONObject;   // owned: how good the predictor was
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
  public
    // Takes ownership of APredictor, which has its network; PredictorItem is
    // its output.
    constructor Create(AStore: TWebUIOutputStore; const ATable: TWebUIPredictTable;
      APredictor: TWebUIColumnPredictor; PredictorItem: TJSONObject;
      AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // The routes of Predict a Column; the store is not owned.
  TWebUIPredictColumnFeature = class(TWebUISmallNetworkFeature)
  private
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandlePredict(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // <id>/fill and <id>/try, which are one route.
    procedure HandleWithPredictor(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleFill(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleTry(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // The job of a training request, nil with the refusal.
    function CreateTrainingJob(RequestObject: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): TWebUIJob;
    // Reads a request with a table, 1 to MaxRowCount rows, for the predictor of
    // output Id; false with the refusal, else the caller owns Item and Predictor.
    function ReadFillRequest(const Id: string; RequestObject: TJSONObject;
      const Fields: array of string; MaxRowCount: integer; out Item: TJSONObject;
      out Predictor: TWebUIColumnPredictor; out Table: TWebUIPredictTable;
      out Status: integer; out ErrorCode, ErrorText: string): boolean;
    // The job of a request to fill a table with the predictor of output Id.
    function CreateFillJob(const Id: string; RequestObject: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): TWebUIJob;
    // The answer to the one row of a request, nil with the refusal.
    function CreateTryAnswer(const Id: string; RequestObject: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): TJSONObject;
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

implementation

uses
  Classes, Math, StrUtils, Generics.Collections,
  neuralchathttp, uwebuicheckpoints, uwebuidatasets,
  uwebuisavedtables;

const
  csTrainingFields: array[0..4] of string = ('name', 'decimal', 'columns',
    'target', 'rows');
  csFillFields: array[0..3] of string = ('name', 'decimal', 'columns', 'rows');
  csTryFields: array[0..2] of string = ('decimal', 'columns', 'rows');
  csColumnsInvalid = 'columns_invalid';
  csTargetInvalid = 'target_invalid';
  csEncoderVersion = 1;
  // Of each eligible row: the share that ends the training early, and the
  // share the predictor is measured on.
  csHeldOutShare = 0.15;
  csMaxEpochs = 200;
  csCancelCheckRows = 256;

type
  // The fit on encoded rows.
  // Coded by Claude (AI).
  TWebUIColumnFit = class(TWebUISmallNetworkFit)
  private
    FPredictor: TWebUIColumnPredictor;   // not owned
    FTraining, FStopping: TWebUIEncodedSamples;
    procedure LoadSample(const Sample: TWebUIEncodedSample;
      pInput, pOutput: TNNetVolume);
  protected
    procedure LoadTrainingSample(SamplePos: integer;
      pInput, pOutput: TNNetVolume); override;
    procedure LoadStoppingSample(SamplePos: integer;
      pInput, pOutput: TNNetVolume); override;
  public
    constructor Create(APredictor: TWebUIColumnPredictor;
      const ATraining, AStopping: TWebUIEncodedSamples); reintroduce;
  end;

// The rows of Table whose target cell is filled (IsFilled) or empty.
function TargetRows(const Table: TWebUIPredictTable;
  IsFilled: boolean): TIntegerDynArray;
var
  RowPos, RowCount: integer;
begin
  Result := nil;
  SetLength(Result, Length(Table.Rows));
  RowCount := 0;
  for RowPos := 0 to High(Table.Rows) do
    if (Table.Rows[RowPos][Table.Target] <> '') = IsFilled then
    begin
      Result[RowCount] := RowPos;
      Inc(RowCount);
    end;
  SetLength(Result, RowCount);
end;

{ TWebUIColumnPredictor }

destructor TWebUIColumnPredictor.Destroy;
begin
  FEncoder.Free;
  inherited Destroy;
end;

function TWebUIColumnPredictor.GetInputCount(): integer;
begin
  Result := FEncoder.InputCount;
end;

procedure TWebUIColumnPredictor.LearnEncoding(const Table: TWebUIPredictTable;
  const TrainingRows: TIntegerDynArray; const ClassValues: TStringArray);
var
  RowPos: integer;
begin
  FreeAndNil(FEncoder);
  FEncoder := TWebUIColumnEncoder.CreateFromRows(Table, TrainingRows,
    Table.Target);
  FTarget := LearnColumnScale(Table, Table.Target, TrainingRows);
  FTarget.Values := ClassValues;
  if FTarget.ColumnType <> wtyNumber then exit;
  // As many decimals as the column has, but no more than 6 digits of its scale.
  FTargetDecimals := 0;
  for RowPos in TrainingRows do
    FTargetDecimals := Max(FTargetDecimals, DecimalsOf(
      Table.Rows[RowPos][Table.Target], Table.DecimalMark));
  FTargetDecimals := LimitedDecimals(FTargetDecimals, FTarget.Scale);
end;

procedure TWebUIColumnPredictor.AddLayers(IsTrainable: boolean);
begin
  AddLayer(TNNetInput.Create(InputCount), IsTrainable);
  AddLayer(TNNetFullConnectReLU.Create(64), IsTrainable);
  AddLayer(TNNetFullConnectReLU.Create(32), IsTrainable);
  if FTarget.ColumnType = wtyNumber then
    AddLayer(TNNetFullConnectLinear.Create(1), IsTrainable)
  else
  begin
    AddLayer(TNNetFullConnectLinear.Create(Length(FTarget.Values)), IsTrainable);
    // 1: the layer passes on the gradient of the cross entropy.
    AddLayer(TNNetSoftMax.Create(1), IsTrainable);
  end;
end;

function TWebUIColumnPredictor.EncoderText(): string;
var
  Encoder: TJSONObject;
begin
  Encoder := TJSONObject.Create(['version', csEncoderVersion, 'network_md5',
    FNetworkMD5]);
  try
    Encoder.Add('target', ColumnEncodingJSON(FTarget));
    if FTarget.ColumnType = wtyNumber then
      Encoder.Objects['target'].Add('decimals', FTargetDecimals);
    Encoder.Add('inputs', FEncoder.EncodingsJSON());
    Result := Encoder.AsJSON;
  finally
    Encoder.Free;
  end;
end;

procedure TWebUIColumnPredictor.ReadEncoder(const Text: string);
var
  Encoder: TJSONData;
begin
  Encoder := GetJSON(Text);
  try
    if not (Encoder is TJSONObject) or
      (TJSONObject(Encoder).Integers['version'] <> csEncoderVersion) then
      raise Exception.Create('another version');
    FNetworkMD5 := TJSONObject(Encoder).Strings['network_md5'];
    FTarget := ReadColumnEncoding(TJSONObject(Encoder).Objects['target']);
    FTargetDecimals := TJSONObject(Encoder).Objects['target'].Get('decimals', 0);
    FreeAndNil(FEncoder);
    FEncoder := TWebUIColumnEncoder.CreateFromJSON(
      TJSONObject(Encoder).Arrays['inputs']);
  finally
    Encoder.Free;
  end;
end;

function TWebUIColumnPredictor.EncodeRows(const Table: TWebUIPredictTable;
  const RowPositions: TIntegerDynArray): TWebUIEncodedSamples;
var
  SamplePos, ValuePos: integer;
  Rows: TWebUIEncodedRows;
  Cell: string;
begin
  Result := nil;
  Rows := FEncoder.EncodeRows(Table, RowPositions);
  SetLength(Result, Length(Rows));
  for SamplePos := 0 to High(Result) do
  begin
    Result[SamplePos].Row := Rows[SamplePos];
    Cell := Table.Rows[RowPositions[SamplePos]][Table.Target];
    if Cell = '' then continue;
    if FTarget.ColumnType = wtyNumber then
      Result[SamplePos].Target := StandardisedNumber(CellNumber(Table,
        RowPositions[SamplePos], Table.Target), FTarget)
    else
      for ValuePos := 0 to High(FTarget.Values) do
        if FTarget.Values[ValuePos] = Cell then
          Result[SamplePos].Target := ValuePos;
  end;
end;

function TWebUIColumnPredictor.Predict(const Row: TWebUIEncodedRow;
  out Confidence: double): string;
var
  ClassPos: integer;
  Value: double;
begin
  FEncoder.FillInput(Row, FInput);
  ClassPos := ComputeAnswer();
  Confidence := FOutput.FData[ClassPos];
  if FTarget.ColumnType = wtyCategory then Exit(FTarget.Values[ClassPos]);
  Value := Confidence * FTarget.Scale + FTarget.Mean;
  Confidence := 0;
  Result := FormatTableNumber(Value, FTargetDecimals, '.');
end;

function TWebUIColumnPredictor.PredictCell(const Row: TWebUIEncodedRow;
  DecimalMark: char; out Confidence: TJSONData): string;
var
  Probability: double;
begin
  Confidence := nil;
  Result := Predict(Row, Probability);
  if FTarget.ColumnType = wtyNumber then
    Result := StringReplace(Result, '.', DecimalMark, [])
  else Confidence := RoundedNumberJSON(Probability, 4);
end;

{ TWebUIColumnFit }

procedure TWebUIColumnFit.LoadSample(const Sample: TWebUIEncodedSample;
  pInput, pOutput: TNNetVolume);
begin
  FPredictor.FEncoder.FillInput(Sample.Row, pInput);
  if FPredictor.Target.ColumnType = wtyNumber then
  begin
    pOutput.ReSize(1, 1, 1);
    pOutput.FData[0] := Sample.Target;
    exit;
  end;
  SetClassOutput(Round(Sample.Target), Length(FPredictor.Target.Values), pOutput);
end;

constructor TWebUIColumnFit.Create(APredictor: TWebUIColumnPredictor;
  const ATraining, AStopping: TWebUIEncodedSamples);
begin
  inherited Create();
  FPredictor := APredictor;
  FTraining := ATraining;
  FStopping := AStopping;
  if FPredictor.Target.ColumnType = wtyNumber then EnableSquaredError()
  else EnableClasses();
end;

procedure TWebUIColumnFit.LoadTrainingSample(SamplePos: integer;
  pInput, pOutput: TNNetVolume);
begin
  LoadSample(FTraining[SamplePos], pInput, pOutput);
end;

procedure TWebUIColumnFit.LoadStoppingSample(SamplePos: integer;
  pInput, pOutput: TNNetVolume);
begin
  LoadSample(FStopping[SamplePos], pInput, pOutput);
end;

{ TWebUIColumnPredictionJob }

constructor TWebUIColumnPredictionJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUIPredictTable; ASettings: TJSONObject;
  AStepDelayMs: integer);
begin
  inherited Create(csWebUIColumnPredictionKind, WebUIJobTitle('Predict',
    ATable.Columns[ATable.Target].Name), AStore, ASettings,
    csWebUISavedTableExtension, AStepDelayMs);
  FTable := ATable;
  Settings.Add('columns', TypedColumnsJSON(FTable));
  Settings.Add('target', FTable.Target);
  Settings.Add('source', TJSONObject.Create(['kind', 'upload', 'name',
    FTable.SourceName]));
  FDoingText := 'predicting the column';
  FSmallerText := 'Use fewer rows or columns.';
end;

destructor TWebUIColumnPredictionJob.Destroy;
begin
  FPredictor.Free;
  inherited Destroy;
end;

function TWebUIColumnPredictionJob.GenerateFailureText(
  const Reason: string): string;
begin
  Result := 'The column was not predicted (' + Reason + '). Leave out a column' +
    ' or use other rows, then try again.';
end;

procedure TWebUIColumnPredictionJob.FillAndSave(const FileName: string;
  Info: TJSONObject);
var
  Table: TJSONObject;
  RowsJSON, Filled, Confidences: TJSONArray;
  EmptyRows: TIntegerDynArray;
  Samples: TWebUIEncodedSamples;
  SamplePos, RowPos: integer;
  Confidence: TJSONData;
begin
  ReportProgress(-1, 0, 0, 'Filling the empty cells');
  EmptyRows := TargetRows(FTable, false);
  Samples := FPredictor.EncodeRows(FTable, EmptyRows);
  Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'decimal',
    string(FTable.DecimalMark), 'columns', TypedColumnsJSON(FTable), 'target',
    FTable.Target]);
  try
    Filled := TJSONArray.Create;
    Confidences := TJSONArray.Create;
    RowsJSON := TJSONArray.Create;
    Table.Add('rows', RowsJSON);
    Table.Add('filled', Filled);
    Table.Add('confidence', Confidences);
    for SamplePos := 0 to High(Samples) do
    begin
      if SamplePos mod csCancelCheckRows = 0 then CheckCancelled();
      RowPos := EmptyRows[SamplePos];
      FTable.Rows[RowPos][FTable.Target] := FPredictor.PredictCell(
        Samples[SamplePos].Row, FTable.DecimalMark, Confidence);
      Filled.Add(RowPos);
      if Confidence <> nil then Confidences.Add(Confidence);
    end;
    if FPredictor.Target.ColumnType = wtyNumber then
      Table.Nulls['confidence'] := true;
    for RowPos := 0 to High(FTable.Rows) do
      RowsJSON.Add(StringArrayJSON(FTable.Rows[RowPos]));
    CheckCancelled();
    SaveTextFile(FileName, Table.AsJSON);
  finally
    Table.Free;
  end;
  Info.Add('row_count', Length(FTable.Rows));
  Info.Add('filled_count', Length(EmptyRows));
  Info.Add('preview', WebUIOneLineStart(FTable.Columns[FTable.Target].Name,
    csWebUISavedTablePreviewBytes));
end;

{ TWebUIColumnTrainingJob }

constructor TWebUIColumnTrainingJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUIPredictTable; const AClassValues,
  ALeftOutValues: TStringArray; AStepDelayMs: integer);
begin
  inherited Create(AStore, ATable, TJSONObject.Create(), AStepDelayMs);
  FClassValues := AClassValues;
  FLeftOutValues := ALeftOutValues;
end;

procedure TWebUIColumnTrainingJob.Measure(const TrainingRows,
  HeldOutRows: TIntegerDynArray; Info: TJSONObject);
var
  Samples: TWebUIEncodedSamples;
  SamplePos, RowPos: integer;
  Expected, Baseline, Found: string;
  Numbers: array of double;
  Confidence, ExpectedNumber, BaselineNumber, FoundNumber: double;
  Score, BaselineScore, ScoreSum, BaselineSum: double;
  Advantages: array of double;
  IsNumber: boolean;
begin
  Baseline := '';
  IsNumber := FPredictor.Target.ColumnType = wtyNumber;
  BaselineNumber := 0;
  if IsNumber then
  begin
    SetLength(Numbers, Length(TrainingRows));
    for RowPos := 0 to High(TrainingRows) do
      Numbers[RowPos] := CellNumber(FTable, TrainingRows[RowPos], FTable.Target);
    specialize TArrayHelper<double>.Sort(Numbers);
    BaselineNumber := Numbers[High(Numbers) div 2];
    // The cell of the median, as the user wrote it.
    for RowPos in TrainingRows do
    begin
      Baseline := FTable.Rows[RowPos][FTable.Target];
      if CellNumber(FTable, RowPos, FTable.Target) = BaselineNumber then break;
    end;
  end
  else
    Baseline := CountValues(ColumnCells(FTable, FTable.Target, TrainingRows),
      1)[0].Text;
  Samples := FPredictor.EncodeRows(FTable, HeldOutRows);
  SetLength(Advantages, Length(Samples));
  ScoreSum := 0;
  BaselineSum := 0;
  for SamplePos := 0 to High(Samples) do
  begin
    Expected := FTable.Rows[HeldOutRows[SamplePos]][FTable.Target];
    // What the user gets is measured, so a number is the rounded one.
    Found := FPredictor.Predict(Samples[SamplePos].Row, Confidence);
    if IsNumber then
    begin
      ExpectedNumber := CellNumber(FTable, HeldOutRows[SamplePos], FTable.Target);
      if not ParsePredictNumber(Found, '.', FoundNumber) then
        raise Exception.Create('the predicted numbers are too large');
      Score := Abs(FoundNumber - ExpectedNumber);
      BaselineScore := Abs(BaselineNumber - ExpectedNumber);
      Advantages[SamplePos] := BaselineScore - Score;
    end
    else
    begin
      Score := Ord(Found = Expected);
      BaselineScore := Ord(Baseline = Expected);
      Advantages[SamplePos] := Score - BaselineScore;
    end;
    ScoreSum := ScoreSum + Score;
    BaselineSum := BaselineSum + BaselineScore;
  end;
  AddPredictorQuality(Info, csWebUITypedColumnTypeNames[
    FPredictor.Target.ColumnType], ScoreSum / Length(Samples), BaselineSum /
    Length(Samples), Baseline, Advantages, Length(TrainingRows), FLeftOutValues);
end;

procedure TWebUIColumnTrainingJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Eligible, Order, TrainingRows, StoppingRows, HeldOutRows: TIntegerDynArray;
  RowPos, EligibleCount, PartCount: integer;

  // Count rows of Order from First on.
  function PartOf(First, Count: integer): TIntegerDynArray;
  var
    PartPos: integer;
  begin
    Result := nil;
    SetLength(Result, Count);
    for PartPos := 0 to Count - 1 do
      Result[PartPos] := Eligible[Order[First + PartPos]];
  end;

begin
  ReportProgress(-1, 0, 0, 'Reading the table');
  Eligible := TargetRows(FTable, true);
  EligibleCount := 0;
  for RowPos in Eligible do
    if (Length(FLeftOutValues) = 0) or not IsStringInList(
      FTable.Rows[RowPos][FTable.Target], FLeftOutValues) then
    begin
      Eligible[EligibleCount] := RowPos;
      Inc(EligibleCount);
    end;
  Order := ShuffledPositions(EligibleCount, csWebUISmallNetworkSeed);
  PartCount := Round(EligibleCount * csHeldOutShare);
  HeldOutRows := PartOf(0, PartCount);
  StoppingRows := PartOf(PartCount, PartCount);
  TrainingRows := PartOf(2 * PartCount, EligibleCount - 2 * PartCount);
  FPredictor := TWebUIColumnPredictor.Create;
  FPredictor.LearnEncoding(FTable, TrainingRows, FClassValues);
  BuildWithFixedSeed(@FPredictor.BuildNetwork);
  Train(TWebUIColumnFit.Create(FPredictor, FPredictor.EncodeRows(FTable,
    TrainingRows), FPredictor.EncodeRows(FTable, StoppingRows)),
    FPredictor.Network, Length(TrainingRows), Length(StoppingRows), csMaxEpochs);
  CheckCancelled();
  // The stored network is the one that is measured and fills the table.
  StorePredictor(FPredictor);
  Measure(TrainingRows, HeldOutRows, Info);
  FillAndSave(FileName, Info);
end;

{ TWebUIColumnFillJob }

constructor TWebUIColumnFillJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUIPredictTable; APredictor: TWebUIColumnPredictor;
  PredictorItem: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(AStore, ATable, TJSONObject.Create(['predictor',
    PredictorSettingJSON(PredictorItem)]), AStepDelayMs);
  FPredictor := APredictor;
  FPredictorInfo := TJSONObject(PredictorItem.Objects['info'].Clone);
end;

destructor TWebUIColumnFillJob.Destroy;
begin
  FPredictorInfo.Free;
  inherited Destroy;
end;

procedure TWebUIColumnFillJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
begin
  CopyPredictorQuality(FPredictorInfo, Info);
  ReportStep(-1, 0, 0, 'Filling the empty cells');
  FillAndSave(FileName, Info);
end;

{ TWebUIPredictColumnFeature }

constructor TWebUIPredictColumnFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIColumnPredictionKind, 'predict_jobs_busy',
    'Another column is being predicted or waiting. Wait until it is done, or' +
    ' stop it, then try again.');
end;

procedure TWebUIPredictColumnFeature.RegisterRoutes();
var
  Rule: TWebUIBodyRule;
begin
  Rule := TableBodyRule(csWebUIPredictMaxBodyBytes, 'Leave out columns or rows');
  Handler.AddRoute('GET', csWebUIPredictColumnPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUIPredictColumnPath, @HandlePredict, Rule);
  Handler.AddRoute('POST', csWebUIPredictColumnPath + '/', @HandleWithPredictor,
    Rule);
end;

procedure TWebUIPredictColumnFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'min_rows', csWebUIPredictMinRows,
    'max_rows', csWebUIPredictMaxRows,
    'min_columns', csWebUIPredictMinColumns,
    'max_columns', csWebUITypedTableMaxColumns,
    'max_cells', csWebUITypedTableMaxCells,
    'max_cell_chars', csWebUITypedTableMaxCellChars,
    'max_name_chars', csWebUITypedTableMaxNameChars,
    'max_inputs', csWebUIPredictMaxInputs,
    'max_values', csWebUIPredictMaxValues,
    'min_value_rows', csWebUIPredictMinValueRows,
    'max_body_bytes', csWebUIPredictMaxBodyBytes]));
end;

// Whether the target can be learned: enough rows and values. ClassValues and
// LeftOutValues are those of a category target.
function CheckTargetCells(const Table: TWebUIPredictTable; out ClassValues,
  LeftOutValues: TStringArray; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Filled: TIntegerDynArray;
  Value: TWebUIValueCount;
  Values: TWebUIValueCounts;
  RowCount, RowPos: integer;
  IsSame: boolean;
  Name: string;

  function RefuseTarget(const Text: string): boolean;
  begin
    Result := WebUIRefuse(400, csTargetInvalid, Text, Status, ErrorCode,
      ErrorText);
  end;

begin
  ClassValues := nil;
  LeftOutValues := nil;
  Name := Table.Columns[Table.Target].Name;
  Filled := TargetRows(Table, true);
  RowCount := Length(Filled);
  Values := CountValues(ColumnCells(Table, Table.Target, Filled),
    csWebUIPredictMaxValues + 1);
  if RowCount >= csWebUIPredictMinRows then
  begin
    IsSame := Length(Values) < 2;
    // "1" and "1.0" are one number.
    if not IsSame and (Table.Columns[Table.Target].ColumnType = wtyNumber) then
    begin
      IsSame := true;
      for RowPos in Filled do
        IsSame := IsSame and (CellNumber(Table, RowPos, Table.Target) =
          CellNumber(Table, Filled[0], Table.Target));
    end;
    if IsSame then
      Exit(RefuseTarget(Format('Every row has the same value in the column' +
        ' "%s", so there is nothing to predict. Choose another column.', [Name])));
    if Table.Columns[Table.Target].ColumnType = wtyCategory then
    begin
      if Length(Values) > csWebUIPredictMaxValues then
        Exit(RefuseTarget(Format('The column "%s" has more than %d different' +
          ' values. Choose another column, or make it a number.', [Name,
          csWebUIPredictMaxValues])));
      for Value in Values do
        if Value.RowCount >= csWebUIPredictMinValueRows then
          Insert(Value.Text, ClassValues, Length(ClassValues))
        else
        begin
          Insert(Value.Text, LeftOutValues, Length(LeftOutValues));
          Dec(RowCount, Value.RowCount);
        end;
      if Length(ClassValues) < 2 then
        Exit(RefuseTarget(Format('Only one value of the column "%s" is in %d or' +
          ' more rows. Choose another column, or add rows.', [Name,
          csWebUIPredictMinValueRows])));
    end;
  end;
  if RowCount < csWebUIPredictMinRows then
    Exit(WebUIRefuse(400, 'too_few_rows', Format('Only %d rows have a value to' +
      ' learn from in the column "%s"; at least %d are needed. A value that' +
      ' fewer than %d rows have does not count.', [RowCount, Name,
      csWebUIPredictMinRows, csWebUIPredictMinValueRows]), Status, ErrorCode,
      ErrorText));
  Result := true;
end;

function TWebUIPredictColumnFeature.CreateTrainingJob(RequestObject: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): TWebUIJob;
var
  Table: TWebUIPredictTable;
  Node: TJSONData;
  Problem: string;
  ClassValues, LeftOutValues: TStringArray;
  InputCount: integer;
begin
  Result := nil;
  Table := Default(TWebUIPredictTable);
  if not CheckTableFields(RequestObject, csTrainingFields, Table.SourceName,
    Table.DecimalMark, Status, ErrorCode, ErrorText) then exit;
  Problem := TypedColumnsProblem(FindRequestValue(RequestObject, 'columns'),
    csWebUIPredictMinColumns, Table);
  if Problem <> '' then
  begin
    WebUIRefuse(400, csColumnsInvalid, Problem, Status, ErrorCode, ErrorText);
    exit;
  end;
  Node := FindRequestValue(RequestObject, 'target');
  if not IsWebUINumberIn(Node, 0, High(Table.Columns), true) or
    (Table.Columns[Node.AsInteger].ColumnType = wtyIgnore) then
  begin
    WebUIRefuse(400, csTargetInvalid, Format('"target" must be the position, 0' +
      ' to %d, of a column of the type "number" or "category".',
      [High(Table.Columns)]), Status, ErrorCode, ErrorText);
    exit;
  end;
  Table.Target := Node.AsInteger;
  if not CheckTypedRows(FindRequestValue(RequestObject, 'rows'),
    Length(Table.Columns), csWebUIPredictMaxRows, Table, Status, ErrorCode,
    ErrorText) or
    not CheckTargetCells(Table, ClassValues, LeftOutValues, Status, ErrorCode,
    ErrorText) then exit;
  InputCount := MaxInputCount(Table, Table.Target);
  if InputCount = 0 then
  begin
    WebUIRefuse(400, csColumnsInvalid, 'Every other column is left out. Use at' +
      ' least one more column as a number or a category.', Status, ErrorCode,
      ErrorText);
    exit;
  end;
  if InputCount > csWebUIPredictMaxInputs then
  begin
    WebUIRefuse(400, 'too_many_inputs', Format('The categories have too many' +
      ' different values together: the network would need %d inputs, and the' +
      ' limit is %d. Leave out a column with many values.', [InputCount,
      csWebUIPredictMaxInputs]), Status, ErrorCode, ErrorText);
    exit;
  end;
  Result := TWebUIColumnTrainingJob.Create(FStore, Table, ClassValues,
    LeftOutValues, Handler.Options.TestStepDelayMs);
end;

function TWebUIPredictColumnFeature.ReadFillRequest(const Id: string;
  RequestObject: TJSONObject; const Fields: array of string;
  MaxRowCount: integer; out Item: TJSONObject;
  out Predictor: TWebUIColumnPredictor; out Table: TWebUIPredictTable;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Columns: TJSONData;
  Column: TWebUITypedColumn;
  Encoding: TWebUIColumnEncoding;
  ColumnPos, SentColumnCount: integer;
  Problem: string;
  MissingNames: TStringArray;
  StoredPredictor: TWebUIStoredPredictor;
begin
  Result := false;
  Predictor := nil;
  Table := Default(TWebUIPredictTable);
  if not ReadStoredPredictor(Id, TWebUIColumnPredictor, Item, StoredPredictor,
    Status, ErrorCode, ErrorText) then exit;
  Predictor := TWebUIColumnPredictor(StoredPredictor);
  try
    if not CheckTableFields(RequestObject, Fields, Table.SourceName,
      Table.DecimalMark, Status, ErrorCode, ErrorText) then exit;
    Columns := FindRequestValue(RequestObject, 'columns');
    Problem := '';
    if not IsColumnCount(Columns, 1) then
      Problem := Format('A table needs 1 to %d columns.',
        [csWebUITypedTableMaxColumns])
    else
      for ColumnPos := 0 to Columns.Count - 1 do
        if Problem = '' then
          Problem := AddTypedColumnProblem(Columns.Items[ColumnPos],
            wtyIgnore, Table);
    if Problem <> '' then
    begin
      WebUIRefuse(400, csColumnsInvalid, Problem, Status, ErrorCode, ErrorText);
      exit;
    end;
    SentColumnCount := Length(Table.Columns);
    MissingNames := nil;
    for Encoding in Predictor.FEncoder.Encodings do
    begin
      ColumnPos := FindColumn(Table, Encoding.Name);
      if ColumnPos < 0 then
        Insert(Encoding.Name, MissingNames, Length(MissingNames))
      else Table.Columns[ColumnPos].ColumnType := Encoding.ColumnType;
    end;
    if MissingNames <> nil then
    begin
      WebUIRefuse(400, 'columns_missing', Format('The table does not have %s,' +
        ' which the predictor needs. Give the columns the same names as in the' +
        ' first table.', [WebUIListText(MissingNames, true, ' and ')]), Status,
        ErrorCode, ErrorText);
      exit;
    end;
    Table.Target := FindColumn(Table, Predictor.Target.Name);
    if Table.Target < 0 then
    begin
      Column.Name := Predictor.Target.Name;
      Table.Target := SentColumnCount;
      Insert(Column, Table.Columns, SentColumnCount);
    end;
    Table.Columns[Table.Target].ColumnType := Predictor.Target.ColumnType;
    Result := CheckTypedRows(FindRequestValue(RequestObject, 'rows'),
      SentColumnCount, MaxRowCount, Table, Status, ErrorCode, ErrorText);
  finally
    if not Result then
    begin
      FreeAndNil(Predictor);
      FreeAndNil(Item);
    end;
  end;
end;

function TWebUIPredictColumnFeature.CreateFillJob(const Id: string;
  RequestObject: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): TWebUIJob;
var
  Item: TJSONObject;
  Predictor: TWebUIColumnPredictor;
  Table: TWebUIPredictTable;
begin
  Result := nil;
  if not ReadFillRequest(Id, RequestObject, csFillFields, csWebUIPredictMaxRows,
    Item, Predictor, Table, Status, ErrorCode, ErrorText) then exit;
  try
    Result := TWebUIColumnFillJob.Create(FStore, Table, Predictor, Item,
      Handler.Options.TestStepDelayMs);
  finally
    Item.Free;
  end;
end;

function TWebUIPredictColumnFeature.CreateTryAnswer(const Id: string;
  RequestObject: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): TJSONObject;
var
  Item: TJSONObject;
  Predictor: TWebUIColumnPredictor;
  Table: TWebUIPredictTable;
  Confidence: TJSONData;
  Answer: string;
begin
  Result := nil;
  if not ReadFillRequest(Id, RequestObject, csTryFields, 1, Item, Predictor,
    Table, Status, ErrorCode, ErrorText) then exit;
  try
    try
      // A sent cell of the target is not an input, so it changes nothing.
      Answer := Predictor.PredictCell(Predictor.EncodeRows(Table, [0])[0].Row,
        Table.DecimalMark, Confidence);
    except
      on E: Exception do
      begin
        RefuseMissingPredictor(Status, ErrorCode, ErrorText);
        exit;
      end;
    end;
    if Confidence = nil then Confidence := TJSONNull.Create;
    Result := TJSONObject.Create(['answer', Answer, 'confidence', Confidence]);
  finally
    Predictor.Free;
    Item.Free;
  end;
end;

procedure TWebUIPredictColumnFeature.HandlePredict(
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
    Job := CreateTrainingJob(RequestObject, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

procedure TWebUIPredictColumnFeature.HandleWithPredictor(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  if EndsStr('/try', PathRest) then HandleTry(ARequest, AResponse, PathRest)
  else HandleFill(ARequest, AResponse, PathRest);
end;

procedure TWebUIPredictColumnFeature.HandleFill(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject: TJSONObject;
  Job: TWebUIJob;
  Status: integer;
  Id, ErrorCode, ErrorText: string;
begin
  if not ParseOutputPartPath(ARequest, AResponse, PathRest, 'fill', Id) or
    not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    Job := CreateFillJob(Id, RequestObject, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  SubmitAndAnswer(AResponse, Job, Status, ErrorCode, ErrorText);
end;

procedure TWebUIPredictColumnFeature.HandleTry(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject, Answer: TJSONObject;
  Status: integer;
  Id, ErrorCode, ErrorText: string;
begin
  if not ParseOutputPartPath(ARequest, AResponse, PathRest, 'try', Id) or
    not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    Answer := CreateTryAnswer(Id, RequestObject, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  if Answer = nil then SendError(AResponse, Status, ErrorText, ErrorCode)
  else SendJSONWithTime(AResponse, 200, 'prediction', Answer);
end;

end.
