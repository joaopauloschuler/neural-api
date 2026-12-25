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

{$mode objfpc}{$H+}

interface

uses
  SysUtils, SyncObjs, Types, fpjson, fphttpserver, neuralvolume, neuralnetwork,
  neuralfit, uwebuihttp, uwebuijobs, uwebuioutputs;

const
  csWebUIPredictColumnPath = '/api/predict-column';
  csWebUIColumnPredictionKind = 'column_prediction';
  csWebUIPredictMinRows = 50;          // with the target filled
  csWebUIPredictMaxRows = 20000;
  csWebUIPredictMinColumns = 2;
  csWebUIPredictMaxColumns = 50;
  csWebUIPredictMaxCells = 500000;
  csWebUIPredictMaxCellChars = 1000;
  csWebUIPredictMaxNameChars = 200;    // of a column
  csWebUIPredictMaxInputs = 2000;      // of the network
  csWebUIPredictMaxValues = 50;        // of a category target
  csWebUIPredictMinValueRows = 5;      // rarer target values are left out
  csWebUIPredictMaxBodyBytes = 16 * 1024 * 1024;
  csWebUIMaxActivePredictJobs = 1;

type
  TWebUIPredictColumnType = (wpcNumber, wpcCategory, wpcIgnore);

  TWebUIPredictColumn = record
    Name: string;
    ColumnType: TWebUIPredictColumnType;
  end;

  // The cells are trimmed texts; an empty one is missing.
  TWebUIPredictTable = record
    SourceName: string;
    DecimalMark: char;
    Columns: array of TWebUIPredictColumn;
    Target: integer;
    Rows: array of TStringArray;
  end;

  // The one network input a column of a row sets; InputPos < 0: none.
  TWebUIEncodedCell = record
    InputPos: integer;
    Value: TNeuralFloat;
  end;
  TWebUIEncodedRow = array of TWebUIEncodedCell;

  // Target: the class, or the standardised number.
  TWebUIEncodedSample = record
    Row: TWebUIEncodedRow;
    Target: TNeuralFloat;
  end;
  TWebUIEncodedSamples = array of TWebUIEncodedSample;

  // How one column that is read becomes network inputs. A number has an input
  // for its standardised value, a category one for each of Values, then one for
  // any other value; the last input is for a missing cell.
  TWebUIColumnEncoding = record
    Name: string;
    ColumnType: TWebUIPredictColumnType;   // never wpcIgnore
    Mean, Scale: double;                   // wpcNumber
    Values: TStringArray;                  // wpcCategory: the most frequent first
    // Whether a training row used the input; an untrained one stays 0.
    HasOther, HasMissing: boolean;
    FirstInput: integer;
  end;

  // A network with the encoding of its columns.
  // Coded by Claude (AI).
  TWebUIColumnPredictor = class(TObject)
  private
    FInputs: array of TWebUIColumnEncoding;
    FTarget: TWebUIColumnEncoding;
    FInputCount: integer;
    FTargetDecimals: integer;              // of a predicted number
    FNetwork: TNNet;
    FNetworkMD5: string;                   // of the text of FNetwork; '': new
    FInput, FOutput: TNNetVolume;
    procedure PlaceInputs();
    procedure FillInput(const Row: TWebUIEncodedRow; Volume: TNNetVolume);
  public
    constructor Create;
    // From the text EncoderText gave; raises when damaged.
    constructor CreateFromText(const EncoderText: string);
    destructor Destroy; override;
    // Learns the encoding from TrainingRows; ClassValues: of a category target.
    procedure LearnEncoding(const Table: TWebUIPredictTable;
      const TrainingRows: TIntegerDynArray; const ClassValues: TStringArray);
    // A new network for the encoding.
    procedure BuildNetwork();
    // Raises when the text is not the one the encoder was stored with.
    procedure LoadNetwork(const NetworkText: string);
    function EncoderText(): string;
    function NetworkText(): string;
    // The rows RowPositions of Table, its columns found by name.
    function EncodeRows(const Table: TWebUIPredictTable;
      const RowPositions: TIntegerDynArray): TWebUIEncodedSamples;
    // The answer with '.' as decimal mark; Confidence: 0..1, of a category.
    function Predict(const Row: TWebUIEncodedRow; out Confidence: double): string;
    property InputCount: integer read FInputCount;
    property Target: TWebUIColumnEncoding read FTarget;
    property Network: TNNet read FNetwork;
  end;

  // The jobs of this unit: each fills the empty target cells of its table with
  // its predictor and saves the table.
  TWebUIColumnPredictionJob = class(TWebUIOutputJob)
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
    procedure Train(const Training, Stopping: TWebUIEncodedSamples);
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
  TWebUIPredictColumnFeature = class(TWebUIFeature)
  private
    FStore: TWebUIOutputStore;
    FSubmitLock: TCriticalSection;   // counts the active jobs and adds one
    FBodySlots: TWebUIBodySlots;
    procedure HandleLimits(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandlePredict(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleFill(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // The job of a training request, nil with the refusal.
    function CreateTrainingJob(RequestObject: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): TWebUIJob;
    // The job of a request to fill a table with the predictor of output Id.
    function CreateFillJob(const Id: string; RequestObject: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): TWebUIJob;
    // Submits Job unless another one is active, and answers; nil: sends the refusal.
    procedure SubmitAndAnswer(AResponse: TFPHTTPConnectionResponse;
      Job: TWebUIJob; Status: integer; const ErrorCode, ErrorText: string);
  public
    constructor Create(AStore: TWebUIOutputStore);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

const
  // The "type" of a column.
  csWebUIPredictColumnTypeNames: array[TWebUIPredictColumnType] of string =
    ('number', 'category', 'ignore');

// Reads an optional sign, digits with at most one DecimalMark, and an optional
// exponent; false for any other text and beyond +-1e30.
function ParsePredictNumber(const Text: string; DecimalMark: char;
  out Value: double): boolean;

implementation

uses
  Classes, Math, StrUtils, md5, Generics.Collections, neuralchathttp,
  neuralhftokenizer, uwebuicheckpoints, uwebuidatasets, uwebuisavedtables;

const
  csTrainingFields: array[0..4] of string = ('name', 'decimal', 'columns',
    'target', 'rows');
  csFillFields: array[0..3] of string = ('name', 'decimal', 'columns', 'rows');
  csColumnFields: array[0..1] of string = ('name', 'type');
  // What a filled table takes over from the info of its predictor.
  csPredictorInfoFields: array[0..7] of string = ('kind', 'score',
    'baseline_score', 'baseline_value', 'is_better', 'held_out_rows',
    'training_rows', 'left_out_values');
  csColumnsInvalid = 'columns_invalid';
  csRowsInvalid = 'rows_invalid';
  csTargetInvalid = 'target_invalid';
  csNetworkCompanion = 'network';
  csNetworkExtension = 'nn';
  csEncoderCompanion = 'encoder';
  csEncoderExtension = 'encoder.json';
  csEncoderVersion = 1;
  csMaxNumber = 1e30;
  // Of each eligible row: the share that ends the training early, and the
  // share the predictor is measured on.
  csHeldOutShare = 0.15;
  // The same table gives the same rows, first weights and order.
  csSeed = 20261225;
  csMaxCategoryInputs = 50;
  // An outlier must not decide the training alone.
  csMaxStandardised = 10;
  csLearningRate = 0.001;
  csBatchSize = 32;
  csMaxEpochs = 200;
  csPatienceEpochs = 15;
  csMaxTargetDecimals = 15;
  csBodyTimeMs = 120 * 1000;
  csMaxBodies = 2;
  csCancelCheckRows = 256;

type
  // The fit on encoded rows: each epoch takes every training row once.
  // Coded by Claude (AI).
  TWebUIColumnFit = class(TNeuralDataLoadingFit)
  private
    FPredictor: TWebUIColumnPredictor;   // not owned
    FTraining, FStopping: TWebUIEncodedSamples;
    FOrder: TIntegerDynArray;
    FEpochStartStep: integer;
    procedure LoadSample(const Sample: TWebUIEncodedSample;
      pInput, pOutput: TNNetVolume);
    procedure GetTrainingSample(Idx, ThreadId: integer;
      pInput, pOutput: TNNetVolume);
    procedure GetStoppingSample(Idx, ThreadId: integer;
      pInput, pOutput: TNNetVolume);
    function SquaredErrorLoss(ExpectedOutput, FoundOutput: TNNetVolume;
      ThreadId: integer): TNeuralFloat;
  public
    procedure ShuffleTraining(Epoch: integer);
    procedure FitPredictor(APredictor: TWebUIColumnPredictor;
      const ATraining, AStopping: TWebUIEncodedSamples);
  end;

  // Reports the epochs of the fit and ends it when the job is stopped.
  TWebUIColumnTrainingCallback = class(TNeuralFitCallback)
  private
    FJob: TWebUIColumnTrainingJob;
  public
    constructor Create(AJob: TWebUIColumnTrainingJob);
    procedure OnEpochBegin(Sender: TNeuralFitBase; Epoch: integer); override;
    procedure OnStepEnd(Sender: TNeuralFitBase; GlobalStep: integer); override;
  end;

function ParsePredictNumber(const Text: string; DecimalMark: char;
  out Value: double): boolean;
var
  CharPos, DigitCount, ExponentDigits, ErrorPos: integer;
  Plain: string;
  Parsed: extended;

  function CountDigits(): integer;
  begin
    Result := 0;
    while (CharPos <= Length(Plain)) and (Plain[CharPos] in ['0'..'9']) do
    begin
      Inc(CharPos);
      Inc(Result);
    end;
  end;

  function SkipOneOf(const Chars: TSysCharSet): boolean;
  begin
    Result := (CharPos <= Length(Plain)) and (Plain[CharPos] in Chars);
    if Result then Inc(CharPos);
  end;

begin
  Value := 0;
  Plain := Text;
  CharPos := 1;
  SkipOneOf(['+', '-']);
  DigitCount := CountDigits();
  if SkipOneOf([DecimalMark]) then
  begin
    Plain[CharPos - 1] := '.';
    Inc(DigitCount, CountDigits());
  end;
  if DigitCount = 0 then Exit(false);
  if SkipOneOf(['e', 'E']) then
  begin
    SkipOneOf(['+', '-']);
    ExponentDigits := CountDigits();
    // Three digits cannot overflow the parser.
    if (ExponentDigits = 0) or (ExponentDigits > 3) then Exit(false);
  end;
  if CharPos <= Length(Plain) then Exit(false);
  Val(Plain, Parsed, ErrorPos);
  Result := (ErrorPos = 0) and (Abs(Parsed) <= csMaxNumber);
  if Result then Value := Parsed;
end;

// The digits after the decimal mark of a number text; its exponent moves it.
function DecimalsOf(const Text: string; DecimalMark: char): integer;
var
  MarkPos, ExponentPos: integer;
begin
  ExponentPos := Pos('e', LowerCase(Text));
  if ExponentPos = 0 then ExponentPos := Length(Text) + 1;
  Result := 0;
  MarkPos := Pos(DecimalMark, Text);
  if MarkPos > 0 then Result := ExponentPos - MarkPos - 1;
  Dec(Result, StrToIntDef(Copy(Text, ExponentPos + 1, MaxInt), 0));
end;

type
  TValueCount = record
    Text: string;
    RowCount: integer;
  end;
  TValueCounts = array of TValueCount;

// The filled cells of a column in the rows RowPositions by frequency, the most
// frequent first and equals in text order; at most MaxValues of them.
function CountValues(const Table: TWebUIPredictTable; ColumnPos: integer;
  const RowPositions: TIntegerDynArray; MaxValues: integer): TValueCounts;
var
  Cells: TStringList;
  RowPos, CellPos, RunStart, Place: integer;
  Found: TValueCount;
begin
  Result := nil;
  Cells := TStringList.Create;
  try
    Cells.CaseSensitive := true;
    Cells.UseLocale := false;
    for RowPos in RowPositions do
      if Table.Rows[RowPos][ColumnPos] <> '' then
        Cells.Add(Table.Rows[RowPos][ColumnPos]);
    Cells.Sort();
    RunStart := 0;
    for CellPos := 1 to Cells.Count do
    begin
      if (CellPos < Cells.Count) and (Cells[CellPos] = Cells[RunStart]) then
        continue;
      Found.Text := Cells[RunStart];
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
    Cells.Free;
  end;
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

function CellNumber(const Table: TWebUIPredictTable;
  RowPos, ColumnPos: integer): double;
begin
  // The request check read every number column.
  if not ParsePredictNumber(Table.Rows[RowPos][ColumnPos], Table.DecimalMark,
    Result) then
    raise Exception.CreateFmt('row %d has no number', [RowPos + 1]);
end;

{ TWebUIColumnPredictor }

constructor TWebUIColumnPredictor.Create;
begin
  inherited Create;
  FInput := TNNetVolume.Create();
  FOutput := TNNetVolume.Create();
end;

destructor TWebUIColumnPredictor.Destroy;
begin
  FNetwork.Free;
  FInput.Free;
  FOutput.Free;
  inherited Destroy;
end;

// The last input of a column.
function MissingInput(const Encoding: TWebUIColumnEncoding): integer;
begin
  Result := Encoding.FirstInput + 1;
  if Encoding.ColumnType = wpcCategory then
    Inc(Result, Length(Encoding.Values));
end;

procedure TWebUIColumnPredictor.PlaceInputs();
var
  ColumnPos: integer;
begin
  FInputCount := 0;
  for ColumnPos := 0 to High(FInputs) do
  begin
    FInputs[ColumnPos].FirstInput := FInputCount;
    FInputCount := MissingInput(FInputs[ColumnPos]) + 1;
  end;
end;

// Learns the mean and the scale of the filled cells of a number column; the
// scale of equal numbers is exactly 0, which a rounded mean would not give.
procedure LearnNumbers(const Table: TWebUIPredictTable; ColumnPos: integer;
  const RowPositions: TIntegerDynArray; var Encoding: TWebUIColumnEncoding);
var
  RowPos, FilledCount: integer;
  Value, Lowest, Highest, Sum, SquareSum: double;
begin
  Lowest := csMaxNumber;
  Highest := -csMaxNumber;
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

procedure TWebUIColumnPredictor.LearnEncoding(const Table: TWebUIPredictTable;
  const TrainingRows: TIntegerDynArray; const ClassValues: TStringArray);
var
  ColumnPos, ValuePos, FilledCount, RowPos: integer;
  Encoding: TWebUIColumnEncoding;
  Values: TValueCounts;
begin
  FInputs := nil;
  for ColumnPos := 0 to High(Table.Columns) do
  begin
    if Table.Columns[ColumnPos].ColumnType = wpcIgnore then continue;
    Encoding := Default(TWebUIColumnEncoding);
    Encoding.Name := Table.Columns[ColumnPos].Name;
    Encoding.ColumnType := Table.Columns[ColumnPos].ColumnType;
    if Encoding.ColumnType = wpcNumber then
      LearnNumbers(Table, ColumnPos, TrainingRows, Encoding);
    if ColumnPos = Table.Target then
    begin
      Encoding.Values := ClassValues;
      FTarget := Encoding;
      continue;
    end;
    FilledCount := 0;
    for RowPos in TrainingRows do
      if Table.Rows[RowPos][ColumnPos] <> '' then Inc(FilledCount);
    Encoding.HasMissing := FilledCount < Length(TrainingRows);
    if Encoding.ColumnType = wpcCategory then
    begin
      Values := CountValues(Table, ColumnPos, TrainingRows, csMaxCategoryInputs);
      SetLength(Encoding.Values, Length(Values));
      for ValuePos := 0 to High(Values) do
      begin
        Encoding.Values[ValuePos] := Values[ValuePos].Text;
        Dec(FilledCount, Values[ValuePos].RowCount);
      end;
      Encoding.HasOther := FilledCount > 0;
    end;
    Insert(Encoding, FInputs, Length(FInputs));
  end;
  PlaceInputs();
  if FTarget.ColumnType <> wpcNumber then exit;
  // As many decimals as the column has, but no more than 6 digits of its scale.
  FTargetDecimals := 0;
  for RowPos in TrainingRows do
    FTargetDecimals := Max(FTargetDecimals, DecimalsOf(
      Table.Rows[RowPos][Table.Target], Table.DecimalMark));
  if FTarget.Scale > 0 then
    FTargetDecimals := Min(FTargetDecimals, 5 - Floor(Log10(FTarget.Scale)));
  FTargetDecimals := EnsureRange(FTargetDecimals, 0, csMaxTargetDecimals);
end;

procedure TWebUIColumnPredictor.BuildNetwork();
begin
  FreeAndNil(FNetwork);
  FNetwork := TNNet.Create();
  FNetwork.AddLayer(TNNetInput.Create(InputCount));
  FNetwork.AddLayer(TNNetFullConnectReLU.Create(64));
  FNetwork.AddLayer(TNNetFullConnectReLU.Create(32));
  if FTarget.ColumnType = wpcNumber then
    FNetwork.AddLayer(TNNetFullConnectLinear.Create(1))
  else
  begin
    FNetwork.AddLayer(TNNetFullConnectLinear.Create(Length(FTarget.Values)));
    // 1: the layer passes on the gradient of the cross entropy.
    FNetwork.AddLayer(TNNetSoftMax.Create(1));
  end;
end;

function TWebUIColumnPredictor.NetworkText(): string;
begin
  // The two lines of TNNet.SaveToFile.
  Result := StringReplace(FNetwork.SaveToString(), '>', #10, []) + #10;
end;

procedure TWebUIColumnPredictor.LoadNetwork(const NetworkText: string);
var
  OutputCount: integer;
  IsUsable: boolean;
  TextMD5: string;
begin
  FreeAndNil(FNetwork);
  FNetwork := TNNet.Create();
  // LoadFromString only prints that a text is damaged.
  TextMD5 := MD5Print(MD5String(NetworkText));
  IsUsable := (FNetworkMD5 = '') or (FNetworkMD5 = TextMD5);
  if IsUsable then
    FNetwork.LoadFromString(StringReplace(TrimRight(NetworkText), #10, '>', []));
  OutputCount := 1;
  if FTarget.ColumnType = wpcCategory then OutputCount := Length(FTarget.Values);
  if not IsUsable or (FNetwork.Layers.Count = 0) or
    (FNetwork.Layers[0].Output.Size <> InputCount) or
    (FNetwork.GetLastLayer().Output.Size <> OutputCount) then
    raise Exception.Create('the network file is damaged');
  FNetworkMD5 := TextMD5;
end;

function EncodingJSON(const Encoding: TWebUIColumnEncoding): TJSONObject;
begin
  Result := TJSONObject.Create(['name', Encoding.Name, 'type',
    csWebUIPredictColumnTypeNames[Encoding.ColumnType]]);
  if Encoding.ColumnType = wpcNumber then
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

// Raises when a field is missing.
function ReadEncoding(Node: TJSONObject): TWebUIColumnEncoding;
var
  ValuePos: integer;
  Values: TJSONArray;
begin
  Result := Default(TWebUIColumnEncoding);
  Result.Name := Node.Strings['name'];
  Result.HasMissing := Node.Booleans['has_missing'];
  if Node.Strings['type'] = csWebUIPredictColumnTypeNames[wpcNumber] then
  begin
    Result.ColumnType := wpcNumber;
    Result.Mean := Node.Floats['mean'];
    Result.Scale := Node.Floats['scale'];
    exit;
  end;
  Result.ColumnType := wpcCategory;
  Result.HasOther := Node.Booleans['has_other'];
  Values := Node.Arrays['values'];
  SetLength(Result.Values, Values.Count);
  for ValuePos := 0 to Values.Count - 1 do
    Result.Values[ValuePos] := Values.Strings[ValuePos];
end;

function TWebUIColumnPredictor.EncoderText(): string;
var
  Encoder: TJSONObject;
  Inputs: TJSONArray;
  ColumnPos: integer;
begin
  Encoder := TJSONObject.Create(['version', csEncoderVersion, 'network_md5',
    FNetworkMD5]);
  try
    Encoder.Add('target', EncodingJSON(FTarget));
    if FTarget.ColumnType = wpcNumber then
      Encoder.Objects['target'].Add('decimals', FTargetDecimals);
    Inputs := TJSONArray.Create;
    Encoder.Add('inputs', Inputs);
    for ColumnPos := 0 to High(FInputs) do
      Inputs.Add(EncodingJSON(FInputs[ColumnPos]));
    Result := Encoder.AsJSON;
  finally
    Encoder.Free;
  end;
end;

constructor TWebUIColumnPredictor.CreateFromText(const EncoderText: string);
var
  Encoder: TJSONData;
  Inputs: TJSONArray;
  ColumnPos: integer;
begin
  Create;
  Encoder := GetJSON(EncoderText);
  try
    if not (Encoder is TJSONObject) or
      (TJSONObject(Encoder).Integers['version'] <> csEncoderVersion) then
      raise Exception.Create('another version');
    FNetworkMD5 := TJSONObject(Encoder).Strings['network_md5'];
    FTarget := ReadEncoding(TJSONObject(Encoder).Objects['target']);
    FTargetDecimals := TJSONObject(Encoder).Objects['target'].Get('decimals', 0);
    Inputs := TJSONObject(Encoder).Arrays['inputs'];
    if Inputs.Count = 0 then raise Exception.Create('no inputs');
    SetLength(FInputs, Inputs.Count);
    for ColumnPos := 0 to Inputs.Count - 1 do
      FInputs[ColumnPos] := ReadEncoding(Inputs.Objects[ColumnPos]);
    PlaceInputs();
  finally
    Encoder.Free;
  end;
end;

function Standardised(Value: double; const Encoding: TWebUIColumnEncoding):
  TNeuralFloat;
begin
  Result := 0;
  if Encoding.Scale > 0 then
    Result := EnsureRange((Value - Encoding.Mean) / Encoding.Scale,
      -csMaxStandardised, csMaxStandardised);
end;

function FindColumn(const Table: TWebUIPredictTable; const Name: string): integer;
begin
  Result := High(Table.Columns);
  while (Result >= 0) and (Table.Columns[Result].Name <> Name) do Dec(Result);
end;

function TWebUIColumnPredictor.EncodeRows(const Table: TWebUIPredictTable;
  const RowPositions: TIntegerDynArray): TWebUIEncodedSamples;
var
  InputPos, SamplePos, ColumnPos, ValuePos: integer;
  ValueInputs: TStringList;   // value -> position, sorted
  Cell: string;
  Encoded: TWebUIEncodedCell;
begin
  Result := nil;
  SetLength(Result, Length(RowPositions));
  for SamplePos := 0 to High(Result) do
  begin
    SetLength(Result[SamplePos].Row, Length(FInputs));
    Cell := Table.Rows[RowPositions[SamplePos]][Table.Target];
    if Cell = '' then continue;
    if FTarget.ColumnType = wpcNumber then
      Result[SamplePos].Target := Standardised(CellNumber(Table,
        RowPositions[SamplePos], Table.Target), FTarget)
    else
      for ValuePos := 0 to High(FTarget.Values) do
        if FTarget.Values[ValuePos] = Cell then
          Result[SamplePos].Target := ValuePos;
  end;
  ValueInputs := TStringList.Create;
  try
    ValueInputs.CaseSensitive := true;
    ValueInputs.UseLocale := false;
    ValueInputs.Sorted := true;
    for InputPos := 0 to High(FInputs) do
    begin
      ColumnPos := FindColumn(Table, FInputs[InputPos].Name);
      ValueInputs.Clear();
      for ValuePos := 0 to High(FInputs[InputPos].Values) do
        ValueInputs.AddObject(FInputs[InputPos].Values[ValuePos],
          TObject(PtrUInt(ValuePos)));
      for SamplePos := 0 to High(Result) do
      begin
        Cell := Table.Rows[RowPositions[SamplePos]][ColumnPos];
        Encoded.InputPos := -1;
        Encoded.Value := 1;
        if Cell = '' then
        begin
          if FInputs[InputPos].HasMissing then
            Encoded.InputPos := MissingInput(FInputs[InputPos]);
        end
        else if FInputs[InputPos].ColumnType = wpcNumber then
        begin
          Encoded.InputPos := FInputs[InputPos].FirstInput;
          Encoded.Value := Standardised(CellNumber(Table,
            RowPositions[SamplePos], ColumnPos), FInputs[InputPos]);
        end
        else if ValueInputs.Find(Cell, ValuePos) then
          Encoded.InputPos := FInputs[InputPos].FirstInput +
            integer(PtrUInt(ValueInputs.Objects[ValuePos]))
        else if FInputs[InputPos].HasOther then
          Encoded.InputPos := FInputs[InputPos].FirstInput +
            Length(FInputs[InputPos].Values);
        Result[SamplePos].Row[InputPos] := Encoded;
      end;
    end;
  finally
    ValueInputs.Free;
  end;
end;

procedure TWebUIColumnPredictor.FillInput(const Row: TWebUIEncodedRow;
  Volume: TNNetVolume);
var
  Cell: TWebUIEncodedCell;
begin
  Volume.ReSize(InputCount, 1, 1);
  Volume.Fill(0);
  for Cell in Row do
    if Cell.InputPos >= 0 then Volume.FData[Cell.InputPos] := Cell.Value;
end;

function TWebUIColumnPredictor.Predict(const Row: TWebUIEncodedRow;
  out Confidence: double): string;
var
  ClassPos: integer;
  Value: double;
  Settings: TFormatSettings;
begin
  FillInput(Row, FInput);
  FNetwork.Compute(FInput);
  FNetwork.GetOutput(FOutput);
  // GetClass answers -1 for the one output of a number.
  ClassPos := Max(0, FOutput.GetClass());
  Confidence := FOutput.FData[ClassPos];
  if IsNan(Confidence) or IsInfinite(Confidence) then
    raise Exception.Create('the training did not lead to numbers');
  if FTarget.ColumnType = wpcCategory then Exit(FTarget.Values[ClassPos]);
  Value := Confidence * FTarget.Scale + FTarget.Mean;
  Confidence := 0;
  Settings := DefaultFormatSettings;
  Settings.DecimalSeparator := '.';
  Result := FloatToStrF(Value, ffFixed, 18, FTargetDecimals, Settings);
  // "-0.00"
  if (Result[1] = '-') and (Result.Trim(['-', '.', '0']) = '') then
    System.Delete(Result, 1, 1);
end;

{ TWebUIColumnFit }

procedure TWebUIColumnFit.LoadSample(const Sample: TWebUIEncodedSample;
  pInput, pOutput: TNNetVolume);
begin
  FPredictor.FillInput(Sample.Row, pInput);
  if FPredictor.Target.ColumnType = wpcNumber then
  begin
    pOutput.ReSize(1, 1, 1);
    pOutput.FData[0] := Sample.Target;
    exit;
  end;
  pOutput.ReSize(Length(FPredictor.Target.Values), 1, 1);
  // Its Tag is what the default loss reads.
  pOutput.SetClassForSoftMax(Round(Sample.Target));
  pOutput.Tag := Round(Sample.Target);
end;

procedure TWebUIColumnFit.GetTrainingSample(Idx, ThreadId: integer;
  pInput, pOutput: TNNetVolume);
var
  OrderPos: integer;
begin
  // The fit runs on one thread; Idx counts from 1 in a batch.
  OrderPos := (FCurrentStep - FEpochStartStep) * FBatchSize + Idx - 1;
  LoadSample(FTraining[FOrder[OrderPos]], pInput, pOutput);
end;

procedure TWebUIColumnFit.GetStoppingSample(Idx, ThreadId: integer;
  pInput, pOutput: TNNetVolume);
begin
  LoadSample(FStopping[Idx], pInput, pOutput);
end;

function TWebUIColumnFit.SquaredErrorLoss(ExpectedOutput,
  FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat;
begin
  Result := Sqr(ExpectedOutput.FData[0] - FoundOutput.FData[0]);
end;

procedure TWebUIColumnFit.ShuffleTraining(Epoch: integer);
begin
  FOrder := ShuffledPositions(Length(FTraining), csSeed + Epoch + 1);
  FEpochStartStep := FCurrentStep;
end;

procedure TWebUIColumnFit.FitPredictor(APredictor: TWebUIColumnPredictor;
  const ATraining, AStopping: TWebUIEncodedSamples);
begin
  FPredictor := APredictor;
  FTraining := ATraining;
  FStopping := AStopping;
  // Without a hit function the fit counts no validation row, so its
  // validation loss would stay 0.
  if FPredictor.Target.ColumnType = wpcNumber then
  begin
    LossFn := @SquaredErrorLoss;
    EnableRegressionComparison();
  end
  else
  begin
    EnableDefaultLoss();
    EnableClassComparison();
  end;
  FitLoading(FPredictor.Network, Length(FTraining), Length(FStopping), 0,
    Min(csBatchSize, Length(FTraining)), csMaxEpochs, @GetTrainingSample,
    @GetStoppingSample, nil);
end;

{ TWebUIColumnTrainingCallback }

constructor TWebUIColumnTrainingCallback.Create(AJob: TWebUIColumnTrainingJob);
begin
  inherited Create;
  FJob := AJob;
end;

procedure TWebUIColumnTrainingCallback.OnEpochBegin(Sender: TNeuralFitBase;
  Epoch: integer);
begin
  TWebUIColumnFit(Sender).ShuffleTraining(Epoch);
  // Raises on a Stop, which ends the fit; so does CheckCancelled below.
  FJob.ReportStep(Epoch / csMaxEpochs, Epoch + 1, csMaxEpochs,
    Format('Training round %d, at most %d', [Epoch + 1, csMaxEpochs]));
end;

procedure TWebUIColumnTrainingCallback.OnStepEnd(Sender: TNeuralFitBase;
  GlobalStep: integer);
begin
  FJob.CheckCancelled();
end;

{ TWebUIColumnPredictionJob }

function PredictColumnsJSON(const Table: TWebUIPredictTable): TJSONArray;
var
  Column: TWebUIPredictColumn;
begin
  Result := TJSONArray.Create;
  for Column in Table.Columns do
    Result.Add(TJSONObject.Create(['name', Column.Name, 'type',
      csWebUIPredictColumnTypeNames[Column.ColumnType]]));
end;

constructor TWebUIColumnPredictionJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUIPredictTable; ASettings: TJSONObject;
  AStepDelayMs: integer);
begin
  inherited Create(csWebUIColumnPredictionKind, WebUIJobTitle('Predict',
    ATable.Columns[ATable.Target].Name), AStore, ASettings,
    csWebUISavedTableExtension, AStepDelayMs);
  FTable := ATable;
  Settings.Add('columns', PredictColumnsJSON(FTable));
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
  Confidence: double;
begin
  ReportProgress(-1, 0, 0, 'Filling the empty cells');
  EmptyRows := TargetRows(FTable, false);
  Samples := FPredictor.EncodeRows(FTable, EmptyRows);
  Table := TJSONObject.Create(['version', csWebUISavedTableVersion, 'decimal',
    string(FTable.DecimalMark), 'columns', PredictColumnsJSON(FTable), 'target',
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
      FTable.Rows[RowPos][FTable.Target] := FPredictor.Predict(
        Samples[SamplePos].Row, Confidence);
      Filled.Add(RowPos);
      if FPredictor.Target.ColumnType = wpcNumber then
        FTable.Rows[RowPos][FTable.Target] := StringReplace(
          FTable.Rows[RowPos][FTable.Target], '.', FTable.DecimalMark, [])
      else Confidences.Add(RoundedNumberJSON(Confidence, 4));
    end;
    if FPredictor.Target.ColumnType = wpcNumber then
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

procedure TWebUIColumnTrainingJob.Train(const Training,
  Stopping: TWebUIEncodedSamples);
var
  Fit: TWebUIColumnFit;
  Optimizer: TNeuralOptimizerAdam;
  Callback: TWebUIColumnTrainingCallback;
  EarlyStopping: TNeuralFitEarlyStopping;
begin
  Optimizer := nil;
  Callback := nil;
  EarlyStopping := nil;
  Fit := TWebUIColumnFit.Create();
  try
    Optimizer := TNeuralOptimizerAdam.Create();
    Callback := TWebUIColumnTrainingCallback.Create(Self);
    EarlyStopping := TNeuralFitEarlyStopping.Create(csPatienceEpochs);
    Fit.HideMessages();
    Fit.Verbose := false;
    Fit.FileNameBase := CompanionTempName('fit');
    Fit.InitialLearningRate := csLearningRate;
    // A rate that changes makes the fit restart the optimizer at each epoch.
    Fit.LearningRateDecay := 0;
    Fit.AvgWeightEpochCount := 1;
    // More threads are no faster on so small a network, and one thread gives
    // the same table the same answers.
    Fit.MaxThreadNum := 1;
    Fit.SaveBest := SaveBestLoss;
    Fit.LoadBestAtEnd := true;
    Fit.TestBestAtEnd := false;
    Fit.TargetAccuracy := 2;
    Fit.Optimizer := Optimizer;
    Fit.AddCallback(Callback);
    Fit.AddCallback(EarlyStopping);
    try
      Fit.FitPredictor(FPredictor, Training, Stopping);
    finally
      DeleteFile(Fit.FileNameBase + '.nn');
      DeleteFile(Fit.FileNameBase + '.csv');
    end;
  finally
    Fit.Free;
    Optimizer.Free;
    Callback.Free;
    EarlyStopping.Free;
  end;
end;

procedure TWebUIColumnTrainingJob.Measure(const TrainingRows,
  HeldOutRows: TIntegerDynArray; Info: TJSONObject);
var
  Samples: TWebUIEncodedSamples;
  SamplePos, RowPos: integer;
  Expected, Baseline, Found: string;
  Numbers: array of double;
  Confidence, ExpectedNumber, BaselineNumber, FoundNumber: double;
  Score, BaselineScore, ScoreSum, BaselineSum, Mean, SquareSum: double;
  Advantages: array of double;
  IsNumber: boolean;
begin
  Baseline := '';
  IsNumber := FPredictor.Target.ColumnType = wpcNumber;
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
    Baseline := CountValues(FTable, FTable.Target, TrainingRows, 1)[0].Text;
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
  Mean := Sum(Advantages) / Length(Advantages);
  SquareSum := 0;
  for SamplePos := 0 to High(Advantages) do
    SquareSum := SquareSum + Sqr(Advantages[SamplePos] - Mean);
  Info.Add('kind', csWebUIPredictColumnTypeNames[FPredictor.Target.ColumnType]);
  Info.Add('score', TWebUIPlainNumber.Create(ScoreSum / Length(Samples)));
  Info.Add('baseline_score', TWebUIPlainNumber.Create(BaselineSum /
    Length(Samples)));
  Info.Add('baseline_value', Baseline);
  // More than two standard errors of the mean advantage.
  Info.Add('is_better', Mean > 2 * Sqrt(SquareSum / (Length(Samples) - 1) /
    Length(Samples)));
  Info.Add('held_out_rows', Length(HeldOutRows));
  Info.Add('training_rows', Length(TrainingRows));
  Info.Add('left_out_values', StringArrayJSON(FLeftOutValues));
end;

procedure TWebUIColumnTrainingJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Eligible, Order, TrainingRows, StoppingRows, HeldOutRows: TIntegerDynArray;
  RowPos, EligibleCount, PartCount: integer;
  StoredNetwork: string;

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
  Order := ShuffledPositions(EligibleCount, csSeed);
  PartCount := Round(EligibleCount * csHeldOutShare);
  HeldOutRows := PartOf(0, PartCount);
  StoppingRows := PartOf(PartCount, PartCount);
  TrainingRows := PartOf(2 * PartCount, EligibleCount - 2 * PartCount);
  FPredictor := TWebUIColumnPredictor.Create;
  FPredictor.LearnEncoding(FTable, TrainingRows, FClassValues);
  RestartRandSeed(csSeed);
  try
    FPredictor.BuildNetwork();
  finally
    // The next job on this thread must not get the numbers of this seed.
    Randomize();
  end;
  Train(FPredictor.EncodeRows(FTable, TrainingRows),
    FPredictor.EncodeRows(FTable, StoppingRows));
  CheckCancelled();
  // The stored network is the one that is measured and fills the table.
  StoredNetwork := FPredictor.NetworkText();
  FPredictor.LoadNetwork(StoredNetwork);
  Measure(TrainingRows, HeldOutRows, Info);
  AddCompanion(csNetworkCompanion, csNetworkExtension);
  SaveTextFile(CompanionTempName(csNetworkExtension), StoredNetwork);
  AddCompanion(csEncoderCompanion, csEncoderExtension);
  SaveTextFile(CompanionTempName(csEncoderExtension), FPredictor.EncoderText());
  FillAndSave(FileName, Info);
end;

{ TWebUIColumnFillJob }

constructor TWebUIColumnFillJob.Create(AStore: TWebUIOutputStore;
  const ATable: TWebUIPredictTable; APredictor: TWebUIColumnPredictor;
  PredictorItem: TJSONObject; AStepDelayMs: integer);
var
  PredictorName: string;
  SourceName: TJSONData;
begin
  PredictorName := PredictorItem.Get(csWebUINameByUserField, '');
  SourceName := PredictorItem.FindPath('settings.source.name');
  if (PredictorName = '') and (SourceName is TJSONString) then
    PredictorName := SourceName.AsString;
  inherited Create(AStore, ATable, TJSONObject.Create(['predictor',
    TJSONObject.Create(['id', PredictorItem.Get('id', ''), 'name',
    PredictorName])]), AStepDelayMs);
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
var
  Field: string;
  Value: TJSONData;
begin
  for Field in csPredictorInfoFields do
  begin
    Value := FPredictorInfo.Find(Field);
    if Value <> nil then Info.Add(Field, Value.Clone);
  end;
  ReportStep(-1, 0, 0, 'Filling the empty cells');
  FillAndSave(FileName, Info);
end;

{ TWebUIPredictColumnFeature }

constructor TWebUIPredictColumnFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create;
  FStore := AStore;
  FSubmitLock := TCriticalSection.Create;
  FBodySlots := TWebUIBodySlots.Create(csMaxBodies);
end;

destructor TWebUIPredictColumnFeature.Destroy;
begin
  FBodySlots.Free;
  FSubmitLock.Free;
  inherited Destroy;
end;

procedure TWebUIPredictColumnFeature.RegisterRoutes();
var
  Rule: TWebUIBodyRule;
begin
  Rule := WebUIJSONBodyRule();
  Rule.MaxBodyBytes := csWebUIPredictMaxBodyBytes;
  Rule.MaxBodyMs := csBodyTimeMs;
  Rule.TooLargeText := Format('The table is larger than %d MB. Leave out' +
    ' columns or rows, then try again.', [csWebUIPredictMaxBodyBytes div
    (1024 * 1024)]);
  Rule.Slots := FBodySlots;
  Rule.BusyText := 'Other tables are being sent right now. Try again in a moment.';
  Handler.AddRoute('GET', csWebUIPredictColumnPath, @HandleLimits);
  Handler.AddRoute('POST', csWebUIPredictColumnPath, @HandlePredict, Rule);
  Handler.AddRoute('POST', csWebUIPredictColumnPath + '/', @HandleFill, Rule);
end;

procedure TWebUIPredictColumnFeature.HandleLimits(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  SendJSONWithTime(AResponse, 200, 'limits', TJSONObject.Create([
    'min_rows', csWebUIPredictMinRows,
    'max_rows', csWebUIPredictMaxRows,
    'min_columns', csWebUIPredictMinColumns,
    'max_columns', csWebUIPredictMaxColumns,
    'max_cells', csWebUIPredictMaxCells,
    'max_cell_chars', csWebUIPredictMaxCellChars,
    'max_name_chars', csWebUIPredictMaxNameChars,
    'max_inputs', csWebUIPredictMaxInputs,
    'max_values', csWebUIPredictMaxValues,
    'min_value_rows', csWebUIPredictMinValueRows,
    'max_body_bytes', csWebUIPredictMaxBodyBytes]));
end;

// Reads "name" and "decimal" and refuses a field that is not one of Fields.
function CheckTableFields(RequestObject: TJSONObject;
  const Fields: array of string; var Table: TWebUIPredictTable;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  UnknownField, Mark: string;
  Node: TJSONData;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  UnknownField := FirstUnknownField(RequestObject, Fields);
  if UnknownField <> '' then
    Exit(WebUIRefuse(400, 'unknown_field', Format('"%s" is not a field of this' +
      ' request. Leave it out.', [UnknownField]), Status, ErrorCode, ErrorText));
  Node := FindRequestValue(RequestObject, 'name');
  if (Node <> nil) and not (Node is TJSONString) then
    Exit(WebUIRefuse(400, 'name_invalid', '"name" must be the name of the' +
      ' table''s file.', Status, ErrorCode, ErrorText));
  if Node <> nil then
    Table.SourceName := WebUIOneLineStart(Node.AsString,
      csWebUISavedTablePreviewBytes);
  Node := FindRequestValue(RequestObject, 'decimal');
  Mark := '.';
  if Node is TJSONString then Mark := Node.AsString;
  if ((Node <> nil) and not (Node is TJSONString)) or
    ((Mark <> '.') and (Mark <> ',')) then
    Exit(WebUIRefuse(400, 'decimal_invalid', '"decimal" must be "." or ",".',
      Status, ErrorCode, ErrorText));
  Table.DecimalMark := Mark[1];
  Result := true;
end;

// Adds a column named NameNode to Table; '' or what to correct.
function AddColumnProblem(NameNode: TJSONData;
  AColumnType: TWebUIPredictColumnType; var Table: TWebUIPredictTable): string;
var
  Column: TWebUIPredictColumn;
  ColumnNumber: integer;
begin
  ColumnNumber := Length(Table.Columns) + 1;
  Column.Name := '';
  Column.ColumnType := AColumnType;
  if NameNode is TJSONString then Column.Name := Trim(NameNode.AsString);
  if Column.Name = '' then
    Exit(Format('Column %d has no name. Give it one.', [ColumnNumber]));
  if not IsWebUIDisplayText(Column.Name, csWebUIPredictMaxNameChars) then
    Exit(Format('The name of column %d is longer than %d characters or has a' +
      ' line break, a control character or a text-direction mark. Give it' +
      ' another name.', [ColumnNumber, csWebUIPredictMaxNameChars]));
  if FindColumn(Table, Column.Name) >= 0 then
    Exit(Format('Two columns have the name "%s". Give each column its own name.',
      [Column.Name]));
  Insert(Column, Table.Columns, Length(Table.Columns));
  Result := '';
end;

function IsColumnCount(Node: TJSONData; Minimum: integer): boolean;
begin
  Result := (Node is TJSONArray) and (Node.Count >= Minimum) and
    (Node.Count <= csWebUIPredictMaxColumns);
end;

// Reads "columns" of a training request; '' or what to correct.
function ColumnsProblem(Node: TJSONData; var Table: TWebUIPredictTable): string;
var
  ColumnObject: TJSONObject;
  TypeNode: TJSONData;
  ColumnPos, TypePos: integer;
  UnknownField: string;
begin
  if not IsColumnCount(Node, csWebUIPredictMinColumns) then
    Exit(Format('A table needs %d to %d columns.', [csWebUIPredictMinColumns,
      csWebUIPredictMaxColumns]));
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
      TypePos := IndexStr(TypeNode.AsString, csWebUIPredictColumnTypeNames);
    if TypePos < 0 then
      Exit(Format('The "type" of column %d must be "number", "category" or' +
        ' "ignore".', [ColumnPos + 1]));
    Result := AddColumnProblem(FindRequestValue(ColumnObject, 'name'),
      TWebUIPredictColumnType(TypePos), Table);
    if Result <> '' then exit;
  end;
  Result := '';
end;

// Reads "rows" with a trimmed cell for each of the first ColumnCount columns
// and an empty one for the others; false with the refusal.
function CheckRows(Node: TJSONData; ColumnCount: integer;
  var Table: TWebUIPredictTable; out Status: integer;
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
    (Node.Count > csWebUIPredictMaxRows) then
    Exit(RefuseRows(Format('A table needs 1 to %d rows.',
      [csWebUIPredictMaxRows])));
  if Node.Count * ColumnCount > csWebUIPredictMaxCells then
    Exit(RefuseRows(Format('The table has %d cells; the limit is %d. Leave out' +
      ' columns or rows.', [Node.Count * ColumnCount, csWebUIPredictMaxCells])));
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
      if (Length(Cell) > csWebUIPredictMaxCellChars) and
        (CodePointCount(Cell) > csWebUIPredictMaxCellChars) then
        Exit(RefuseRows(Format('Row %d, column "%s": the cell is longer than %d' +
          ' characters. Shorten it, or leave out the column.', [RowPos + 1,
          Table.Columns[ColumnPos].Name, csWebUIPredictMaxCellChars])));
      if (Table.Columns[ColumnPos].ColumnType = wpcNumber) and (Cell <> '') and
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

// Whether the target can be learned: enough rows and values. ClassValues and
// LeftOutValues are those of a category target.
function CheckTargetCells(const Table: TWebUIPredictTable; out ClassValues,
  LeftOutValues: TStringArray; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Filled: TIntegerDynArray;
  Value: TValueCount;
  Values: TValueCounts;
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
  Values := CountValues(Table, Table.Target, Filled, csWebUIPredictMaxValues + 1);
  if RowCount >= csWebUIPredictMinRows then
  begin
    IsSame := Length(Values) < 2;
    // "1" and "1.0" are one number.
    if not IsSame and (Table.Columns[Table.Target].ColumnType = wpcNumber) then
    begin
      IsSame := true;
      for RowPos in Filled do
        IsSame := IsSame and (CellNumber(Table, RowPos, Table.Target) =
          CellNumber(Table, Filled[0], Table.Target));
    end;
    if IsSame then
      Exit(RefuseTarget(Format('Every row has the same value in the column' +
        ' "%s", so there is nothing to predict. Choose another column.', [Name])));
    if Table.Columns[Table.Target].ColumnType = wpcCategory then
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

// The most inputs the network of Table can need.
function MaxInputCount(const Table: TWebUIPredictTable): integer;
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
    if ColumnPos = Table.Target then continue;
    if Table.Columns[ColumnPos].ColumnType = wpcNumber then Inc(Result, 2)
    else if Table.Columns[ColumnPos].ColumnType = wpcCategory then
      Inc(Result, Length(CountValues(Table, ColumnPos, AllRows,
        csMaxCategoryInputs)) + 2);
  end;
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
  if not CheckTableFields(RequestObject, csTrainingFields, Table, Status,
    ErrorCode, ErrorText) then exit;
  Problem := ColumnsProblem(FindRequestValue(RequestObject, 'columns'), Table);
  if Problem <> '' then
  begin
    WebUIRefuse(400, csColumnsInvalid, Problem, Status, ErrorCode, ErrorText);
    exit;
  end;
  Node := FindRequestValue(RequestObject, 'target');
  if not IsWebUINumberIn(Node, 0, High(Table.Columns), true) or
    (Table.Columns[Node.AsInteger].ColumnType = wpcIgnore) then
  begin
    WebUIRefuse(400, csTargetInvalid, Format('"target" must be the position, 0' +
      ' to %d, of a column of the type "number" or "category".',
      [High(Table.Columns)]), Status, ErrorCode, ErrorText);
    exit;
  end;
  Table.Target := Node.AsInteger;
  if not CheckRows(FindRequestValue(RequestObject, 'rows'),
    Length(Table.Columns), Table, Status, ErrorCode, ErrorText) or
    not CheckTargetCells(Table, ClassValues, LeftOutValues, Status, ErrorCode,
    ErrorText) then exit;
  InputCount := MaxInputCount(Table);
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

function TWebUIPredictColumnFeature.CreateFillJob(const Id: string;
  RequestObject: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): TWebUIJob;
var
  Item: TJSONObject;
  Predictor: TWebUIColumnPredictor;
  Table: TWebUIPredictTable;
  Columns: TJSONData;
  Column: TWebUIPredictColumn;
  Encoding: TWebUIColumnEncoding;
  ColumnPos, SentColumnCount: integer;
  Problem: string;
  MissingNames: TStringArray;

  procedure ReadPredictor();
  begin
    if (Item.Find(csNetworkCompanion + '_url') = nil) or
      (Item.Find(csEncoderCompanion + '_url') = nil) or
      not (Item.Find('info') is TJSONObject) then exit;
    try
      Predictor := TWebUIColumnPredictor.CreateFromText(ReadFileBytes(
        FStore.ItemFileName(csWebUIColumnPredictionKind, Id, csEncoderExtension)));
      Predictor.LoadNetwork(ReadFileBytes(FStore.ItemFileName(
        csWebUIColumnPredictionKind, Id, csNetworkExtension)));
    except
      // Deleted meanwhile, or damaged.
      on E: Exception do FreeAndNil(Predictor);
    end;
  end;

begin
  Result := nil;
  Predictor := nil;
  Item := FStore.ItemJSON(csWebUIColumnPredictionKind, Id);
  if Item = nil then
  begin
    RefuseUnknownOutput(Status, ErrorCode, ErrorText);
    exit;
  end;
  try
    ReadPredictor();
    if Predictor = nil then
    begin
      WebUIRefuse(409, 'predictor_missing', 'This result has no predictor that' +
        ' can be used again. Open the result it was made with, or train a new' +
        ' one.', Status, ErrorCode, ErrorText);
      exit;
    end;
    Table := Default(TWebUIPredictTable);
    if not CheckTableFields(RequestObject, csFillFields, Table, Status,
      ErrorCode, ErrorText) then exit;
    Columns := FindRequestValue(RequestObject, 'columns');
    Problem := '';
    if not IsColumnCount(Columns, 1) then
      Problem := Format('A table needs 1 to %d columns.',
        [csWebUIPredictMaxColumns])
    else
      for ColumnPos := 0 to Columns.Count - 1 do
        if Problem = '' then
          Problem := AddColumnProblem(Columns.Items[ColumnPos], wpcIgnore, Table);
    if Problem <> '' then
    begin
      WebUIRefuse(400, csColumnsInvalid, Problem, Status, ErrorCode, ErrorText);
      exit;
    end;
    SentColumnCount := Length(Table.Columns);
    MissingNames := nil;
    for Encoding in Predictor.FInputs do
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
    if not CheckRows(FindRequestValue(RequestObject, 'rows'), SentColumnCount,
      Table, Status, ErrorCode, ErrorText) then exit;
    Result := TWebUIColumnFillJob.Create(FStore, Table, Predictor, Item,
      Handler.Options.TestStepDelayMs);
    Predictor := nil;
  finally
    Predictor.Free;
    Item.Free;
  end;
end;

procedure TWebUIPredictColumnFeature.SubmitAndAnswer(
  AResponse: TFPHTTPConnectionResponse; Job: TWebUIJob; Status: integer;
  const ErrorCode, ErrorText: string);
var
  JobId: integer;
  Snapshot: TJSONObject;
begin
  if Job = nil then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  JobId := 0;
  FSubmitLock.Enter;
  try
    if Handler.JobSystem.Jobs.ActiveCount(csWebUIColumnPredictionKind) <
      csWebUIMaxActivePredictJobs then
      JobId := Handler.JobSystem.Submit(Job)
    else Job.Release();
  finally
    FSubmitLock.Leave;
  end;
  if JobId = 0 then
  begin
    SendError(AResponse, 429, 'Another column is being predicted or waiting.' +
      ' Wait until it is done, or stop it, then try again.', 'predict_jobs_busy');
    exit;
  end;
  Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
    SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create())
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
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

end.
