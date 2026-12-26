unit uwebuismallnetworks;

(*
uwebuismallnetworks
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

// uwebuismallnetworks -- what Predict a Column and Forecast a Column share: a
// small network that a compute job trains on the numbers of a user's table.
//   ParsePredictNumber ... FormatTableNumber  the number texts of a table;
//   TWebUISmallNetworkFit      the fit, on samples a subclass loads;
//   TWebUISmallNetworkJob      an output job that trains a network with it;
//   TWebUISmallNetworkFeature  the body rule and the submit of their routes,
//                              and of those of Find Duplicates and
//                              Match Two Tables.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, Types, fpjson, fphttpserver, neuralvolume,
  neuralnetwork, neuralfit, uwebuihttp, uwebuijobs, uwebuioutputs;

const
  // The largest number of a table, and its negative the smallest.
  csWebUIMaxTableNumber = 1e30;
  // The same table gives the same order of its samples and first weights.
  csWebUISmallNetworkSeed = 20261225;

type
  // Each epoch takes every training sample once, on one thread.
  // Coded by Claude (AI).
  TWebUISmallNetworkFit = class(TNeuralDataLoadingFit)
  private
    FOrder: TIntegerDynArray;
    FEpochStartStep: integer;
    procedure GetTrainingSample(Idx, ThreadId: integer;
      pInput, pOutput: TNNetVolume);
    procedure GetStoppingSample(Idx, ThreadId: integer;
      pInput, pOutput: TNNetVolume);
    function MeanSquaredErrorLoss(ExpectedOutput, FoundOutput: TNNetVolume;
      ThreadId: integer): TNeuralFloat;
  protected
    // SamplePos counts from 0.
    procedure LoadTrainingSample(SamplePos: integer;
      pInput, pOutput: TNNetVolume); virtual; abstract;
    procedure LoadStoppingSample(SamplePos: integer;
      pInput, pOutput: TNNetVolume); virtual; abstract;
    // For number outputs: the loss is the mean over the outputs.
    procedure EnableSquaredError();
  public
    procedure ShuffleTraining(Epoch, TrainingCount: integer);
    procedure FitNetwork(Network: TNNet; TrainingCount, StoppingCount,
      MaxEpochs: integer);
  end;

  TWebUISmallNetworkJob = class(TWebUIOutputJob)
  protected
    // Calls BuildNetwork so that its first weights are always the same.
    procedure BuildWithFixedSeed(BuildNetwork: TThreadMethod);
    // Trains Network, reports each round and leaves it with the weights that
    // did best on the stopping samples. Frees Fit. A Stop raises.
    procedure Train(Fit: TWebUISmallNetworkFit; Network: TNNet;
      TrainingCount, StoppingCount, MaxEpochs: integer);
  end;

  // The base of the routes that take a table and submit a job of one kind, of
  // which one may be active. The store is not owned.
  TWebUISmallNetworkFeature = class(TWebUIFeature)
  private
    FJobKind, FBusyCode, FBusyText: string;
    FSubmitLock: TCriticalSection;   // counts the active jobs and adds one
    FBodySlots: TWebUIBodySlots;
  protected
    FStore: TWebUIOutputStore;
    // Advice: how to make the table smaller, as the start of a sentence, like
    // Subject, which says what is too large.
    function TableBodyRule(MaxBodyBytes: integer; const Advice: string;
      const Subject: string = 'The table is'): TWebUIBodyRule;
    // Submits Job unless another one is active, and answers; nil: sends the refusal.
    procedure SubmitAndAnswer(AResponse: TFPHTTPConnectionResponse;
      Job: TWebUIJob; Status: integer; const ErrorCode, ErrorText: string);
  public
    constructor Create(AStore: TWebUIOutputStore; const AJobKind, ABusyCode,
      ABusyText: string);
    destructor Destroy; override;
  end;

// Reads an optional sign, digits with at most one DecimalMark, and an optional
// exponent; false for any other text and beyond +-1e30.
function ParsePredictNumber(const Text: string; DecimalMark: char;
  out Value: double): boolean;
// The digits after the decimal mark of a number text; its exponent moves it.
function DecimalsOf(const Text: string; DecimalMark: char): integer;
// ColumnDecimals, but no more than 6 digits of numbers that spread by Scale.
function LimitedDecimals(ColumnDecimals: integer; Scale: double): integer;
// Value with Decimals digits after DecimalMark; never "-0".
function FormatTableNumber(Value: double; Decimals: integer;
  DecimalMark: char): string;
// Reads "name" and "decimal" of a request with a table and refuses a field that
// is not one of Fields.
function CheckTableFields(RequestObject: TJSONObject;
  const Fields: array of string; out SourceName: string;
  out DecimalMark: char; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;

implementation

uses
  Math, neuralchathttp, uwebuidatasets, uwebuisavedtables;

const
  csLearningRate = 0.001;
  csBatchSize = 32;
  csPatienceEpochs = 15;
  csMaxDecimals = 15;
  csBodyTimeMs = 120 * 1000;
  csMaxBodies = 2;

type
  // Reports the epochs of the fit and ends it when the job is stopped.
  TWebUISmallNetworkCallback = class(TNeuralFitCallback)
  private
    FJob: TWebUISmallNetworkJob;
    FTrainingCount, FMaxEpochs: integer;
  public
    constructor Create(AJob: TWebUISmallNetworkJob; ATrainingCount,
      AMaxEpochs: integer);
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
  Result := (ErrorPos = 0) and (Abs(Parsed) <= csWebUIMaxTableNumber);
  if Result then Value := Parsed;
end;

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

function LimitedDecimals(ColumnDecimals: integer; Scale: double): integer;
begin
  Result := ColumnDecimals;
  if Scale > 0 then Result := Min(Result, 5 - Floor(Log10(Scale)));
  Result := EnsureRange(Result, 0, csMaxDecimals);
end;

function FormatTableNumber(Value: double; Decimals: integer;
  DecimalMark: char): string;
var
  Settings: TFormatSettings;
begin
  Settings := DefaultFormatSettings;
  Settings.DecimalSeparator := DecimalMark;
  Result := FloatToStrF(Value, ffFixed, 18, Decimals, Settings);
  // "-0.00"
  if (Result[1] = '-') and (Result.Trim(['-', DecimalMark, '0']) = '') then
    System.Delete(Result, 1, 1);
end;

function CheckTableFields(RequestObject: TJSONObject;
  const Fields: array of string; out SourceName: string;
  out DecimalMark: char; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  UnknownField, Mark: string;
  Node: TJSONData;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  SourceName := '';
  DecimalMark := '.';
  UnknownField := FirstUnknownField(RequestObject, Fields);
  if UnknownField <> '' then
    Exit(WebUIRefuse(400, 'unknown_field', Format('"%s" is not a field of this' +
      ' request. Leave it out.', [UnknownField]), Status, ErrorCode, ErrorText));
  Node := FindRequestValue(RequestObject, 'name');
  if (Node <> nil) and not (Node is TJSONString) then
    Exit(WebUIRefuse(400, 'name_invalid', '"name" must be the name of the' +
      ' table''s file.', Status, ErrorCode, ErrorText));
  if Node <> nil then
    SourceName := WebUIOneLineStart(Node.AsString,
      csWebUISavedTablePreviewBytes);
  Node := FindRequestValue(RequestObject, 'decimal');
  Mark := '.';
  if Node is TJSONString then Mark := Node.AsString;
  if ((Node <> nil) and not (Node is TJSONString)) or
    ((Mark <> '.') and (Mark <> ',')) then
    Exit(WebUIRefuse(400, 'decimal_invalid', '"decimal" must be "." or ",".',
      Status, ErrorCode, ErrorText));
  DecimalMark := Mark[1];
  Result := true;
end;

{ TWebUISmallNetworkFit }

procedure TWebUISmallNetworkFit.GetTrainingSample(Idx, ThreadId: integer;
  pInput, pOutput: TNNetVolume);
var
  OrderPos: integer;
begin
  // The fit runs on one thread; Idx counts from 1 in a batch.
  OrderPos := (FCurrentStep - FEpochStartStep) * FBatchSize + Idx - 1;
  LoadTrainingSample(FOrder[OrderPos], pInput, pOutput);
end;

procedure TWebUISmallNetworkFit.GetStoppingSample(Idx, ThreadId: integer;
  pInput, pOutput: TNNetVolume);
begin
  LoadStoppingSample(Idx, pInput, pOutput);
end;

function TWebUISmallNetworkFit.MeanSquaredErrorLoss(ExpectedOutput,
  FoundOutput: TNNetVolume; ThreadId: integer): TNeuralFloat;
var
  OutputPos: integer;
begin
  Result := 0;
  for OutputPos := 0 to ExpectedOutput.Size - 1 do
    Result := Result + Sqr(ExpectedOutput.FData[OutputPos] -
      FoundOutput.FData[OutputPos]);
  Result := Result / ExpectedOutput.Size;
end;

procedure TWebUISmallNetworkFit.EnableSquaredError();
begin
  LossFn := @MeanSquaredErrorLoss;
  // Without a hit function the fit counts no validation row, so its
  // validation loss would stay 0.
  EnableRegressionComparison();
end;

procedure TWebUISmallNetworkFit.ShuffleTraining(Epoch, TrainingCount: integer);
begin
  FOrder := ShuffledPositions(TrainingCount, csWebUISmallNetworkSeed + Epoch + 1);
  FEpochStartStep := FCurrentStep;
end;

procedure TWebUISmallNetworkFit.FitNetwork(Network: TNNet; TrainingCount,
  StoppingCount, MaxEpochs: integer);
begin
  FitLoading(Network, TrainingCount, StoppingCount, 0, Min(csBatchSize,
    TrainingCount), MaxEpochs, @GetTrainingSample, @GetStoppingSample, nil);
end;

{ TWebUISmallNetworkCallback }

constructor TWebUISmallNetworkCallback.Create(AJob: TWebUISmallNetworkJob;
  ATrainingCount, AMaxEpochs: integer);
begin
  inherited Create;
  FJob := AJob;
  FTrainingCount := ATrainingCount;
  FMaxEpochs := AMaxEpochs;
end;

procedure TWebUISmallNetworkCallback.OnEpochBegin(Sender: TNeuralFitBase;
  Epoch: integer);
begin
  TWebUISmallNetworkFit(Sender).ShuffleTraining(Epoch, FTrainingCount);
  // Raises on a Stop, which ends the fit; so does CheckCancelled below.
  FJob.ReportStep(Epoch / FMaxEpochs, Epoch + 1, FMaxEpochs,
    Format('Training round %d, at most %d', [Epoch + 1, FMaxEpochs]));
end;

procedure TWebUISmallNetworkCallback.OnStepEnd(Sender: TNeuralFitBase;
  GlobalStep: integer);
begin
  FJob.CheckCancelled();
end;

{ TWebUISmallNetworkJob }

procedure TWebUISmallNetworkJob.BuildWithFixedSeed(BuildNetwork: TThreadMethod);
begin
  RestartRandSeed(csWebUISmallNetworkSeed);
  try
    BuildNetwork();
  finally
    // The next job on this thread must not get the numbers of this seed.
    Randomize();
  end;
end;

procedure TWebUISmallNetworkJob.Train(Fit: TWebUISmallNetworkFit;
  Network: TNNet; TrainingCount, StoppingCount, MaxEpochs: integer);
var
  Optimizer: TNeuralOptimizerAdam;
  Callback: TWebUISmallNetworkCallback;
  EarlyStopping: TNeuralFitEarlyStopping;
begin
  Optimizer := nil;
  Callback := nil;
  EarlyStopping := nil;
  try
    Optimizer := TNeuralOptimizerAdam.Create();
    Callback := TWebUISmallNetworkCallback.Create(Self, TrainingCount, MaxEpochs);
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
      Fit.FitNetwork(Network, TrainingCount, StoppingCount, MaxEpochs);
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

{ TWebUISmallNetworkFeature }

constructor TWebUISmallNetworkFeature.Create(AStore: TWebUIOutputStore;
  const AJobKind, ABusyCode, ABusyText: string);
begin
  inherited Create;
  FStore := AStore;
  FJobKind := AJobKind;
  FBusyCode := ABusyCode;
  FBusyText := ABusyText;
  FSubmitLock := TCriticalSection.Create;
  FBodySlots := TWebUIBodySlots.Create(csMaxBodies);
end;

destructor TWebUISmallNetworkFeature.Destroy;
begin
  FBodySlots.Free;
  FSubmitLock.Free;
  inherited Destroy;
end;

function TWebUISmallNetworkFeature.TableBodyRule(MaxBodyBytes: integer;
  const Advice, Subject: string): TWebUIBodyRule;
begin
  Result := WebUIJSONBodyRule();
  Result.MaxBodyBytes := MaxBodyBytes;
  Result.MaxBodyMs := csBodyTimeMs;
  Result.TooLargeText := Format('%s larger than %d MB. %s, then try again.',
    [Subject, MaxBodyBytes div (1024 * 1024), Advice]);
  Result.Slots := FBodySlots;
  Result.BusyText := 'Other tables are being sent right now. Try again in a' +
    ' moment.';
end;

procedure TWebUISmallNetworkFeature.SubmitAndAnswer(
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
    if Handler.JobSystem.Jobs.ActiveCount(FJobKind) = 0 then
      JobId := Handler.JobSystem.Submit(Job)
    else Job.Release();
  finally
    FSubmitLock.Leave;
  end;
  if JobId = 0 then
  begin
    SendError(AResponse, 429, FBusyText, FBusyCode);
    exit;
  end;
  Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
    SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create())
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

end.
