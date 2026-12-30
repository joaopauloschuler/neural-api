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

// uwebuismallnetworks -- what Predict a Column, Forecast a Column, Label Texts from
// Examples and Find Unusual Rows share: a small network that a compute job trains
// on a user's table.
//   ParsePredictNumber ... FormatTableNumber  the number texts of a table;
//   TWebUIStoredPredictor      a network that an output keeps for later use;
//   TWebUISmallNetworkFit      the fit, on samples a subclass loads;
//   TWebUISmallNetworkJob      an output job that trains a network with it;
//   TWebUISmallNetworkFeature  the body rule and the submit of their routes,
//                              and of those of Find Duplicates, Match Two
//                              Tables, Put Tables Together, Group Rows, Totals of
//                              a Table, Find Similar Photos, Make an Animated GIF,
//                              Search by Meaning and Find Photos by Words.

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
  // A small network and its encoder: what its inputs and answers mean, which a
  // subclass keeps. Both are stored as texts.
  // Coded by Claude (AI).
  TWebUIStoredPredictor = class(TObject)
  private
    FNetwork: TNNet;
    // A new FNetwork; without IsTrainable its weights stay 0 and Random, which
    // the compute lane owns, is not used.
    procedure MakeNetwork(IsTrainable: boolean);
  protected
    FNetworkMD5: string;                   // of the text of FNetwork; '': new
    FInput, FOutput: TNNetVolume;          // of ComputeAnswer
    procedure AddLayer(Layer: TNNetLayer; IsTrainable: boolean);
    // Adds every layer with AddLayer.
    procedure AddLayers(IsTrainable: boolean); virtual; abstract;
    // Reads what EncoderText gave; raises when damaged.
    procedure ReadEncoder(const Text: string); virtual; abstract;
    // Computes FOutput from FInput and returns the position of its largest
    // value; raises when that is not a number.
    function ComputeAnswer(): integer;
  public
    constructor Create;
    // From the text EncoderText gave, without a network; raises when damaged.
    constructor CreateFromText(const Text: string);
    destructor Destroy; override;
    // A new network for the encoder.
    procedure BuildNetwork();
    // Raises when the text is not the one the encoder was stored with.
    procedure LoadNetwork(const NetworkText: string);
    // Names the network by its MD5, so it comes after LoadNetwork.
    function EncoderText(): string; virtual; abstract;
    function NetworkText(): string;
    property Network: TNNet read FNetwork;
  end;
  TWebUIStoredPredictorClass = class of TWebUIStoredPredictor;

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
    // For classes, whose samples come from SetClassOutput.
    procedure EnableClasses();
    procedure SetClassOutput(ClassPos, ClassCount: integer; pOutput: TNNetVolume);
  public
    procedure ShuffleTraining(Epoch, TrainingCount: integer);
    procedure FitNetwork(Network: TNNet; TrainingCount, StoppingCount,
      MaxEpochs: integer);
  end;

  TWebUISmallNetworkJob = class(TWebUIOutputJob)
  protected
    // Calls BuildNetwork so that its first weights are always the same.
    procedure BuildWithFixedSeed(BuildNetwork: TThreadMethod);
    // Leaves the best weights on the stopping samples and ends when 15 epochs gain
    // at most LeastGain; without such samples, the last of MaxEpochs. Frees Fit.
    procedure Train(Fit: TWebUISmallNetworkFit; Network: TNNet;
      TrainingCount, StoppingCount, MaxEpochs: integer; LeastGain: double = 0;
      PartPos: integer = 0; PartCount: integer = 1);   // which network of the job
    // Writes the network and the encoder as companions of the output. Predictor
    // then has the network of the stored text.
    procedure StorePredictor(Predictor: TWebUIStoredPredictor);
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
    // Reads output Id of the job kind and the predictor StorePredictor stored
    // with it; false with the refusal, else the caller owns both.
    function ReadStoredPredictor(const Id: string;
      PredictorClass: TWebUIStoredPredictorClass; out Item: TJSONObject;
      out Predictor: TWebUIStoredPredictor; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
  public
    constructor Create(AStore: TWebUIOutputStore; const AJobKind, ABusyCode,
      ABusyText: string);
    destructor Destroy; override;
  end;

// Reads an optional sign, digits with at most one DecimalMark, and either an
// exponent or thousands separators (1,234.5); false for others and beyond +-1e30.
function ParsePredictNumber(const Text: string; DecimalMark: char;
  out Value: double): boolean;
// The digits after the decimal mark of a number text; its exponent moves it.
function DecimalsOf(const Text: string; DecimalMark: char): integer;
// ColumnDecimals, but no more than 6 digits of numbers that spread by Scale.
function LimitedDecimals(ColumnDecimals: integer; Scale: double): integer;
// Value with Decimals digits after DecimalMark; never "-0".
function FormatTableNumber(Value: double; Decimals: integer;
  DecimalMark: char): string;
// The next number of a private generator, from 0 to below 1; DrawCount starts at
// 0. Not Random: the threads of other requests draw from it too.
function NextFraction(var DrawCount: UInt64): double;
// Reads "name" and "decimal" of a request with a table and refuses a field that
// is not one of Fields.
function CheckTableFields(RequestObject: TJSONObject;
  const Fields: array of string; out SourceName: string;
  out DecimalMark: char; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// Adds the quality of a predictor to Info. The scores are means over the held-out
// rows; Advantages: of each row, positive when the predictor beats the baseline.
procedure AddPredictorQuality(Info: TJSONObject; const AnswerKind: string;
  Score, BaselineScore: double; const BaselineValue: string;
  const Advantages: array of double; TrainingCount: integer;
  const LeftOutValues: TStringArray);
// Copies the quality fields of a predictor's info.
procedure CopyPredictorQuality(PredictorInfo, Info: TJSONObject);
// {id, name} of the output a predictor is from, for "predictor" of the settings.
function PredictorSettingJSON(PredictorItem: TJSONObject): TJSONObject;
// The refusal of an output without a predictor that works.
procedure RefuseMissingPredictor(out Status: integer;
  out ErrorCode, ErrorText: string);

implementation

uses
  Math, md5, neuralchathttp, uwebuidatasets, uwebuisavedtables;

const
  csLearningRate = 0.001;
  csBatchSize = 32;
  csPatienceEpochs = 15;
  csMaxDecimals = 15;
  // Also the no-break space, its narrow form, the thin space and U+2019.
  csThousandsSeparators: array[0..7] of string = (',', '.', ' ', '''',
    #$C2#$A0, #$E2#$80#$AF, #$E2#$80#$89, #$E2#$80#$99);
  csBodyTimeMs = 120 * 1000;
  csMaxBodies = 2;
  csNetworkCompanion = 'network';
  csNetworkExtension = 'nn';
  csEncoderCompanion = 'encoder';
  csEncoderExtension = 'encoder.json';
  // What a filled table takes over from the info of its predictor.
  csPredictorInfoFields: array[0..8] of string = ('kind', 'score',
    'baseline_score', 'baseline_value', 'is_better', 'held_out_rows',
    'held_out_repeated_rows', 'training_rows', 'left_out_values');

type
  // Reports the epochs of the fit and ends it when the job is stopped.
  TWebUISmallNetworkCallback = class(TNeuralFitCallback)
  private
    FJob: TWebUISmallNetworkJob;
    FTrainingCount, FMaxEpochs, FPartPos, FPartCount: integer;
  public
    constructor Create(AJob: TWebUISmallNetworkJob; ATrainingCount,
      AMaxEpochs, APartPos, APartCount: integer);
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

  // The thousands separator at CharPos, or ''.
  function SeparatorHere(): string;
  begin
    if (CharPos <= Length(Plain)) and
      not (Plain[CharPos] in [DecimalMark, 'e', 'E']) then
      for Result in csThousandsSeparators do
        if Copy(Plain, CharPos, Length(Result)) = Result then exit;
    Result := '';
  end;

  // Takes the thousands separators after CharPos out of Plain; false when the
  // digits between them are not groups of three.
  function RemoveSeparators(): boolean;
  var
    StartPos, FirstCount: integer;
    Separator: string;
  begin
    StartPos := CharPos;
    FirstCount := CountDigits();
    Separator := SeparatorHere();
    Result := Separator = '';
    if not Result then
    begin
      if not (FirstCount in [1..3]) or (Plain[StartPos] = '0') then exit;
      repeat
        Delete(Plain, CharPos, Length(Separator));
        if CountDigits() <> 3 then exit;
      until SeparatorHere() <> Separator;
      // Only a decimal mark with digits may follow, no exponent.
      Result := (CharPos > Length(Plain)) or ((Plain[CharPos] = DecimalMark) and
        (CharPos < Length(Plain)) and (Pos('e', LowerCase(Plain)) = 0));
    end;
    CharPos := StartPos;
  end;

begin
  Value := 0;
  Plain := Text;
  CharPos := 1;
  SkipOneOf(['+', '-']);
  if not RemoveSeparators() then Exit(false);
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

function NextFraction(var DrawCount: UInt64): double;
begin
  Inc(DrawCount);
  Result := (SplitMix64(SplitMix64(csWebUISmallNetworkSeed) xor DrawCount)
    shr 11) / (UInt64(1) shl 53);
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

procedure AddPredictorQuality(Info: TJSONObject; const AnswerKind: string;
  Score, BaselineScore: double; const BaselineValue: string;
  const Advantages: array of double; TrainingCount: integer;
  const LeftOutValues: TStringArray);
var
  Advantage, Mean, SquareSum: double;
  RowCount: integer;
begin
  RowCount := Length(Advantages);
  Mean := Sum(Advantages) / RowCount;
  SquareSum := 0;
  for Advantage in Advantages do SquareSum := SquareSum + Sqr(Advantage - Mean);
  Info.Add('kind', AnswerKind);
  Info.Add('score', TWebUIPlainNumber.Create(Score));
  Info.Add('baseline_score', TWebUIPlainNumber.Create(BaselineScore));
  Info.Add('baseline_value', BaselineValue);
  // More than two standard errors of the mean advantage.
  Info.Add('is_better', Mean > 2 * Sqrt(SquareSum / (RowCount - 1) / RowCount));
  Info.Add('held_out_rows', RowCount);
  Info.Add('training_rows', TrainingCount);
  Info.Add('left_out_values', StringArrayJSON(LeftOutValues));
end;

procedure CopyPredictorQuality(PredictorInfo, Info: TJSONObject);
var
  Field: string;
  Value: TJSONData;
begin
  for Field in csPredictorInfoFields do
  begin
    Value := PredictorInfo.Find(Field);
    if Value <> nil then Info.Add(Field, Value.Clone);
  end;
end;

function PredictorSettingJSON(PredictorItem: TJSONObject): TJSONObject;
var
  PredictorName: string;
  SourceName: TJSONData;
begin
  PredictorName := PredictorItem.Get(csWebUINameByUserField, '');
  SourceName := PredictorItem.FindPath('settings.source.name');
  if (PredictorName = '') and (SourceName is TJSONString) then
    PredictorName := SourceName.AsString;
  Result := TJSONObject.Create(['id', PredictorItem.Get('id', ''), 'name',
    PredictorName]);
end;

procedure RefuseMissingPredictor(out Status: integer;
  out ErrorCode, ErrorText: string);
begin
  WebUIRefuse(409, 'predictor_missing', 'This result has no predictor that' +
    ' can be used again. Open the result it was made with, or train a new' +
    ' one.', Status, ErrorCode, ErrorText);
end;

{ TWebUIStoredPredictor }

constructor TWebUIStoredPredictor.Create;
begin
  inherited Create;
  FInput := TNNetVolume.Create();
  FOutput := TNNetVolume.Create();
end;

constructor TWebUIStoredPredictor.CreateFromText(const Text: string);
begin
  Create;
  ReadEncoder(Text);
end;

destructor TWebUIStoredPredictor.Destroy;
begin
  FNetwork.Free;
  FInput.Free;
  FOutput.Free;
  inherited Destroy;
end;

procedure TWebUIStoredPredictor.AddLayer(Layer: TNNetLayer; IsTrainable: boolean);
begin
  // Before the layer gets its weights.
  if not IsTrainable then Layer.SetTrainable(false);
  FNetwork.AddLayer(Layer);
end;

procedure TWebUIStoredPredictor.MakeNetwork(IsTrainable: boolean);
begin
  FreeAndNil(FNetwork);
  FNetwork := TNNet.Create();
  AddLayers(IsTrainable);
end;

procedure TWebUIStoredPredictor.BuildNetwork();
begin
  MakeNetwork(true);
end;

function TWebUIStoredPredictor.NetworkText(): string;
begin
  // The two lines of TNNet.SaveToFile.
  Result := StringReplace(FNetwork.SaveToString(), '>', #10, []) + #10;
end;

procedure TWebUIStoredPredictor.LoadNetwork(const NetworkText: string);
var
  StructureLength: integer;
  TextMD5: string;
begin
  // LoadDataFromString only prints that a text is damaged.
  TextMD5 := MD5Print(MD5String(NetworkText));
  MakeNetwork(false);
  StructureLength := Pos(#10, NetworkText) - 1;
  if ((FNetworkMD5 <> '') and (FNetworkMD5 <> TextMD5)) or
    (Copy(NetworkText, 1, StructureLength) <> FNetwork.SaveStructureToString()) then
    raise Exception.Create('the network file is damaged');
  FNetwork.LoadDataFromString(TrimRight(Copy(NetworkText, StructureLength + 2,
    MaxInt)));
  FNetworkMD5 := TextMD5;
end;

function TWebUIStoredPredictor.ComputeAnswer(): integer;
begin
  FNetwork.Compute(FInput);
  FNetwork.GetOutput(FOutput);
  // GetClass answers -1 for a network with one output.
  Result := Max(0, FOutput.GetClass());
  if IsNan(FOutput.FData[Result]) or IsInfinite(FOutput.FData[Result]) then
    raise Exception.Create('the training did not lead to numbers');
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

procedure TWebUISmallNetworkFit.EnableClasses();
begin
  EnableDefaultLoss();
  EnableClassComparison();
end;

procedure TWebUISmallNetworkFit.SetClassOutput(ClassPos, ClassCount: integer;
  pOutput: TNNetVolume);
begin
  pOutput.ReSize(ClassCount, 1, 1);
  pOutput.SetClassForSoftMax(ClassPos);
  // The default loss reads the Tag.
  pOutput.Tag := ClassPos;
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
  ATrainingCount, AMaxEpochs, APartPos, APartCount: integer);
begin
  inherited Create;
  FJob := AJob;
  FTrainingCount := ATrainingCount;
  FMaxEpochs := AMaxEpochs;
  FPartPos := APartPos;
  FPartCount := APartCount;
end;

procedure TWebUISmallNetworkCallback.OnEpochBegin(Sender: TNeuralFitBase;
  Epoch: integer);
var
  RoundPos, RoundCount: integer;         // over all networks of the job
begin
  TWebUISmallNetworkFit(Sender).ShuffleTraining(Epoch, FTrainingCount);
  // Raises on a Stop, which ends the fit; so does CheckCancelled below.
  RoundPos := FPartPos * FMaxEpochs + Epoch;
  RoundCount := FPartCount * FMaxEpochs;
  FJob.ReportStep(RoundPos / RoundCount, RoundPos + 1, RoundCount,
    Format('Training round %d, at most %d', [RoundPos + 1, RoundCount]));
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
  Network: TNNet; TrainingCount, StoppingCount, MaxEpochs: integer;
  LeastGain: double; PartPos, PartCount: integer);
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
    Callback := TWebUISmallNetworkCallback.Create(Self, TrainingCount, MaxEpochs,
      PartPos, PartCount);
    EarlyStopping := TNeuralFitEarlyStopping.Create(csPatienceEpochs,
      LeastGain);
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

procedure TWebUISmallNetworkJob.StorePredictor(Predictor: TWebUIStoredPredictor);
var
  StoredNetwork: string;
begin
  StoredNetwork := Predictor.NetworkText();
  Predictor.LoadNetwork(StoredNetwork);
  AddCompanion(csNetworkCompanion, csNetworkExtension);
  SaveTextFile(CompanionTempName(csNetworkExtension), StoredNetwork);
  AddCompanion(csEncoderCompanion, csEncoderExtension);
  SaveTextFile(CompanionTempName(csEncoderExtension), Predictor.EncoderText());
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

function TWebUISmallNetworkFeature.ReadStoredPredictor(const Id: string;
  PredictorClass: TWebUIStoredPredictorClass; out Item: TJSONObject;
  out Predictor: TWebUIStoredPredictor; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;

  procedure ReadPredictor();
  begin
    if (Item.Find(csNetworkCompanion + '_url') = nil) or
      (Item.Find(csEncoderCompanion + '_url') = nil) or
      not (Item.Find('info') is TJSONObject) then exit;
    try
      Predictor := PredictorClass.CreateFromText(ReadFileBytes(
        FStore.ItemFileName(FJobKind, Id, csEncoderExtension)));
      Predictor.LoadNetwork(ReadFileBytes(FStore.ItemFileName(FJobKind, Id,
        csNetworkExtension)));
    except
      // Deleted meanwhile, or damaged.
      on E: Exception do FreeAndNil(Predictor);
    end;
  end;

begin
  Predictor := nil;
  // Clears it: reading the output would raise the error of a number of the
  // request like 1e999.
  HasPendingMathError();
  Item := FStore.ItemJSON(FJobKind, Id);
  if Item = nil then
  begin
    RefuseUnknownOutput(Status, ErrorCode, ErrorText);
    Exit(false);
  end;
  ReadPredictor();
  Result := Predictor <> nil;
  if Result then exit;
  FreeAndNil(Item);
  RefuseMissingPredictor(Status, ErrorCode, ErrorText);
end;

end.
