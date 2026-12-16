unit uwebuiclassifiers;

(*
uwebuiclassifiers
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

// uwebuiclassifiers -- training image classifiers in WebUIServer:
//   GET  /api/classifier-training   the settings' defaults and limits
//   POST /api/classifier-training   {"dataset": "<id>", "name"?, settings?,
//                                    "layers"?}
// The HTTP thread checks the request and reserves the dataset (uwebuidatasets)
// until the job ends; a TWebUIClassifierTrainingJob (kind "training", compute
// lane) builds the ready-made network or the request's layer list
// (uwebuinetworks), trains it with TNeuralImageLoadingFit
// over the dataset's training/ and held-out/ folders, keeps the network of
// its best held-out accuracy in <data>/classifiers/<folder>/ and lists it as a
// model of task "classify" (uwebuicheckpoints). "Category" is the code's word
// for what the page calls a class.

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver, neuralnetwork, neuralfit,
  uwebuijobs, uwebuihttp, uwebuicheckpoints, uwebuidatasets;

const
  csWebUIClassifierTrainingPath = '/api/classifier-training';
  csWebUITrainingJobKind = 'training';
  // The ready-made network's input side: pictures are stretched to a square
  // of it (TNeuralImageLoadingFit), their shape not kept.
  csWebUIClassifierInputSide = 64;
  // Beside csWebUIClassifierModelFile: the category names in network output
  // order, and the training record.
  csWebUIClassifierCategoriesFile = 'categories.json';
  csWebUIClassifierRecordFile = 'training.json';
  // A folder of a training that has not ended yet; deleted at start.
  csWebUIPartialClassifierExtension = '.partial';
  // Epoch e (from 0) trains at learning_rate x (1 - learning_rate_decay) ^
  // (this x (e div this)) (TNeuralFitBase.CheckLearningRate).
  csWebUIClassifierStaircaseEpochs = 10;
  csWebUIClassifierOptimizers: array[0..3] of string = ('sgd', 'adam', 'adamw',
    'lion');
  csWebUIClassifierOptimizerNames: array[0..3] of string = ('SGD', 'Adam',
    'AdamW', 'Lion');
  // Per optimizer its default learning rate: Lion's sign step of +-rate wants
  // a smaller one than the others.
  csWebUIClassifierDefaultRates: array[0..3] of double = (0.001, 0.001, 0.001,
    0.0001);
  // The defaults of examples/SimplePlantLeafDisease, but the optimizer.
  csWebUIClassifierDefaultOptimizer = 1;
  csWebUIClassifierDefaultEpochs = 50;
  csWebUIClassifierDefaultBatchSize = 64;
  csWebUIClassifierDefaultRateDecay = 0.01;
  csWebUIClassifierDefaultL2Decay = 0.00001;
  csWebUIClassifierDefaultMomentum = 0.9;
  csWebUIClassifierMinRate = 0.000001;
  csWebUIClassifierMaxRate = 1;
  csWebUIClassifierMaxEpochs = 500;
  csWebUIClassifierMaxBatchSize = 1024;
  // CheckLearningRate reads a decay of 0.5 and more as 1 - decay.
  csWebUIClassifierMaxRateDecay = 0.49;
  csWebUIClassifierMaxL2Decay = 0.1;
  csWebUIClassifierMaxMomentum = 0.99;

type
  // A checked training request.
  TWebUIClassifierSettings = record
    OptimizerPos: integer;        // in csWebUIClassifierOptimizers
    LearningRate, LearningRateDecay, L2Decay, Momentum: double;
    Epochs, BatchSize: integer;
    HasFlip: boolean;
  end;

  // What a trained classifier's folder says about it (ReadTrainedClassifierFacts).
  TWebUITrainedClassifierFacts = record
    CategoryNames: SysUtils.TStringArray;
    InputSide: integer;
    // The held-out pass: each answer the average over the picture, its flip
    // (HasFlip) and its centre crop (CropSize >= 2), when IsAveraged.
    IsAveraged, HasFlip: boolean;
    CropSize: integer;
    DatasetName: string;
    HeldOutAccuracy: double;
    HeldOutCounted, HeldOutPictures, EpochsDone: integer;
    TrainedMs: int64;
  end;

  TWebUIClassifierTrainingFeature = class(TWebUIFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FDatasets: TWebUIDatasetStore;
    FDataDir: string;
    procedure HandleSettings(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleTrain(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    // Not owned; both must outlive the job system. DataDir: <data>.
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      ADatasets: TWebUIDatasetStore; const ADataDir: string);
    procedure RegisterRoutes(); override;
  end;

// The network and category names of the trained classifier in Folder; raises
// with a sentence when its files are missing, malformed or do not match.
function LoadTrainedClassifier(const Folder: string;
  out CategoryNames: SysUtils.TStringArray): TNNet;
// The network of the trained classifier in Folder, checked to take its input
// and to have CategoryCount outputs; raises with a sentence.
function LoadTrainedClassifierNetwork(const Folder: string;
  CategoryCount: integer): TNNet;
// Value rounded to the 7 significant digits of the library's single precision:
// a typed setting, a rate the fit ran with, or an output, as it was.
function SinglePrecisionNumber(Value: double): double;
// The category names and training record of the trained classifier in Folder;
// raises with a sentence when a file is missing, malformed or of another input.
function ReadTrainedClassifierFacts(const Folder: string):
  TWebUITrainedClassifierFacts;
// The settings of RequestObject (absent or null fields: the defaults), checked
// against a dataset of TrainingCount training pictures; false with the refusal.
function CheckClassifierSettings(RequestObject: TJSONObject;
  TrainingCount: integer; out Settings: TWebUIClassifierSettings;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// The GET /api/classifier-training reply without now_ms.
function ClassifierTrainingLimitsJSON(): TJSONObject;
// Deletes below <DataDir>/classifiers the folders of trainings that never
// ended and, when Catalogue.IsEveryAddedModelListed, the trained ones it lacks.
procedure RemoveUnusedClassifierFolders(const DataDir: string;
  Catalogue: TWebUICheckpointCatalogue; out PartialCount,
  UnlistedCount: integer);

implementation

uses
  Math, jsonparser, neuralvolume, neuralthread, neuraldatasets, neuralchathttp,
  neuralhfhub, uwebuioutputs, uwebuisettings, uwebuinetworks;

type
  // Raised with the sentence a failed training shows.
  EWebUITrainingError = class(Exception);

  // The library's loading fit with the hits of the batch that just ended (its
  // TrainingAccuracy is a running average over batches that trails the network).
  TWebUIClassifierFit = class(TNeuralImageLoadingFit)
  public
    property BatchHitCount: integer read FGlobalHit;
    property BatchMissCount: integer read FGlobalMiss;
  end;

  TWebUIClassifierTrainingJob = class(TWebUIJob)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FDatasets: TWebUIDatasetStore;
    FSlot: TWebUICheckpointSlot;
    FDataDir: string;
    FDataset: TWebUIDataset;
    FName: string;
    FSettings: TWebUIClassifierSettings;
    FLayers: TWebUILayerSpecArray;
    FIsOwnNetwork: boolean;       // FLayers came with the request
    FStepDelayMs: integer;
    FIsReserved: boolean;
    // While training (compute thread only).
    FFit: TWebUIClassifierFit;
    FNN: TNNet;
    // Training pictures of the epoch so far, and those the network got right.
    FEpochPictureCount, FEpochHitCount: integer;
    FEpochList: TJSONArray;
    FModelFile: string;           // the best network so far, in the partial folder
    FSaveError: string;           // a save in a callback failed: training stops
    FBatchesPerEpoch: integer;
    FEpochStartStep: integer;
    FEpochStartTick: QWord;
    FBestAccuracy: double;
    FBestEpoch: integer;          // 0: no epoch ended
    // The held-out pictures the library's pass counts, of all of them.
    FHeldOutCounted, FHeldOutCount: integer;
    // From an epoch's last batch to its held-out result: a Stop waits for it.
    FIsMeasuring: boolean;
    procedure ReleaseDataset();
    // The cancel target: the fit's worker threads leave at their next sample;
    // a running held-out pass ends first.
    procedure QuitFit();
    procedure AfterStep(Sender: TObject);
    procedure EpochBegan();
    procedure Evaluated(Epoch: integer; HeldOutLoss, HeldOutAccuracy: double);
    // "95.8% on 24 of 24 pictures".
    function HeldOutAccuracyText(Accuracy: double): string;
    // {"kind": "ready_made" or "own", "layers"}: the record's and result's.
    function NetworkJSON(): TJSONObject;
    // The kept classifier's folder name below <data>/classifiers: lists it.
    function Publish(const PartialFolder, FolderName: string; Threads,
      BatchSize: integer): TWebUICheckpointEntry;
  protected
    procedure Execute(); override;
    procedure Finished(); override;
  public
    // Takes the dataset's reservation (made by the HTTP thread).
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      ADatasets: TWebUIDatasetStore; ASlot: TWebUICheckpointSlot;
      const ADataDir: string; const ADataset: TWebUIDataset;
      const AName: string; const ASettings: TWebUIClassifierSettings;
      const ALayers: TWebUILayerSpecArray; AIsOwnNetwork: boolean;
      AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // Passes the fit's epoch events to the job.
  TWebUITrainingCallback = class(TNeuralFitCallback)
  private
    FJob: TWebUIClassifierTrainingJob;
  public
    constructor Create(AJob: TWebUIClassifierTrainingJob);
    procedure OnEpochBegin(Sender: TNeuralFitBase; Epoch: integer); override;
    procedure OnEvaluate(Sender: TNeuralFitBase; Epoch: integer;
      ValLoss, ValAcc: TNeuralFloat); override;
  end;

const
  csSettingsAdvice = ' Change it in the training settings, or leave it empty' +
    ' to use the default.';
  csRequestFields: array[0..10] of string = ('dataset', 'name', 'optimizer',
    'learning_rate', 'epochs', 'batch_size', 'learning_rate_decay',
    'l2_decay', 'momentum', 'flip', 'layers');
  // The library's own best-model file and log, in the partial folder.
  csFitFileBase = 'fit';

// The JSON of FileName; raises EWebUITrainingError with a sentence when it
// cannot be read.
function ReadJSONFile(const FileName: string): TJSONData;
begin
  try
    Result := uwebuioutputs.ReadJSONFile(FileName);
  except
    on E: Exception do
      raise EWebUITrainingError.CreateFmt('%s could not be read (%s).',
        [FileName, E.Message]);
  end;
end;

// The category names of csWebUIClassifierCategoriesFile in Folder (with its
// trailing delimiter), in network output order.
function ReadClassifierCategoryNames(const Prefix: string):
  SysUtils.TStringArray;
var
  Root: TJSONData;
  NamePos: integer;
begin
  Result := nil;
  Root := ReadJSONFile(Prefix + csWebUIClassifierCategoriesFile);
  try
    if not (Root is TJSONArray) or (Root.Count < 2) then
      raise EWebUITrainingError.CreateFmt('%s is not a list of class names.',
        [Prefix + csWebUIClassifierCategoriesFile]);
    SetLength(Result, Root.Count);
    for NamePos := 0 to Root.Count - 1 do
    begin
      if not (Root.Items[NamePos] is TJSONString) then
        raise EWebUITrainingError.CreateFmt('%s is not a list of class names:' +
          ' item %d is not a text.', [Prefix + csWebUIClassifierCategoriesFile,
          NamePos + 1]);
      Result[NamePos] := Root.Items[NamePos].AsString;
    end;
  finally
    Root.Free;
  end;
end;

function LoadTrainedClassifier(const Folder: string;
  out CategoryNames: SysUtils.TStringArray): TNNet;
begin
  CategoryNames := ReadClassifierCategoryNames(IncludeTrailingPathDelimiter(
    Folder));
  Result := LoadTrainedClassifierNetwork(Folder, Length(CategoryNames));
end;

function LoadTrainedClassifierNetwork(const Folder: string;
  CategoryCount: integer): TNNet;
var
  InputLayer: TNNetLayer;
  Prefix: string;
begin
  Prefix := IncludeTrailingPathDelimiter(Folder);
  Result := TNNet.Create();
  try
    Result.LoadFromFile(Prefix + csWebUIClassifierModelFile);
    if Result.Layers.Count = 0 then InputLayer := nil
    else InputLayer := Result.Layers[0];
    if (InputLayer = nil) or (InputLayer.Output.SizeX <>
      csWebUIClassifierInputSide) or (InputLayer.Output.SizeY <>
      csWebUIClassifierInputSide) or (InputLayer.Output.Depth <> 3) or
      (Result.GetLastLayer().Output.Size <> CategoryCount) then
      raise EWebUITrainingError.CreateFmt('%s does not hold a network for' +
        ' %d x %d RGB pictures with %d outputs, one per class.',
        [Prefix + csWebUIClassifierModelFile, csWebUIClassifierInputSide,
        csWebUIClassifierInputSide, CategoryCount]);
  except
    Result.Free;
    raise;
  end;
end;

function ReadTrainedClassifierFacts(const Folder: string):
  TWebUITrainedClassifierFacts;
var
  Root: TJSONData;
  TrainingRecord, Input, Pass, Dataset: TJSONObject;
  Averaged: TJSONArray;
  ItemPos: integer;
  Prefix, RecordName: string;

  // Raises "<record> is not a training record ...: Problem".
  procedure Malformed(const Problem: string);
  begin
    raise EWebUITrainingError.CreateFmt('%s is not a training record this' +
      ' program can use: %s.', [RecordName, Problem]);
  end;

  function NeedObject(Parent: TJSONObject; const Name: string): TJSONObject;
  begin
    if not (Parent.Find(Name) is TJSONObject) then
      Malformed(Format('"%s" is not an object', [Name]));
    Result := Parent.Objects[Name];
  end;

  function NeedWhole(Parent: TJSONObject; const Name: string; Low,
    High: int64): int64;
  begin
    if not (Parent.Find(Name) is TJSONIntegerNumber) and
      not (Parent.Find(Name) is TJSONInt64Number) then
      Malformed(Format('"%s" is not a whole number', [Name]));
    Result := Parent.Int64s[Name];
    if (Result < Low) or (Result > High) then
      Malformed(Format('"%s" is not from %d to %d', [Name, Low, High]));
  end;

begin
  Result := Default(TWebUITrainedClassifierFacts);
  Prefix := IncludeTrailingPathDelimiter(Folder);
  Result.CategoryNames := ReadClassifierCategoryNames(Prefix);
  RecordName := Prefix + csWebUIClassifierRecordFile;
  Root := ReadJSONFile(RecordName);
  try
    if not (Root is TJSONObject) then Malformed('it is not an object');
    TrainingRecord := TJSONObject(Root);
    // Only the input InputJSON describes: the classify job gives that one.
    Input := NeedObject(TrainingRecord, 'input');
    Result.InputSide := NeedWhole(Input, 'side', 1, MaxInt);
    if (Result.InputSide <> csWebUIClassifierInputSide) or
      (NeedWhole(Input, 'depth', 1, MaxInt) <> 3) or
      (Input.Get('encoding', '') <> 'csEncodeRGB') or
      (Input.Get('resizing', '') <> 'stretched') then
      Malformed(Format('its "input" is not %d x %d RGB pictures, stretched',
        [csWebUIClassifierInputSide, csWebUIClassifierInputSide]));
    Pass := NeedObject(TrainingRecord, 'held_out_pass');
    if not (Pass.Find('averaged') is TJSONArray) then
      Malformed('"averaged" is not a list');
    Averaged := Pass.Arrays['averaged'];
    for ItemPos := 0 to Averaged.Count - 1 do
      if Averaged.Items[ItemPos].AsJSON = '"flip"' then Result.HasFlip := true
      else if Averaged.Items[ItemPos].AsJSON = '"centre_crop"' then
        Result.CropSize := NeedWhole(Pass, 'crop_size', 2, Result.InputSide - 1)
      else if Averaged.Items[ItemPos].AsJSON <> '"picture"' then
        Malformed('"averaged" holds ' + Averaged.Items[ItemPos].AsJSON);
    Result.IsAveraged := Averaged.Count > 1;
    Result.HeldOutPictures := NeedWhole(Pass, 'pictures', 0, MaxInt);
    Result.HeldOutCounted := NeedWhole(Pass, 'pictures_counted', 0,
      Result.HeldOutPictures);
    Dataset := NeedObject(TrainingRecord, 'dataset');
    Result.DatasetName := Dataset.Get('name', '');
    if not (TrainingRecord.Find('best_held_out_accuracy') is TJSONNumber) or
      not InRange(TrainingRecord.Floats['best_held_out_accuracy'], 0, 1) then
      Malformed('"best_held_out_accuracy" is not a number from 0 to 1');
    Result.HeldOutAccuracy := TrainingRecord.Floats['best_held_out_accuracy'];
    Result.EpochsDone := NeedWhole(TrainingRecord, 'epochs_done', 1,
      csWebUIClassifierMaxEpochs);
    Result.TrainedMs := NeedWhole(TrainingRecord, 'trained_ms', 0, High(int64));
  finally
    Root.Free;
  end;
end;

function CheckClassifierSettings(RequestObject: TJSONObject;
  TrainingCount: integer; out Settings: TWebUIClassifierSettings;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  OptimizerPos: integer;

  function ReadSettingNumber(const Name, Caption: string; Low, High,
    Default: double; IsWhole: boolean; out Value: double): boolean;
  begin
    Result := CheckAdvancedNumber(RequestObject, Name, Caption, Low, High,
      IsWhole, Node, Status, ErrorCode, ErrorText, csSettingsAdvice);
    if Node = nil then Value := Default
    else if Result then Value := Node.AsFloat;
  end;

var
  Value: double;
begin
  Settings := Default(TWebUIClassifierSettings);
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Settings.OptimizerPos := csWebUIClassifierDefaultOptimizer;
  Node := FindRequestValue(RequestObject, 'optimizer');
  if Node <> nil then
  begin
    Settings.OptimizerPos := -1;
    if Node is TJSONString then
      for OptimizerPos := 0 to High(csWebUIClassifierOptimizers) do
        if Node.AsString = csWebUIClassifierOptimizers[OptimizerPos] then
          Settings.OptimizerPos := OptimizerPos;
    if Settings.OptimizerPos < 0 then
      Exit(WebUIRefuse(400, 'optimizer_invalid', 'The optimizer must be ' +
        WebUIListText(csWebUIClassifierOptimizers, true, ' or ') + '.' +
        csSettingsAdvice, Status, ErrorCode, ErrorText));
  end;
  if not ReadSettingNumber('learning_rate', 'The learning rate', csWebUIClassifierMinRate,
    csWebUIClassifierMaxRate,
    csWebUIClassifierDefaultRates[Settings.OptimizerPos], false,
    Settings.LearningRate) then Exit(false);
  if not ReadSettingNumber('epochs', 'Epochs', 1, csWebUIClassifierMaxEpochs,
    csWebUIClassifierDefaultEpochs, true, Value) then Exit(false);
  Settings.Epochs := Round(Value);
  if not ReadSettingNumber('batch_size', 'The batch size', 1,
    csWebUIClassifierMaxBatchSize, csWebUIClassifierDefaultBatchSize, true,
    Value) then Exit(false);
  Settings.BatchSize := Round(Value);
  if not ReadSettingNumber('learning_rate_decay', 'The learning rate decay', 0,
    csWebUIClassifierMaxRateDecay, csWebUIClassifierDefaultRateDecay, false,
    Settings.LearningRateDecay) then Exit(false);
  if not ReadSettingNumber('l2_decay', 'The L2 decay', 0, csWebUIClassifierMaxL2Decay,
    csWebUIClassifierDefaultL2Decay, false, Settings.L2Decay) then Exit(false);
  if not ReadSettingNumber('momentum', 'The momentum', 0, csWebUIClassifierMaxMomentum,
    csWebUIClassifierDefaultMomentum, false, Settings.Momentum) then Exit(false);
  Node := FindRequestValue(RequestObject, 'flip');
  Settings.HasFlip := true;
  if Node <> nil then
  begin
    if not (Node is TJSONBoolean) then
      Exit(WebUIRefuse(400, 'flip_invalid', 'Flip must be on or off (true or' +
        ' false).', Status, ErrorCode, ErrorText));
    Settings.HasFlip := Node.AsBoolean;
  end;
  if Settings.BatchSize > TrainingCount then
    Exit(WebUIRefuse(400, 'batch_size_too_large', Format('The batch size (%d)' +
      ' is larger than the %d training pictures of this dataset. Choose %d or' +
      ' less.', [Settings.BatchSize, TrainingCount, TrainingCount]), Status,
      ErrorCode, ErrorText));
  Result := true;
end;

function ClassifierTrainingLimitsJSON(): TJSONObject;
var
  Optimizers: TJSONArray;
  OptimizerPos: integer;
begin
  Optimizers := TJSONArray.Create;
  for OptimizerPos := 0 to High(csWebUIClassifierOptimizers) do
    Optimizers.Add(TJSONObject.Create(['id',
      csWebUIClassifierOptimizers[OptimizerPos], 'name',
      csWebUIClassifierOptimizerNames[OptimizerPos], 'learning_rate',
      csWebUIClassifierDefaultRates[OptimizerPos], 'uses_momentum',
      OptimizerPos = 0]));
  Result := TJSONObject.Create([
    'defaults', TJSONObject.Create([
      'optimizer', csWebUIClassifierOptimizers[csWebUIClassifierDefaultOptimizer],
      'learning_rate',
      csWebUIClassifierDefaultRates[csWebUIClassifierDefaultOptimizer],
      'epochs', csWebUIClassifierDefaultEpochs,
      'batch_size', csWebUIClassifierDefaultBatchSize,
      'learning_rate_decay', csWebUIClassifierDefaultRateDecay,
      'l2_decay', csWebUIClassifierDefaultL2Decay,
      'momentum', csWebUIClassifierDefaultMomentum,
      'flip', true]),
    'limits', TJSONObject.Create([
      'learning_rate_min', csWebUIClassifierMinRate,
      'learning_rate_max', csWebUIClassifierMaxRate,
      'epochs_min', 1, 'epochs_max', csWebUIClassifierMaxEpochs,
      'batch_size_min', 1, 'batch_size_max', csWebUIClassifierMaxBatchSize,
      'learning_rate_decay_min', 0,
      'learning_rate_decay_max', csWebUIClassifierMaxRateDecay,
      'l2_decay_min', 0, 'l2_decay_max', csWebUIClassifierMaxL2Decay,
      'momentum_min', 0, 'momentum_max', csWebUIClassifierMaxMomentum]),
    'optimizers', Optimizers,
    'input_side', csWebUIClassifierInputSide,
    'staircase_epochs', csWebUIClassifierStaircaseEpochs,
    'cpu_threads', NeuralDefaultThreadCount]);
end;

procedure RemoveUnusedClassifierFolders(const DataDir: string;
  Catalogue: TWebUICheckpointCatalogue; out PartialCount,
  UnlistedCount: integer);
var
  Listed: TStringList;
  Entries: TWebUICheckpointEntryArray;
  Info: TSearchRec;
  EntryPos: integer;
  Root, Folder, UnsafePath: string;
begin
  PartialCount := 0;
  UnlistedCount := 0;
  Root := IncludeTrailingPathDelimiter(ExpandFileName(DataDir));
  Folder := Root + csWebUIClassifiersFolder;
  if IsSymbolicLink(Folder) then exit;
  Folder := Folder + PathDelim;
  Listed := TStringList.Create;
  try
    Listed.Sorted := true;
    Entries := Catalogue.Entries();
    for EntryPos := 0 to High(Entries) do
      if Entries[EntryPos].IsTrainedByUser() then
        Listed.Add(Entries[EntryPos].Sources[0].TrainedFolderName);
    if FindFirst(Folder + '*', faDirectory or faSymLink, Info) = 0 then
    try
      repeat
        if (Info.Attr and (faDirectory or faSymLink)) = 0 then continue;
        if (ExtractFileExt(Info.Name) = csWebUIPartialClassifierExtension) and
          IsWebUITimeId(ChangeFileExt(Info.Name, '')) then
        begin
          if RemoveFolderTree(Folder + Info.Name) then Inc(PartialCount);
        end
        // Only a folder name the training gives; a link is never followed.
        else if Catalogue.IsEveryAddedModelListed and IsWebUITimeId(Info.Name)
          and (Listed.IndexOf(Info.Name) < 0) and IsSafeCheckpointPath(Root,
          Folder + Info.Name + PathDelim + csWebUIClassifierModelFile,
          UnsafePath) and RemoveFolderTree(Folder + Info.Name) then
          Inc(UnlistedCount);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
  finally
    Listed.Free;
  end;
end;

function SinglePrecisionNumber(Value: double): double;
begin
  Result := StrToFloat(FloatToStrF(Value, ffGeneral, 7, 0));
end;

// The settings as the training record and job result give them.
function SettingsJSON(const Settings: TWebUIClassifierSettings;
  BatchSize: integer): TJSONObject;
begin
  Result := TJSONObject.Create([
    'optimizer', csWebUIClassifierOptimizers[Settings.OptimizerPos],
    'learning_rate', SinglePrecisionNumber(Settings.LearningRate),
    'epochs', Settings.Epochs,
    'batch_size', BatchSize,
    'learning_rate_decay', SinglePrecisionNumber(Settings.LearningRateDecay),
    'l2_decay', SinglePrecisionNumber(Settings.L2Decay)]);
  // Only SGD uses the momentum (TNeuralFitBase.Inertia).
  if Settings.OptimizerPos = 0 then
    Result.Add('momentum', SinglePrecisionNumber(Settings.Momentum))
  else Result.Add('momentum', TJSONNull.Create);
  Result.Add('flip', Settings.HasFlip);
  Result.Add('staircase_epochs', csWebUIClassifierStaircaseEpochs);
end;

// How a picture becomes the network's input, as the training record gives it.
function InputJSON(): TJSONObject;
begin
  Result := TJSONObject.Create(['side', csWebUIClassifierInputSide,
    'depth', 3, 'encoding', 'csEncodeRGB', 'resizing', 'stretched']);
end;

// How Fit measured the held-out accuracy: Counted of Count pictures, each
// answer the average over the picture, its flip and its centre crop.
function HeldOutPassJSON(Fit: TNeuralImageLoadingFit; Counted,
  Count: integer): TJSONObject;
var
  Averaged: TJSONArray;
begin
  Averaged := TJSONArray.Create(['picture']);
  if Fit.MultipleSamplesAtValidation then
  begin
    if Fit.HasFlipX then Averaged.Add('flip');
    if Fit.MaxCropSize >= 2 then Averaged.Add('centre_crop');
  end;
  Result := TJSONObject.Create(['pictures_counted', Counted, 'pictures', Count,
    'averaged', Averaged, 'crop_size', Fit.MaxCropSize]);
end;

function CreateOptimizer(OptimizerPos: integer): TNeuralOptimizer;
begin
  case OptimizerPos of
    0: Result := TNeuralOptimizerSGD.Create();
    1: Result := TNeuralOptimizerAdam.Create();
    2: Result := TNeuralOptimizerAdamW.Create();
  else
    Result := TNeuralOptimizerLion.Create();
  end;
end;

// "1 epoch", "6 epochs".
function EpochCountText(Count: integer): string;
begin
  if Count = 1 then Result := '1 epoch'
  else Result := Format('%d epochs', [Count]);
end;

function Percent(Rate: double): string;
begin
  Result := FormatFloat('0.#', Rate * 100) + '%';
end;

{ TWebUITrainingCallback }

constructor TWebUITrainingCallback.Create(AJob: TWebUIClassifierTrainingJob);
begin
  inherited Create;
  FJob := AJob;
end;

procedure TWebUITrainingCallback.OnEpochBegin(Sender: TNeuralFitBase;
  Epoch: integer);
begin
  FJob.EpochBegan();
end;

procedure TWebUITrainingCallback.OnEvaluate(Sender: TNeuralFitBase;
  Epoch: integer; ValLoss, ValAcc: TNeuralFloat);
begin
  FJob.Evaluated(Epoch, ValLoss, ValAcc);
end;

{ TWebUIClassifierTrainingJob }

constructor TWebUIClassifierTrainingJob.Create(
  ACatalogue: TWebUICheckpointCatalogue; ADatasets: TWebUIDatasetStore;
  ASlot: TWebUICheckpointSlot; const ADataDir: string;
  const ADataset: TWebUIDataset; const AName: string;
  const ASettings: TWebUIClassifierSettings;
  const ALayers: TWebUILayerSpecArray; AIsOwnNetwork: boolean;
  AStepDelayMs: integer);
begin
  inherited Create(csWebUITrainingJobKind, WebUIJobTitle('Train', AName),
    wjlCompute);
  FCatalogue := ACatalogue;
  FDatasets := ADatasets;
  FSlot := ASlot;
  FDataDir := ADataDir;
  FDataset := ADataset;
  FName := AName;
  FSettings := ASettings;
  FLayers := ALayers;
  FIsOwnNetwork := AIsOwnNetwork;
  FStepDelayMs := AStepDelayMs;
  FIsReserved := true;
  FEpochList := TJSONArray.Create;
  SetResultValue('dataset', TJSONObject.Create(['id', FDataset.Id, 'name',
    FDataset.Name]));
  // The title cuts a long name; the page's Trainings list shows it whole.
  SetResultValue('name', TJSONString.Create(FName));
  SetResultValue('epoch_count', TJSONIntegerNumber.Create(FSettings.Epochs));
  SetResultValue('network', NetworkJSON());
  SetResultValue('epochs', TJSONArray.Create);
  SetResultValue('classifier', TJSONNull.Create);
  SetResultValue('stopped', TJSONBoolean.Create(false));
end;

destructor TWebUIClassifierTrainingJob.Destroy;
begin
  // A job freed by a refused Submit never reached Finished.
  ReleaseDataset();
  FEpochList.Free;
  inherited Destroy;
end;

procedure TWebUIClassifierTrainingJob.ReleaseDataset();
begin
  if not FIsReserved then exit;
  FIsReserved := false;
  FDatasets.Unreserve(FDataset.Id);
end;

procedure TWebUIClassifierTrainingJob.Finished();
begin
  ReleaseDataset();
  if CancelRequested then SetResultValue('stopped', TJSONBoolean.Create(true));
end;

procedure TWebUIClassifierTrainingJob.QuitFit();
begin
  if not FIsMeasuring then FFit.ShouldQuit := true;
end;

function TWebUIClassifierTrainingJob.HeldOutAccuracyText(
  Accuracy: double): string;
begin
  Result := Format('%s on %d of %d pictures', [Percent(Accuracy),
    FHeldOutCounted, FHeldOutCount]);
end;

procedure TWebUIClassifierTrainingJob.EpochBegan();
begin
  FIsMeasuring := false;
  FEpochStartStep := FFit.CurrentStep;
  FEpochStartTick := GetTickCount64();
  FEpochPictureCount := 0;
  FEpochHitCount := 0;
end;

procedure TWebUIClassifierTrainingJob.AfterStep(Sender: TObject);
var
  StepInEpoch, EpochPos: integer;
begin
  // CurrentStep counts this batch only after the event.
  StepInEpoch := FFit.CurrentStep - FEpochStartStep + 1;
  EpochPos := FFit.CurrentEpoch;
  Inc(FEpochHitCount, FFit.BatchHitCount);
  Inc(FEpochPictureCount, FFit.BatchHitCount + FFit.BatchMissCount);
  ReportProgress((EpochPos * FBatchesPerEpoch + StepInEpoch) /
    (FSettings.Epochs * FBatchesPerEpoch), StepInEpoch, FBatchesPerEpoch,
    Format('Epoch %d of %d', [EpochPos + 1, FSettings.Epochs]));
  if FStepDelayMs > 0 then Sleep(FStepDelayMs);
  // QuitFit set ShouldQuit, unless FitLoading's start cleared it again: the
  // fit leaves its loop before the next batch; the cut epoch is not kept.
  if CancelRequested then FFit.ShouldQuit := true
  else if StepInEpoch >= FBatchesPerEpoch then FIsMeasuring := true;
end;

procedure TWebUIClassifierTrainingJob.Evaluated(Epoch: integer;
  HeldOutLoss, HeldOutAccuracy: double);
begin
  FIsMeasuring := false;
  // Only a QuitFit that raced the start of the pass may have cut it short:
  // that epoch counts for nothing.
  if FFit.ShouldQuit then exit;
  FEpochList.Add(TJSONObject.Create([
    'epoch', Epoch,
    'training_accuracy', WebUISettingNumber(FEpochHitCount /
      Max(1, FEpochPictureCount)),
    'held_out_accuracy', WebUISettingNumber(HeldOutAccuracy),
    'held_out_loss', WebUISettingNumber(HeldOutLoss),
    'learning_rate', SinglePrecisionNumber(FFit.CurrentLearningRate),
    'seconds', RoundTo((GetTickCount64() - FEpochStartTick) / 1000, -1)]));
  SetResultValue('epochs', FEpochList.Clone);
  // The first epoch's network, then each better one; the network is the one
  // just measured (AvgWeightEpochCount 1).
  if (FBestEpoch = 0) or (HeldOutAccuracy > FBestAccuracy) then
  begin
    try
      FNN.SaveToFile(FModelFile);
    except
      on E: Exception do
      begin
        FSaveError := Format('The trained network could not be written to %s' +
          ' (%s).', [FModelFile, E.Message]);
        FFit.ShouldQuit := true;
        exit;
      end;
    end;
    FBestAccuracy := HeldOutAccuracy;
    FBestEpoch := Epoch;
    SetResultValue('best_epoch', TJSONIntegerNumber.Create(FBestEpoch));
    SetResultValue('best_held_out_accuracy',
      TJSONFloatNumber.Create(WebUISettingNumber(FBestAccuracy)));
  end;
  // The training is complete once its last epoch is measured: a Stop from now
  // on is too late. A Stop during the pass ends the training here.
  if Epoch >= FSettings.Epochs then EndCancel()
  else if CancelRequested then FFit.ShouldQuit := true;
end;

function TWebUIClassifierTrainingJob.NetworkJSON(): TJSONObject;
const
  csNetworkKinds: array[boolean] of string = ('ready_made', 'own');
begin
  Result := TJSONObject.Create(['kind', csNetworkKinds[FIsOwnNetwork],
    'layers', LayerSpecsJSON(FLayers)]);
end;

function TWebUIClassifierTrainingJob.Publish(const PartialFolder,
  FolderName: string; Threads, BatchSize: integer): TWebUICheckpointEntry;
var
  Categories: TJSONArray;
  TrainingRecord, Item: TJSONObject;
  CategoryPos: integer;
  FinalFolder: string;
begin
  Categories := TJSONArray.Create;
  TrainingRecord := TJSONObject.Create;
  Item := nil;
  FinalFolder := WebUIClassifierFolder(FDataDir, FolderName);
  try
    for CategoryPos := 0 to High(FDataset.Categories) do
      Categories.Add(FDataset.Categories[CategoryPos].Name);
    TrainingRecord.Add('dataset', TJSONObject.Create(['id', FDataset.Id,
      'name', FDataset.Name]));
    TrainingRecord.Add('settings', SettingsJSON(FSettings, BatchSize));
    TrainingRecord.Add('network', NetworkJSON());
    TrainingRecord.Add('threads', Threads);
    TrainingRecord.Add('input', InputJSON());
    TrainingRecord.Add('held_out_pass', HeldOutPassJSON(FFit, FHeldOutCounted,
      FHeldOutCount));
    TrainingRecord.Add('epochs_done', FEpochList.Count);
    TrainingRecord.Add('best_epoch', FBestEpoch);
    TrainingRecord.Add('best_held_out_accuracy',
      WebUISettingNumber(FBestAccuracy));
    TrainingRecord.Add('epochs', FEpochList.Clone);
    TrainingRecord.Add('trained_ms', TJSONInt64Number.Create(WebUIUnixMs()));
    if not WriteFileReplacing(PartialFolder + csWebUIClassifierCategoriesFile,
      Categories.FormatJSON()) or not WriteFileReplacing(PartialFolder +
      csWebUIClassifierRecordFile, TrainingRecord.FormatJSON()) or
      not RenameFile(ExcludeTrailingPathDelimiter(PartialFolder),
      ExcludeTrailingPathDelimiter(FinalFolder)) then
      raise EWebUITrainingError.CreateFmt('The trained classifier could not be' +
        ' saved in %s. Check the free space and the rights of that folder.',
        [ExtractFileDir(ExcludeTrailingPathDelimiter(FinalFolder))]);
    Item := TJSONObject.Create([
      'name', FName,
      'task', csWebUIClassifyTask,
      'family', csWebUIImageClassifierFamily,
      'description', Format('Trained on %s: %d classes, %s, held-out' +
        ' accuracy %s.', [FDataset.Name, Length(FDataset.Categories),
        EpochCountText(FEpochList.Count), HeldOutAccuracyText(FBestAccuracy)]),
      'added_by_user', true]);
    Item.Add('size_bytes', TJSONInt64Number.Create(HubLocalFileSize(
      FinalFolder + csWebUIClassifierModelFile)));
    Item.Add('added_ms', TJSONInt64Number.Create(WebUIUnixMs()));
    try
      Result := FCatalogue.AddTrainedEntry(Item, FolderName);
    except
      on E: Exception do
      begin
        RemoveFolderTree(ExcludeTrailingPathDelimiter(FinalFolder));
        raise EWebUITrainingError.CreateFmt('The trained classifier could not' +
          ' be listed (%s), so it was not kept.', [E.Message]);
      end;
    end;
  finally
    Item.Free;
    TrainingRecord.Free;
    Categories.Free;
  end;
end;

procedure TWebUIClassifierTrainingJob.Execute();
var
  TrainingFolders, HeldOutFolders: TClassesAndElements;
  TrainingList, HeldOutList, TestList: TFileNameList;
  Optimizer: TNeuralOptimizer;
  Callback: TWebUITrainingCallback;
  ClassifiersFolder, FolderName, PartialFolder, UnloadedName, Summary,
    FailureText: string;
  Threads, BatchSize, CategoryCount: integer;
  Entry: TWebUICheckpointEntry;
  NetworkError: TWebUINetworkError;
  IsDone: boolean;

  function IsTaken(const Id: string): boolean;
  begin
    Result := DirectoryExists(ClassifiersFolder + Id) or
      DirectoryExists(ClassifiersFolder + Id + csWebUIPartialClassifierExtension);
  end;

  // The category folders of Part as a list of the fit, checked against the record.
  function ListPart(Folders: TClassesAndElements;
    Part: TWebUIDatasetPart): TFileNameList;
  begin
    Folders.LoadFoldersAsClasses(FDatasets.PartFolder(FDataset.Id, Part));
    if Folders.GetClassesCount() <> CategoryCount then
      raise EWebUITrainingError.CreateFmt('The %s folder of dataset %s has %d' +
        ' class folders, but the dataset has %d classes. Delete the dataset and' +
        ' make it again.', [csWebUIDatasetPartFolders[Part], FDataset.Name,
        Folders.GetClassesCount(), CategoryCount]);
    Result := TFileNameList.Create();
    Folders.AddFileNamesTo(Result);
    Result.ClassCount := CategoryCount;
  end;

begin
  CategoryCount := Length(FDataset.Categories);
  if FSlot.Current <> nil then
  begin
    UnloadedName := FSlot.Current.DisplayName;
    FSlot.Unload();
    AddPhase('Unloaded ' + UnloadedName);
  end;
  ReportProgress(-1, 0, 0, 'Reading the dataset');
  ClassifiersFolder := IncludeTrailingPathDelimiter(FDataDir) +
    csWebUIClassifiersFolder;
  if IsSymbolicLink(ClassifiersFolder) then
    raise EWebUITrainingError.CreateFmt('%s is a link to another place; this' +
      ' program writes classifiers only into a real folder. Replace the link' +
      ' with a folder, then train again.', [ClassifiersFolder]);
  ClassifiersFolder := ClassifiersFolder + PathDelim;
  TrainingFolders := TClassesAndElements.Create();
  HeldOutFolders := TClassesAndElements.Create();
  TrainingList := nil;
  HeldOutList := nil;
  TestList := TFileNameList.Create();
  TestList.ClassCount := CategoryCount;
  Optimizer := nil;
  Callback := nil;
  PartialFolder := '';
  IsDone := false;
  try
    try
      TrainingList := ListPart(TrainingFolders, wdpTraining);
      HeldOutList := ListPart(HeldOutFolders, wdpHeldOut);
      CheckCancelled();
      // As AllocateMemory: each worker takes BatchSize div Threads pictures of a
      // batch from its own range of the training list, so each needs one picture.
      Threads := Max(1, Min(NeuralDefaultThreadCount, Min(FSettings.BatchSize,
        TrainingList.Count)));
      BatchSize := (FSettings.BatchSize div Threads) * Threads;
      FHeldOutCount := HeldOutList.Count;
      FHeldOutCounted := FHeldOutCount;
      FBatchesPerEpoch := Max(1, TrainingList.Count div BatchSize);
      SetResultValue('threads', TJSONIntegerNumber.Create(Threads));
      SetResultValue('settings', SettingsJSON(FSettings, BatchSize));
      SetResultValue('held_out_counted', TJSONIntegerNumber.Create(
        FHeldOutCounted));
      SetResultValue('held_out_pictures', TJSONIntegerNumber.Create(
        FHeldOutCount));
      FolderName := NewWebUITimeId(@IsTaken);
      PartialFolder := ClassifiersFolder + FolderName +
        csWebUIPartialClassifierExtension + PathDelim;
      if not ForceDirectories(PartialFolder) then
        raise EWebUITrainingError.CreateFmt('The folder %s could not be made.' +
          ' Check the free space and the rights of %s.', [PartialFolder,
          ClassifiersFolder]);
      FModelFile := PartialFolder + csWebUIClassifierModelFile;
      FNN := TNNet.Create();
      if not BuildClassifierNetwork(FNN, FLayers, CategoryCount, nil,
        NetworkError) then
        raise EWebUITrainingError.Create(NetworkError.Text);
      FFit := TWebUIClassifierFit.Create();
      FFit.HideMessages();
      FFit.Verbose := false;
      FFit.FileNameBase := PartialFolder + csFitFileBase;
      FFit.InitialLearningRate := FSettings.LearningRate;
      FFit.LearningRateDecay := FSettings.LearningRateDecay;
      FFit.StaircaseEpochs := csWebUIClassifierStaircaseEpochs;
      FFit.Inertia := FSettings.Momentum;
      FFit.L2Decay := FSettings.L2Decay;
      FFit.HasFlipX := FSettings.HasFlip;
      FFit.MaxThreadNum := Threads;
      // The held-out accuracy and the kept network are each epoch's own.
      FFit.AvgWeightEpochCount := 1;
      FFit.LoadBestAtEnd := false;
      // Never ends early at 100% held-out accuracy: the epoch count is the user's.
      FFit.TargetAccuracy := 2;
      Optimizer := CreateOptimizer(FSettings.OptimizerPos);
      FFit.Optimizer := Optimizer;
      FFit.OnAfterStep := @AfterStep;
      Callback := TWebUITrainingCallback.Create(Self);
      FFit.AddCallback(Callback);
      ReportProgress(0, 0, FBatchesPerEpoch, Format('Epoch 1 of %d',
        [FSettings.Epochs]));
      SetCancelTarget(@QuitFit);
      try
        FFit.FitLoading(FNN, csWebUIClassifierInputSide,
          csWebUIClassifierInputSide, TrainingList, HeldOutList, TestList,
          BatchSize, FSettings.Epochs);
      finally
        ClearCancelTarget();
        // A worker's exception leaves the fit without its FreeMemory.
        if FFit.Running then FFit.FreeMemory();
      end;
      if FSaveError <> '' then raise EWebUITrainingError.Create(FSaveError);
      DeleteFile(PartialFolder + csFitFileBase + '.nn');
      DeleteFile(PartialFolder + csFitFileBase + '.csv');
      if FBestEpoch = 0 then
      begin
        if not CancelRequested then
          raise EWebUITrainingError.Create('The training ended before its' +
            ' first epoch, so nothing was kept.');
        SetResultValue('summary', TJSONString.Create('Stopped before the first' +
          ' epoch ended, so nothing was kept.'));
        exit;
      end;
      Entry := Publish(PartialFolder, FolderName, Threads, BatchSize);
      IsDone := true;
      SetResultValue('classifier', TJSONObject.Create(['id', Entry.Id, 'name',
        Entry.Name]));
      if CancelRequested then
        Summary := Format('Stopped after %d of %d epochs.', [FEpochList.Count,
          FSettings.Epochs])
      else Summary := 'Trained ' + EpochCountText(FEpochList.Count) + '.';
      SetResultValue('summary', TJSONString.Create(Summary + Format(' Kept the' +
        ' network of epoch %d (held-out accuracy %s) as "%s".', [FBestEpoch,
        HeldOutAccuracyText(FBestAccuracy), Entry.Name])));
    except
      on E: EWebUIJobCancelled do
      begin
        SetResultValue('summary', TJSONString.Create('Stopped before the' +
          ' first epoch ended, so nothing was kept.'));
        raise;
      end;
      on E: Exception do
      begin
        if E is EWebUITrainingError then FailureText := E.Message
        else if E is EOutOfMemory then
          FailureText := 'There was not enough memory to train this' +
            ' classifier, so nothing was kept. Choose a smaller batch size or' +
            ' close other programs, then train again.'
        else FailureText := Format('The training failed (%s), so nothing was' +
          ' kept.', [E.Message]);
        // Also seen when a Stop came meanwhile (the job then ends cancelled).
        SetResultValue('summary', TJSONString.Create(FailureText));
        raise EWebUITrainingError.Create(FailureText);
      end;
    end;
  finally
    if (PartialFolder <> '') and not IsDone then
      RemoveFolderTree(ExcludeTrailingPathDelimiter(PartialFolder));
    FreeAndNil(FFit);
    FreeAndNil(FNN);
    Callback.Free;
    Optimizer.Free;
    TestList.Free;
    HeldOutList.Free;
    TrainingList.Free;
    HeldOutFolders.Free;
    TrainingFolders.Free;
  end;
end;

{ TWebUIClassifierTrainingFeature }

constructor TWebUIClassifierTrainingFeature.Create(
  ACatalogue: TWebUICheckpointCatalogue; ADatasets: TWebUIDatasetStore;
  const ADataDir: string);
begin
  inherited Create;
  FCatalogue := ACatalogue;
  FDatasets := ADatasets;
  // RemoveFolderTree takes absolute paths only.
  FDataDir := ExpandFileName(ADataDir);
end;

procedure TWebUIClassifierTrainingFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUIClassifierTrainingPath, @HandleSettings);
  Handler.AddRoute('POST', csWebUIClassifierTrainingPath, @HandleTrain);
end;

procedure TWebUIClassifierTrainingFeature.HandleSettings(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  Reply: TJSONObject;
begin
  if PathRest <> '' then
  begin
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  Reply := ClassifierTrainingLimitsJSON();
  Reply.Add('now_ms', TJSONInt64Number.Create(WebUIUnixMs()));
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUIClassifierTrainingFeature.HandleTrain(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject, Snapshot: TJSONObject;
  Node: TJSONData;
  Dataset: TWebUIDataset;
  Settings: TWebUIClassifierSettings;
  Layers: TWebUILayerSpecArray;
  NetworkError: TWebUINetworkError;
  Network: TJSONObject;
  FieldName, Name, ErrorCode, ErrorText: string;
  Status, CategoryPos, TrainingCount, JobId: integer;
  IsAccepted, IsOwnNetwork: boolean;
begin
  if PathRest <> '' then
  begin
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    FieldName := FirstUnknownField(RequestObject, csRequestFields);
    if FieldName <> '' then
    begin
      SendError(AResponse, 400, Format('"%s" is not a field of this request.' +
        ' Leave it out.', [FieldName]), 'unknown_field');
      exit;
    end;
    Node := FindRequestValue(RequestObject, 'dataset');
    if not (Node is TJSONString) then
    begin
      SendError(AResponse, 400, 'The request named no dataset. Choose a' +
        ' dataset, then train again.', 'dataset_missing');
      exit;
    end;
    if not FDatasets.Find(Node.AsString, Dataset) then
    begin
      SendError(AResponse, 404, 'There is no such dataset; it may have been' +
        ' deleted. Reload the page, then choose a dataset.', 'dataset_not_found');
      exit;
    end;
    if Dataset.State <> wdsReady then
    begin
      SendError(AResponse, 409, Format('Dataset %s is not finished: only a' +
        ' finished dataset can train a classifier. Finish sending its' +
        ' pictures, then train again.', [Dataset.Name]), 'dataset_not_ready');
      exit;
    end;
    Name := Dataset.Name;
    Node := FindRequestValue(RequestObject, 'name');
    if Node <> nil then
    begin
      if Node is TJSONString then Name := Node.AsString else Name := '';
      if not CheckAddedModelName(Name, ErrorText) then
      begin
        SendError(AResponse, 400, ErrorText, 'name_invalid');
        exit;
      end;
      Name := Trim(Name);
    end;
    TrainingCount := 0;
    for CategoryPos := 0 to High(Dataset.Categories) do
      Inc(TrainingCount, Dataset.Categories[CategoryPos].PictureCounts[wdpTraining]);
    IsAccepted := CheckClassifierSettings(RequestObject, TrainingCount,
      Settings, Status, ErrorCode, ErrorText);
    Node := FindRequestValue(RequestObject, 'layers');
    IsOwnNetwork := Node <> nil;
    if not IsOwnNetwork then Layers := ReadyMadeLayerSpecs()
    else if IsAccepted and not ReadNetworkLayers(Node, Layers, NetworkError) then
      IsAccepted := WebUIRefuse(400, NetworkError.Code, NetworkError.Text,
        Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  if not IsAccepted then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  // The check's own build: a list it refuses never reaches the job.
  if IsOwnNetwork then
  begin
    Network := CheckClassifierNetwork(Layers, Length(Dataset.Categories));
    if Network = nil then
    begin
      SendError(AResponse, 429, NetworkChecksBusyText(), 'network_check_busy');
      exit;
    end;
    try
      if not Network.Booleans['is_valid'] then
      begin
        SendError(AResponse, 400, Network.Objects['error'].Strings['message'],
          Network.Objects['error'].Strings['code']);
        exit;
      end;
    finally
      Network.Free;
    end;
  end;
  // Until the job ends: a delete of the dataset is refused meanwhile.
  if not FDatasets.Reserve(Dataset.Id) then
  begin
    SendError(AResponse, 409, Format('Dataset %s was deleted or changed just' +
      ' now. Reload the page, then train again.', [Dataset.Name]),
      'dataset_not_ready');
    exit;
  end;
  JobId := Handler.JobSystem.Submit(TWebUIClassifierTrainingJob.Create(
    FCatalogue, FDatasets, Handler.JobSystem.CheckpointSlot, FDataDir, Dataset,
    Name, Settings, Layers, IsOwnNetwork, Handler.Options.TestStepDelayMs));
  Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
    SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create())
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

end.
