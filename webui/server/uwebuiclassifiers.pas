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
//   GET  /api/classifier-training   the settings' defaults and limits;
//        ?dataset=<id>              + the trained models it can continue
//                                   and those whose layers it can reuse
//        ?start_from=<model id>     + the datasets that model can train further on
//        ?reuse_from=<model id>     + that model, when its layers can be reused
//   POST /api/classifier-training   {"dataset": "<id>", "name"?, settings?,
//                                    "layers"?, "start_from"? or
//                                    "reuse_from"?}
// The HTTP thread checks the request and reserves the dataset (uwebuidatasets)
// until the job ends; a TWebUIClassifierTrainingJob (kind "training", compute
// lane) builds the ready-made network or the request's layer list
// (uwebuinetworks), copies a trained model's layers into it when the request
// reuses one, or loads the trained model it continues, trains it with
// TNeuralImageLoadingFit
// over the dataset's training/ and held-out/ folders, keeps the network of
// its best held-out accuracy in <data>/classifiers/<folder>/ and lists it as a
// model of task "classify" (uwebuicheckpoints). "Category" is the code's word
// for what the page calls a class.

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver, neuralnetwork, neuralfit,
  uwebuijobs, uwebuihttp, uwebuicheckpoints, uwebuidatasets, uwebuinetworks;

const
  csWebUIClassifierTrainingPath = '/api/classifier-training';
  csWebUITrainingJobKind = 'training';
  // Default preview size without a dataset. Training uses the dataset size.
  csWebUIClassifierInputSide = 64;
  // Beside csWebUIClassifierModelFile: the category names in network output
  // order, and the training record.
  csWebUIClassifierCategoriesFile = 'categories.json';
  csWebUIClassifierRecordFile = 'training.json';
  // A folder of a training that has not ended yet.
  csWebUIPartialClassifierExtension = '.partial';
  // A folder whose network could not be listed; no start deletes it.
  csWebUIKeptClassifierExtension = '.kept';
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
  // The most epochs a chain of continued trainings holds in all: ten trainings
  // of the most epochs one takes. Bounds a record's epoch list and stretches.
  csWebUIClassifierMaxChainEpochs = 10 * csWebUIClassifierMaxEpochs;
  csWebUIClassifierMaxBatchSize = 1024;
  // CheckLearningRate reads a decay of 0.5 and more as 1 - decay.
  csWebUIClassifierMaxRateDecay = 0.49;
  csWebUIClassifierMaxL2Decay = 0.1;
  csWebUIClassifierMaxMomentum = 0.99;
  csWebUIClassifierMaxColourShift = 0.3;

type
  // A checked training request.
  TWebUIClassifierSettings = record
    OptimizerPos: integer;        // in csWebUIClassifierOptimizers
    LearningRate, LearningRateDecay, L2Decay, Momentum: double;
    // The most a channel's strength changes at random (ChannelShiftRate).
    ColourShift: double;
    Epochs, BatchSize, InputWidth, InputHeight: integer;
    HasFlip, HasGrey: boolean;
  end;

  // What a trained classifier's folder says about it (ReadTrainedClassifierFacts).
  TWebUITrainedClassifierFacts = record
    CategoryNames: SysUtils.TStringArray;
    // The name given to the training; '' when the record has none.
    Name: string;
    InputWidth, InputHeight: integer;
    IsLegacyInput: boolean;
    // The held-out pass: each answer the average over the picture, its flip
    // (HasFlip) and its centre crop (CropSize >= 2), when IsAveraged.
    IsAveraged, HasFlip: boolean;
    CropSize: integer;
    DatasetId, DatasetName: string;
    // The record's network: NetworkKind '' when it has none (trained before
    // the record kept it).
    NetworkKind: string;
    NetworkLayerCount: integer;
    // The layers of that network; LayersProblem says why they cannot be read.
    Layers: TWebUILayerSpecArray;
    LayersProblem: string;
    // The trained model this training continued, as it was then; StartId ''
    // when it started from nothing.
    StartId, StartName: string;
    StartEpochs: integer;
    // The trained model whose layers this training reused; ReusedId '': none.
    ReusedId, ReusedName: string;
    HeldOutAccuracy: double;
    HeldOutCounted, HeldOutPictures, EpochsDone: integer;
    // The epoch whose network classifier.nn holds (best_epoch; EpochsDone for
    // a record without it): a continued training goes on from it.
    BestEpoch: integer;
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
    procedure HandleDetails(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // The trained classifier listed as Id and its facts; false with the refusal,
    // its code after FieldName (start_from or reuse_from).
    function FindStart(const FieldName, Id: string; out Entry: TWebUICheckpointEntry;
      out Facts: TWebUITrainedClassifierFacts; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
    // The classifiers Dataset can continue (same classes and size) and those
    // whose layers it can reuse (same size), newest first.
    procedure AddStartingPoints(Reply: TJSONObject; const Dataset: TWebUIDataset);
    // Offer to resize the selected dataset, or the original when none was selected.
    procedure AddMatchingDatasets(Reply: TJSONObject;
      const Facts: TWebUITrainedClassifierFacts; ResizeDatasetId: string);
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
// Checks the network's input and output against the record and class names.
function LoadTrainedClassifierNetwork(const Folder: string;
  const Facts: TWebUITrainedClassifierFacts): TNNet;
// Value rounded to the 7 significant digits of the library's single precision:
// a typed setting, a rate the fit ran with, or an output, as it was.
function SinglePrecisionNumber(Value: double): double;
// The category names and training record of the trained classifier in Folder;
// raises with a sentence when a file is missing, malformed or of another input.
function ReadTrainedClassifierFacts(const Folder: string):
  TWebUITrainedClassifierFacts;
// '' when CategoryNames (the classes of the trained model ModelName) are the
// category names of Dataset in the same order, else the first difference and SameRuleText.
function CategoryMismatchText(const ModelName: string;
  const CategoryNames: SysUtils.TStringArray; const Dataset: TWebUIDataset;
  const SameRuleText: string): string;
// False with 409 dataset_unavailable when the picture sizes of Dataset are unknown.
function CheckDatasetSizesKnown(const Dataset: TWebUIDataset;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// Keep input_side for older clients when both dimensions are equal.
procedure AddClassifierInputSize(Reply: TJSONObject; Width, Height: integer);
// {"kind", "layer_count"} of the network of Facts; nil when the record has none.
function TrainedNetworkFactsJSON(const Facts: TWebUITrainedClassifierFacts):
  TJSONObject;
// {"id", "name", "epochs"} of the model the training of Facts continued; nil
// when it started from nothing.
function TrainedStartFactsJSON(const Facts: TWebUITrainedClassifierFacts):
  TJSONObject;
// {"id", "name"} of the model whose layers the training of Facts reused, or nil.
function TrainedReuseFactsJSON(const Facts: TWebUITrainedClassifierFacts):
  TJSONObject;
// Checks the training settings against Dataset's picture count and resolution.
function CheckClassifierSettings(RequestObject: TJSONObject;
  const Dataset: TWebUIDataset; out Settings: TWebUIClassifierSettings;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// The defaults and limits shared by all GET /api/classifier-training replies.
function ClassifierTrainingLimitsJSON(): TJSONObject;
// Makes <DataDir>/classifiers/<FolderName>.partial/ under a new time id and
// returns it with its trailing delimiter; raises with a sentence.
function MakePartialClassifierFolder(const DataDir: string;
  out FolderName: string): string;
// Name when CheckAddedModelName takes it, else DatasetName, else a general one.
function TrainedClassifierName(const Name, DatasetName: string): string;
// The added-models.json item (without "id" and "sources") of the trained
// classifier in Folder, whose files ReadTrainedClassifierFacts read as Facts.
function TrainedClassifierItem(const Folder, Name: string;
  const Facts: TWebUITrainedClassifierFacts): TJSONObject;
// A copy of a training record of any origin with only the fields the server
// reads, each of its type; never the texts that may hold paths (ended_early).
function PortableTrainingRecord(TrainingRecord: TJSONObject): TJSONObject;
// Message without its last full stop, to go on inside a sentence.
function WithoutFullStop(const Message: string): string;
// At start: lists the unlisted trained classifiers of <DataDir>/classifiers or
// keeps them, deletes only folders without a network; the lines to print.
function RestoreClassifierFolders(const DataDir: string;
  Catalogue: TWebUICheckpointCatalogue; out RemovedCount: integer): string;

implementation

uses
  Math, jsonparser, neuralvolume, neuralthread, neuraldatasets, neuralchathttp,
  neuralhfhub, uwebuioutputs, uwebuisettings;

const
  csContinueRuleText = 'A model trains further only on a dataset with the same' +
    ' classes in the same order.';

type
  // Raised with the sentence a failed training shows.
  EWebUITrainingError = class(Exception);
  // A file is there but could not be read, perhaps only for now.
  EWebUIFileReadError = class(EWebUITrainingError);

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
    // The trained model this training continues ('' none): its name (at the
    // submit, then at the start) and the epoch of its saved network, the
    // fit's InitialEpoch.
    FStartId, FStartName: string;
    FStartEpochs: integer;
    FStartRecord: TJSONObject;    // its training.json, read at the start
    // The trained model whose layers this training copies ('' none).
    FReusedId, FReusedName: string;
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
    FEarlyEndReason: string;      // a failure ended the fit after a kept epoch
    FThreads: integer;
    FBatchSize: integer;          // the requested one, cut to a multiple of FThreads
    FBatchesPerEpoch: integer;
    FEpochStartStep: integer;
    FEpochStartTick: QWord;
    FBestAccuracy: double;
    FBestEpoch: integer;          // 0: no epoch's network was saved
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
    // Saves FNN and its training record as the best so far, so that a crash at
    // any step leaves a pair a start can list; false with FSaveError.
    function SaveBestNetwork(Epoch: integer; HeldOutAccuracy: double): boolean;
    // HeldOutAccuracyText of Accuracy on this training's held-out pictures.
    function AccuracyText(Accuracy: double): string;
    // {"kind": "ready_made" or "own", "layers"}: the record's and result's;
    // reused layers keep their source's kind; a continued training's is its start's or null.
    function NetworkJSON(): TJSONData;
    // Reserves the listed trained model TrainedId against a removal; its folder,
    // and Name as it is now. Raises when it is gone: "..., so <Consequence>. ...".
    function ReserveTrained(const TrainedId: string; var Name: string;
      const Consequence: string): string;
    // Builds the reused model's network for this dataset's classes in FNN and
    // copies all its weights but the class layer's; raises a sentence.
    procedure TakeReused();
    function ReusedFromJSON(): TJSONObject;
    // Reserves the starting model while it loads its network into FNN and
    // reads its record; raises a sentence when it is gone or does not fit.
    procedure TakeStart();
    function StartFromJSON(): TJSONObject;
    // The starting model's epochs, then this training's.
    function AllEpochsJSON(): TJSONArray;
    // The starting model's stretches (one made from an older record without
    // them), then this training's with its settings.
    function StretchesJSON(): TJSONArray;
    // The text of csWebUIClassifierRecordFile up to now; EndedEarly '': none.
    function TrainingRecordText(const EndedEarly: string): string;
    // The kept classifier's folder name below <data>/classifiers: lists it.
    function Publish(const PartialFolder, FolderName: string):
      TWebUICheckpointEntry;
    // Moves a network Publish could not list to <folder>.kept; the sentences
    // that say so and where it is.
    function KeepUnlisted(const PartialFolder, FolderName: string;
      Failure: Exception): string;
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
      const AStartId, AStartName: string; AStartEpochs: integer;
      const AReusedId, AReusedName: string; AStepDelayMs: integer);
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
  csOtherStartText = 'A training that reuses the layers of a trained model' +
    ' takes its network from that model. Leave out "layers" and "start_from",' +
    ' or leave out "reuse_from".';
  csSettingsAdvice = ' Change it in the training settings, or leave it empty' +
    ' to use the default.';
  csRequestFields: array[0..16] of string = ('dataset', 'name', 'optimizer',
    'learning_rate', 'epochs', 'batch_size', 'learning_rate_decay',
    'l2_decay', 'momentum', 'flip', 'grey', 'colour_shift', 'layers',
    'start_from', 'reuse_from', 'input_width', 'input_height');
  // The library's own best-model file and log, in the partial folder.
  csFitFileBase = 'fit';
  // ended_early of a record written while the training still runs.
  csProgramStoppedText = 'The program stopped during the training';

// The JSON of FileName; raises EWebUITrainingError with a sentence when it
// cannot be read (EWebUIFileReadError when its content is not the reason).
function ReadJSONFile(const FileName: string): TJSONData;
begin
  try
    Result := uwebuioutputs.ReadJSONFile(FileName);
  except
    on E: Exception do
    begin
      if (E is EOutOfMemory) or
        ((E is EStreamError) and not IsFileMissing(FileName)) then
        raise EWebUIFileReadError.CreateFmt('%s could not be read (%s).',
          [FileName, E.Message]);
      raise EWebUITrainingError.CreateFmt('%s could not be read (%s).',
        [FileName, E.Message]);
    end;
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
var
  Facts: TWebUITrainedClassifierFacts;
begin
  Facts := ReadTrainedClassifierFacts(Folder);
  CategoryNames := Facts.CategoryNames;
  Result := LoadTrainedClassifierNetwork(Folder, Facts);
end;

// True when the last byte of FileName ends a line, as in every whole file
// TNNet.SaveToFile wrote: LoadFromFile only prints that a file is cut short.
function EndsWithLineEnd(const FileName: string): boolean;
var
  Stream: TFileStream;
begin
  Stream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    Result := Stream.Size > 0;
    if not Result then exit;
    Stream.Seek(-1, soFromEnd);
    Result := Stream.ReadByte() = 10;
  finally
    Stream.Free;
  end;
end;

function LoadTrainedClassifierNetwork(const Folder: string;
  const Facts: TWebUITrainedClassifierFacts): TNNet;
var
  InputLayer: TNNetLayer;
  Prefix: string;
begin
  Prefix := IncludeTrailingPathDelimiter(Folder);
  if not EndsWithLineEnd(Prefix + csWebUIClassifierModelFile) then
    raise EWebUITrainingError.CreateFmt('%s is cut short.',
      [Prefix + csWebUIClassifierModelFile]);
  Result := TNNet.Create();
  try
    Result.LoadFromFile(Prefix + csWebUIClassifierModelFile);
    if Result.Layers.Count = 0 then InputLayer := nil
    else InputLayer := Result.Layers[0];
    if not (InputLayer is TNNetInput) or
      (InputLayer.Output.SizeX <> Facts.InputWidth) or
      (InputLayer.Output.SizeY <> Facts.InputHeight) or
      (InputLayer.Output.Depth <> 3) or
      (Result.GetLastLayer().Output.Size <> Length(Facts.CategoryNames)) then
      raise EWebUITrainingError.CreateFmt('%s does not hold a network for' +
        ' %d x %d RGB pictures with %d outputs, one per class.',
        [Prefix + csWebUIClassifierModelFile, Facts.InputWidth,
        Facts.InputHeight, Length(Facts.CategoryNames)]);
  except
    Result.Free;
    raise;
  end;
end;

function ReadTrainedClassifierFacts(const Folder: string):
  TWebUITrainedClassifierFacts;
const
  LegacyInputSide = 64;
var
  Root: TJSONData;
  TrainingRecord, Input, Pass, Dataset, Network, Start: TJSONObject;
  Averaged: TJSONArray;
  ItemPos: integer;
  Prefix, RecordName: string;
  LayersError: TWebUINetworkError;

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
    Result.Name := TrainingRecord.Get('name', '');
    Input := NeedObject(TrainingRecord, 'input');
    if (NeedWhole(Input, 'depth', 1, MaxInt) <> 3) or
      (Input.Get('encoding', '') <> 'csEncodeRGB') then
      Malformed('the input must be RGB pictures');
    Result.IsLegacyInput := Input.Find('side') <> nil;
    if Result.IsLegacyInput then
    begin
      if (Input.Find('width') <> nil) or (Input.Find('height') <> nil) or
        (NeedWhole(Input, 'side', 1, MaxInt) <> LegacyInputSide) or
        (Input.Get('resizing', '') <> 'stretched') then
        Malformed('legacy input must use pictures stretched to 64 x 64');
      Result.InputWidth := LegacyInputSide;
      Result.InputHeight := LegacyInputSide;
    end
    else
    begin
      Result.InputWidth := NeedWhole(Input, 'width', 1, MaxInt);
      Result.InputHeight := NeedWhole(Input, 'height', 1, MaxInt);
      if not IsValidClassifierInputSize(Result.InputWidth, Result.InputHeight)
        or (Input.Get('resizing', '') <> 'none') then
        Malformed('the input must have a supported size without resizing');
    end;
    Pass := NeedObject(TrainingRecord, 'held_out_pass');
    if not (Pass.Find('averaged') is TJSONArray) then
      Malformed('"averaged" is not a list');
    Averaged := Pass.Arrays['averaged'];
    for ItemPos := 0 to Averaged.Count - 1 do
      if Averaged.Items[ItemPos].AsJSON = '"flip"' then Result.HasFlip := true
      else if Result.IsLegacyInput and
        (Averaged.Items[ItemPos].AsJSON = '"centre_crop"') then
        Result.CropSize := NeedWhole(Pass, 'crop_size', 2, Result.InputWidth - 1)
      else if Averaged.Items[ItemPos].AsJSON <> '"picture"' then
        Malformed('"averaged" holds ' + Averaged.Items[ItemPos].AsJSON);
    Result.IsAveraged := Averaged.Count > 1;
    Result.HeldOutPictures := NeedWhole(Pass, 'pictures', 0, MaxInt);
    Result.HeldOutCounted := NeedWhole(Pass, 'pictures_counted', 0,
      Result.HeldOutPictures);
    Dataset := NeedObject(TrainingRecord, 'dataset');
    Result.DatasetId := Dataset.Get('id', '');
    Result.DatasetName := Dataset.Get('name', '');
    if TrainingRecord.Find('network') is TJSONObject then
    begin
      Network := TrainingRecord.Objects['network'];
      Result.NetworkKind := Network.Get('kind', '');
      if ((Result.NetworkKind <> 'ready_made') and (Result.NetworkKind <> 'own'))
        or not (Network.Find('layers') is TJSONArray) then
        Malformed('"network" is not a ready-made or own list of layers');
      Result.NetworkLayerCount := Network.Arrays['layers'].Count;
      if not ReadNetworkLayers(Network.Arrays['layers'], Result.Layers,
        LayersError) then Result.LayersProblem := LayersError.Text;
    end;
    if TrainingRecord.Find('start_from') is TJSONObject then
    begin
      Start := TrainingRecord.Objects['start_from'];
      Result.StartId := Start.Get('id', '');
      Result.StartName := Start.Get('name', '');
      Result.StartEpochs := NeedWhole(Start, 'epochs', 1,
        csWebUIClassifierMaxChainEpochs);
      if Result.StartId = '' then Malformed('"start_from" names no model');
    end;
    if TrainingRecord.Find('reused_from') is TJSONObject then
    begin
      Result.ReusedId := TrainingRecord.Objects['reused_from'].Get('id', '');
      Result.ReusedName := TrainingRecord.Objects['reused_from'].Get('name', '');
    end;
    if not (TrainingRecord.Find('best_held_out_accuracy') is TJSONNumber) or
      not InRange(TrainingRecord.Floats['best_held_out_accuracy'], 0, 1) then
      Malformed('"best_held_out_accuracy" is not a number from 0 to 1');
    Result.HeldOutAccuracy := TrainingRecord.Floats['best_held_out_accuracy'];
    // A continued training adds its epochs to those it started from.
    Result.EpochsDone := NeedWhole(TrainingRecord, 'epochs_done', 1,
      csWebUIClassifierMaxChainEpochs);
    Result.BestEpoch := Result.EpochsDone;
    if TrainingRecord.Find('best_epoch') <> nil then
      Result.BestEpoch := NeedWhole(TrainingRecord, 'best_epoch', 1,
        Result.EpochsDone);
    if (TrainingRecord.Find('epochs') is TJSONArray) and
      (TrainingRecord.Arrays['epochs'].Count > csWebUIClassifierMaxChainEpochs)
      then Malformed(Format('"epochs" lists more than %d epochs',
      [csWebUIClassifierMaxChainEpochs]));
    if (TrainingRecord.Find('stretches') is TJSONArray) and
      (TrainingRecord.Arrays['stretches'].Count >
      csWebUIClassifierMaxChainEpochs) then
      Malformed(Format('"stretches" lists more than %d trainings',
      [csWebUIClassifierMaxChainEpochs]));
    Result.TrainedMs := NeedWhole(TrainingRecord, 'trained_ms', 0, High(int64));
  finally
    Root.Free;
  end;
end;

function CategoryMismatchText(const ModelName: string;
  const CategoryNames: SysUtils.TStringArray; const Dataset: TWebUIDataset;
  const SameRuleText: string): string;
var
  CategoryPos: integer;
begin
  Result := '';
  if Length(CategoryNames) <> Length(Dataset.Categories) then
    Exit(Format('%s has %d classes, but dataset %s has %d.', [ModelName,
      Length(CategoryNames), Dataset.Name, Length(Dataset.Categories)]) +
      ' ' + SameRuleText);
  for CategoryPos := 0 to High(CategoryNames) do
    if CategoryNames[CategoryPos] <> Dataset.Categories[CategoryPos].Name then
      Exit(Format('Class %d of %s is "%s", but class %d of dataset %s is' +
        ' "%s".', [CategoryPos + 1, ModelName, CategoryNames[CategoryPos],
        CategoryPos + 1, Dataset.Name, Dataset.Categories[CategoryPos].Name]) +
        ' ' + SameRuleText);
end;

procedure AddClassifierInputSize(Reply: TJSONObject; Width, Height: integer);
begin
  Reply.Add('input_width', Width);
  Reply.Add('input_height', Height);
  if Width = Height then Reply.Add('input_side', Width);
end;

function TrainedNetworkFactsJSON(const Facts: TWebUITrainedClassifierFacts):
  TJSONObject;
begin
  if Facts.NetworkKind = '' then Exit(nil);
  Result := TJSONObject.Create(['kind', Facts.NetworkKind, 'layer_count',
    Facts.NetworkLayerCount]);
end;

function TrainedStartFactsJSON(const Facts: TWebUITrainedClassifierFacts):
  TJSONObject;
begin
  if Facts.StartId = '' then Exit(nil);
  Result := TJSONObject.Create(['id', Facts.StartId, 'name', Facts.StartName,
    'epochs', Facts.StartEpochs]);
end;

function TrainedReuseFactsJSON(const Facts: TWebUITrainedClassifierFacts):
  TJSONObject;
begin
  if Facts.ReusedId = '' then Exit(nil);
  Result := TJSONObject.Create(['id', Facts.ReusedId, 'name', Facts.ReusedName]);
end;

function CheckDatasetSizesKnown(const Dataset: TWebUIDataset;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Result := Dataset.Resolution.IsKnown();
  if not Result then
    WebUIRefuse(409, 'dataset_unavailable', Format('The server could not' +
      ' check the picture sizes in %s. Check that all pictures are readable,' +
      ' then restart the server to scan them again.', [Dataset.Name]),
      Status, ErrorCode, ErrorText);
end;

function CheckDatasetInput(const Dataset: TWebUIDataset; InputWidth,
  InputHeight: integer; const NetworkName: string; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  if not CheckDatasetSizesKnown(Dataset, Status, ErrorCode, ErrorText) then
    Exit(false);
  if not Dataset.Resolution.IsUniform() then
    Exit(WebUIRefuse(400, 'dataset_resolution_mixed', Format('Dataset %s has' +
      ' pictures of different sizes. Choose a dataset where every training' +
      ' and held-out picture has the same width and height.', [Dataset.Name]),
      Status, ErrorCode, ErrorText));
  if (InputWidth <> Dataset.Resolution.MinWidth) or
    (InputHeight <> Dataset.Resolution.MinHeight) then
    Exit(WebUIRefuse(400, 'input_size_mismatch', Format('%s takes %d x %d' +
      ' pictures, but dataset %s has %d x %d pictures. Choose a dataset or' +
      ' network with the same width and height.', [NetworkName, InputWidth,
      InputHeight, Dataset.Name, Dataset.Resolution.MinWidth,
      Dataset.Resolution.MinHeight]), Status, ErrorCode, ErrorText));
  Result := true;
end;

function CanContinue(const ModelName: string;
  const Facts: TWebUITrainedClassifierFacts; const Dataset: TWebUIDataset;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Result := CheckDatasetInput(Dataset, Facts.InputWidth, Facts.InputHeight,
    ModelName, Status, ErrorCode, ErrorText);
  if not Result then exit;
  ErrorText := CategoryMismatchText(ModelName, Facts.CategoryNames, Dataset,
    csContinueRuleText);
  if ErrorText <> '' then
  begin
    Status := 400;
    ErrorCode := 'categories_differ';
    Result := false;
  end;
end;

// True when the record of Facts gives the layers of its network and one of them
// has learned weights.
function HasReusableLayers(const ModelName: string;
  const Facts: TWebUITrainedClassifierFacts; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  LayerPos: integer;
begin
  if Facts.NetworkKind = '' then
    Exit(WebUIRefuse(409, 'reuse_from_no_network', ModelName + ' has no record' +
      ' of its network, so its layers cannot be reused. Choose another model.',
      Status, ErrorCode, ErrorText));
  if Facts.LayersProblem <> '' then
    Exit(WebUIRefuse(409, 'reuse_from_unusable', Format('The layers in the' +
      ' record of %s cannot be read, so they cannot be reused: %s Choose' +
      ' another model.', [ModelName, Facts.LayersProblem]), Status, ErrorCode,
      ErrorText));
  for LayerPos := 0 to High(Facts.Layers) do
    if Facts.Layers[LayerPos].Kind in [wlkConvolution, wlkFullyConnected] then
      Exit(true);
  Result := WebUIRefuse(400, 'reuse_from_no_weights', ModelName + ' has no' +
    ' convolution or fully connected layer before its class layer, so there is' +
    ' nothing to reuse. Choose another model.', Status, ErrorCode, ErrorText);
end;

function CheckClassifierSettings(RequestObject: TJSONObject;
  const Dataset: TWebUIDataset; out Settings: TWebUIClassifierSettings;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  NetworkError: TWebUINetworkError;
  CategoryPos, TrainingCount, OptimizerPos: integer;

  function ReadSettingNumber(const Name, Caption: string; Low, High,
    Default: double; IsWhole: boolean; out Value: double): boolean;
  begin
    Result := CheckAdvancedNumber(RequestObject, Name, Caption, Low, High,
      IsWhole, Node, Status, ErrorCode, ErrorText, csSettingsAdvice);
    if Node = nil then Value := Default
    else if Result then Value := Node.AsFloat;
  end;

  // Refuses with <Name>_invalid.
  function ReadSettingBoolean(const Name, Caption: string; Default: boolean;
    out Value: boolean): boolean;
  begin
    Result := true;
    Value := Default;
    Node := FindRequestValue(RequestObject, Name);
    if Node = nil then exit;
    if not (Node is TJSONBoolean) then
      Exit(WebUIRefuse(400, Name + '_invalid', Caption + ' must be on or off' +
        ' (true or false).', Status, ErrorCode, ErrorText));
    Value := Node.AsBoolean;
  end;

var
  Value: double;
begin
  Settings := Default(TWebUIClassifierSettings);
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  if not ReadClassifierInputSize(RequestObject, Dataset.Resolution,
    Settings.InputWidth, Settings.InputHeight, NetworkError) then
    Exit(WebUIRefuse(400, NetworkError.Code, NetworkError.Text, Status,
      ErrorCode, ErrorText));
  if not CheckDatasetInput(Dataset, Settings.InputWidth, Settings.InputHeight,
    'The network', Status, ErrorCode, ErrorText) then Exit(false);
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
  if not ReadSettingBoolean('flip', 'Flip', true, Settings.HasFlip) then
    Exit(false);
  if not ReadSettingBoolean('grey', 'Grey copies', false, Settings.HasGrey) then
    Exit(false);
  if not ReadSettingNumber('colour_shift', 'The random colour change', 0,
    csWebUIClassifierMaxColourShift, 0, false, Settings.ColourShift) then
    Exit(false);
  TrainingCount := 0;
  for CategoryPos := 0 to High(Dataset.Categories) do
    Inc(TrainingCount, Dataset.Categories[CategoryPos].PictureCounts[wdpTraining]);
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
      'flip', true, 'grey', false, 'colour_shift', 0]),
    'limits', TJSONObject.Create([
      'learning_rate_min', csWebUIClassifierMinRate,
      'learning_rate_max', csWebUIClassifierMaxRate,
      'epochs_min', 1, 'epochs_max', csWebUIClassifierMaxEpochs,
      'chain_epochs_max', csWebUIClassifierMaxChainEpochs,
      'batch_size_min', 1, 'batch_size_max', csWebUIClassifierMaxBatchSize,
      'learning_rate_decay_min', 0,
      'learning_rate_decay_max', csWebUIClassifierMaxRateDecay,
      'l2_decay_min', 0, 'l2_decay_max', csWebUIClassifierMaxL2Decay,
      'momentum_min', 0, 'momentum_max', csWebUIClassifierMaxMomentum,
      'colour_shift_min', 0,
      'colour_shift_max', csWebUIClassifierMaxColourShift]),
    'optimizers', Optimizers,
    'staircase_epochs', csWebUIClassifierStaircaseEpochs,
    'cpu_threads', NeuralDefaultThreadCount]);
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

// "95.8% on 24 of 24 pictures".
function HeldOutAccuracyText(Accuracy: double; Counted,
  Count: integer): string;
begin
  Result := Format('%s on %d of %d pictures', [Percent(Accuracy), Counted,
    Count]);
end;

function TrainedClassifierName(const Name, DatasetName: string): string;
var
  ErrorText: string;
begin
  Result := Name;
  if not CheckAddedModelName(Result, ErrorText) then Result := DatasetName;
  if not CheckAddedModelName(Result, ErrorText) then
    Result := 'Trained classifier';
end;

function MakePartialClassifierFolder(const DataDir: string;
  out FolderName: string): string;
var
  ClassifiersFolder: string;

  function IsTaken(const Id: string): boolean;
  begin
    Result := DirectoryExists(ClassifiersFolder + Id) or
      DirectoryExists(ClassifiersFolder + Id + csWebUIPartialClassifierExtension)
      or DirectoryExists(ClassifiersFolder + Id + csWebUIKeptClassifierExtension);
  end;

begin
  ClassifiersFolder := IncludeTrailingPathDelimiter(DataDir) +
    csWebUIClassifiersFolder;
  if IsSymbolicLink(ClassifiersFolder) then
    raise EWebUITrainingError.CreateFmt('%s is a link to another place; this' +
      ' program writes classifiers only into a real folder. Replace the link' +
      ' with a folder, then try again.', [ClassifiersFolder]);
  ClassifiersFolder := ClassifiersFolder + PathDelim;
  FolderName := NewWebUITimeId(@IsTaken);
  Result := ClassifiersFolder + FolderName + csWebUIPartialClassifierExtension +
    PathDelim;
  // CreateDir fails when the folder is there: two makers never share one.
  if not ForceDirectories(ClassifiersFolder) or not CreateDir(Result) then
    raise EWebUITrainingError.CreateFmt('The folder %s could not be made.' +
      ' Check the free space and the rights of %s.', [Result,
      ClassifiersFolder]);
end;

function TrainedClassifierItem(const Folder, Name: string;
  const Facts: TWebUITrainedClassifierFacts): TJSONObject;
var
  ContinuedText: string;
begin
  ContinuedText := '';
  if Facts.StartId <> '' then
    ContinuedText := Format(' Continued from %s after its epoch %d.',
      [Facts.StartName, Facts.StartEpochs])
  else if Facts.ReusedId <> '' then
    ContinuedText := Format(' Reused the layers of %s.', [Facts.ReusedName]);
  Result := TJSONObject.Create([
    'name', Name,
    'task', csWebUIClassifyTask,
    'family', csWebUIImageClassifierFamily,
    'description', Format('Trained on %s: %d classes, %s, held-out' +
      ' accuracy %s.%s', [Facts.DatasetName, Length(Facts.CategoryNames),
      EpochCountText(Facts.EpochsDone), HeldOutAccuracyText(
      Facts.HeldOutAccuracy, Facts.HeldOutCounted, Facts.HeldOutPictures),
      ContinuedText]),
    'added_by_user', true]);
  Result.Add('size_bytes', TJSONInt64Number.Create(HubLocalFileSize(
    IncludeTrailingPathDelimiter(Folder) + csWebUIClassifierModelFile)));
  Result.Add('added_ms', TJSONInt64Number.Create(Facts.TrainedMs));
end;

function WithoutFullStop(const Message: string): string;
begin
  Result := TrimRight(Message);
  if (Result <> '') and (Result[Length(Result)] = '.') then
    SetLength(Result, Length(Result) - 1);
end;

// Renames Folder to NewFolder; false when that exists or the rename fails.
function RenameFolderToNew(const Folder, NewFolder: string): boolean;
begin
  // A Unix rename would replace an empty folder.
  Result := not DirectoryExists(NewFolder) and
    RenameFile(Folder, NewFolder);
end;

// False when the content of FileName is not a whole JSON object; raises
// EWebUIFileReadError when it cannot be read.
function HoldsJSONObject(const FileName: string): boolean;
var
  Root: TJSONData;
begin
  try
    Root := ReadJSONFile(FileName);
    Result := Root is TJSONObject;
    Root.Free;
  except
    on E: EWebUIFileReadError do raise;
    on E: EWebUITrainingError do Result := false;
  end;
end;

function RestoreClassifierFolders(const DataDir: string;
  Catalogue: TWebUICheckpointCatalogue; out RemovedCount: integer): string;
var
  Listed, Names, Lines: TStringList;
  Entries: TWebUICheckpointEntryArray;
  Entry: TWebUICheckpointEntry;
  Info: TSearchRec;
  ItemPos: integer;
  Root, Folder, UnsafePath, Path, Id, ModelFile, NetworkText: string;
  IsRestoring, IsPartial: boolean;

  // An unreadable file counts as a network too.
  function HasNetwork(): boolean;
  begin
    ModelFile := Path + PathDelim + csWebUIClassifierModelFile;
    Result := not IsFileMissing(ModelFile) and
      (HubLocalFileSize(ModelFile) <> 0);
  end;

  procedure Keep(const KeptText: string);
  var
    KeptFolder: string;
  begin
    KeptFolder := Folder + Id + csWebUIKeptClassifierExtension;
    if RenameFolderToNew(Path, KeptFolder) then
      Lines.Add('Classifiers:       kept ' + KeptText + ' in ' + KeptFolder)
    else
      Lines.Add(Format('Classifiers:       kept %s in %s, which could not be' +
        ' renamed to %s', [KeptText, Path, KeptFolder]));
  end;

  procedure CheckNetworkOpens();
  begin
    if HubLocalFileSize(ModelFile) < 0 then
      raise EWebUIFileReadError.CreateFmt('%s could not be opened.', [ModelFile]);
  end;

  // Checks the best network and record of the .partial folder Path and renames
  // it to its final name; raises, with the folder still there, when it cannot.
  procedure FinishPartialFolder();
  var
    FinalFolder, RecordFile: string;
    Facts: TWebUITrainedClassifierFacts;
  begin
    FinalFolder := Folder + Id;
    if DirectoryExists(FinalFolder) then
      raise EWebUITrainingError.CreateFmt('%s exists already.', [FinalFolder]);
    CheckNetworkOpens();
    RecordFile := Path + PathDelim + csWebUIClassifierRecordFile;
    // SaveBestNetwork had renamed the network, not yet its record. A record cut
    // short is Publish's: the one it was to replace is whole.
    if not FileExists(ModelFile + '.tmp') and FileExists(RecordFile + '.tmp')
      and HoldsJSONObject(RecordFile + '.tmp') and
      not ReplaceFileWith(RecordFile + '.tmp', RecordFile) then
      raise EWebUIFileReadError.CreateFmt('%s could not be replaced.',
        [RecordFile]);
    Facts := ReadTrainedClassifierFacts(Path);
    try
      LoadTrainedClassifierNetwork(Path, Facts).Free;
    except
      on E: Exception do
      begin
        if (E is EWebUITrainingError) or (E is EOutOfMemory) or
          (E is EStreamError) then raise;
        raise EWebUITrainingError.CreateFmt('%s does not hold a network (%s).',
          [ModelFile, WithoutFullStop(E.Message)]);
      end;
    end;
    DeleteFile(Path + PathDelim + csFitFileBase + '.nn');
    DeleteFile(Path + PathDelim + csFitFileBase + '.csv');
    // The record's first: alone, a next start would take it for this network's.
    DeleteFile(RecordFile + '.tmp');
    DeleteFile(ModelFile + '.tmp');
    if not RenameFolderToNew(Path, FinalFolder) then
      raise EWebUIFileReadError.CreateFmt('it could not be renamed to %s.',
        [FinalFolder]);
    Path := FinalFolder;
    ModelFile := Path + PathDelim + csWebUIClassifierModelFile;
  end;

  function ListAgain(): TWebUICheckpointEntry;
  var
    Facts: TWebUITrainedClassifierFacts;
    Item: TJSONObject;
  begin
    CheckNetworkOpens();
    Facts := ReadTrainedClassifierFacts(Path);
    Item := TrainedClassifierItem(Path, TrainedClassifierName(Facts.Name,
      Facts.DatasetName), Facts);
    try
      Result := Catalogue.AddTrainedEntry(Item, Id);
    finally
      Item.Free;
    end;
  end;

begin
  Result := '';
  RemovedCount := 0;
  Root := IncludeTrailingPathDelimiter(ExpandFileName(DataDir));
  Folder := Root + csWebUIClassifiersFolder;
  if IsSymbolicLink(Folder) then exit;
  Folder := Folder + PathDelim;
  IsRestoring := not Catalogue.MayHideAddedModels();
  Listed := TStringList.Create;
  Names := TStringList.Create;
  Lines := TStringList.Create;
  try
    Listed.Sorted := true;
    Entries := Catalogue.Entries();
    for ItemPos := 0 to High(Entries) do
      if Entries[ItemPos].IsTrainedByUser() then
        Listed.Add(Entries[ItemPos].Sources[0].TrainedFolderName);
    // Only a folder name the training gives; a link is never followed.
    if FindFirst(Folder + '*', faDirectory or faSymLink, Info) = 0 then
    try
      repeat
        if ((Info.Attr and faDirectory) <> 0) and IsSafeCheckpointPath(Root,
          Folder + Info.Name + PathDelim + csWebUIClassifierModelFile,
          UnsafePath) then Names.Add(Info.Name);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
    Names.Sort;
    for ItemPos := 0 to Names.Count - 1 do
    begin
      Path := Folder + Names[ItemPos];
      Id := Names[ItemPos];
      IsPartial := ExtractFileExt(Id) = csWebUIPartialClassifierExtension;
      if IsPartial then Id := ChangeFileExt(Id, '');
      if not IsWebUITimeId(Id) or (not IsPartial and (not IsRestoring or
        (Listed.IndexOf(Id) >= 0))) then continue;
      if not HasNetwork() then
      begin
        if RemoveFolderTree(Path) then Inc(RemovedCount);
        continue;
      end;
      if not IsRestoring then continue;
      NetworkText := 'a trained classifier';
      if IsPartial then NetworkText := 'the network of an unfinished training';
      try
        if IsPartial then FinishPartialFolder();
        Entry := ListAgain();
        if IsPartial then
          Lines.Add(Format('Classifiers:       the training of "%s" was cut' +
            ' off and is listed with its best network (%s)', [Entry.Name, Path]))
        else
          Lines.Add(Format('Classifiers:       "%s" was missing in %s and is' +
            ' listed again (%s)', [Entry.Name, csWebUIAddedModelsFile, Path]));
      except
        on E: EWebUIAddedModelsSaveError do
        begin
          IsRestoring := false;
          Lines.Add(Format('Classifiers:       the trained classifiers in %s' +
            ' that %s does not name are not listed. %s', [Folder,
            csWebUIAddedModelsFile, E.Message]));
        end;
        on E: Exception do
          // Only invalid content: any other failure may be gone next time.
          if ((E is EWebUITrainingError) or (E is EWebUICatalogueError)) and
            not (E is EWebUIFileReadError) then
            Keep(Format('%s that cannot be listed (%s)', [NetworkText,
              WithoutFullStop(E.Message)]))
          else
            Lines.Add(Format('Classifiers:       %s in %s is not listed (%s).' +
              ' The next start tries again.', [NetworkText, Path,
              WithoutFullStop(E.Message)]));
      end;
    end;
    Result := Lines.Text;
  finally
    Lines.Free;
    Names.Free;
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
  Result.Add('grey', Settings.HasGrey);
  Result.Add('colour_shift', SinglePrecisionNumber(Settings.ColourShift));
  Result.Add('staircase_epochs', csWebUIClassifierStaircaseEpochs);
end;

// How a picture becomes the network's input, as the training record gives it.
function InputJSON(const Settings: TWebUIClassifierSettings): TJSONObject;
begin
  Result := TJSONObject.Create(['width', Settings.InputWidth, 'height',
    Settings.InputHeight, 'depth', 3, 'encoding', 'csEncodeRGB',
    'resizing', 'none']);
end;

// Each held-out prediction uses the whole picture and optionally its flip.
function HeldOutPassJSON(Fit: TNeuralImageLoadingFit; Counted,
  Count: integer): TJSONObject;
var
  Averaged: TJSONArray;
begin
  Averaged := TJSONArray.Create(['picture']);
  if Fit.MultipleSamplesAtValidation and Fit.HasFlipX then Averaged.Add('flip');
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
  const AStartId, AStartName: string; AStartEpochs: integer;
  const AReusedId, AReusedName: string; AStepDelayMs: integer);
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
  FStartId := AStartId;
  FStartName := AStartName;
  FStartEpochs := AStartEpochs;
  FReusedId := AReusedId;
  FReusedName := AReusedName;
  FStepDelayMs := AStepDelayMs;
  FIsReserved := true;
  FEpochList := TJSONArray.Create;
  SetResultValue('dataset', TJSONObject.Create(['id', FDataset.Id, 'name',
    FDataset.Name]));
  // The title cuts a long name; the page's Trainings list shows it whole.
  SetResultValue('name', TJSONString.Create(FName));
  SetResultValue('input_width', TJSONIntegerNumber.Create(FSettings.InputWidth));
  SetResultValue('input_height', TJSONIntegerNumber.Create(FSettings.InputHeight));
  SetResultValue('epoch_count', TJSONIntegerNumber.Create(FStartEpochs +
    FSettings.Epochs));
  if FStartId <> '' then SetResultValue('start_from', StartFromJSON());
  if FReusedId <> '' then SetResultValue('reused_from', ReusedFromJSON());
  SetResultValue('network', NetworkJSON());
  SetResultValue('epochs', TJSONArray.Create);
  SetResultValue('classifier', TJSONNull.Create);
  SetResultValue('stopped', TJSONBoolean.Create(false));
  SetResultValue('ended_early', TJSONNull.Create);
end;

destructor TWebUIClassifierTrainingJob.Destroy;
begin
  // A job freed by a refused Submit never reached Finished.
  ReleaseDataset();
  FEpochList.Free;
  FStartRecord.Free;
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

function TWebUIClassifierTrainingJob.AccuracyText(Accuracy: double): string;
begin
  Result := HeldOutAccuracyText(Accuracy, FHeldOutCounted, FHeldOutCount);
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
  // Of this training's epochs; the detail counts on from the starting model's.
  EpochPos := FFit.CurrentEpoch - FStartEpochs;
  Inc(FEpochHitCount, FFit.BatchHitCount);
  Inc(FEpochPictureCount, FFit.BatchHitCount + FFit.BatchMissCount);
  ReportProgress((EpochPos * FBatchesPerEpoch + StepInEpoch) /
    (FSettings.Epochs * FBatchesPerEpoch), StepInEpoch, FBatchesPerEpoch,
    Format('Epoch %d of %d', [FFit.CurrentEpoch + 1, FStartEpochs +
    FSettings.Epochs]));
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
  SetResultValue('epochs', AllEpochsJSON());
  // The first epoch's network, then each better one; the network is the one
  // just measured (AvgWeightEpochCount 1). A failed save leaves the last one.
  if (FBestEpoch = 0) or (HeldOutAccuracy > FBestAccuracy) then
  begin
    if not SaveBestNetwork(Epoch, HeldOutAccuracy) then
    begin
      FFit.ShouldQuit := true;
      exit;
    end;
    SetResultValue('best_epoch', TJSONIntegerNumber.Create(FBestEpoch));
    SetResultValue('best_held_out_accuracy',
      TJSONFloatNumber.Create(WebUISettingNumber(FBestAccuracy)));
  end;
  // The training is complete once its last epoch is measured: a Stop from now
  // on is too late. A Stop during the pass ends the training here.
  if Epoch >= FStartEpochs + FSettings.Epochs then EndCancel()
  else if CancelRequested then FFit.ShouldQuit := true;
end;

function TWebUIClassifierTrainingJob.SaveBestNetwork(Epoch: integer;
  HeldOutAccuracy: double): boolean;
var
  RecordFile: string;
  EarlierEpoch: integer;
  EarlierAccuracy: double;
begin
  Result := false;
  RecordFile := ExtractFilePath(FModelFile) + csWebUIClassifierRecordFile;
  EarlierEpoch := FBestEpoch;
  EarlierAccuracy := FBestAccuracy;
  FBestEpoch := Epoch;
  FBestAccuracy := HeldOutAccuracy;
  // FinishPartialFolder reads this order: with the network's .tmp the earlier
  // pair is valid; with only the record's, the record's rename is missing.
  try
    FNN.SaveToFile(FModelFile + '.tmp');
    // On disk before the network's rename, which leaves it the only new record.
    if not WriteTempFile(RecordFile + '.tmp',
      TrainingRecordText(csProgramStoppedText)) or
      not FlushFileToDisk(RecordFile + '.tmp') then
      raise EWebUITrainingError.CreateFmt('%s could not be written',
        [RecordFile + '.tmp']);
    if not ReplaceFileDurably(FModelFile + '.tmp', FModelFile) then
      raise EWebUITrainingError.CreateFmt('%s could not be replaced',
        [FModelFile]);
  except
    on E: Exception do
    begin
      FBestEpoch := EarlierEpoch;
      FBestAccuracy := EarlierAccuracy;
      FSaveError := Format('The network of epoch %d could not be saved (%s).',
        [Epoch, E.Message]);
      DeleteFile(RecordFile + '.tmp');
      DeleteFile(FModelFile + '.tmp');
      exit;
    end;
  end;
  // After a failure the .tmp stays for a start to rename; Publish writes the
  // record anew.
  ReplaceFileDurably(RecordFile + '.tmp', RecordFile);
  Result := true;
end;

function TWebUIClassifierTrainingJob.NetworkJSON(): TJSONData;
const
  csNetworkKinds: array[boolean] of string = ('ready_made', 'own');
begin
  if FStartId = '' then
    Result := TJSONObject.Create(['kind', csNetworkKinds[FIsOwnNetwork],
      'layers', LayerSpecsJSON(FLayers)])
  else if (FStartRecord <> nil) and (FStartRecord.Find('network') is
    TJSONObject) then Result := FStartRecord.Objects['network'].Clone
  else Result := TJSONNull.Create;
end;

// A copy of Data; null for nil.
function CloneOrNull(Data: TJSONData): TJSONData;
begin
  if Data = nil then Result := TJSONNull.Create
  else Result := Data.Clone;
end;

function TWebUIClassifierTrainingJob.ReserveTrained(const TrainedId: string;
  var Name: string; const Consequence: string): string;
var
  Entry: TWebUICheckpointEntry;
begin
  // As BeginCheckpointLoad: a removal answers "in use" while it is reserved.
  FCatalogue.FilesLock.Enter;
  try
    Entry := FCatalogue.FindById(TrainedId);
    if (Entry = nil) or not Entry.IsTrainedByUser() then
      raise EWebUITrainingError.CreateFmt('%s was deleted before this training' +
        ' started, so %s. Choose another starting point, then train again.',
        [Name, Consequence]);
    FCatalogue.Reserve(TrainedId);
    // A rename while the training waited is taken.
    Name := Entry.Name;
    Result := Entry.SnapshotDir(0);
  finally
    FCatalogue.FilesLock.Leave;
  end;
end;

procedure TWebUIClassifierTrainingJob.TakeStart();
var
  Facts: TWebUITrainedClassifierFacts;
  Folder, ErrorCode, Mismatch: string;
  Status: integer;
  Root: TJSONData;
begin
  Folder := ReserveTrained(FStartId, FStartName, 'there is nothing to continue');
  try
    Facts := ReadTrainedClassifierFacts(Folder);
    if not CanContinue(FStartName, Facts, FDataset, Status, ErrorCode,
      Mismatch) then raise EWebUITrainingError.Create(Mismatch);
    // classifier.nn holds the best epoch's network: training goes on from it.
    FStartEpochs := Facts.BestEpoch;
    Root := ReadJSONFile(IncludeTrailingPathDelimiter(Folder) +
      csWebUIClassifierRecordFile);
    // ReadTrainedClassifierFacts read it as an object.
    FStartRecord := Root as TJSONObject;
    FNN := LoadTrainedClassifierNetwork(Folder, Facts);
  finally
    FCatalogue.Unreserve(FStartId);
  end;
end;

// True when CopyWeights can copy every weight of Source into Layer.
function HasSameWeightShape(Layer, Source: TNNetLayer): boolean;
var
  NeuronPos: integer;
begin
  Result := (Layer.ClassType = Source.ClassType) and
    (Layer.Neurons.Count = Source.Neurons.Count);
  if Result then
    for NeuronPos := 0 to Layer.Neurons.Count - 1 do
      if Layer.Neurons[NeuronPos].Weights.Size <>
        Source.Neurons[NeuronPos].Weights.Size then Exit(false);
end;

procedure TWebUIClassifierTrainingJob.TakeReused();
const
  // The class layer and its softmax.
  csClassLayerCount = 2;
var
  Facts: TWebUITrainedClassifierFacts;
  Folder, ErrorCode, Refusal: string;
  Status, LayerPos: integer;
  NetworkError: TWebUINetworkError;
  Source: TNNet;
begin
  Folder := ReserveTrained(FReusedId, FReusedName, 'its layers cannot be' +
    ' reused');
  try
    Facts := ReadTrainedClassifierFacts(Folder);
    if not HasReusableLayers(FReusedName, Facts, Status, ErrorCode, Refusal) or
      not CheckDatasetInput(FDataset, Facts.InputWidth, Facts.InputHeight,
      FReusedName, Status, ErrorCode, Refusal) then
      raise EWebUITrainingError.Create(Refusal);
    FLayers := Facts.Layers;
    FIsOwnNetwork := Facts.NetworkKind = 'own';
    FNN := TNNet.Create();
    if not BuildClassifierNetwork(FNN, FLayers, Length(FDataset.Categories),
      Facts.InputWidth, Facts.InputHeight, nil, NetworkError) then
      raise EWebUITrainingError.Create(NetworkError.Text);
    Source := LoadTrainedClassifierNetwork(Folder, Facts);
    try
      // TNNet.CopyWeights would also copy the class layer.
      for LayerPos := 0 to FNN.Layers.Count - 1 - csClassLayerCount do
      begin
        if (Source.Layers.Count <> FNN.Layers.Count) or not HasSameWeightShape(
          FNN.Layers[LayerPos], Source.Layers[LayerPos]) then
          raise EWebUITrainingError.CreateFmt('The saved network of %s does not' +
            ' have the layers its record names, so its layers cannot be reused.' +
            ' Choose another starting point, then train again.', [FReusedName]);
        FNN.Layers[LayerPos].CopyWeights(Source.Layers[LayerPos]);
      end;
    finally
      Source.Free;
    end;
  finally
    FCatalogue.Unreserve(FReusedId);
  end;
end;

function TWebUIClassifierTrainingJob.ReusedFromJSON(): TJSONObject;
begin
  Result := TJSONObject.Create(['id', FReusedId, 'name', FReusedName]);
end;

function TWebUIClassifierTrainingJob.StartFromJSON(): TJSONObject;
begin
  Result := TJSONObject.Create(['id', FStartId, 'name', FStartName, 'epochs',
    FStartEpochs]);
end;

function TWebUIClassifierTrainingJob.AllEpochsJSON(): TJSONArray;
var
  Carried: TJSONArray;
  EpochPos: integer;
begin
  Result := TJSONArray.Create;
  // Only the epochs up to the saved network's: the later ones are not in it.
  if (FStartRecord <> nil) and (FStartRecord.Find('epochs') is TJSONArray) then
  begin
    Carried := FStartRecord.Arrays['epochs'];
    for EpochPos := 0 to Carried.Count - 1 do
      if (Carried.Items[EpochPos] is TJSONObject) and
        (Carried.Objects[EpochPos].Get('epoch', 0) <= FStartEpochs) then
        Result.Add(Carried.Items[EpochPos].Clone);
  end;
  for EpochPos := 0 to FEpochList.Count - 1 do
    Result.Add(FEpochList.Items[EpochPos].Clone);
end;

// True when Stretches is a list of {first_epoch, epoch_count (whole numbers
// of 1 and more), dataset, settings (objects)} items, as StretchesJSON writes.
function IsStretchList(Stretches: TJSONData): boolean;
var
  ItemPos: integer;
  Item: TJSONObject;
begin
  Result := Stretches is TJSONArray;
  if Result then
    for ItemPos := 0 to Stretches.Count - 1 do
    begin
      if not (Stretches.Items[ItemPos] is TJSONObject) then Exit(false);
      Item := TJSONObject(Stretches.Items[ItemPos]);
      if not (Item.Find('first_epoch') is TJSONIntegerNumber) or
        not (Item.Find('epoch_count') is TJSONIntegerNumber) or
        (Item.Integers['first_epoch'] < 1) or (Item.Integers['epoch_count'] < 1)
        or not (Item.Find('dataset') is TJSONObject) or
        not (Item.Find('settings') is TJSONObject) then Exit(false);
    end;
end;

function TWebUIClassifierTrainingJob.StretchesJSON(): TJSONArray;
var
  Stretch, Carried: TJSONObject;
  Stretches: TJSONArray;
  ItemPos, FirstEpoch: integer;
begin
  Result := TJSONArray.Create;
  if FStartRecord <> nil then
  begin
    if IsStretchList(FStartRecord.Find('stretches')) then
    begin
      // The stretches up to the saved network's epoch, the last one cut there.
      Stretches := FStartRecord.Arrays['stretches'];
      for ItemPos := 0 to Stretches.Count - 1 do
      begin
        FirstEpoch := Stretches.Objects[ItemPos].Integers['first_epoch'];
        if FirstEpoch > FStartEpochs then continue;
        Carried := TJSONObject(Stretches.Objects[ItemPos].Clone);
        Carried.Integers['epoch_count'] := Min(Carried.Integers['epoch_count'],
          FStartEpochs - FirstEpoch + 1);
        Result.Add(Carried);
      end;
    end
    else
      Result.Add(TJSONObject.Create(['first_epoch', 1, 'epoch_count',
        FStartEpochs, 'dataset', CloneOrNull(FStartRecord.Find('dataset')),
        'settings', CloneOrNull(FStartRecord.Find('settings'))]));
  end;
  Stretch := TJSONObject.Create(['first_epoch', FStartEpochs + 1,
    'epoch_count', FEpochList.Count,
    'dataset', TJSONObject.Create(['id', FDataset.Id, 'name', FDataset.Name]),
    'settings', SettingsJSON(FSettings, FBatchSize)]);
  if FStartId <> '' then Stretch.Add('start_from', StartFromJSON());
  if FReusedId <> '' then Stretch.Add('reused_from', ReusedFromJSON());
  Result.Add(Stretch);
end;

function TWebUIClassifierTrainingJob.TrainingRecordText(
  const EndedEarly: string): string;
var
  TrainingRecord: TJSONObject;
  Network: TJSONData;
begin
  TrainingRecord := TJSONObject.Create;
  try
    TrainingRecord.Add('name', FName);
    TrainingRecord.Add('dataset', TJSONObject.Create(['id', FDataset.Id,
      'name', FDataset.Name]));
    TrainingRecord.Add('settings', SettingsJSON(FSettings, FBatchSize));
    // A starting model trained before the record kept its network has none.
    Network := NetworkJSON();
    if Network is TJSONObject then TrainingRecord.Add('network', Network)
    else Network.Free;
    if FStartId <> '' then TrainingRecord.Add('start_from', StartFromJSON());
    if FReusedId <> '' then TrainingRecord.Add('reused_from', ReusedFromJSON());
    TrainingRecord.Add('stretches', StretchesJSON());
    TrainingRecord.Add('threads', FThreads);
    TrainingRecord.Add('input', InputJSON(FSettings));
    TrainingRecord.Add('held_out_pass', HeldOutPassJSON(FFit, FHeldOutCounted,
      FHeldOutCount));
    TrainingRecord.Add('epochs_done', FStartEpochs + FEpochList.Count);
    TrainingRecord.Add('best_epoch', FBestEpoch);
    TrainingRecord.Add('best_held_out_accuracy',
      WebUISettingNumber(FBestAccuracy));
    TrainingRecord.Add('epochs', AllEpochsJSON());
    if EndedEarly <> '' then TrainingRecord.Add('ended_early', EndedEarly);
    TrainingRecord.Add('trained_ms', TJSONInt64Number.Create(WebUIUnixMs()));
    Result := TrainingRecord.FormatJSON();
  finally
    TrainingRecord.Free;
  end;
end;

function TWebUIClassifierTrainingJob.Publish(const PartialFolder,
  FolderName: string): TWebUICheckpointEntry;
var
  Item: TJSONObject;
  FinalFolder: string;
begin
  Item := nil;
  FinalFolder := WebUIClassifierFolder(FDataDir, FolderName);
  try
    if not WriteFileReplacing(PartialFolder + csWebUIClassifierRecordFile,
      TrainingRecordText(FEarlyEndReason)) or
      not RenameFile(ExcludeTrailingPathDelimiter(PartialFolder),
      ExcludeTrailingPathDelimiter(FinalFolder)) then
      raise EWebUITrainingError.CreateFmt('Its files could not be written in' +
        ' %s. Check the free space and the rights of that folder.',
        [ExtractFileDir(ExcludeTrailingPathDelimiter(FinalFolder))]);
    Item := TrainedClassifierItem(FinalFolder, FName,
      ReadTrainedClassifierFacts(FinalFolder));
    Result := FCatalogue.AddTrainedEntry(Item, FolderName);
  finally
    Item.Free;
  end;
end;

function TWebUIClassifierTrainingJob.KeepUnlisted(const PartialFolder,
  FolderName: string; Failure: Exception): string;
var
  Folder, KeptFolder: string;
begin
  Folder := ExcludeTrailingPathDelimiter(WebUIClassifierFolder(FDataDir,
    FolderName));
  KeptFolder := Folder + csWebUIKeptClassifierExtension;
  if not DirectoryExists(Folder) then
    Folder := ExcludeTrailingPathDelimiter(PartialFolder);
  Result := Format('The trained classifier could not be added to the models:' +
    ' %s. The network of epoch %d (held-out accuracy %s) is ',
    [WithoutFullStop(Failure.Message), FBestEpoch,
    AccuracyText(FBestAccuracy)]);
  if RenameFolderToNew(Folder, KeptFolder) then
    Result := Result + 'in the folder ' + KeptFolder + '.'
  else Result := Result + 'in the folder ' + Folder + '. The next start of' +
    ' this program tries again to list it.';
end;

procedure TWebUIClassifierTrainingJob.Execute();
var
  TrainingList, HeldOutList, TestList: TFileNameList;
  Optimizer: TNeuralOptimizer;
  Callback: TWebUITrainingCallback;
  FolderName, PartialFolder, UnloadedName, Summary, FailureText: string;
  CategoryCount: integer;
  Entry: TWebUICheckpointEntry;
  NetworkError: TWebUINetworkError;

  procedure WriteCategoryNames(const FileName: string);
  var
    Categories: TJSONArray;
    CategoryPos: integer;
  begin
    Categories := TJSONArray.Create;
    try
      for CategoryPos := 0 to High(FDataset.Categories) do
        Categories.Add(FDataset.Categories[CategoryPos].Name);
      if not WriteFileReplacing(FileName, Categories.FormatJSON()) then
        raise EWebUITrainingError.CreateFmt('The file %s could not be written.' +
          ' Check the free space and the rights of %s.', [FileName,
          ExtractFilePath(ExcludeTrailingPathDelimiter(PartialFolder))]);
    finally
      Categories.Free;
    end;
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
  TrainingList := nil;
  HeldOutList := nil;
  TestList := TFileNameList.Create();
  TestList.ClassCount := CategoryCount;
  Optimizer := nil;
  Callback := nil;
  PartialFolder := '';
  try
    try
      if FStartId <> '' then
      begin
        TakeStart();
        SetResultValue('start_from', StartFromJSON());
        SetResultValue('network', NetworkJSON());
        SetResultValue('epochs', AllEpochsJSON());
      end
      else if FReusedId <> '' then
      begin
        TakeReused();
        SetResultValue('reused_from', ReusedFromJSON());
        SetResultValue('network', NetworkJSON());
      end;
      TrainingList := TFileNameList.Create;
      HeldOutList := TFileNameList.Create;
      FDatasets.ListPictures(FDataset, TrainingList, HeldOutList);
      CheckCancelled();
      // TakeStart or TakeReused made the network of a trained model.
      if FNN = nil then
      begin
        FNN := TNNet.Create();
        if not BuildClassifierNetwork(FNN, FLayers, CategoryCount,
          FSettings.InputWidth, FSettings.InputHeight, nil, NetworkError) then
          raise EWebUITrainingError.Create(NetworkError.Text);
      end;
      FThreads := ClassifierTrainingThreadLimit(FNN);
      if FThreads = 0 then
        raise EWebUITrainingError.Create('There is not enough memory for one' +
          ' training worker. Choose a smaller network or close other programs' +
          ' and try again.');
      // As AllocateMemory: each worker takes FBatchSize div FThreads pictures of a
      // batch from its own range of the training list, so each needs one picture.
      FThreads := Min(FThreads, Min(FSettings.BatchSize, TrainingList.Count));
      FBatchSize := (FSettings.BatchSize div FThreads) * FThreads;
      FHeldOutCount := HeldOutList.Count;
      FHeldOutCounted := FHeldOutCount;
      FBatchesPerEpoch := Max(1, TrainingList.Count div FBatchSize);
      SetResultValue('threads', TJSONIntegerNumber.Create(FThreads));
      SetResultValue('settings', SettingsJSON(FSettings, FBatchSize));
      SetResultValue('held_out_counted', TJSONIntegerNumber.Create(
        FHeldOutCounted));
      SetResultValue('held_out_pictures', TJSONIntegerNumber.Create(
        FHeldOutCount));
      PartialFolder := MakePartialClassifierFolder(FDataDir, FolderName);
      // Now, not at the end: a network left by a crash has its class names.
      WriteCategoryNames(PartialFolder + csWebUIClassifierCategoriesFile);
      FModelFile := PartialFolder + csWebUIClassifierModelFile;
      FFit := TWebUIClassifierFit.Create();
      FFit.HideMessages();
      FFit.Verbose := false;
      FFit.FileNameBase := PartialFolder + csFitFileBase;
      // Epoch numbers and the learning rate schedule go on from the starting
      // model's epochs; the optimizer starts afresh (its state is never saved).
      FFit.InitialEpoch := FStartEpochs;
      FFit.InitialLearningRate := FSettings.LearningRate;
      FFit.LearningRateDecay := FSettings.LearningRateDecay;
      FFit.StaircaseEpochs := csWebUIClassifierStaircaseEpochs;
      FFit.Inertia := FSettings.Momentum;
      FFit.L2Decay := FSettings.L2Decay;
      FFit.StrictImageLoading := true;
      FFit.HasResizing := false;
      FFit.MaxCropSize := 0;
      FFit.HasFlipX := FSettings.HasFlip;
      FFit.HasMakeGray := FSettings.HasGrey;
      FFit.ChannelShiftRate := FSettings.ColourShift;
      FFit.MaxThreadNum := FThreads;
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
      ReportProgress(0, 0, FBatchesPerEpoch, Format('Epoch %d of %d',
        [FStartEpochs + 1, FStartEpochs + FSettings.Epochs]));
      SetCancelTarget(@QuitFit);
      try
        try
          FFit.FitLoading(FNN, FSettings.InputWidth, FSettings.InputHeight,
            TrainingList, HeldOutList, TestList,
            FBatchSize, FStartEpochs + FSettings.Epochs);
        finally
          ClearCancelTarget();
          // Fall back to explicit cleanup only if FitLoading left the fit running.
          if FFit.Running then FFit.FreeMemory();
        end;
        if FSaveError <> '' then raise EWebUITrainingError.Create(FSaveError);
      except
        on E: Exception do
        begin
          if FBestEpoch = 0 then raise;
          // The best epoch's network is saved: the training ends here, with it.
          if E is EOutOfMemory then
            FEarlyEndReason := 'There was not enough memory to go on'
          else FEarlyEndReason := WithoutFullStop(E.Message);
          SetResultValue('ended_early', TJSONString.Create(FEarlyEndReason));
          EndCancel();
        end;
      end;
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
      try
        Entry := Publish(PartialFolder, FolderName);
      except
        on E: Exception do
          raise EWebUITrainingError.Create(KeepUnlisted(PartialFolder,
            FolderName, E));
      end;
      SetResultValue('classifier', TJSONObject.Create(['id', Entry.Id, 'name',
        Entry.Name]));
      if FStartId <> '' then
      begin
        Summary := Format('Continued "%s" (%s)', [FStartName,
          EpochCountText(FStartEpochs)]);
        if FEarlyEndReason <> '' then
          Summary := Summary + Format('; the training ended early after %d of' +
            ' %d more epochs: %s.', [FEpochList.Count, FSettings.Epochs,
            FEarlyEndReason])
        else if CancelRequested then
          Summary := Summary + Format(' and stopped after %d of %d more epochs.',
            [FEpochList.Count, FSettings.Epochs])
        else if FEpochList.Count = 1 then
          Summary := Summary + ' with 1 more epoch.'
        else Summary := Summary + Format(' with %d more epochs.',
          [FEpochList.Count]);
      end
      else if FEarlyEndReason <> '' then
        Summary := Format('Training ended early after %d of %d epochs: %s.',
          [FEpochList.Count, FSettings.Epochs, FEarlyEndReason])
      else if CancelRequested then
        Summary := Format('Stopped after %d of %d epochs.', [FEpochList.Count,
          FSettings.Epochs])
      else Summary := 'Trained ' + EpochCountText(FEpochList.Count) + '.';
      Summary := Summary + Format(' Kept the network of epoch %d (held-out' +
        ' accuracy %s) as "%s".', [FBestEpoch, AccuracyText(
        FBestAccuracy), Entry.Name]);
      if FStartId <> '' then
        Summary := Summary + Format(' "%s" is unchanged.', [FStartName])
      else if FReusedId <> '' then
        Summary := Summary + Format(' It reused the layers of "%s", which is' +
          ' unchanged.', [FReusedName]);
      SetResultValue('summary', TJSONString.Create(Summary));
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
    if (PartialFolder <> '') and (FBestEpoch = 0) then
      RemoveFolderTree(ExcludeTrailingPathDelimiter(PartialFolder));
    FreeAndNil(FFit);
    FreeAndNil(FNN);
    Callback.Free;
    Optimizer.Free;
    TestList.Free;
    HeldOutList.Free;
    TrainingList.Free;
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
  Handler.AddRoute('GET', csWebUIClassifierTrainingPath + '/', @HandleDetails);
  Handler.AddRoute('POST', csWebUIClassifierTrainingPath, @HandleTrain);
end;

// Why a model that goes on from its epoch StartEpoch takes no more than it can.
function ChainLimitText(const ModelName: string; StartEpoch: integer): string;
begin
  Result := Format('%s goes on from its epoch %d, and a model trains at most' +
    ' %d epochs in all, ', [ModelName, StartEpoch,
    csWebUIClassifierMaxChainEpochs]);
  if StartEpoch >= csWebUIClassifierMaxChainEpochs then
    Result := Result + 'so it cannot be trained more.'
  else Result := Result + Format('so it can take %d more. Choose %d or fewer' +
    ' more epochs.', [csWebUIClassifierMaxChainEpochs - StartEpoch,
    csWebUIClassifierMaxChainEpochs - StartEpoch]);
end;

function TWebUIClassifierTrainingFeature.FindStart(const FieldName, Id: string;
  out Entry: TWebUICheckpointEntry; out Facts: TWebUITrainedClassifierFacts;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
const
  csConsequences: array[boolean] of string = ('training cannot continue from' +
    ' it', 'its layers cannot be reused');
begin
  Facts := Default(TWebUITrainedClassifierFacts);
  // An id looked up in the catalogue, never a path.
  Entry := FCatalogue.FindById(Id);
  if Entry = nil then
    Exit(WebUIRefuse(404, FieldName + '_not_found', 'There is no trained model' +
      ' of that id; it may have been deleted. Reload the page, then choose the' +
      ' starting point again.', Status, ErrorCode, ErrorText));
  if not Entry.IsTrainedByUser() or (Entry.Family <>
    csWebUIImageClassifierFamily) then
    Exit(WebUIRefuse(400, FieldName + '_not_classifier', Format('%s is not a' +
      ' classifier trained here, so %s. Choose one of the trained models.',
      [Entry.Name, csConsequences[FieldName = 'reuse_from']]), Status, ErrorCode,
      ErrorText));
  try
    Facts := ReadTrainedClassifierFacts(Entry.SnapshotDir(0));
    if not FileExists(Entry.Sources[0].LocalFilePath) then
      raise EWebUITrainingError.CreateFmt('its network file %s is missing',
        [Entry.Sources[0].LocalFilePath]);
  except
    on E: EOutOfMemory do raise;
    on E: Exception do
      Exit(WebUIRefuse(409, FieldName + '_unusable', TrainedEntryProblemText(
        Entry, E.Message), Status, ErrorCode, ErrorText));
  end;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Result := true;
end;

// The classifier and its saved network's epoch, input size and remaining epochs.
function StartPointJSON(Entry: TWebUICheckpointEntry;
  const Facts: TWebUITrainedClassifierFacts): TJSONObject;
var
  Network: TJSONObject;
begin
  Result := TJSONObject.Create(['id', Entry.Id, 'name', Entry.Name,
    'input_width', Facts.InputWidth, 'input_height', Facts.InputHeight,
    'epochs_done', Facts.EpochsDone, 'start_epoch', Facts.BestEpoch,
    'more_epochs_max', Min(csWebUIClassifierMaxEpochs,
    csWebUIClassifierMaxChainEpochs - Facts.BestEpoch),
    'dataset_name', Facts.DatasetName]);
  Network := TrainedNetworkFactsJSON(Facts);
  if Network <> nil then Result.Add('network', Network);
end;

procedure TWebUIClassifierTrainingFeature.AddStartingPoints(
  Reply: TJSONObject; const Dataset: TWebUIDataset);
var
  Entries: TWebUICheckpointEntryArray;
  Entry: TWebUICheckpointEntry;
  Facts: TWebUITrainedClassifierFacts;
  StartingPoints, ReusePoints: TJSONArray;
  EntryPos, Status: integer;
  ErrorCode, ErrorText: string;
begin
  StartingPoints := TJSONArray.Create;
  Reply.Add('starting_points', StartingPoints);
  ReusePoints := TJSONArray.Create;
  Reply.Add('reuse_points', ReusePoints);
  if (Dataset.State <> wdsReady) or not Dataset.Resolution.IsUniform() then exit;
  Entries := FCatalogue.Entries();
  for EntryPos := High(Entries) downto 0 do
  begin
    if not Entries[EntryPos].IsTrainedByUser() or not FindStart('start_from',
      Entries[EntryPos].Id, Entry, Facts, Status, ErrorCode, ErrorText) or
      not CheckDatasetInput(Dataset, Facts.InputWidth, Facts.InputHeight,
      Entry.Name, Status, ErrorCode, ErrorText) then continue;
    if CanContinue(Entry.Name, Facts, Dataset, Status, ErrorCode, ErrorText) then
      StartingPoints.Add(StartPointJSON(Entry, Facts));
    if HasReusableLayers(Entry.Name, Facts, Status, ErrorCode, ErrorText) then
      ReusePoints.Add(StartPointJSON(Entry, Facts));
  end;
end;

procedure TWebUIClassifierTrainingFeature.AddMatchingDatasets(
  Reply: TJSONObject; const Facts: TWebUITrainedClassifierFacts;
  ResizeDatasetId: string);
var
  Datasets: TWebUIDatasetArray;
  Dataset: TWebUIDataset;
  Matches: TJSONArray;
  Status: integer;
  ErrorCode, ErrorText: string;
  Item: TJSONObject;
begin
  Matches := TJSONArray.Create;
  Reply.Add('datasets', Matches);
  if ResizeDatasetId = '' then ResizeDatasetId := Facts.DatasetId;
  Datasets := FDatasets.ReadyDatasets();
  for Dataset in Datasets do
    if CanContinue('The model', Facts, Dataset, Status, ErrorCode, ErrorText) then
    begin
      Item := TJSONObject.Create(['id', Dataset.Id, 'name', Dataset.Name,
        'is_trained_on', Dataset.Id = Facts.DatasetId, 'input_width',
        Facts.InputWidth, 'input_height', Facts.InputHeight]);
      if Dataset.Id = Facts.DatasetId then Matches.Insert(0, Item)
      else Matches.Add(Item);
    end
    else if (Dataset.Id = ResizeDatasetId) and Dataset.Resolution.IsKnown() and
      (CategoryMismatchText('The model', Facts.CategoryNames, Dataset,
      csContinueRuleText) = '') then
      Reply.Add('resize_dataset', TJSONObject.Create(['id', Dataset.Id,
        'name', Dataset.Name, 'state', csWebUIDatasetStateNames[Dataset.State],
        'resolution', Dataset.Resolution.AsJSON()]));
end;

procedure TWebUIClassifierTrainingFeature.HandleSettings(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  Reply: TJSONObject;
  Dataset: TWebUIDataset;
  Entry, ReusedEntry: TWebUICheckpointEntry;
  Facts, ReusedFacts: TWebUITrainedClassifierFacts;
  DatasetId, StartId, ReusedId, ErrorCode, ErrorText: string;
  Status: integer;
begin
  if PathRest <> '' then
  begin
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  DatasetId := ARequest.QueryFields.Values['dataset'];
  StartId := ARequest.QueryFields.Values['start_from'];
  if (DatasetId <> '') and not FDatasets.Find(DatasetId, Dataset) then
  begin
    SendError(AResponse, 404, 'There is no such dataset; it may have been' +
      ' deleted. Reload the page, then choose a dataset.', 'dataset_not_found');
    exit;
  end;
  Entry := nil;
  if (StartId <> '') and not FindStart('start_from', StartId, Entry, Facts,
    Status, ErrorCode, ErrorText) then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  ReusedId := ARequest.QueryFields.Values['reuse_from'];
  ReusedEntry := nil;
  if ReusedId <> '' then
    if (StartId <> '') and not WebUIRefuse(400, 'reuse_from_with_other_start',
      csOtherStartText, Status, ErrorCode, ErrorText) or
      not FindStart('reuse_from', ReusedId, ReusedEntry, ReusedFacts, Status,
      ErrorCode, ErrorText) or not HasReusableLayers(ReusedEntry.Name,
      ReusedFacts, Status, ErrorCode, ErrorText) or ((DatasetId <> '') and
      not CheckDatasetInput(Dataset, ReusedFacts.InputWidth,
      ReusedFacts.InputHeight, ReusedEntry.Name, Status, ErrorCode, ErrorText))
      then
    begin
      SendError(AResponse, Status, ErrorText, ErrorCode);
      exit;
    end;
  Reply := ClassifierTrainingLimitsJSON();
  if DatasetId <> '' then AddStartingPoints(Reply, Dataset);
  if ReusedEntry <> nil then
    Reply.Add('reuse_from', StartPointJSON(ReusedEntry, ReusedFacts));
  if Entry <> nil then
  begin
    AddClassifierInputSize(Reply, Facts.InputWidth, Facts.InputHeight);
    Reply.Add('start_from', StartPointJSON(Entry, Facts));
    AddMatchingDatasets(Reply, Facts, DatasetId);
  end
  else if DatasetId = '' then
    AddClassifierInputSize(Reply, csWebUIClassifierInputSide, csWebUIClassifierInputSide)
  else if Dataset.Resolution.IsUniform() then
    AddClassifierInputSize(Reply, Dataset.Resolution.MinWidth, Dataset.Resolution.MinHeight);
  Reply.Add('now_ms', TJSONInt64Number.Create(WebUIUnixMs()));
  SendJSON(AResponse, 200, Reply);
end;

// The epochs of a training record a page can draw: numbered upward to EpochsDone,
// both accuracies from 0 to 1; each without a rate or time that is no number.
function DrawableEpochsJSON(Epochs: TJSONArray; EpochsDone: integer): TJSONArray;
var
  EpochPos, LastEpoch: integer;
  Item, Epoch: TJSONObject;
  FieldName: string;
begin
  Result := TJSONArray.Create;
  LastEpoch := 0;
  for EpochPos := 0 to Epochs.Count - 1 do
  begin
    if not (Epochs.Items[EpochPos] is TJSONObject) then continue;
    Item := Epochs.Objects[EpochPos];
    if not IsWebUINumberIn(Item.Find('epoch'), LastEpoch + 1, EpochsDone, true)
      or not IsWebUINumberIn(Item.Find('training_accuracy'), 0, 1, false) or
      not IsWebUINumberIn(Item.Find('held_out_accuracy'), 0, 1, false) then
      continue;
    LastEpoch := Round(Item.Floats['epoch']);
    Epoch := TJSONObject.Create(['epoch', LastEpoch, 'training_accuracy',
      Item.Floats['training_accuracy'], 'held_out_accuracy',
      Item.Floats['held_out_accuracy']]);
    for FieldName in ['held_out_loss', 'learning_rate', 'seconds'] do
      if IsWebUINumberIn(Item.Find(FieldName), 0, MaxInt, false) then
        Epoch.Add(FieldName, Item.Floats[FieldName]);
    Result.Add(Epoch);
  end;
end;

function PortableTrainingRecord(TrainingRecord: TJSONObject): TJSONObject;
const
  csSettingNumbers: array[0..7] of string = ('learning_rate', 'epochs',
    'batch_size', 'learning_rate_decay', 'l2_decay', 'momentum',
    'colour_shift', 'staircase_epochs');
  // The last time a page's Date can show; every other number is smaller.
  csMaxNumber = 8.64e15;
var
  Source, Copied: TJSONObject;
  Stretches: TJSONArray;
  Specs: TWebUILayerSpecArray;
  LayersError: TWebUINetworkError;
  Item: TJSONData;
  Kind: string;
  ItemPos: integer;

  procedure CopyNumbers(From, Target: TJSONObject; const Names: array of string);
  var
    Name: string;
  begin
    for Name in Names do
      if IsWebUINumberIn(From.Find(Name), 0, csMaxNumber, false) then
        Target.Add(Name, From.Find(Name).Clone);
  end;

  // A text of a fixed vocabulary.
  procedure CopyWord(From, Target: TJSONObject; const Name: string;
    const Words: array of string);
  begin
    if (From.Find(Name) is TJSONString) and
      IsStringInList(From.Strings[Name], Words) then
      Target.Add(Name, From.Strings[Name]);
  end;

  // The {id, name} (and epochs) of a dataset or model that FieldName names.
  procedure CopyReference(From, Target: TJSONObject; const FieldName: string);
  const
    csMaxIdLength = 200;
  var
    Reference: TJSONObject;
    Id, Name: string;
    CharPos: integer;
  begin
    if not (From.Find(FieldName) is TJSONObject) then exit;
    Reference := From.Objects[FieldName];
    Id := Reference.Get('id', '');
    if Length(Id) > csMaxIdLength then Id := '';
    for CharPos := 1 to Length(Id) do
      if not (Id[CharPos] in ['0'..'9', 'A'..'Z', 'a'..'z', '-', '_', '.']) then
      begin
        Id := '';
        break;
      end;
    // Only a dataset may stay without an id (ReadTrainedClassifierFacts).
    if (Id = '') and (FieldName <> 'dataset') then exit;
    Name := Trim(Reference.Get('name', ''));
    if not IsWebUIDisplayText(Name, csWebUIMaxAddedNameLength) then
      Name := 'unnamed';
    Target.Add(FieldName, TJSONObject.Create(['id', Id, 'name', Name]));
    CopyNumbers(Reference, Target.Objects[FieldName], ['epochs']);
  end;

  procedure CopySettings(From, Target: TJSONObject);
  var
    Settings, Known: TJSONObject;
    Name: string;
  begin
    if not (From.Find('settings') is TJSONObject) then exit;
    Settings := From.Objects['settings'];
    Known := TJSONObject.Create;
    Target.Add('settings', Known);
    CopyWord(Settings, Known, 'optimizer', csWebUIClassifierOptimizers);
    CopyNumbers(Settings, Known, csSettingNumbers);
    // Null: the optimizer takes no momentum (SettingsJSON).
    if Settings.Find('momentum') is TJSONNull then
      Known.Add('momentum', TJSONNull.Create);
    for Name in ['flip', 'grey'] do
      if Settings.Find(Name) is TJSONBoolean then
        Known.Add(Name, Settings.Booleans[Name]);
  end;

begin
  Result := TJSONObject.Create;
  try
    if (TrainingRecord.Find('name') is TJSONString) and IsWebUIDisplayText(
      TrainingRecord.Strings['name'], csWebUIMaxAddedNameLength) then
      Result.Add('name', Trim(TrainingRecord.Strings['name']));
    CopyReference(TrainingRecord, Result, 'dataset');
    CopySettings(TrainingRecord, Result);
    if TrainingRecord.Find('network') is TJSONObject then
    begin
      Source := TrainingRecord.Objects['network'];
      Kind := Source.Get('kind', '');
      if ((Kind = 'ready_made') or (Kind = 'own')) and
        ReadNetworkLayers(Source.Find('layers'), Specs, LayersError) then
        Result.Add('network', TJSONObject.Create(['kind', Kind, 'layers',
          LayerSpecsJSON(Specs)]));
    end;
    CopyReference(TrainingRecord, Result, 'start_from');
    CopyReference(TrainingRecord, Result, 'reused_from');
    Item := TrainingRecord.Find('stretches');
    if (Item <> nil) and (Item.Count <= csWebUIClassifierMaxChainEpochs) and
      IsStretchList(Item) then
    begin
      Stretches := TJSONArray.Create;
      Result.Add('stretches', Stretches);
      for ItemPos := 0 to Item.Count - 1 do
      begin
        Source := TJSONObject(Item.Items[ItemPos]);
        Copied := TJSONObject.Create;
        Stretches.Add(Copied);
        CopyNumbers(Source, Copied, ['first_epoch', 'epoch_count']);
        CopyReference(Source, Copied, 'dataset');
        CopySettings(Source, Copied);
        CopyReference(Source, Copied, 'start_from');
        CopyReference(Source, Copied, 'reused_from');
      end;
    end;
    CopyNumbers(TrainingRecord, Result, ['threads']);
    if TrainingRecord.Find('input') is TJSONObject then
    begin
      Source := TrainingRecord.Objects['input'];
      Copied := TJSONObject.Create;
      Result.Add('input', Copied);
      CopyNumbers(Source, Copied, ['width', 'height', 'side', 'depth']);
      CopyWord(Source, Copied, 'encoding', ['csEncodeRGB']);
      CopyWord(Source, Copied, 'resizing', ['none', 'stretched']);
    end;
    if TrainingRecord.Find('held_out_pass') is TJSONObject then
    begin
      Source := TrainingRecord.Objects['held_out_pass'];
      Copied := TJSONObject.Create;
      Result.Add('held_out_pass', Copied);
      CopyNumbers(Source, Copied, ['pictures_counted', 'pictures', 'crop_size']);
      Item := Source.Find('averaged');
      // Three words at most; ReadTrainedClassifierFacts checks them.
      if (Item is TJSONArray) and (Item.Count <= 3) and
        (Length(Item.AsJSON) < 100) then Copied.Add('averaged', Item.Clone);
    end;
    CopyNumbers(TrainingRecord, Result, ['epochs_done', 'best_epoch',
      'best_held_out_accuracy']);
    Item := TrainingRecord.Find('epochs');
    if (Item is TJSONArray) and
      (Item.Count <= csWebUIClassifierMaxChainEpochs) then
      Result.Add('epochs', DrawableEpochsJSON(TJSONArray(Item),
        csWebUIClassifierMaxChainEpochs));
    CopyNumbers(TrainingRecord, Result, ['trained_ms']);
  except
    Result.Free;
    raise;
  end;
end;

// What the training record of Entry says, named as in a training job's result;
// a field the record lacks is left out. Raises when the record cannot be read.
function TrainingDetailsJSON(Entry: TWebUICheckpointEntry;
  const Facts: TWebUITrainedClassifierFacts): TJSONObject;
var
  Root: TJSONData;
  TrainingRecord, Start: TJSONObject;
  FieldName: string;
begin
  Root := ReadJSONFile(IncludeTrailingPathDelimiter(Entry.SnapshotDir(0)) +
    csWebUIClassifierRecordFile);
  try
    // ReadTrainedClassifierFacts read it as an object.
    TrainingRecord := Root as TJSONObject;
    Result := TJSONObject.Create(['classifier', TJSONObject.Create(['id',
      Entry.Id, 'name', Entry.Name]), 'epoch_count', Facts.EpochsDone,
      'best_held_out_accuracy', Facts.HeldOutAccuracy, 'held_out_counted',
      Facts.HeldOutCounted, 'held_out_pictures', Facts.HeldOutPictures,
      'input_width', Facts.InputWidth, 'input_height', Facts.InputHeight]);
    Result.Add('trained_ms', TJSONInt64Number.Create(Facts.TrainedMs));
    if Facts.IsLegacyInput then Result.Add('is_legacy_input', true);
    if Facts.DatasetName <> '' then
      Result.Add('dataset', TJSONObject.Create(['id', Facts.DatasetId, 'name',
        Facts.DatasetName]));
    if TrainingRecord.Find('best_epoch') <> nil then
      Result.Add('best_epoch', Facts.BestEpoch);
    for FieldName in ['settings', 'network'] do
      if TrainingRecord.Find(FieldName) is TJSONObject then
        Result.Add(FieldName, TrainingRecord.Objects[FieldName].Clone);
    Start := TrainedStartFactsJSON(Facts);
    if Start <> nil then Result.Add('start_from', Start);
    Start := TrainedReuseFactsJSON(Facts);
    if Start <> nil then Result.Add('reused_from', Start);
    if IsStretchList(TrainingRecord.Find('stretches')) then
      Result.Add('stretches', TrainingRecord.Arrays['stretches'].Clone);
    if TrainingRecord.Find('epochs') is TJSONArray then
      Result.Add('epochs', DrawableEpochsJSON(TrainingRecord.Arrays['epochs'],
        Facts.EpochsDone));
  finally
    Root.Free;
  end;
end;

procedure TWebUIClassifierTrainingFeature.HandleDetails(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  Entry: TWebUICheckpointEntry;
  Facts: TWebUITrainedClassifierFacts;
  Training: TJSONObject;
  ErrorCode, ErrorText: string;
  Status: integer;
begin
  if not FindStart('start_from', PathRest, Entry, Facts, Status, ErrorCode,
    ErrorText) then
  begin
    // FindStart's other sentences advise on a starting point.
    if Status = 404 then
      ErrorText := 'There is no trained model of that id; it may have been' +
        ' deleted.'
    else if Status = 400 then
      ErrorText := Format('%s is not a classifier trained here, so it has no' +
        ' training details.', [Entry.Name]);
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  try
    Training := TrainingDetailsJSON(Entry, Facts);
  except
    // The record changed or went away since FindStart read it.
    on E: EWebUITrainingError do
    begin
      SendError(AResponse, 409, TrainedEntryProblemText(Entry, E.Message),
        'start_from_unusable');
      exit;
    end;
  end;
  SendJSON(AResponse, 200, TJSONObject.Create(['now_ms',
    TJSONInt64Number.Create(WebUIUnixMs()), 'training', Training]));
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
  StartEntry: TWebUICheckpointEntry;
  StartFacts: TWebUITrainedClassifierFacts;
  FieldName, Name, StartId, StartName, ReusedId, ReusedName, ErrorCode,
    ErrorText: string;
  Status, JobId, StartEpochs: integer;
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
    StartId := '';
    StartName := '';
    StartEpochs := 0;
    ReusedId := '';
    ReusedName := '';
    Node := FindRequestValue(RequestObject, 'reuse_from');
    if Node <> nil then
    begin
      IsAccepted := (Node is TJSONString) or WebUIRefuse(400,
        'reuse_from_invalid', '"reuse_from" must be the id of a trained model,' +
        ' as a text.', Status, ErrorCode, ErrorText);
      if IsAccepted and ((FindRequestValue(RequestObject, 'layers') <> nil) or
        (FindRequestValue(RequestObject, 'start_from') <> nil)) then
        IsAccepted := WebUIRefuse(400, 'reuse_from_with_other_start',
          csOtherStartText, Status, ErrorCode, ErrorText);
      IsAccepted := IsAccepted and FindStart('reuse_from', Node.AsString,
        StartEntry, StartFacts, Status, ErrorCode, ErrorText) and
        HasReusableLayers(StartEntry.Name, StartFacts, Status, ErrorCode,
        ErrorText) and CheckDatasetInput(Dataset, StartFacts.InputWidth,
        StartFacts.InputHeight, StartEntry.Name, Status, ErrorCode, ErrorText);
      if not IsAccepted then
      begin
        SendError(AResponse, Status, ErrorText, ErrorCode);
        exit;
      end;
      ReusedId := StartEntry.Id;
      ReusedName := StartEntry.Name;
    end;
    Node := FindRequestValue(RequestObject, 'start_from');
    if Node <> nil then
    begin
      if not (Node is TJSONString) then
      begin
        SendError(AResponse, 400, '"start_from" must be the id of a trained' +
          ' model, as a text.', 'start_from_invalid');
        exit;
      end;
      if FindRequestValue(RequestObject, 'layers') <> nil then
      begin
        SendError(AResponse, 400, 'A training that continues a trained model' +
          ' keeps that model''s network, so it takes no layers. Leave out' +
          ' "layers", or start from nothing.', 'layers_with_start_from');
        exit;
      end;
      if not FindStart('start_from', Node.AsString, StartEntry, StartFacts,
        Status, ErrorCode, ErrorText) then
      begin
        SendError(AResponse, Status, ErrorText, ErrorCode);
        exit;
      end;
      if not CanContinue(StartEntry.Name, StartFacts, Dataset, Status,
        ErrorCode, ErrorText) then
      begin
        SendError(AResponse, Status, ErrorText, ErrorCode);
        exit;
      end;
      StartId := StartEntry.Id;
      StartName := StartEntry.Name;
      StartEpochs := StartFacts.BestEpoch;
    end;
    IsAccepted := CheckClassifierSettings(RequestObject, Dataset,
      Settings, Status, ErrorCode, ErrorText);
    if IsAccepted and (StartId <> '') and (StartEpochs + Settings.Epochs >
      csWebUIClassifierMaxChainEpochs) then
      IsAccepted := WebUIRefuse(400, 'epochs_beyond_chain', ChainLimitText(
        StartName, StartEpochs), Status, ErrorCode, ErrorText);
    Node := FindRequestValue(RequestObject, 'layers');
    IsOwnNetwork := Node <> nil;
    if ReusedId <> '' then
    begin
      Layers := StartFacts.Layers;
      IsOwnNetwork := StartFacts.NetworkKind = 'own';
    end
    else if not IsOwnNetwork then Layers := ReadyMadeLayerSpecs()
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
  // Check ready-made, custom and reused networks before queueing.
  if StartId = '' then
  begin
    Network := CheckClassifierNetwork(Layers, Length(Dataset.Categories),
      Settings.InputWidth, Settings.InputHeight);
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
    Name, Settings, Layers, IsOwnNetwork, StartId, StartName,
    StartEpochs, ReusedId, ReusedName, Handler.Options.TestStepDelayMs));
  Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
    SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create())
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

end.
