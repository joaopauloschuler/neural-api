unit uwebuiclassify;

(*
uwebuiclassify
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

// uwebuiclassify -- the Classify feature of WebUIServer:
//   POST /api/classify  {"model": "<trained classifier>", "upload": "<id>",
//                        "name"?, "top"?}
//                    or {"model", "output": {"kind": "image"|"upscale"|
//                        "cutout"|"colorize"|"blur"|"detect"|"erase", "id"}, "top"?}
// The HTTP thread checks the request, reads the classifier's category names
// and training record (uwebuiclassifiers) and takes the upload; a
// TWebUIClassifyJob (a TWebUIGenerateJob of kind "classify") loads the
// classifier into the slot when needed, classifies the picture as the held-out
// pass of its training measured, and publishes the picture as the output file
// with the top categories in its record. "Category" is the code's word for
// what the page calls a class.
//   POST /api/classify-explanation  {"output": "<classify output id>",
//                                    "category": "<name>"}
// A compute job answers the Grad-CAM map of that picture and category. It
// trains nothing, but the backward pass needs a trainable copy of the network,
// so it loads its own on the CPU and leaves the slot alone.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Types, fpjson, fphttpserver, neuralvolume, neuralnetwork,
  neuralfit, uwebuioptions, uwebuihttp, uwebuijobs, uwebuicheckpoints,
  uwebuioutputs, uwebuiuploads, uwebuiclassifiers;

const
  csWebUIClassifyPath = '/api/classify';
  // The categories an answer lists when the request gives no "top" (at most
  // the classifier's category count).
  csWebUIClassifyDefaultTop = 5;
  csWebUIClassifyExplanationPath = '/api/classify-explanation';
  csWebUIClassifyExplanationJobKind = 'classify_explanation';
  // A larger map is averaged down to this many cells on that side: the map is
  // coarse, and GET /api/jobs sends the map of every kept job.
  csWebUIExplanationMaxMapSide = 32;

type
  // A trained classifier ready to answer: its network, its category names and
  // a fit set up as its training's held-out pass.
  TWebUIImageClassifier = class(TWebUIOpenCLSession)
  private
    FNN: TNNet;
    FFit: TNeuralImageLoadingFit;
    FInput: TNNetVolume;
    FCategoryNames: SysUtils.TStringArray;
    FIsLegacyInput: boolean;
  public
    // Reads the classifier in Folder, inference only, on OpenCL's device;
    // raises with a sentence.
    constructor Create(const Folder: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    // Picture (RGB, 0..255) to probabilities as in the held-out pass.
    // Legacy classifiers may shrink Picture in place.
    procedure Classify(Picture, Probabilities: TNNetVolume);
    // The category of the highest probability not yet in IsListed (nil: of all);
    // the first of equal ones.
    function BestCategoryPos(Probabilities: TNNetVolume;
      const IsListed: TBooleanDynArray = nil): integer;
    property CategoryNames: SysUtils.TStringArray read FCategoryNames;
  end;

  // A loaded trained classifier: owns its TWebUIImageClassifier.
  TWebUIClassifierCheckpoint =
    specialize TWebUISessionCheckpoint<TWebUIImageClassifier>;

  // Classifies the source picture; the picture is the output file.
  TWebUIClassifyJob = class(TWebUIImageSourceJob)
  protected
    function CreateSession(const Local: TWebUICheckpointLocal;
      const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); override;
  end;

  // POST /api/classify. The catalogue and the stores are not owned.
  TWebUIClassifyFeature = class(TWebUIImageSourceFeature)
  protected
    // unknown_field and model_missing, then the base class's checks.
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    // top_out_of_range (model_not_downloaded when the record went bad since
    // the model check); adds "top".
    function CheckOwnFields(RequestObject: TJSONObject;
      Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

  // The explanation route. The catalogue and the output store are not owned.
  TWebUIClassifyExplanationFeature = class(TWebUIFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FStore: TWebUIOutputStore;
    procedure HandleExplanation(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

// "classifier" of a trained classifier entry: its categories, training facts
// and "top_default"; nil when its files cannot be read.
function ClassifierFactsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// Why the category names or training record of a trained classifier entry
// cannot be used; '' when they can (RegisterWebUITrainedEntryProblem).
function TrainedClassifierProblem(Entry: TWebUICheckpointEntry): string;
// The record of a trained classifier entry; false with 409 model_not_downloaded
// when it went bad since the model check.
function ReadEntryClassifierFacts(Entry: TWebUICheckpointEntry;
  out Facts: TWebUITrainedClassifierFacts; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// Reads the classifier of Local; raises EWebUIOutputError with a sentence.
function CreateClassifierSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIImageClassifier;
// Picture (RGB, 0..255) to the network input of Input's size. For legacy
// classifiers it may shrink Picture in place.
procedure PrepareClassifierInput(Picture, Input: TNNetVolume;
  IsLegacyInput: boolean);
// Raises with a sentence about Entry when a value of Values, computed by its
// network, is not a valid number.
procedure RequireValidNumbers(Values: TNNetVolume; Entry: TWebUICheckpointEntry);

implementation

uses
  Math, neuralchathttp, neuralimageresize, uwebuidatasets;

const
  csRequestFields: array[0..4] of string = ('model', 'upload', 'output', 'name',
    'top');
  csExplanationFields: array[0..1] of string = ('output', 'category');

type
  // The Grad-CAM map of one classified picture for one category.
  TWebUIClassifyExplanationJob = class(TWebUIJob)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FEntry: TWebUICheckpointEntry;
    FPicture: TWebUISourceFile;
    FCategoryPos: integer;
    FFacts: TWebUITrainedClassifierFacts;
    function LoadNetwork(): TNNet;
    // The map of the picture, 0..1; ViewCount is how many views it averages.
    procedure ComputeMap(NN: TNNet; Map: TNNetVolume; out ViewCount: integer);
    procedure PublishMap(Map: TNNetVolume; ViewCount: integer);
  protected
    procedure Execute(); override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AEntry: TWebUICheckpointEntry; const OutputId, PictureFileName,
      Category: string; ACategoryPos: integer);
  end;

function ClassifierFactsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
var
  Facts: TWebUITrainedClassifierFacts;
  Network, Start: TJSONObject;
begin
  if not Entry.IsTrainedByUser() then Exit(nil);
  try
    Facts := ReadTrainedClassifierFacts(Entry.SnapshotDir(0));
  except
    on E: Exception do Exit(nil);
  end;
  Result := TJSONObject.Create([
    'category_count', Length(Facts.CategoryNames),
    'categories', StringArrayJSON(Facts.CategoryNames),
    'dataset_name', Facts.DatasetName,
    'held_out_accuracy', TWebUIPlainNumber.Create(Facts.HeldOutAccuracy),
    'held_out_counted', Facts.HeldOutCounted,
    'held_out_pictures', Facts.HeldOutPictures,
    'epochs_done', Facts.EpochsDone,
    'top_default', Min(csWebUIClassifyDefaultTop, Length(Facts.CategoryNames))]);
  AddClassifierInputSize(Result, Facts.InputWidth, Facts.InputHeight);
  Result.Add('trained_ms', TJSONInt64Number.Create(Facts.TrainedMs));
  // Absent for a model whose record does not say (trained before it did).
  Network := TrainedNetworkFactsJSON(Facts);
  if Network <> nil then Result.Add('network', Network);
  Start := TrainedStartFactsJSON(Facts);
  if Start <> nil then Result.Add('start_from', Start);
  Start := TrainedReuseFactsJSON(Facts);
  if Start <> nil then Result.Add('reused_from', Start);
end;

function TrainedClassifierProblem(Entry: TWebUICheckpointEntry): string;
begin
  Result := '';
  try
    ReadTrainedClassifierFacts(Entry.SnapshotDir(0));
  except
    on E: EOutOfMemory do raise;
    on E: Exception do Result := E.Message;
  end;
end;

function ReadEntryClassifierFacts(Entry: TWebUICheckpointEntry;
  out Facts: TWebUITrainedClassifierFacts; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := true;
  try
    Facts := ReadTrainedClassifierFacts(Entry.SnapshotDir(0));
  except
    on E: Exception do
      Result := WebUIRefuse(409, 'model_not_downloaded', TrainedEntryProblemText(
        Entry, E.Message), Status, ErrorCode, ErrorText);
  end;
end;

function CreateClassifierSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIImageClassifier;
begin
  try
    Result := TWebUIImageClassifier.Create(Local.SourceDirs[0], OpenCL);
  except
    on E: EOutOfMemory do raise;
    on E: Exception do
      raise EWebUIOutputError.Create(TrainedEntryProblemText(Local.Entry,
        E.Message));
  end;
end;

procedure PrepareClassifierInput(Picture, Input: TNNetVolume;
  IsLegacyInput: boolean);
begin
  // Legacy classifiers first shrank the long side at dataset import.
  if IsLegacyInput then ShrinkDatasetPicture(Picture, Input.SizeX);
  Input.CopyResizing(Picture, Input.SizeX, Input.SizeY);
  Input.RgbImgToNeuronalInput(csEncodeRGB);
end;

procedure RaiseInvalidNumbers(Entry: TWebUICheckpointEntry);
begin
  raise EWebUIOutputError.Create(TrainedEntryProblemText(Entry,
    'its network answers with numbers that are not valid (its training went' +
    ' wrong)'));
end;

procedure RequireValidNumbers(Values: TNNetVolume; Entry: TWebUICheckpointEntry);
var
  ValuePos: integer;
begin
  for ValuePos := 0 to Values.Size - 1 do
    if IsNan(Values.FData[ValuePos]) or IsInfinite(Values.FData[ValuePos]) then
      RaiseInvalidNumbers(Entry);
end;

{ TWebUIImageClassifier }

constructor TWebUIImageClassifier.Create(const Folder: string;
  const OpenCL: TWebUIOpenCLChoice);
var
  Facts: TWebUITrainedClassifierFacts;
begin
  inherited Create(OpenCL);
  Facts := ReadTrainedClassifierFacts(Folder);
  FCategoryNames := Facts.CategoryNames;
  FNN := LoadTrainedClassifierNetwork(Folder, Facts);
  // The held-out pass ran without dropout (TestNNThread).
  FNN.EnableDropouts(false);
  FNN.SetTrainable(false);
  EnableOpenCLOn(FNN);
  FIsLegacyInput := Facts.IsLegacyInput;
  FInput := TNNetVolume.Create(Facts.InputWidth, Facts.InputHeight, 3);
  FFit := TNeuralImageLoadingFit.Create();
  FFit.HideMessages();
  FFit.Verbose := false;
  FFit.MultipleSamplesAtValidation := Facts.IsAveraged;
  FFit.HasFlipX := Facts.HasFlip;
  FFit.MaxCropSize := Facts.CropSize;
end;

destructor TWebUIImageClassifier.Destroy;
begin
  FFit.Free;
  FInput.Free;
  FNN.Free;
  inherited Destroy;
end;

procedure TWebUIImageClassifier.Classify(Picture, Probabilities: TNNetVolume);
begin
  PrepareClassifierInput(Picture, FInput, FIsLegacyInput);
  FFit.ClassifyImage(FNN, FInput, Probabilities);
end;

function TWebUIImageClassifier.BestCategoryPos(Probabilities: TNNetVolume;
  const IsListed: TBooleanDynArray): integer;
var
  CategoryPos: integer;
begin
  Result := -1;
  for CategoryPos := 0 to High(FCategoryNames) do
    if ((IsListed = nil) or not IsListed[CategoryPos]) and ((Result < 0) or
      (Probabilities.FData[CategoryPos] > Probabilities.FData[Result])) then
      Result := CategoryPos;
end;

{ TWebUIClassifyJob }

constructor TWebUIClassifyJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(csWebUIClassifyTask, ATitle, TWebUIClassifierCheckpoint,
    ACatalogue, ASlot, AStore, AEntry, ASettings, AStepDelayMs,
    {IsInputCompanion=}false);
  FDoingText := 'classifying the image';
  FSmallerText := 'Choose a smaller image.';
end;

function TWebUIClassifyJob.CreateSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := CreateClassifierSession(Local, OpenCL);
end;

procedure TWebUIClassifyJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Classifier: TWebUIImageClassifier;
  Color, Alpha, Probabilities: TNNetVolume;
  Answers: TJSONArray;
  IsListed: TBooleanDynArray;
  HasAlpha: boolean;
  CategoryCount, TopCount, AnswerPos, BestPos: integer;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  Classifier := (Loaded as TWebUIClassifierCheckpoint).Session;
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  Probabilities := TNNetVolume.Create;
  try
    // The picture itself is the output file.
    ReadSplitImageSource(Color, Alpha, HasAlpha, FileName);
    Info.Add('width', Color.SizeX);
    Info.Add('height', Color.SizeY);
    Info.Add('input_width', Classifier.FInput.SizeX);
    Info.Add('input_height', Classifier.FInput.SizeY);
    RestartGeneratingClock();
    ReportStep(-1, 0, 1, 'Classifying');
    Classifier.Classify(Color, Probabilities);
    CategoryCount := Length(Classifier.CategoryNames);
    RequireValidNumbers(Probabilities, Entry);
    TopCount := Min(Settings.Get('top', csWebUIClassifyDefaultTop),
      CategoryCount);
    // Highest first; equal probabilities in category order.
    SetLength(IsListed, CategoryCount);
    Answers := TJSONArray.Create;
    Info.Add('categories', Answers);
    for AnswerPos := 0 to TopCount - 1 do
    begin
      BestPos := Classifier.BestCategoryPos(Probabilities, IsListed);
      IsListed[BestPos] := true;
      Answers.Add(TJSONObject.Create([
        'name', Classifier.CategoryNames[BestPos],
        'probability', RoundedNumberJSON(Probabilities.FData[BestPos], 6)]));
    end;
    Info.Add('category_count', CategoryCount);
    Info.Add('elapsed_seconds', RoundedNumberJSON((GetTickCount64() -
      StartTick) / 1000, 3));
    ReportProgress(1, 1, 1, 'Classifying');
  finally
    Probabilities.Free;
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIClassifyJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The image could not be classified (' + Reason + '). Choose' +
    ' another image and try again.';
end;

{ TWebUIClassifyFeature }

constructor TWebUIClassifyFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, AUploads, TWebUIClassifyJob,
    csWebUIClassifyPath, csWebUIClassifyTask, 'trained classifier', 'classify',
    'Classify', 'Classify');
end;

function TWebUIClassifyFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  FieldName: string;
begin
  Entry := nil;
  Settings := nil;
  FieldName := FirstUnknownField(RequestObject, csRequestFields);
  if FieldName <> '' then
    Exit(WebUIRefuse(400, 'unknown_field', Format('"%s" is not a field of' +
      ' this request. Leave it out.', [FieldName]), Status, ErrorCode,
      ErrorText));
  // No classifier is recommended: the request names one.
  if FindRequestValue(RequestObject, 'model') = nil then
    Exit(WebUIRefuse(400, 'model_missing', 'The request named no trained' +
      ' classifier. Choose one, then press Classify.', Status, ErrorCode,
      ErrorText));
  Result := inherited CheckRequest(RequestObject, Entry, Settings, Status,
    ErrorCode, ErrorText);
end;

function TWebUIClassifyFeature.CheckOwnFields(RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Facts: TWebUITrainedClassifierFacts;
  Node: TJSONData;
  CategoryCount: integer;
begin
  if not ReadEntryClassifierFacts(Entry, Facts, Status, ErrorCode, ErrorText) then
    Exit(false);
  CategoryCount := Length(Facts.CategoryNames);
  if not CheckAdvancedNumber(RequestObject, 'top', 'The number of classes to' +
    ' show', 1, CategoryCount, true, Node, Status, ErrorCode, ErrorText,
    Format(' %s has %d classes.', [Entry.Name, CategoryCount])) then
    Exit(false);
  if Node = nil then
    Settings.Add('top', Min(csWebUIClassifyDefaultTop, CategoryCount))
  else Settings.Add('top', Node.AsInteger);
  Result := true;
end;

{ TWebUIClassifyExplanationJob }

constructor TWebUIClassifyExplanationJob.Create(
  ACatalogue: TWebUICheckpointCatalogue; AEntry: TWebUICheckpointEntry;
  const OutputId, PictureFileName, Category: string; ACategoryPos: integer);
begin
  inherited Create(csWebUIClassifyExplanationJobKind, WebUIJobTitle('Explain',
    Category), wjlCompute);
  FCatalogue := ACatalogue;
  FEntry := AEntry;
  FPicture := Default(TWebUISourceFile);
  FPicture.FileName := PictureFileName;
  FCategoryPos := ACategoryPos;
  SetResultValue('output_id', TJSONString.Create(OutputId));
  SetResultValue('checkpoint', TJSONObject.Create(['id', FEntry.Id, 'name',
    FEntry.Name]));
  SetResultValue('category', TJSONString.Create(Category));
end;

function TWebUIClassifyExplanationJob.LoadNetwork(): TNNet;
var
  Local: TWebUICheckpointLocal;
begin
  ReserveLocalCheckpoint(FCatalogue, FEntry.Id, Local);
  try
    try
      FFacts := ReadTrainedClassifierFacts(Local.SourceDirs[0]);
      Result := LoadTrainedClassifierNetwork(Local.SourceDirs[0], FFacts);
    except
      on E: EOutOfMemory do raise;
      on E: Exception do
        raise EWebUIOutputError.Create(TrainedEntryProblemText(FEntry,
          E.Message));
    end;
  finally
    FCatalogue.Unreserve(FEntry.Id);
  end;
  Result.EnableDropouts(false);
  // Layers skip the backward pass at a learning rate of 0; no weight changes.
  Result.SetLearningRate(0.001, 0);
end;

// The deepest convolution whose output has more than one position; raises
// with a sentence when there is none.
function ExplainedLayerIdx(NN: TNNet): integer;
var
  HasConvolution: boolean;
begin
  HasConvolution := false;
  for Result := NN.GetLastLayerIdx() downto 0 do
    if NN.Layers[Result] is TNNetConvolutionBase then
    begin
      HasConvolution := true;
      if NN.Layers[Result].Output.SizeX * NN.Layers[Result].Output.SizeY > 1
        then exit;
    end;
  if HasConvolution then
    raise EWebUIOutputError.Create('The convolution layers of this network see' +
      ' the picture as a single point, so it cannot show where it looked.');
  raise EWebUIOutputError.Create('This network has no convolution layer, so it' +
    ' cannot show where it looked.');
end;

procedure TWebUIClassifyExplanationJob.ComputeMap(NN: TNNet; Map: TNNetVolume;
  out ViewCount: integer);
var
  Image, Color, Alpha, Input, FlippedMap: TNNetVolume;
  LayerIdx: integer;

  procedure ComputeView(ViewMap: TNNetVolume);
  var
    UsedLayerIdx, UsedClass: integer;
  begin
    CheckCancelled();
    try
      TNNet.GradCAM(NN, Input, ViewMap, UsedLayerIdx, UsedClass, LayerIdx,
        FCategoryPos, {IsNormalized=}false);
    except
      // Comparing a value that is not a number raises before the checks below.
      on E: EMathError do RaiseInvalidNumbers(FEntry);
    end;
    RequireValidNumbers(NN.GetLastLayer().Output, FEntry);
    RequireValidNumbers(ViewMap, FEntry);
  end;

begin
  LayerIdx := ExplainedLayerIdx(NN);
  Image := TNNetVolume.Create;
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  Input := TNNetVolume.Create(FFacts.InputWidth, FFacts.InputHeight, 3);
  FlippedMap := TNNetVolume.Create;
  try
    ReportProgress(-1, 0, 0, 'Reading the image');
    LoadImageSource(FPicture, Image);
    SplitColorAndAlpha(Image, Color, Alpha);
    PrepareClassifierInput(Color, Input, FFacts.IsLegacyInput);
    ReportProgress(-1, 0, 0, 'Making the map');
    ComputeView(Map);
    ViewCount := 1;
    // The legacy centre crop shows another area, so the map leaves it out.
    if FFacts.IsAveraged and FFacts.HasFlip then
    begin
      Input.FlipX();
      ComputeView(FlippedMap);
      FlippedMap.FlipX();
      Map.Add(FlippedMap);
      Map.Divi(2);
      ViewCount := 2;
    end;
  finally
    FlippedMap.Free;
    Input.Free;
    Alpha.Free;
    Color.Free;
    Image.Free;
  end;
  ResizeImagePIL(Map, Map, Min(Map.SizeX, csWebUIExplanationMaxMapSide),
    Min(Map.SizeY, csWebUIExplanationMaxMapSide), irfBox);
  if Map.GetMax() > 0 then Map.Divi(Map.GetMax());
end;

procedure TWebUIClassifyExplanationJob.PublishMap(Map: TNNetVolume;
  ViewCount: integer);
var
  Cells: TJSONArray;
  CellPos: integer;
begin
  Cells := TJSONArray.Create;
  for CellPos := 0 to Map.Size - 1 do
    Cells.Add(RoundedNumberJSON(Map.FData[CellPos], 3));
  SetResultValue('map_width', TJSONIntegerNumber.Create(Map.SizeX));
  SetResultValue('map_height', TJSONIntegerNumber.Create(Map.SizeY));
  SetResultValue('map', Cells);
  SetResultValue('view_count', TJSONIntegerNumber.Create(ViewCount));
  SetResultValue('has_evidence', TJSONBoolean.Create(Map.GetMax() > 0));
end;

procedure TWebUIClassifyExplanationJob.Execute();
var
  NN: TNNet;
  Map: TNNetVolume;
  ViewCount: integer;
begin
  NN := nil;
  Map := TNNetVolume.Create;
  try
    try
      ReportProgress(-1, 0, 0, 'Loading ' + FEntry.Name);
      NN := LoadNetwork();
      ComputeMap(NN, Map, ViewCount);
    except
      on E: EOutOfMemory do
        raise EWebUIOutputError.Create('The server ran out of memory while' +
          ' making the map. Free some memory, then try again.');
    end;
    // A Stop accepted before this keeps no map; a later one is refused.
    EndCancel(true);
    PublishMap(Map, ViewCount);
  finally
    Map.Free;
    NN.Free;
  end;
end;

{ TWebUIClassifyExplanationFeature }

constructor TWebUIClassifyExplanationFeature.Create(
  ACatalogue: TWebUICheckpointCatalogue; AStore: TWebUIOutputStore);
begin
  inherited Create;
  FCatalogue := ACatalogue;
  FStore := AStore;
end;

procedure TWebUIClassifyExplanationFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', csWebUIClassifyExplanationPath, @HandleExplanation);
end;

procedure TWebUIClassifyExplanationFeature.HandleExplanation(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject, Snapshot: TJSONObject;
  Entry: TWebUICheckpointEntry;
  OutputId, PictureFileName, Category, ErrorCode, ErrorText: string;
  CategoryPos, Status, JobId: integer;
  IsAccepted: boolean;

  // The classifier that answered the output Item; false with the refusal.
  function FindAnsweringEntry(Item: TJSONObject): boolean;
  var
    ModelRequest: TJSONObject;
    CheckpointId: string;
  begin
    CheckpointId := '';
    if Item.Find('checkpoint') is TJSONObject then
      CheckpointId := Item.Objects['checkpoint'].Get('id', '');
    if FCatalogue.FindById(CheckpointId) = nil then
      Exit(WebUIRefuse(404, 'unknown_model', 'The classifier that gave this' +
        ' answer was deleted, so it cannot show where it looked. Classify the' +
        ' image again with another classifier.', Status, ErrorCode, ErrorText));
    ModelRequest := TJSONObject.Create(['model', CheckpointId]);
    try
      Result := FindGenerateEntry(FCatalogue, ModelRequest, csWebUIClassifyTask,
        'trained classifier', Entry, Status, ErrorCode, ErrorText);
    finally
      ModelRequest.Free;
    end;
  end;

  function CheckRequest(): boolean;
  var
    Facts: TWebUITrainedClassifierFacts;
    Item: TJSONObject;
    Node: TJSONData;
    FieldName: string;
  begin
    FieldName := FirstUnknownField(RequestObject, csExplanationFields);
    if FieldName <> '' then
      Exit(WebUIRefuse(400, 'unknown_field', Format('"%s" is not a field of' +
        ' this request. Leave it out.', [FieldName]), Status, ErrorCode,
        ErrorText));
    Node := FindRequestValue(RequestObject, 'output');
    if not (Node is TJSONString) or not IsWebUIOutputId(Node.AsString) then
      Exit(WebUIRefuse(400, 'output_invalid', '"output" must be the id of a' +
        ' classified image. Classify an image, then try again.', Status,
        ErrorCode, ErrorText));
    OutputId := Node.AsString;
    Item := FStore.ItemJSON(csWebUIClassifyTask, OutputId);
    if Item = nil then
      Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
    try
      PictureFileName := FStore.KindDir(csWebUIClassifyTask) +
        Item.Get('file', '');
      if not FindAnsweringEntry(Item) then Exit(false);
    finally
      Item.Free;
    end;
    if not ReadEntryClassifierFacts(Entry, Facts, Status, ErrorCode, ErrorText)
      then Exit(false);
    Category := '';
    Node := FindRequestValue(RequestObject, 'category');
    if Node is TJSONString then Category := Node.AsString;
    CategoryPos := High(Facts.CategoryNames);
    while (CategoryPos >= 0) and (Facts.CategoryNames[CategoryPos] <> Category) do
      Dec(CategoryPos);
    Result := (CategoryPos >= 0) or WebUIRefuse(400, 'category_unknown',
      Format('"category" must be one of the classes of %s. Choose one of the' +
      ' classes in the answer.', [Entry.Name]), Status, ErrorCode, ErrorText);
  end;

begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    IsAccepted := CheckRequest();
  finally
    RequestObject.Free;
  end;
  if not IsAccepted then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  JobId := Handler.JobSystem.Submit(TWebUIClassifyExplanationJob.Create(
    FCatalogue, Entry, OutputId, PictureFileName, Category, CategoryPos));
  Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
    SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create())
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

initialization
  RegisterWebUIEntryLimits(csWebUIImageClassifierFamily,
    @UploadedImageEntryLimitsJSON);
  RegisterWebUITrainedEntryProblem(@TrainedClassifierProblem);
  RegisterWebUIEntryDetail(csWebUIImageClassifierFamily, 'classifier',
    @ClassifierFactsJSON);
end.
