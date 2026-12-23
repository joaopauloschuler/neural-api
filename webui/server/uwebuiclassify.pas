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
//                        "cutout", "id"}, "top"?}
// The HTTP thread checks the request, reads the classifier's category names
// and training record (uwebuiclassifiers) and takes the upload; a
// TWebUIClassifyJob (a TWebUIGenerateJob of kind "classify") loads the
// classifier into the slot when needed, classifies the picture as the held-out
// pass of its training measured, and publishes the picture as the output file
// with the top categories in its record. "Category" is the code's word for
// what the page calls a class.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Types, fpjson, neuralvolume, neuralnetwork, neuralfit,
  uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads,
  uwebuiclassifiers;

const
  csWebUIClassifyPath = '/api/classify';
  // The categories an answer lists when the request gives no "top" (at most
  // the classifier's category count).
  csWebUIClassifyDefaultTop = 5;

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
    // Raises with a sentence about Entry when a probability is not a valid number.
    procedure RequireValidNumbers(Probabilities: TNNetVolume;
      Entry: TWebUICheckpointEntry);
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

implementation

uses
  Math, uwebuihttp, uwebuidatasets;

const
  csRequestFields: array[0..4] of string = ('model', 'upload', 'output', 'name',
    'top');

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
  // Legacy classifiers first shrank the long side at dataset import.
  if FIsLegacyInput then ShrinkDatasetPicture(Picture, FInput.SizeX);
  FInput.CopyResizing(Picture, FInput.SizeX, FInput.SizeY);
  FInput.RgbImgToNeuronalInput(csEncodeRGB);
  FFit.ClassifyImage(FNN, FInput, Probabilities);
end;

procedure TWebUIImageClassifier.RequireValidNumbers(Probabilities: TNNetVolume;
  Entry: TWebUICheckpointEntry);
var
  CategoryPos: integer;
begin
  for CategoryPos := 0 to High(FCategoryNames) do
    if IsNan(Probabilities.FData[CategoryPos]) or
      IsInfinite(Probabilities.FData[CategoryPos]) then
      raise EWebUIOutputError.Create(TrainedEntryProblemText(Entry,
        'its network answers with numbers that are not valid (its training' +
        ' went wrong)'));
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
    Classifier.RequireValidNumbers(Probabilities, Entry);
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

initialization
  RegisterWebUIEntryLimits(csWebUIImageClassifierFamily,
    @UploadedImageEntryLimitsJSON);
  RegisterWebUITrainedEntryProblem(@TrainedClassifierProblem);
  RegisterWebUIEntryDetail(csWebUIImageClassifierFamily, 'classifier',
    @ClassifierFactsJSON);
end.
