unit uwebuiclassifiercheck;

(*
uwebuiclassifiercheck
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
*)

// uwebuiclassifiercheck -- POST /api/classifier-check {"model", "dataset"}:
// a compute job that classifies every held-out picture of a dataset with a
// trained classifier and counts the answers per class. It writes no file.

{$mode objfpc}{$H+}

interface

uses
  fphttpserver, uwebuihttp, uwebuicheckpoints, uwebuidatasets;

const
  csWebUIClassifierCheckPath = '/api/classifier-check';
  csWebUIClassifierCheckJobKind = 'classifier_check';
  // The result holds the whole confusion table up to this many classes.
  csWebUIConfusionMaxClasses = 20;
  csWebUIMaxMixUps = 20;
  // The result lists this many wrong pictures, the most probable answers first.
  csWebUIMaxWrongPictures = 60;

type
  // The check route; the catalogue and the dataset store are not owned.
  TWebUIClassifierCheckFeature = class(TWebUIFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FDatasets: TWebUIDatasetStore;
    procedure HandleCheck(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      ADatasets: TWebUIDatasetStore);
    procedure RegisterRoutes(); override;
  end;

implementation

uses
  SysUtils, Math, fpjson, neuralchathttp, neuralvolume, neuraldatasets, uwebuijobs,
  uwebuioptions, uwebuisettings, uwebuioutputs, uwebuiclassifiers, uwebuiclassify;

const
  csRequestFields: array[0..1] of string = ('model', 'dataset');
  csCheckRuleText = 'A check needs the same classes in the same order.';

type
  // Counts[C, A]: held-out pictures of dataset class C answered as class A.
  TAnswerCounts = array of array of integer;

  // A held-out picture answered as another class. Position counts the held-out
  // pictures of its class before it, as TWebUIDatasetStore.StoredPictureFile.
  TWrongPicture = record
    CategoryPos, Position, AnswerPos: integer;
    Probability: TNeuralFloat;
    FileName: string;
  end;
  TWrongPictures = array of TWrongPicture;

  TWebUIClassifierCheckJob = class(TWebUIJob)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FDatasets: TWebUIDatasetStore;   // nil once the reservation is released
    FSlot: TWebUICheckpointSlot;
    FEngine: TWebUIEngineSettings;
    FEntry: TWebUICheckpointEntry;
    FDataset: TWebUIDataset;
    FOpenCL: TWebUIOpenCLChoice;
    FStepDelayMs: integer;
    procedure DatasetPictureListed(const FileName: string; Width, Height: integer);
    function LoadModel(Job: TWebUIJob;
      const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
    function LoadClassifier(): TWebUIImageClassifier;
    function CountAnswers(Classifier: TWebUIImageClassifier;
      Pictures: TFileNameList; out WrongPictures: TWrongPictures): TAnswerCounts;
    function WrongPicturesJSON(const WrongPictures: TWrongPictures): TJSONArray;
    procedure PublishCounts(const Counts: TAnswerCounts;
      const WrongPictures: TWrongPictures);
  protected
    procedure Execute(); override;
    procedure Finished(); override;
  public
    // Reserves the dataset until the job ends; 409 dataset_not_ready when it cannot.
    constructor Create(Handler: TWebUIHTTPHandler;
      ACatalogue: TWebUICheckpointCatalogue; ADatasets: TWebUIDatasetStore;
      AEntry: TWebUICheckpointEntry; const ADataset: TWebUIDataset);
    destructor Destroy; override;
  end;

function IntegerArrayJSON(const Items: array of integer): TJSONArray;
var
  ItemPos: integer;
begin
  Result := TJSONArray.Create;
  for ItemPos := 0 to High(Items) do Result.Add(Items[ItemPos]);
end;

// Up to csWebUIMaxMixUps [dataset class, answer, count], largest count first,
// equal ones by dataset class, then by answer.
function MixUpsJSON(const Counts: TAnswerCounts): TJSONArray;
var
  CategoryPos, AnswerPos, MixUpPos: integer;
begin
  Result := TJSONArray.Create;
  for CategoryPos := 0 to High(Counts) do
    for AnswerPos := 0 to High(Counts) do
    begin
      if (AnswerPos = CategoryPos) or (Counts[CategoryPos, AnswerPos] = 0) then
        continue;
      MixUpPos := Result.Count;
      while (MixUpPos > 0) and (Result.Arrays[MixUpPos - 1].Integers[2] <
        Counts[CategoryPos, AnswerPos]) do Dec(MixUpPos);
      if MixUpPos = csWebUIMaxMixUps then continue;
      Result.Insert(MixUpPos, IntegerArrayJSON([CategoryPos, AnswerPos,
        Counts[CategoryPos, AnswerPos]]));
      if Result.Count > csWebUIMaxMixUps then Result.Delete(csWebUIMaxMixUps);
    end;
end;

// Keeps the csWebUIMaxWrongPictures most probable answers, largest first, equal
// ones in the order they came.
procedure AddWrongPicture(var WrongPictures: TWrongPictures;
  const Wrong: TWrongPicture);
var
  WrongPos: integer;
begin
  WrongPos := Length(WrongPictures);
  while (WrongPos > 0) and
    (WrongPictures[WrongPos - 1].Probability < Wrong.Probability) do Dec(WrongPos);
  if WrongPos = csWebUIMaxWrongPictures then exit;
  Insert(Wrong, WrongPictures, WrongPos);
  if Length(WrongPictures) > csWebUIMaxWrongPictures then
    SetLength(WrongPictures, csWebUIMaxWrongPictures);
end;

{ TWebUIClassifierCheckJob }

constructor TWebUIClassifierCheckJob.Create(Handler: TWebUIHTTPHandler;
  ACatalogue: TWebUICheckpointCatalogue; ADatasets: TWebUIDatasetStore;
  AEntry: TWebUICheckpointEntry; const ADataset: TWebUIDataset);
begin
  inherited Create(csWebUIClassifierCheckJobKind, WebUIJobTitle('Check',
    AEntry.Name), wjlCompute);
  FCatalogue := ACatalogue;
  FSlot := Handler.JobSystem.CheckpointSlot;
  FEngine := Handler.EngineSettings;
  FStepDelayMs := Handler.Options.TestStepDelayMs;
  FEntry := AEntry;
  FDataset := ADataset;
  if not ADatasets.Reserve(FDataset.Id) then
    raise EWebUIDatasetRefused.Create(409, 'dataset_not_ready', Format(
      'Dataset %s was deleted or changed just now. Reload the page, then check' +
      ' again.', [FDataset.Name]));
  FDatasets := ADatasets;
  SetResultValue('dataset_id', TJSONString.Create(FDataset.Id));
  SetResultValue('dataset_name', TJSONString.Create(FDataset.Name));
  SetResultValue('checkpoint', TJSONObject.Create(['id', FEntry.Id, 'name',
    FEntry.Name]));
end;

procedure TWebUIClassifierCheckJob.Finished();
begin
  if FDatasets = nil then exit;
  FDatasets.Unreserve(FDataset.Id);
  FDatasets := nil;
  FDataset := Default(TWebUIDataset);
end;

destructor TWebUIClassifierCheckJob.Destroy;
begin
  // A job freed without running (the job system was stopping).
  Finished();
  inherited Destroy;
end;

procedure TWebUIClassifierCheckJob.DatasetPictureListed(const FileName: string;
  Width, Height: integer);
begin
  CheckCancelled();
end;

function TWebUIClassifierCheckJob.LoadModel(Job: TWebUIJob;
  const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
var
  Loaded: TWebUIClassifierCheckpoint;
begin
  Job.AddPhase('Loading ' + Local.Entry.Name);
  Job.ReportDetail('Loading ' + Local.Entry.Name);
  Job.CheckCancelled();
  Job.AddPhase('Reading the model');
  Loaded := TWebUIClassifierCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  try
    Loaded.AdoptSession(CreateClassifierSession(Local, FOpenCL));
  except
    Loaded.Free;
    raise;
  end;
  Job.AddPhase('Running on ' + Loaded.Session.ComputeDescription);
  if FOpenCL.IsEnabled then
    FEngine.NoteOpenCLOutcome(Loaded.Session.IsOnOpenCL(),
      Loaded.Session.ComputeDescription);
  Job.AddPhase('Loaded ' + Local.Entry.Name);
  Result := Loaded;
end;

function TWebUIClassifierCheckJob.LoadClassifier(): TWebUIImageClassifier;
var
  Values: TWebUIEngineSettingValues;
  Loaded: TWebUILoadedCheckpoint;
  MismatchText: string;
begin
  Values := FEngine.Values();
  FOpenCL := FEngine.OpenCLChoice(Values);
  Loaded := BeginCheckpointLoad(Self, FCatalogue, FSlot, FEntry.Id, @LoadModel,
    Values, csWebUIOpenCLEngineSettings);
  Result := (Loaded as TWebUIClassifierCheckpoint).Session;
  MismatchText := CategoryMismatchText(FEntry.Name, Result.CategoryNames,
    FDataset, csCheckRuleText);
  if MismatchText <> '' then raise EWebUIOutputError.Create(MismatchText);
end;

function TWebUIClassifierCheckJob.CountAnswers(
  Classifier: TWebUIImageClassifier; Pictures: TFileNameList;
  out WrongPictures: TWrongPictures): TAnswerCounts;
var
  Picture, Probabilities: TNNetVolume;
  PicturePos: integer;
  Answered: TWrongPicture;
begin
  Result := nil;
  WrongPictures := nil;
  SetLength(Result, Length(FDataset.Categories), Length(FDataset.Categories));
  Picture := TNNetVolume.Create;
  Probabilities := TNNetVolume.Create;
  try
    for PicturePos := 0 to Pictures.Count - 1 do
    begin
      CheckCancelled();
      ReportProgress(PicturePos / Pictures.Count, PicturePos + 1, Pictures.Count,
        Format('Picture %d of %d', [PicturePos + 1, Pictures.Count]));
      ReadDatasetPictureFile(Pictures[PicturePos], Picture);
      Classifier.Classify(Picture, Probabilities);
      RequireValidNumbers(Probabilities, FEntry);
      Answered.CategoryPos := Pictures.Integers[PicturePos];
      Answered.Position := SumInt(Result[Answered.CategoryPos]);
      Answered.AnswerPos := Classifier.BestCategoryPos(Probabilities);
      Answered.Probability := Probabilities.FData[Answered.AnswerPos];
      Answered.FileName := Pictures[PicturePos];
      Inc(Result[Answered.CategoryPos, Answered.AnswerPos]);
      if Answered.AnswerPos <> Answered.CategoryPos then
        AddWrongPicture(WrongPictures, Answered);
      if FStepDelayMs > 0 then Sleep(FStepDelayMs);
    end;
  finally
    Probabilities.Free;
    Picture.Free;
  end;
end;

function TWebUIClassifierCheckJob.WrongPicturesJSON(
  const WrongPictures: TWrongPictures): TJSONArray;
var
  WrongPos: integer;
  Item: TJSONObject;
begin
  Result := TJSONArray.Create;
  for WrongPos := 0 to High(WrongPictures) do
  begin
    Item := TJSONObject.Create(['class', WrongPictures[WrongPos].CategoryPos,
      'position', WrongPictures[WrongPos].Position,
      'answer', WrongPictures[WrongPos].AnswerPos,
      'probability', RoundedNumberJSON(WrongPictures[WrongPos].Probability, 4)]);
    // The server does not send the pictures of a server folder.
    if FDataset.SourceKind = csWebUIDatasetSourceServer then
      Item.Add('file', ExtractFileName(WrongPictures[WrongPos].FileName));
    Result.Add(Item);
  end;
end;

procedure TWebUIClassifierCheckJob.PublishCounts(const Counts: TAnswerCounts;
  const WrongPictures: TWrongPictures);
var
  ClassCounts, ClassCorrect: array of integer;
  Confusion: TJSONArray;
  CategoryPos, PictureTotal, CorrectTotal: integer;
begin
  SetLength(ClassCounts, Length(Counts));
  SetLength(ClassCorrect, Length(Counts));
  PictureTotal := 0;
  CorrectTotal := 0;
  for CategoryPos := 0 to High(Counts) do
  begin
    ClassCounts[CategoryPos] := SumInt(Counts[CategoryPos]);
    ClassCorrect[CategoryPos] := Counts[CategoryPos, CategoryPos];
    Inc(PictureTotal, ClassCounts[CategoryPos]);
    Inc(CorrectTotal, ClassCorrect[CategoryPos]);
  end;
  SetResultValue('picture_count', TJSONIntegerNumber.Create(PictureTotal));
  SetResultValue('correct_count', TJSONIntegerNumber.Create(CorrectTotal));
  SetResultValue('class_counts', IntegerArrayJSON(ClassCounts));
  SetResultValue('class_correct', IntegerArrayJSON(ClassCorrect));
  SetResultValue('mix_ups', MixUpsJSON(Counts));
  SetResultValue('wrong_count', TJSONIntegerNumber.Create(PictureTotal -
    CorrectTotal));
  SetResultValue('wrong_pictures', WrongPicturesJSON(WrongPictures));
  if Length(Counts) > csWebUIConfusionMaxClasses then exit;
  Confusion := TJSONArray.Create;
  for CategoryPos := 0 to High(Counts) do
    Confusion.Add(IntegerArrayJSON(Counts[CategoryPos]));
  SetResultValue('confusion', Confusion);
end;

procedure TWebUIClassifierCheckJob.Execute();
var
  Training, HeldOut: TFileNameList;
  Counts: TAnswerCounts;
  WrongPictures: TWrongPictures;
begin
  Training := TFileNameList.Create;
  HeldOut := TFileNameList.Create;
  try
    try
      ReportProgress(-1, 0, 0, 'Checking the dataset');
      FDatasets.ListPictures(FDataset, Training, HeldOut, @DatasetPictureListed);
      Counts := CountAnswers(LoadClassifier(), HeldOut, WrongPictures);
    except
      on E: EOutOfMemory do
        raise EWebUIOutputError.Create('The server ran out of memory while' +
          ' checking the pictures. Free some memory, then check again.');
    end;
    // A Stop accepted before this keeps no counts; a later one is refused.
    EndCancel(true);
    PublishCounts(Counts, WrongPictures);
  finally
    HeldOut.Free;
    Training.Free;
  end;
end;

{ TWebUIClassifierCheckFeature }

constructor TWebUIClassifierCheckFeature.Create(
  ACatalogue: TWebUICheckpointCatalogue; ADatasets: TWebUIDatasetStore);
begin
  inherited Create;
  FCatalogue := ACatalogue;
  FDatasets := ADatasets;
end;

procedure TWebUIClassifierCheckFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', csWebUIClassifierCheckPath, @HandleCheck);
end;

procedure TWebUIClassifierCheckFeature.HandleCheck(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject, Snapshot: TJSONObject;
  Entry: TWebUICheckpointEntry;
  Dataset: TWebUIDataset;
  Status, JobId: integer;
  ErrorCode, ErrorText: string;
  IsAccepted: boolean;

  function CheckRequest(): boolean;
  var
    Facts: TWebUITrainedClassifierFacts;
    Node: TJSONData;
    FieldName, MismatchText: string;
  begin
    FieldName := FirstUnknownField(RequestObject, csRequestFields);
    if FieldName <> '' then
      Exit(WebUIRefuse(400, 'unknown_field', Format('"%s" is not a field of' +
        ' this request. Leave it out.', [FieldName]), Status, ErrorCode,
        ErrorText));
    if FindRequestValue(RequestObject, 'model') = nil then
      Exit(WebUIRefuse(400, 'model_missing', 'The request named no trained' +
        ' classifier. Choose one, then check again.', Status, ErrorCode,
        ErrorText));
    Node := FindRequestValue(RequestObject, 'dataset');
    if not (Node is TJSONString) then
      Exit(WebUIRefuse(400, 'dataset_missing', 'The request named no dataset.' +
        ' Choose a dataset, then check again.', Status, ErrorCode, ErrorText));
    if not FindGenerateEntry(FCatalogue, RequestObject, csWebUIClassifyTask,
      'trained classifier', Entry, Status, ErrorCode, ErrorText) then
      Exit(false);
    if not FDatasets.Find(Node.AsString, Dataset) then
      Exit(WebUIRefuse(404, 'dataset_not_found', 'There is no such dataset; it' +
        ' may have been deleted. Reload the page, then choose a dataset.',
        Status, ErrorCode, ErrorText));
    if Dataset.State <> wdsReady then
      Exit(WebUIRefuse(409, 'dataset_not_ready', Format('Dataset %s is not' +
        ' finished. Finish sending its pictures, then check again.',
        [Dataset.Name]), Status, ErrorCode, ErrorText));
    if not CheckDatasetSizesKnown(Dataset, Status, ErrorCode, ErrorText) or
      not ReadEntryClassifierFacts(Entry, Facts, Status, ErrorCode, ErrorText) then
      Exit(false);
    MismatchText := CategoryMismatchText(Entry.Name, Facts.CategoryNames,
      Dataset, csCheckRuleText);
    Result := (MismatchText = '') or WebUIRefuse(400, 'categories_differ',
      MismatchText, Status, ErrorCode, ErrorText);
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
  try
    JobId := Handler.JobSystem.Submit(TWebUIClassifierCheckJob.Create(Handler,
      FCatalogue, FDatasets, Entry, Dataset));
  except
    on E: EWebUIDatasetRefused do
    begin
      SendError(AResponse, E.Status, E.Message, E.Code);
      exit;
    end;
  end;
  Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
    SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create())
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

end.
