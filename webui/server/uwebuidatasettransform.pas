unit uwebuidatasettransform;

(*
uwebuidatasettransform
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

{$mode objfpc}{$H+}

interface

uses
  fphttpserver, uwebuihttp, uwebuidatasets, uwebuicheckpoints;

const
  csWebUIDatasetTransformJobKind = 'dataset_transform';

procedure HandleDatasetTransform(Handler: TWebUIHTTPHandler;
  Store: TWebUIDatasetStore; Catalogue: TWebUICheckpointCatalogue;
  const SourceId: string; ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse);

implementation

uses
  SysUtils, Math, fpjson, neuralchathttp, neuralvolume, neuraldatasets, neuralthread,
  uwebuijobs, uwebuioptions, uwebuisettings, uwebuioutputs, uwebuiuploads,
  uwebuiupscale, uwebuipicturetransform;

type
  TWebUIDatasetTransformJob = class(TWebUIJob)
  private
    FStore: TWebUIDatasetStore;
    FCatalogue: TWebUICheckpointCatalogue;
    FEngine: TWebUIEngineSettings;
    FSlot: TWebUICheckpointSlot;
    FSource: TWebUIDataset;
    FName, FModelName, FBackend: string;
    FTransform: TWebUIPictureTransform;
    FOpenCL: TWebUIOpenCLChoice;
    FUpscaler: TWebUIUpscaler;
    FResolution: TWebUIDatasetResolution;
    FEstimatedBytes, FMaxPictureBytes: int64;
    FMaxWorkingPixels, FPlanned, FSaved, FStepDelayMs: integer;
    FFingerprint: TWebUIDatasetFingerprint;
    FOriginalFingerprint: string;
    FCheckStored, FChecking: boolean;
    FFiles: TFileNameList;
    FBatch: array of TNNetVolume;
    FBatchStart, FBatchCount: integer;
    function CheckpointJSON(): TJSONData;
    procedure ScanPicture(const FileName: string; Width, Height: integer);
    procedure CheckDisk(Bytes: int64);
    function LoadModel(Job: TWebUIJob;
      const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
    procedure PrepareBackend();
    procedure TileStep(TileIndex, TileCount: integer);
    procedure TransformPicture(Index, WorkerCount: integer);
    procedure TransformPart(const TargetId: string; Part: TWebUIDatasetPart;
      Files: TFileNameList; Workers: TNeuralThreadList);
    procedure TransformDataset(Training, HeldOut: TFileNameList);
  protected
    procedure Execute(); override;
    procedure Finished(); override;
  public
    constructor Create(Handler: TWebUIHTTPHandler; Store: TWebUIDatasetStore;
      Catalogue: TWebUICheckpointCatalogue; const SourceId, Name: string;
      RequestObject: TJSONObject);
    destructor Destroy; override;
    function Preview(): TJSONObject;
  end;

constructor TWebUIDatasetTransformJob.Create(Handler: TWebUIHTTPHandler;
  Store: TWebUIDatasetStore; Catalogue: TWebUICheckpointCatalogue;
  const SourceId, Name: string; RequestObject: TJSONObject);
var
  Entry: TWebUICheckpointEntry;
  Status: integer;
  ErrorCode, Reason: string;
begin
  inherited Create(csWebUIDatasetTransformJobKind, WebUIJobTitle('Transform', Name),
    wjlCompute);
  FName := Name;
  FTransform := ReadPictureTransform(RequestObject);
  FCatalogue := Catalogue;
  FEngine := Handler.EngineSettings;
  FSlot := Handler.JobSystem.CheckpointSlot;
  FStepDelayMs := Handler.Options.TestStepDelayMs;
  if FTransform.UsesModel() then
  begin
    if Catalogue = nil then
      raise EWebUIDatasetRefused.Create(404, 'unknown_model',
        'No image enlarge model is available.');
    if not FindGenerateEntry(Catalogue, RequestObject, 'upscale',
      'image enlarge model', Entry, Status, ErrorCode, Reason) then
      raise EWebUIDatasetRefused.Create(Status, ErrorCode, Reason);
    FTransform.ModelId := Entry.Id;
    FModelName := Entry.Name;
  end;
  if not Store.Find(SourceId, FSource) then
    raise EWebUIDatasetRefused.Create(404, 'dataset_not_found',
      'The source dataset does not exist. Reload the dataset list.');
  if not Store.Reserve(SourceId) then
    raise EWebUIDatasetRefused.Create(409, 'dataset_not_ready',
      'This dataset is not finished, or it was deleted or changed just now.' +
      ' Reload the dataset list, then try again.');
  FStore := Store;
  if not FSource.Resolution.IsKnown() then
    raise EWebUIDatasetRefused.Create(409, 'dataset_unavailable',
      'Check the source pictures and restart the server to scan them again.');
  if FSource.Resolution.IsUniform() then
    FTransform.Geometry(FSource.Resolution.MinWidth, FSource.Resolution.MinHeight);
  FPlanned := PictureCount(FSource);
  SetResultValue('name', TJSONString.Create(FName));
  SetResultValue('source_id', TJSONString.Create(FSource.Id));
  SetResultValue('settings', FTransform.AsJSON());
  SetResultValue('checkpoint', CheckpointJSON());
  SetResultValue('backend', TJSONNull.Create);
  SetResultValue('dataset', TJSONNull.Create);
  SetResultValue('pictures_planned', TJSONIntegerNumber.Create(FPlanned));
  SetResultValue('pictures_saved', TJSONIntegerNumber.Create(0));
  SetResultValue('error_code', TJSONNull.Create);
end;

procedure TWebUIDatasetTransformJob.Finished();
begin
  if FStore = nil then exit;
  FStore.Unreserve(FSource.Id);
  FStore := nil;
  FSource := Default(TWebUIDataset);
end;

destructor TWebUIDatasetTransformJob.Destroy;
begin
  Finished();
  inherited Destroy;
end;

function TWebUIDatasetTransformJob.CheckpointJSON(): TJSONData;
begin
  if FTransform.UsesModel() then
    Result := TJSONObject.Create(['id', FTransform.ModelId, 'name', FModelName])
  else Result := TJSONNull.Create;
end;

procedure TWebUIDatasetTransformJob.ScanPicture(const FileName: string;
  Width, Height: integer);
var
  Shape: TWebUIPictureGeometry;
begin
  CheckCancelled();
  if FCheckStored then FFingerprint.Add(FileName, FileName, Width, Height);
  if FChecking then exit;
  Shape := FTransform.Geometry(Width, Height);
  FResolution.Add(Shape.Width, Shape.Height);
  FMaxWorkingPixels := Max(FMaxWorkingPixels, Shape.WorkingPixels);
  FMaxPictureBytes := Max(FMaxPictureBytes, MaxPictureFileBytes(Shape.Width, Shape.Height));
  // Uncompressed RGB plus the PNG filter byte of each row and a small header.
  Inc(FEstimatedBytes, int64(Shape.Width * 3 + 1) * Shape.Height + 64);
end;

function MinimumFreeBytes(PictureBytes: int64): int64;
begin
  // Keep more than 16 MiB free after the write, as for folder imports.
  Result := PictureBytes + 16 * 1024 * 1024 + 1;
end;

function TWebUIDatasetTransformJob.Preview(): TJSONObject;
var
  FreeBytes: int64;
begin
  FStore.ListPictures(FSource, nil, nil, @ScanPicture);
  FreeBytes := FreeDiskBytes(FStore.DatasetsDir);
  Result := TJSONObject.Create(['source_id', FSource.Id, 'source_name', FSource.Name,
    'name', FName, 'picture_count', FPlanned, 'category_count', Length(FSource.Categories),
    'resolution', FResolution.AsJSON(), 'estimated_bytes', TJSONInt64Number.Create(FEstimatedBytes),
    'min_free_bytes', TJSONInt64Number.Create(MinimumFreeBytes(FMaxPictureBytes)),
    'stored_bytes_max', TJSONInt64Number.Create(csWebUIMaxDatasetBytes),
    'settings', FTransform.AsJSON(), 'checkpoint', CheckpointJSON()]);
  if FreeBytes < 0 then Result.Add('free_bytes', TJSONNull.Create)
  else Result.Add('free_bytes', TJSONInt64Number.Create(FreeBytes));
end;

procedure TWebUIDatasetTransformJob.CheckDisk(Bytes: int64);
var
  Available: int64;
begin
  Available := FreeDiskBytes(FStore.DatasetsDir);
  if (Available >= 0) and (Available < MinimumFreeBytes(Bytes)) then
    raise EWebUIDatasetRefused.Create(507, 'disk_full',
      'There is too little disk space to save another picture. Free some space and try again.');
end;

function TWebUIDatasetTransformJob.LoadModel(Job: TWebUIJob;
  const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
var
  Loaded: TWebUIUpscaleCheckpoint;
begin
  Job.AddPhase('Loading ' + Local.Entry.Name);
  Job.ReportDetail('Loading ' + Local.Entry.Name);
  Job.CheckCancelled();
  Loaded := TWebUIUpscaleCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  try
    Loaded.AdoptSession(CreateUpscaleSession(Local, FOpenCL));
    Result := Loaded;
  except
    Loaded.Free;
    raise;
  end;
end;

procedure TWebUIDatasetTransformJob.PrepareBackend();
var
  Values: TWebUIEngineSettingValues;
  Loaded: TWebUILoadedCheckpoint;
begin
  FBackend := 'CPU';
  if FTransform.UsesModel() then
  begin
    Values := FEngine.Values();
    FOpenCL := FEngine.OpenCLChoice(Values);
    Loaded := BeginCheckpointLoad(Self, FCatalogue, FSlot, FTransform.ModelId,
      @LoadModel, Values, csWebUIOpenCLEngineSettings);
    FUpscaler := (Loaded as TWebUIUpscaleCheckpoint).Session;
    FBackend := FUpscaler.ComputeDescription;
    if FOpenCL.IsEnabled then FEngine.NoteOpenCLOutcome(FUpscaler.IsOnOpenCL(), FBackend);
  end;
  SetResultValue('backend', TJSONString.Create(FBackend));
  AddPhase('Running on ' + FBackend);
end;

procedure TWebUIDatasetTransformJob.TileStep(TileIndex, TileCount: integer);
begin
  CheckCancelled();
  ReportProgress((FSaved + (TileIndex + 1) / TileCount) / FPlanned, FSaved + 1,
    FPlanned, Format('Enlarging picture %d of %d, tile %d of %d',
      [FSaved + 1, FPlanned, TileIndex + 1, TileCount]));
end;

procedure TWebUIDatasetTransformJob.TransformPicture(Index, WorkerCount: integer);
var
  Picture: TNNetVolume;
begin
  if Index >= FBatchCount then exit;
  CheckCancelled();
  Picture := TNNetVolume.Create;
  try
    ReadDatasetPictureFile(FFiles[FBatchStart + Index], Picture);
    CheckCancelled();
    if FTransform.Geometry(Picture.SizeX, Picture.SizeY).WorkingPixels > FMaxWorkingPixels then
      raise EWebUIDatasetRefused.Create(409, 'dataset_changed',
        'A source picture changed size during the transform.');
    FBatch[Index] := FTransform.Apply(Picture, FUpscaler, @TileStep);
  finally
    Picture.Free;
  end;
end;

procedure TWebUIDatasetTransformJob.TransformPart(const TargetId: string;
  Part: TWebUIDatasetPart; Files: TFileNameList; Workers: TNeuralThreadList);
var
  PicturePos: integer;
begin
  FFiles := Files;
  FBatchStart := 0;
  while FBatchStart < Files.Count do
  begin
    CheckCancelled();
    FBatchCount := Min(Length(FBatch), Files.Count - FBatchStart);
    try
      // The lane alone calls the shared upscaler and writes each batch in source order.
      if FBatchCount = 1 then TransformPicture(0, 1)
      else Workers.StartProc(@TransformPicture);
      for PicturePos := 0 to FBatchCount - 1 do
      begin
        CheckCancelled();
        CheckDisk(MaxPictureFileBytes(FBatch[PicturePos].SizeX, FBatch[PicturePos].SizeY));
        FStore.AddPicture(TargetId, Files.Integers[FBatchStart + PicturePos],
          Part, FBatch[PicturePos], Self);
        Inc(FSaved);
        SetResultValue('pictures_saved', TJSONIntegerNumber.Create(FSaved));
        ReportProgress(FSaved / FPlanned, FSaved, FPlanned,
          Format('Saved picture %d of %d', [FSaved, FPlanned]));
        if FStepDelayMs > 0 then Sleep(FStepDelayMs);
      end;
    finally
      for PicturePos := 0 to FBatchCount - 1 do FreeAndNil(FBatch[PicturePos]);
    end;
    Inc(FBatchStart, FBatchCount);
  end;
end;

procedure TWebUIDatasetTransformJob.TransformDataset(Training, HeldOut: TFileNameList);
const
  // At most 192 MiB of RGB volumes. Also bound simultaneous input streams and codecs.
  csMaxWorkingPixels = 4 * csWebUIMaxUploadPixels;
  csMaxWorkers = 8;
var
  Workers: TNeuralThreadList;
  WorkerCount, CategoryPos: integer;
  Names: array of string;
  Details: TJSONObject;
  Target: TWebUIDataset;
begin
  WorkerCount := 1;
  if not FTransform.UsesModel() then
    WorkerCount := Max(1, Min(Min(NeuralDefaultThreadCount, csMaxWorkers),
      Min(Max(Training.Count, HeldOut.Count), csMaxWorkingPixels div FMaxWorkingPixels)));
  SetLength(FBatch, WorkerCount);
  SetLength(Names, Length(FSource.Categories));
  for CategoryPos := 0 to High(Names) do Names[CategoryPos] := FSource.Categories[CategoryPos].Name;
  Details := TJSONObject.Create(['source_id', FSource.Id, 'source_name', FSource.Name,
    'settings', FTransform.AsJSON(), 'backend', FBackend]);
  try
    Target := FStore.CreateDataset(FName, Names, csWebUIDatasetSourceTransform,
      FSource.Id, Details.AsJSON, nil, Self);
  finally
    Details.Free;
  end;
  Workers := nil;
  try
    try
      if WorkerCount > 1 then Workers := TNeuralThreadList.Create(WorkerCount);
      ReportProgress(0, 0, FPlanned, 'Transforming pictures');
      TransformPart(Target.Id, wdpTraining, Training, Workers);
      TransformPart(Target.Id, wdpHeldOut, HeldOut, Workers);
    finally
      Workers.Free;
    end;
    CheckCancelled();
    ReportDetail('Checking the source pictures');
    FChecking := true;
    if FCheckStored then FFingerprint.Start();
    FStore.ListPictures(FSource, nil, nil, @ScanPicture);
    if FCheckStored and (FFingerprint.Finish() <> FOriginalFingerprint) then
      raise EWebUIDatasetRefused.Create(409, 'dataset_changed',
        'The source pictures changed during the transform. Check them and try again.');
    EndCancel(true);
    Target := FStore.Finish(Target.Id, FSource.SplitSeed, Self);
  except
    FStore.Delete(Target.Id, false, Self);
    raise;
  end;
  SetResultValue('dataset', DatasetJSON(Target, true));
end;

procedure TWebUIDatasetTransformJob.Execute();
var
  Training, HeldOut: TFileNameList;
begin
  Training := nil;
  HeldOut := nil;
  try
    try
      ReportProgress(-1, 0, FPlanned, 'Checking the source pictures');
      Training := TFileNameList.Create;
      HeldOut := TFileNameList.Create;
      // ListExternalPictures already checks the server folder's fingerprint.
      FCheckStored := FSource.SourceKind <> csWebUIDatasetSourceServer;
      if FCheckStored then FFingerprint.Start();
      FStore.ListPictures(FSource, Training, HeldOut, @ScanPicture);
      if FCheckStored then FOriginalFingerprint := FFingerprint.Finish();
      CheckCancelled();
      CheckDisk(FMaxPictureBytes);
      PrepareBackend();
      CheckCancelled();
      TransformDataset(Training, HeldOut);
    except
      on E: EWebUIDatasetRefused do
      begin
        SetResultValue('error_code', TJSONString.Create(E.Code));
        raise;
      end;
      on E: EWebUIDatasetSaveError do
      begin
        SetResultValue('error_code', TJSONString.Create('dataset_not_saved'));
        raise;
      end;
    end;
  finally
    HeldOut.Free;
    Training.Free;
    FBatch := nil;
  end;
end;

procedure HandleDatasetTransform(Handler: TWebUIHTTPHandler;
  Store: TWebUIDatasetStore; Catalogue: TWebUICheckpointCatalogue;
  const SourceId: string; ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse);
var
  RequestObject: TJSONObject;
  Snapshot, Node: TJSONData;
  Name, Problem, FieldName: string;
  DryRun: boolean;
  Job: TWebUIDatasetTransformJob;
  FieldPos, JobId: integer;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    try
      for FieldPos := 0 to RequestObject.Count - 1 do
      begin
        FieldName := RequestObject.Names[FieldPos];
        if not IsStringInList(FieldName, ['name', 'dry_run', 'aspect', 'padding',
          'size', 'filter', 'width', 'height', 'model']) then
          raise EWebUIDatasetRefused.Create(400, 'unknown_field',
            Format('"%s" is not a field of this request. Leave it out.', [FieldName]));
        if RequestObject.Items[FieldPos] is TJSONNull then
          raise EWebUIDatasetRefused.Create(400, 'invalid_transform',
            Format('Give a value for "%s" or leave it out.', [FieldName]));
      end;
      Node := RequestObject.Find('dry_run');
      if (Node <> nil) and not (Node is TJSONBoolean) then
        raise EWebUIDatasetRefused.Create(400, 'invalid_transform',
          'Give "dry_run" as true or false.');
      DryRun := (Node <> nil) and Node.AsBoolean;
      Node := RequestObject.Find('name');
      Name := '';
      if (Node <> nil) or not DryRun then
      begin
        if Node is TJSONString then Name := Node.AsString;
        Problem := DatasetNameProblem(Name);
        if Problem <> '' then
          raise EWebUIDatasetRefused.Create(400, 'dataset_name_invalid', Problem);
      end;
      Job := TWebUIDatasetTransformJob.Create(Handler, Store, Catalogue, SourceId,
        Trim(Name), RequestObject);
      if DryRun then
      begin
        try
          SendJSONWithTime(AResponse, 200, 'plan', Job.Preview());
        finally
          Job.Free;
        end;
        exit;
      end;
      JobId := Handler.JobSystem.Submit(Job);
      Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
      if Snapshot = nil then Snapshot := TJSONNull.Create;
      SendJSONWithTime(AResponse, 200, 'job', Snapshot);
    except
      on E: EWebUIDatasetRefused do SendError(AResponse, E.Status, E.Message, E.Code);
    end;
  finally
    RequestObject.Free;
  end;
end;

end.
