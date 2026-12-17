unit uwebuidatasetcatalogue;

(*
uwebuidatasetcatalogue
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
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver, uwebuihttp;

type
  TWebUIDatasetCatalogueFeature = class(TWebUIFeature)
  private
    FRoot, FTestEndpoint: string;
    FLock: TCriticalSection;
    FJobIds: array of integer;
    function ActiveJobId(Index: integer): integer;
    procedure HandleList(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleChange(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(const DataDir, TestEndpoint: string);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

implementation

uses
  neuralhfhub, neuralchathttp, uwebuicheckpoints, uwebuijobs, uwebuihubdatasets;

type
  TDatasetEntry = record
    Id, Name, Kind, Repo, Revision, FilePath: string;
    TrainingShards: integer;
    DownloadBytes: int64;
  end;

const
  csCataloguePath = '/api/dataset-catalogue';
  // Paths and sizes from the Hub dataset API at each pinned revision.
  Entries: array[0..7] of TDatasetEntry = (
    (Id: 'cifar10'; Name: 'CIFAR-10'; Kind: 'image';
     Repo: 'uoft-cs/cifar10'; Revision: '';
     FilePath: '';
     TrainingShards: 0; DownloadBytes: 0),
    (Id: 'mnist'; Name: 'MNIST'; Kind: 'image';
     Repo: 'ylecun/mnist'; Revision: '';
     FilePath: '';
     TrainingShards: 0; DownloadBytes: 0),
    (Id: 'fashion-mnist'; Name: 'Fashion-MNIST'; Kind: 'image';
     Repo: 'zalando-datasets/fashion_mnist'; Revision: '';
     FilePath: '';
     TrainingShards: 0; DownloadBytes: 0),
    (Id: 'tiny-stories'; Name: 'TinyStories for Pascal'; Kind: 'text';
     Repo: 'schuler/TinyStories4PascalTxt'; Revision: 'f4378e0fcca0e02a7d141da8c8b51246ce03624f';
     FilePath: 'tinystories.txt.zip';
     TrainingShards: 0; DownloadBytes: 573959738),
    (Id: 'cosmopedia'; Name: 'Cosmopedia v2 Textbook and How-to 2.3M'; Kind: 'text';
     Repo: 'schuler/cosmopedia-v2-textbook-and-howto-2.3m'; Revision: 'cce4f27c59c46014bbb9edfa5216630b28ee7a66';
     FilePath: 'cosmopedia-v2-textbook-and-howto-00-to-25-b.txt.zip';
     TrainingShards: 0; DownloadBytes: 3256917288),
    (Id: 'smol-smoltalk'; Name: 'smol-smoltalk'; Kind: 'chat';
     Repo: 'HuggingFaceTB/smol-smoltalk'; Revision: 'f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc';
     FilePath: 'data/';
     TrainingShards: 4; DownloadBytes: 970652749),
    (Id: 'smoltalk'; Name: 'SmolTalk (all)'; Kind: 'chat';
     Repo: 'HuggingFaceTB/smoltalk'; Revision: '5feaf2fd3ffca7c237fc38d1861bc30365d48ffa';
     FilePath: 'data/all/';
     TrainingShards: 9; DownloadBytes: 2114145746),
    (Id: 'the-tome'; Name: 'The Tome'; Kind: 'chat';
     Repo: 'arcee-ai/The-Tome'; Revision: 'd08df4e0e1b104ca3cf4628892a0cefb451f4f85';
     FilePath: 'the_tome.jsonl';
     TrainingShards: 0; DownloadBytes: 4581983383));

type
  TCorpusDownloadJob = class(TWebUIJob)
  private
    FEntry: TDatasetEntry;
    FFolder, FTestEndpoint: string;
    FCompletedBytes: int64;
    procedure Progress(Sender: TObject; const Data: THubFetchProgress;
      var Cancel: boolean);
  protected
    procedure Execute(); override;
  public
    constructor Create(const Entry: TDatasetEntry; const Folder, TestEndpoint: string);
  end;

constructor TCorpusDownloadJob.Create(const Entry: TDatasetEntry;
  const Folder, TestEndpoint: string);
begin
  inherited Create(csWebUIDatasetDownloadJobKind, 'Download ' + Entry.Name, wjlDownload);
  FEntry := Entry;
  FFolder := Folder;
  FTestEndpoint := TestEndpoint;
end;

procedure TCorpusDownloadJob.Progress(Sender: TObject; const Data: THubFetchProgress;
  var Cancel: boolean);
var
  Received: int64;
begin
  Cancel := CancelRequested;
  Received := FCompletedBytes + Data.FileBytesReceived;
  if Received > FEntry.DownloadBytes then
    raise Exception.Create('Hugging Face sent more bytes than the dataset size.');
  ReportTransfer(Received, FEntry.DownloadBytes, Received);
  ReportProgress(Received / FEntry.DownloadBytes, 0, 0, Data.FileName);
end;

function DatasetFile(const Entry: TDatasetEntry; Index: integer): string;
begin
  Result := Entry.FilePath;
  if Entry.TrainingShards = 0 then exit;
  if Index = Entry.TrainingShards then
    Result := Result + 'test-00000-of-00001.parquet'
  else Result := Result + Format('train-%.5d-of-%.5d.parquet',
    [Index, Entry.TrainingShards]);
end;

procedure TCorpusDownloadJob.Execute();
var
  Fetcher: THubFetcher;
  Stage, RepoPath, URL, LocalPath: string;
  FreeBytes, FileBytes: int64;
  FilePos: integer;
begin
  Stage := FFolder + '.partial';
  if IsSymbolicLink(ExtractFileDir(FFolder)) or not RemoveFolderTree(Stage) then
    raise Exception.Create('Cannot prepare the dataset folder.');
  FreeBytes := FreeDiskBytes(ExtractFileDir(FFolder));
  if (FreeBytes >= 0) and (FreeBytes < FEntry.DownloadBytes) then
    raise Exception.Create('There is too little disk space for ' + FEntry.Name + '.');
  Fetcher := THubFetcher.Create;
  try
    if FTestEndpoint <> '' then Fetcher.Endpoint := FTestEndpoint;
    Fetcher.OnProgress := @Progress;
    SetCancelTarget(@Fetcher.Cancel);
    for FilePos := 0 to FEntry.TrainingShards do
    begin
      CheckCancelled();
      RepoPath := DatasetFile(FEntry, FilePos);
      URL := HubDefaultEndpoint + '/datasets/' + FEntry.Repo + '/resolve/' +
        FEntry.Revision + '/' + RepoPath;
      if FTestEndpoint <> '' then URL := TestHubURL(FTestEndpoint, URL);
      LocalPath := Stage + PathDelim + ExtractFileName(RepoPath);
      try
        Fetcher.FetchURLToPath(URL, RepoPath, LocalPath);
      except
        on E: EHubCancelled do raise EWebUIJobCancelled.Create('cancelled');
        on E: EHubError do raise Exception.CreateFmt('Could not download %s from %s. '+
          'Check the connection and available disk space, then try again.', [RepoPath, FEntry.Repo]);
      end;
      FileBytes := HubLocalFileSize(LocalPath);
      if FileBytes <= 0 then raise Exception.Create('Missing data for ' + RepoPath);
      Inc(FCompletedBytes, FileBytes);
    end;
    CheckCancelled();
    if FCompletedBytes <> FEntry.DownloadBytes then
      raise Exception.Create('The download size differs from the catalogue.');
    EndCancel();
    if not RenameFile(Stage, FFolder) then
      raise Exception.Create('Cannot save ' + FEntry.Name + ' in ' + FFolder);
    SetResultValue('catalogue_id', TJSONString.Create(FEntry.Id));
  finally
    ClearCancelTarget();
    Fetcher.Free;
    if not IsSymbolicLink(ExtractFileDir(FFolder)) then RemoveFolderTree(Stage);
  end;
end;

constructor TWebUIDatasetCatalogueFeature.Create(const DataDir, TestEndpoint: string);
var
  Index: integer;
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FRoot := IncludeTrailingPathDelimiter(ExpandFileName(DataDir)) + 'corpora';
  FTestEndpoint := TestEndpoint;
  SetLength(FJobIds, Length(Entries));
  if not IsSymbolicLink(FRoot) then
    for Index := 0 to High(Entries) do
      if Entries[Index].Kind <> 'image' then
        RemoveFolderTree(FRoot + PathDelim + Entries[Index].Id + '.partial');
end;

destructor TWebUIDatasetCatalogueFeature.Destroy;
begin
  FLock.Free;
  inherited Destroy;
end;

procedure TWebUIDatasetCatalogueFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csCataloguePath, @HandleList);
  Handler.AddRoute('POST', csCataloguePath + '/', @HandleChange);
  Handler.AddRoute('DELETE', csCataloguePath + '/', @HandleChange);
end;

function TWebUIDatasetCatalogueFeature.ActiveJobId(Index: integer): integer;
var
  Snapshot: TJSONObject;
begin
  Result := FJobIds[Index];
  if Result = 0 then exit;
  Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(Result);
  try
    if (Snapshot = nil) or ((Snapshot.Get('state', '') <> 'queued') and
      (Snapshot.Get('state', '') <> 'running')) then Result := 0;
  finally
    Snapshot.Free;
  end;
end;

procedure TWebUIDatasetCatalogueFeature.HandleList(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Items: TJSONArray;
  Item: TJSONObject;
  Index: integer;
  Folder: string;
  Entry: TDatasetEntry;
begin
  Items := TJSONArray.Create;
  FLock.Enter;
  try
    for Index := 0 to High(Entries) do
    begin
      Entry := Entries[Index];
      Item := TJSONObject.Create(['id', Entry.Id, 'name', Entry.Name,
        'kind', Entry.Kind, 'repo', Entry.Repo]);
      Items.Add(Item);
      if Entry.Kind = 'image' then continue;
      Folder := FRoot + PathDelim + Entry.Id;
      Item.Add('revision', Entry.Revision);
      Item.Add('download_bytes', Entry.DownloadBytes);
      Item.Add('job_id', ActiveJobId(Index));
      if not IsSymbolicLink(FRoot) and not IsSymbolicLink(Folder) and
        DirectoryExists(Folder) then Item.Add('stored_bytes', FolderByteCount(Folder));
    end;
  finally
    FLock.Leave;
  end;
  SendJSONWithTime(AResponse, 200, 'entries', Items);
end;

procedure TWebUIDatasetCatalogueFeature.HandleChange(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Index, JobId: integer;
  Folder, Suffix: string;
  Snapshot: TJSONObject;
begin
  if ARequest.Method = 'POST' then Suffix := '/download' else Suffix := '';
  Index := High(Entries);
  while (Index >= 0) and (Entries[Index].Id + Suffix <> PathRest) do Dec(Index);
  if (Index < 0) or (Entries[Index].Kind = 'image') then
  begin
    SendError(AResponse, 404, 'No such text or chat dataset.', 'dataset_unknown');
    exit;
  end;
  Folder := FRoot + PathDelim + Entries[Index].Id;
  FLock.Enter;
  try
    if IsSymbolicLink(FRoot) or IsSymbolicLink(Folder) then
    begin
      SendError(AResponse, 409, 'The dataset folder is a link.', 'dataset_linked');
      exit;
    end;
    JobId := ActiveJobId(Index);
    if ARequest.Method = 'DELETE' then
    begin
      if JobId <> 0 then SendError(AResponse, 409,
        'Cancel the download before deleting this dataset.', 'dataset_busy')
      else if not RemoveFolderTree(Folder) then SendError(AResponse, 500,
        'Cannot delete the dataset folder.', 'dataset_delete_failed')
      else SendJSONWithTime(AResponse, 200, 'deleted', TJSONBoolean.Create(true));
      exit;
    end;
    if JobId = 0 then
    begin
      if DirectoryExists(Folder) then
      begin
        SendError(AResponse, 409, 'This dataset is on the server.', 'dataset_present');
        exit;
      end;
      JobId := Handler.JobSystem.Submit(TCorpusDownloadJob.Create(Entries[Index],
        Folder, FTestEndpoint));
      FJobIds[Index] := JobId;
    end;
    Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
  finally
    FLock.Leave;
  end;
  if Snapshot = nil then SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create)
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

end.
