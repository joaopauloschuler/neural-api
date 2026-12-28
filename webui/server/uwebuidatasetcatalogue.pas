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
{$WARN SYMBOL_PLATFORM OFF}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver, uwebuihttp, uwebuijobs;

type
  TWebUIDatasetEntry = record
    Id, Name, Kind, Repo, Revision, FilePath: string;
    TrainingShards: integer;
    HasTestShard: boolean;
    DownloadBytes: int64;
  end;
  TWebUIDatasetEntries = array of TWebUIDatasetEntry;

  TWebUIDatasetCatalogueFeature = class(TWebUIFeature)
  private
    FRoot, FTestEndpoint, FImports: string;
    FEntries: TWebUIDatasetEntries;
    FSlots: TWebUIBodySlots;
    FLock: TCriticalSection;
    FDownloadJobs: TWebUIHeldJobs;
    procedure DeleteStalePartialFolders();
    procedure HandleHub(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleList(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleChange(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    // TestEntries join the built-in catalogue (selftest).
    constructor Create(const DataDir, TestEndpoint: string;
      const TestEntries: TWebUIDatasetEntries = nil);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

implementation

uses
  StrUtils, neuralhfhub, neuralchathttp, uwebuicheckpoints, uwebuihubdatasets,
  uwebuidatasets, uwebuiaddedmodels, uwebuidatasetimports;

const
  csCataloguePath = '/api/dataset-catalogue';
  // Paths and sizes from the Hub dataset API at each pinned revision.
  Entries: array[0..9] of TWebUIDatasetEntry = (
    (Id: 'cifar10'; Name: 'CIFAR-10'; Kind: 'image';
     Repo: 'uoft-cs/cifar10'; Revision: '';
     FilePath: '';
     TrainingShards: 0; HasTestShard: false; DownloadBytes: 0),
    (Id: 'mnist'; Name: 'MNIST'; Kind: 'image';
     Repo: 'ylecun/mnist'; Revision: '';
     FilePath: '';
     TrainingShards: 0; HasTestShard: false; DownloadBytes: 0),
    (Id: 'fashion-mnist'; Name: 'Fashion-MNIST'; Kind: 'image';
     Repo: 'zalando-datasets/fashion_mnist'; Revision: '';
     FilePath: '';
     TrainingShards: 0; HasTestShard: false; DownloadBytes: 0),
    (Id: 'tiny-stories'; Name: 'TinyStories for Pascal'; Kind: 'text';
     Repo: 'schuler/TinyStories4PascalTxt'; Revision: 'f4378e0fcca0e02a7d141da8c8b51246ce03624f';
     FilePath: 'tinystories.txt.zip';
     TrainingShards: 0; HasTestShard: false; DownloadBytes: 573959738),
    (Id: 'cosmopedia'; Name: 'Cosmopedia v2 Textbook and How-to 2.3M'; Kind: 'text';
     Repo: 'schuler/cosmopedia-v2-textbook-and-howto-2.3m'; Revision: 'cce4f27c59c46014bbb9edfa5216630b28ee7a66';
     FilePath: 'cosmopedia-v2-textbook-and-howto-00-to-25-b.txt.zip';
     TrainingShards: 0; HasTestShard: false; DownloadBytes: 3256917288),
    (Id: 'cosmopedia-4.5m'; Name: 'Cosmopedia v2 Textbook and How-to 4.5M'; Kind: 'text';
     Repo: 'schuler/cosmopedia-v2-textbook-and-howto-4.5m'; Revision: '0d35516b3d5bc095364ddcf0c574ee90e44f90a7';
     FilePath: 'data/';
     TrainingShards: 36; HasTestShard: false; DownloadBytes: 10559665450),
    (Id: 'cosmopedia-8.3m'; Name: 'Cosmopedia v2 Textbook and How-to 8.3M'; Kind: 'text';
     Repo: 'schuler/cosmopedia-v2-textbook-and-howto-8.3m'; Revision: 'abd7d3e6c89c8c07fe91a28d732780d85cffe017';
     FilePath: 'data/';
     TrainingShards: 67; HasTestShard: false; DownloadBytes: 19707298673),
    (Id: 'smol-smoltalk'; Name: 'smol-smoltalk'; Kind: 'chat';
     Repo: 'HuggingFaceTB/smol-smoltalk'; Revision: 'f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc';
     FilePath: 'data/';
     TrainingShards: 4; HasTestShard: true; DownloadBytes: 970652749),
    (Id: 'smoltalk'; Name: 'SmolTalk (all)'; Kind: 'chat';
     Repo: 'HuggingFaceTB/smoltalk'; Revision: '5feaf2fd3ffca7c237fc38d1861bc30365d48ffa';
     FilePath: 'data/all/';
     TrainingShards: 9; HasTestShard: true; DownloadBytes: 2114145746),
    (Id: 'the-tome'; Name: 'The Tome'; Kind: 'chat';
     Repo: 'arcee-ai/The-Tome'; Revision: 'd08df4e0e1b104ca3cf4628892a0cefb451f4f85';
     FilePath: 'the_tome.jsonl';
     TrainingShards: 0; HasTestShard: false; DownloadBytes: 4581983383));

type
  // The bytes on disk cannot become the dataset, so they are not worth keeping.
  EDownloadMismatch = class(Exception);

  TCorpusDownloadJob = class(TWebUIJob)
  private
    FEntry: TWebUIDatasetEntry;
    FFolder, FStage, FTestEndpoint: string;
    FFiles: TWebUIHubFileArray;
    FConfig: string;
    FCompletedBytes: int64;
    FReusedBytes: int64; // of earlier jobs, without the current file's resumed part
    FResumedBytes: int64; // of the current file
    procedure Progress(Sender: TObject; const Data: THubFetchProgress;
      var Cancel: boolean);
  protected
    procedure Execute(); override;
  public
    constructor Create(const Entry: TWebUIDatasetEntry;
      const Folder, Stage, TestEndpoint: string);
  end;

function MismatchError(): EDownloadMismatch;
begin
  Result := EDownloadMismatch.Create('The downloaded files did not match the' +
    ' dataset, so they were deleted. Download it again.');
end;

constructor TCorpusDownloadJob.Create(const Entry: TWebUIDatasetEntry;
  const Folder, Stage, TestEndpoint: string);
begin
  inherited Create(csWebUIDatasetDownloadJobKind, 'Download ' + Entry.Name, wjlDownload);
  FEntry := Entry;
  FFolder := Folder;
  FStage := Stage;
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
    raise MismatchError();
  FResumedBytes := Data.FileBytesResumed;
  ReportTransfer(Received, FEntry.DownloadBytes,
    Received - FReusedBytes - FResumedBytes);
  ReportProgress(Received / FEntry.DownloadBytes, 0, 0, Data.FileName);
end;

function DatasetFile(const Entry: TWebUIDatasetEntry; Index: integer): string;
begin
  Result := Entry.FilePath;
  if Entry.TrainingShards = 0 then exit;
  if Index = Entry.TrainingShards then
    Result := Result + 'test-00000-of-00001.parquet'
  else Result := Result + Format('train-%.5d-of-%.5d.parquet',
    [Index, Entry.TrainingShards]);
end;

function DatasetFileCount(const Entry: TWebUIDatasetEntry): integer;
begin
  Result := Entry.TrainingShards;
  if (Result = 0) or Entry.HasTestShard then Inc(Result);
end;

// The revision keeps files of two catalogue versions apart.
function PartialFolder(const Root: string; const Entry: TWebUIDatasetEntry): string;
begin
  Result := Root + PathDelim + Entry.Id + '.' + Entry.Revision + '.partial';
end;

// The bytes in Stage that the next download of Entry does not fetch again.
function PartialBytes(const Entry: TWebUIDatasetEntry; const Stage: string): int64;
var
  FilePos: integer;
  FileBytes: int64;
  LocalPath: string;
begin
  Result := 0;
  for FilePos := 0 to DatasetFileCount(Entry) - 1 do
  begin
    LocalPath := Stage + PathDelim + ExtractFileName(DatasetFile(Entry, FilePos));
    FileBytes := HubLocalFileSize(LocalPath);
    if FileBytes <= 0 then FileBytes := HubPartFileSize(LocalPath);
    Inc(Result, FileBytes);
  end;
end;

procedure TCorpusDownloadJob.Execute();
var
  Fetcher: THubFetcher;
  RepoPath, URL, LocalPath: string;
  FreeBytes, FileBytes, KeptBytes: int64;
  IsStageKept: boolean;
  FilePos, FileCount: integer;
  Item: TJSONObject;

  function DownloadFailureReason(Error: EHubError): string;
  var
    Detail, LowerDetail, Advice: string;
  begin
    Detail := StringReplace(Error.Message, 'neuralhfhub: GET ' + URL +
      ' failed (HTTP ' + IntToStr(Error.Status) + '): ', '', []);
    Detail := StringReplace(Detail, 'neuralhfhub: GET ' + URL, 'The transfer', []);
    Detail := StringReplace(Detail, 'neuralhfhub: ', '', []);
    Detail := StringReplace(Detail, FStage + PathDelim, '', [rfReplaceAll]);
    LowerDetail := LowerCase(Detail);
    // Redirects may contain signed URLs.
    if (Pos('://', Detail) > 0) or (Pos('?', Detail) > 0) or
       (Pos('authorization:', LowerDetail) > 0) or (Pos('hf_', LowerDetail) > 0) then
      Detail := '';
    if Error is EHubDiskError then
      Advice := 'Check free space and write permissions in the server dataset folder.'
    else if OpenSSLLoadError(LowerDetail) <> '' then
      {$IFDEF WIN64}
      Advice := 'Place libssl-1_1-x64.dll and libcrypto-1_1-x64.dll next to WebUIServer.exe, then restart WebUI.'
      {$ELSE}
      Advice := 'Install compatible OpenSSL libraries on the server, then restart WebUI.'
      {$ENDIF}
    else if Pos('certificate verify failed', LowerDetail) > 0 then
      Advice := 'Check the server clock and trusted certificates.'
    else case Error.Status of
      HubStatusConnection, 200:
        Advice := 'Check the server connection to Hugging Face and try again.';
      401, 403:
        Advice := 'Check that the dataset allows public downloads.';
      404:
        Advice := 'Check the file and revision on Hugging Face.';
      429, 500..599:
        Advice := 'Wait a few minutes and try again.';
      else
        Advice := 'Check the dataset address on Hugging Face and try again.';
    end;
    if (Detail = '') and (Error.Status > 0) then
      Detail := 'HTTP ' + IntToStr(Error.Status);
    if (Detail <> '') and not (Detail[Length(Detail)] in ['.', '!', '?']) then
      Detail := Detail + '.';
    Result := Trim(Detail + ' ' + Advice);
  end;

begin
  if IsSymbolicLink(ExtractFileDir(FFolder)) or
    ((FFiles <> nil) and not RemoveFolderTree(FStage)) or
    IsSymbolicLink(FStage) then
    raise Exception.Create('Cannot prepare the dataset folder.');
  KeptBytes := 0;
  if FFiles = nil then KeptBytes := PartialBytes(FEntry, FStage);
  // A part that cannot resume must not take the space this download needs.
  if KeptBytes = 0 then RemoveFolderTree(FStage);
  if KeptBytes > FEntry.DownloadBytes then
  begin
    RemoveFolderTree(FStage);
    raise MismatchError();
  end;
  FreeBytes := FreeDiskBytes(ExtractFileDir(FFolder));
  if (FreeBytes >= 0) and (FreeBytes < FEntry.DownloadBytes - KeptBytes) then
    raise Exception.Create('There is too little disk space for ' + FEntry.Name + '.');
  IsStageKept := FFiles = nil;
  Fetcher := THubFetcher.Create;
  try
    if FTestEndpoint <> '' then Fetcher.Endpoint := FTestEndpoint;
    Fetcher.OnProgress := @Progress;
    SetCancelTarget(@Fetcher.Cancel);
    FileCount := Length(FFiles);
    if FileCount = 0 then FileCount := DatasetFileCount(FEntry);
    for FilePos := 0 to FileCount - 1 do
    begin
      CheckCancelled();
      if FFiles <> nil then RepoPath := FFiles[FilePos].Name
      else RepoPath := DatasetFile(FEntry, FilePos);
      URL := HubDefaultEndpoint + '/datasets/' + FEntry.Repo + '/resolve/' +
        FEntry.Revision + '/' + RepoPath;
      if FTestEndpoint <> '' then URL := TestHubURL(FTestEndpoint, URL);
      if FFiles <> nil then LocalPath := FStage + PathDelim +
        Format('%.6d', [FilePos]) + LowerCase(ExtractFileExt(RepoPath))
      else LocalPath := FStage + PathDelim + ExtractFileName(RepoPath);
      FileBytes := HubLocalFileSize(LocalPath);
      if FileBytes = 0 then DeleteFile(LocalPath)
      else if FileBytes > 0 then Inc(FReusedBytes, FileBytes);
      try
        Fetcher.FetchURLToPath(URL, RepoPath, LocalPath);
      except
        on EDownloadMismatch do
        begin
          IsStageKept := false;
          raise;
        end;
        on E: EHubCancelled do raise EWebUIJobCancelled.Create('cancelled');
        on E: EHubError do raise Exception.CreateFmt('Could not download %s from %s. %s',
          [RepoPath, FEntry.Repo, DownloadFailureReason(E)]);
      end;
      FileBytes := HubLocalFileSize(LocalPath);
      if FileBytes <= 0 then raise Exception.Create('Missing data for ' + RepoPath);
      if (FFiles <> nil) and (FileBytes <> FFiles[FilePos].SizeBytes) then
        raise Exception.Create('Unexpected size for ' + RepoPath);
      Inc(FCompletedBytes, FileBytes);
      Inc(FReusedBytes, FResumedBytes);
      // A stop right after the last rename leaves the part's info file.
      HubDeletePartFiles(LocalPath);
    end;
    CheckCancelled();
    if FCompletedBytes <> FEntry.DownloadBytes then
    begin
      IsStageKept := false;
      raise MismatchError();
    end;
    EndCancel();
    if FFiles <> nil then
    begin
      Item := NewDatasetImport(FEntry.Name, FEntry.Kind, 'huggingface');
      try
        Item.Add('repo', FEntry.Repo);
        Item.Add('revision', FEntry.Revision);
        Item.Add('config', FConfig);
        Item.Add('file_count', FileCount);
        Item.Add('stored_bytes', FCompletedBytes);
        PublishDatasetImport(ExtractFileDir(FFolder), FStage, Item);
        SetResultValue('import_id', Item.Find('id').Clone);
      finally
        Item.Free;
      end;
      exit;
    end;
    if not RenameFile(FStage, FFolder) then
      raise Exception.Create('Cannot save ' + FEntry.Name + ' in ' + FFolder);
    SetResultValue('catalogue_id', TJSONString.Create(FEntry.Id));
  finally
    ClearCancelTarget();
    Fetcher.Free;
    // Without usable bytes there is nothing to continue.
    if not IsSymbolicLink(ExtractFileDir(FFolder)) and
      not (IsStageKept and (PartialBytes(FEntry, FStage) > 0)) then
      RemoveFolderTree(FStage);
  end;
end;

constructor TWebUIDatasetCatalogueFeature.Create(const DataDir, TestEndpoint: string;
  const TestEntries: TWebUIDatasetEntries);
var
  Index: integer;
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FRoot := IncludeTrailingPathDelimiter(ExpandFileName(DataDir)) + 'corpora';
  SetLength(FEntries, Length(Entries));
  for Index := 0 to High(Entries) do FEntries[Index] := Entries[Index];
  FEntries := Concat(FEntries, TestEntries);
  FTestEndpoint := TestEndpoint;
  FImports := DatasetImportsRoot(DataDir);
  FSlots := TWebUIBodySlots.Create(csWebUIMaxHubLookUps);
  if not IsSymbolicLink(FImports) then RemoveFolderTree(FImports + PathDelim + 'hub.partial');
  FDownloadJobs := TWebUIHeldJobs.Create;
  if not IsSymbolicLink(FRoot) then DeleteStalePartialFolders();
end;

// Keeps only what a download of a catalogue entry can still continue.
procedure TWebUIDatasetCatalogueFeature.DeleteStalePartialFolders();
var
  Info: TSearchRec;
  Entry: TWebUIDatasetEntry;
  Path: string;
  IsKept: boolean;
begin
  if FindFirst(FRoot + PathDelim + '*.partial', faAnyFile or faSymLink, Info) = 0 then
    repeat
      Path := FRoot + PathDelim + Info.Name;
      IsKept := false;
      for Entry in FEntries do
        if (Entry.Kind <> 'image') and (Path = PartialFolder(FRoot, Entry)) then
          IsKept := not DirectoryExists(FRoot + PathDelim + Entry.Id);
      if not IsKept then RemoveFolderTree(Path);
    until FindNext(Info) <> 0;
  FindClose(Info);
end;

destructor TWebUIDatasetCatalogueFeature.Destroy;
begin
  FSlots.Free;
  FDownloadJobs.Free;
  FLock.Free;
  inherited Destroy;
end;

procedure TWebUIDatasetCatalogueFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', '/api/dataset-hub/', @HandleHub);
  Handler.AddRoute('GET', csCataloguePath, @HandleList);
  Handler.AddRoute('POST', csCataloguePath + '/', @HandleChange);
  Handler.AddRoute('DELETE', csCataloguePath + '/', @HandleChange);
end;

procedure TWebUIDatasetCatalogueFeature.HandleList(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Items: TJSONArray;
  Item: TJSONObject;
  Job: TWebUIJob;
  Index: integer;
  Folder, Stage: string;
  KeptBytes: int64;
  Entry: TWebUIDatasetEntry;
begin
  Items := TJSONArray.Create;
  FLock.Enter;
  try
    FDownloadJobs.ReleaseFinished(nil);
    for Index := 0 to High(FEntries) do
    begin
      Entry := FEntries[Index];
      Item := TJSONObject.Create(['id', Entry.Id, 'name', Entry.Name,
        'kind', Entry.Kind, 'repo', Entry.Repo]);
      Items.Add(Item);
      if Entry.Kind = 'image' then continue;
      Folder := FRoot + PathDelim + Entry.Id;
      Item.Add('revision', Entry.Revision);
      Item.Add('download_bytes', Entry.DownloadBytes);
      Job := FDownloadJobs.Active(Entry.Id, false);
      if Job = nil then Item.Add('job_id', 0) else Item.Add('job_id', Job.Id);
      if IsSymbolicLink(FRoot) or IsSymbolicLink(Folder) then continue;
      Stage := PartialFolder(FRoot, Entry);
      if DirectoryExists(Folder) then Item.Add('stored_bytes', FolderByteCount(Folder))
      // A running job owns its files: on Windows, reading them could block it.
      else if (Job = nil) and DirectoryExists(Stage) and not IsSymbolicLink(Stage) then
      begin
        KeptBytes := PartialBytes(Entry, Stage);
        if KeptBytes > 0 then Item.Add('partial_bytes', KeptBytes);
      end;
    end;
  finally
    FLock.Leave;
  end;
  SendJSONWithTime(AResponse, 200, 'entries', Items);
end;

procedure TWebUIDatasetCatalogueFeature.HandleChange(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Index: integer;
  Job: TWebUIJob;
  Folder, Stage, Suffix: string;
  Snapshot: TJSONObject;
  IsPartialOnly: boolean;
begin
  IsPartialOnly := (ARequest.Method = 'DELETE') and AnsiEndsStr('/partial', PathRest);
  if ARequest.Method = 'POST' then Suffix := '/download'
  else if IsPartialOnly then Suffix := '/partial'
  else Suffix := '';
  Index := High(FEntries);
  while (Index >= 0) and (FEntries[Index].Id + Suffix <> PathRest) do Dec(Index);
  if (Index < 0) or (FEntries[Index].Kind = 'image') then
  begin
    SendError(AResponse, 404, 'No such text or chat dataset.', 'dataset_unknown');
    exit;
  end;
  Folder := FRoot + PathDelim + FEntries[Index].Id;
  Stage := PartialFolder(FRoot, FEntries[Index]);
  FLock.Enter;
  try
    if IsSymbolicLink(FRoot) or IsSymbolicLink(Folder) or IsSymbolicLink(Stage) then
    begin
      SendError(AResponse, 409, 'The dataset folder is a link.', 'dataset_linked');
      exit;
    end;
    FDownloadJobs.ReleaseFinished(nil);
    Job := FDownloadJobs.Active(FEntries[Index].Id, false);
    if ARequest.Method = 'DELETE' then
    begin
      if Job <> nil then SendError(AResponse, 409, IfThen(IsPartialOnly,
        'Cancel the download before deleting its partial files.',
        'Cancel the download before deleting this dataset.'), 'dataset_busy')
      else if IsPartialOnly and DirectoryExists(Folder) then
        SendError(AResponse, 409, 'This dataset has finished downloading. ' +
          'Nothing was deleted.', 'dataset_present')
      else if not (IsPartialOnly or RemoveFolderTree(Folder)) or
        not RemoveFolderTree(Stage) then
        SendError(AResponse, 500, 'Cannot delete the dataset folder.', 'dataset_delete_failed')
      else SendJSONWithTime(AResponse, 200, 'deleted', TJSONBoolean.Create(true));
      exit;
    end;
    if Job = nil then
    begin
      if DirectoryExists(Folder) then
      begin
        SendError(AResponse, 409, 'This dataset is on the server.', 'dataset_present');
        exit;
      end;
      Job := Handler.JobSystem.SubmitHeld(TCorpusDownloadJob.Create(FEntries[Index],
        Folder, Stage, FTestEndpoint));
      FDownloadJobs.Add(FEntries[Index].Id, Job);
    end;
    Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(Job.Id);
  finally
    FLock.Leave;
  end;
  if Snapshot = nil then SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create)
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

procedure TWebUIDatasetCatalogueFeature.HandleHub(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Request, Facts, Snapshot: TJSONObject;
  Files: TWebUIHubFileArray;
  Entry: TWebUIDatasetEntry;
  Job: TCorpusDownloadJob;
  Index, JobId: integer;
begin
  if (PathRest <> 'look-up') and (PathRest <> 'download') then
  begin
    SendError(AResponse, 404, 'Unknown dataset request.');
    exit;
  end;
  if not ParseRequestObject(ARequest, AResponse, Request) then exit;
  Facts := nil;
  try
    if not FSlots.TryEnter() then
    begin
      SendError(AResponse, 429, 'Wait for another look-up to finish.', 'hub_busy');
      exit;
    end;
    try
      try
        Facts := InspectHubDataset(Request.Get('dataset', ''), Request.Get('config', ''),
          FTestEndpoint, Files);
      except
        on E: EWebUIDatasetRefused do
        begin
          SendError(AResponse, E.Status, E.Message, E.Code);
          exit;
        end;
      end;
    finally
      FSlots.Leave;
    end;
    Entry := Default(TWebUIDatasetEntry);
    Entry.Repo := Facts.Get('repo', '');
    Entry.Revision := Facts.Get('revision', '');
    Entry.DownloadBytes := Facts.Get('download_bytes', int64(0));
    if PathRest = 'look-up' then
    begin
      for Index := 0 to High(FEntries) do
        if SameText(FEntries[Index].Repo, Entry.Repo) then
        begin
          if (FEntries[Index].Kind = 'image') or
            ((Entry.Revision = FEntries[Index].Revision) and
             (Entry.DownloadBytes = FEntries[Index].DownloadBytes)) then
            Facts.Add('catalogue_id', FEntries[Index].Id);
          if Facts.Get('kind', '') = '' then Facts.Strings['kind'] := FEntries[Index].Kind;
          break;
        end;
      SendJSONWithTime(AResponse, 200, 'dataset', Facts.Clone);
      exit;
    end;
    Entry.Kind := Request.Get('kind', '');
    Entry.Name := Trim(Request.Get('name', ''));
    if (Entry.Revision <> Request.Get('revision', '')) or
      (Facts.Get('config', '') <> Request.Get('config', '')) then
    begin
      SendError(AResponse, 409, 'Look up this dataset again.', 'dataset_changed');
      exit;
    end;
    if ((Entry.Kind <> 'text') and (Entry.Kind <> 'chat')) or
      (DatasetNameProblem(Entry.Name) <> '') then
    begin
      SendError(AResponse, 400, 'Choose Text or Chat and a valid dataset name.', 'invalid_dataset');
      exit;
    end;
    if Length(Files) = 0 then
    begin
      SendError(AResponse, 422, 'No supported files for this configuration.', 'no_files');
      exit;
    end;
    if IsSymbolicLink(FImports) or not ForceDirectories(FImports) then
    begin
      SendError(AResponse, 409, 'Cannot create the dataset folder.', 'dataset_folder');
      exit;
    end;
    Job := TCorpusDownloadJob.Create(Entry, FImports + PathDelim + 'hub',
      FImports + PathDelim + 'hub.partial', FTestEndpoint);
    Job.FFiles := Files;
    Job.FConfig := Facts.Get('config', '');
    JobId := Handler.JobSystem.Submit(Job);
    Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
    SendJSONWithTime(AResponse, 200, 'job', Snapshot);
  finally
    Facts.Free;
    Request.Free;
  end;
end;

end.
