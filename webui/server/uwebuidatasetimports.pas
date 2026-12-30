unit uwebuidatasetimports;

(*
uwebuidatasetimports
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
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver, neuraldatasets,
  uwebuihttp, uwebuidatasets, uwebuicheckpoints;

const
  // Refuses an import; a reply of TWebUIFolderImports names its
  // ErrorSubject() instead of 'dataset'.
  csInvalidImport = 'dataset_import_invalid';

type
  TWebUIFolderImports = class(TWebUIFeature)
  private
    FStore: TWebUIDatasetStore;
    FModels: TWebUICheckpointCatalogue;
    FRoute: string;
    FLock: TCriticalSection;
    FSlots: TWebUIBodySlots;
    FUpload: TJSONObject;
    FFileIndex: integer;
    FOffset, FLastContactMs: int64;
    // The last finished upload, so a lost last reply can be asked for again.
    FFinishedId: string;
    FFinishedItem: TJSONObject;
    // Returns the catalogue entry of the new model; the caller owns it.
    function RegisterModel(const Name, Folder, Id: string;
      Uploaded: boolean): TJSONObject;
    // Adds a checked model to the catalogue; an uploaded Folder moves to its
    // final place. Takes over Files, the names the catalogue entry lists.
    function PublishModel(const Name, Folder, Id: string; Files: TJSONArray;
      Bytes: int64; Uploaded: boolean): TJSONObject;
    // False again once the finished dataset or model was removed.
    function IsFinishedUpload(const Id: string): boolean;
    procedure SendUploadStart(Response: TFPHTTPConnectionResponse);
    // Refuses a new upload while FUpload is active, and says which one that is.
    procedure SendUploadInProgress(Response: TFPHTTPConnectionResponse);
    procedure SendUploadState(Response: TFPHTTPConnectionResponse; const Id: string);
    procedure CancelUnfinished(const Id: string);
    // Writes at FOffset; after a failure the file is cut back to FOffset.
    procedure WriteChunk(const FileName: string; Body: TMemoryStream);
    // Publishes the received files; the upload ends also when this raises.
    procedure FinishUpload();
    function ListImports(): TJSONArray;
    procedure ReceiveChunk(Request: TFPHTTPConnectionRequest;
      Response: TFPHTTPConnectionResponse; const Id: string);
    procedure Handle(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  protected
    FRoot, FStage: string;
    // For a subclass with its own items below Route, kept in Root.
    constructor CreateAt(const Route, Root: string);
    // The reply field of a finished import: 'dataset' or 'checkpoint'.
    function ItemFieldName(): string; virtual;
    // What the error codes and sentences call an item: 'dataset' or 'model'.
    function ErrorSubject(): string; virtual;
    // Answers GET <route>, DELETE <route>/<Id> and a POST <route> body.
    procedure SendList(Response: TFPHTTPConnectionResponse); virtual;
    procedure DeleteItem(const Id: string); virtual;
    procedure BeginImport(Request: TJSONObject;
      Response: TFPHTTPConnectionResponse); virtual;
    // Opens the upload of Request.files once CheckManifest accepted them; the
    // active upload_id again gets the first reply again.
    procedure BeginUpload(const Name, Kind: string; Request: TJSONObject;
      Response: TFPHTTPConnectionResponse);
    // Refuses names, types or counts; each entry has a name and a size above 0.
    procedure CheckManifest(Manifest: TJSONArray; const Kind: string;
      Bytes: int64); virtual;
    // The name in FStage of manifest file FileIndex, called Name there.
    function StagedFileName(FileIndex: integer; const Name: string): string; virtual;
    // Moves the received FStage to its final place; the reply's item.
    function PublishUpload(const Id: string; Upload: TJSONObject): TJSONObject; virtual;
    function IsActiveUpload(const Id: string): boolean;
    procedure ClearUpload();
  public
    constructor Create(const DataDir: string; Store: TWebUIDatasetStore;
      Models: TWebUICheckpointCatalogue = nil);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

// Refuses the import with Reason (csInvalidImport) unless Condition.
procedure Require(Condition: boolean; const Reason: string);
// True for the id of an import (a GUID); ImportFolderIds: those of the folders
// in Root, without links.
function IsImportId(const Id: string): boolean;
function ImportFolderIds(const Root: string): TStringArray;
// Server folders must be absolute, with no linked components.
function ServerImportFolder(const Path: string): string;
function ListExternalPictures(const Dataset: TWebUIDataset;
  Training, HeldOut: TFileNameList;
  OnPicture: TWebUIDatasetPictureEvent = nil): TWebUIDataset;
function DatasetImportsRoot(const DataDir: string): string;
// Writes a record and publishes Stage under the record id. Caller owns RecordData.
procedure PublishDatasetImport(const Root, Stage: string; RecordData: TJSONObject);
// Id '': a new id.
function NewDatasetImport(const Name, Kind, Source: string;
  const Id: string = ''): TJSONObject;

implementation

uses
  Types, StrUtils, neuralvolume, neuralchathttp, uwebuioutputs, neuralhfhub,
  neuralpretrained, neuralgguf, neuralhftokenizer, neuralchatengine,
  uwebuiuploads, uwebuijobs, uwebuisettings, ncapproval {$ifdef unix}, BaseUnix {$endif};

const
  csImports = '/api/dataset-imports';
  csRecord = 'import.json';
  csChunkBytes = 8 * 1024 * 1024;
  // Above the largest tokenizer.json of the supported models (Gemma: 32 MB).
  csMaxModelJSONMiB = 64;
  csGGUFExtension = '.gguf';

procedure Require(Condition: boolean; const Reason: string);
begin
  if not Condition then
    raise EWebUIDatasetRefused.Create(400, csInvalidImport, Reason);
end;

function IsImportId(const Id: string): boolean;
begin
  Result := (Length(Id) = 36) and IsWebUIOutputId(Id);
end;

function ImportFolderIds(const Root: string): SysUtils.TStringArray;
var
  Info: TSearchRec;
begin
  Result := nil;
  if FindFirst(Root + PathDelim + '*', faDirectory or faSymLink, Info) <> 0 then exit;
  try
    repeat
      if IsImportId(Info.Name) and ((Info.Attr and faSymLink) = 0) then
        Insert(Info.Name, Result, Length(Result));
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
  end;
end;

procedure RefuseUnknownUpload();
begin
  raise EWebUIDatasetRefused.Create(404, 'upload_unknown',
    'This upload is no longer on the server. Start it again.');
end;

function ServerImportFolder(const Path: string): string;
var
  Folder, Parent: string;
begin
  Result := ExcludeTrailingPathDelimiter(Path);
  Require((Result <> '') and (Pos(#0, Result) = 0) and
    (ExpandFileName(Result) = Result) and (ExtractFileDir(Result) <> Result) and
    DirectoryExists(Result),
    'Enter an absolute path to a readable folder on the server.');
  Folder := Result;
  repeat
    Require(not IsSymbolicLink(Folder), 'Choose a path without symbolic links.');
    Parent := ExtractFileDir(Folder);
    if Parent = Folder then break;
    Folder := Parent;
  until Folder = '';
end;

function AcceptFile(const Name, Kind: string): boolean;
var
  Extension: string;
begin
  Extension := LowerCase(ExtractFileExt(Name));
  if Kind = 'image' then
    Result := MatchStr(Extension, ['.png', '.jpg', '.jpeg', '.bmp'])
  else Result := MatchStr(Extension, ['.txt', '.json', '.jsonl', '.ndjson',
    '.parquet', '.csv', '.md', '.tsv', '.zip', '.gz']);
end;

procedure ScanFolder(const Folder, Kind: string; Files: TStringList;
  var Bytes: int64; Depth: integer);
var
  Info: TSearchRec;
  Path: string;
  {$ifdef unix} FileInfo: Stat; {$endif}
begin
  Require(Depth <= 32, 'Choose a folder with fewer subfolder levels.');
  {$ifdef unix}
  Require(fpAccess(Folder, R_OK or X_OK) = 0,
    'The server must be able to read the dataset folder and every subfolder.');
  {$endif}
  if FindFirst(Folder + PathDelim + '*', faAnyFile or faSymLink, Info) <> 0 then exit;
  try
    repeat
      if (Info.Name = '.') or (Info.Name = '..') then continue;
      Path := Folder + PathDelim + Info.Name;
      Require(((Info.Attr and faSymLink) = 0) and not IsSymbolicLink(Path),
        'Choose a folder without symbolic links.');
      if (Info.Attr and faDirectory) <> 0 then
        ScanFolder(Path, Kind, Files, Bytes, Depth + 1)
      else if ((Kind <> 'image') or (Depth > 0)) and AcceptFile(Info.Name, Kind) then
      begin
        if Info.Size <= 0 then
        begin
          Require(Kind <> 'image', 'Picture "' + Info.Name +
            '" is empty. Replace or remove it before using this folder.');
          continue;
        end;
        {$ifdef unix}
        Require((fpLStat(Path, FileInfo) = 0) and fpS_ISREG(FileInfo.st_mode)
          and (fpAccess(Path, R_OK) = 0), 'Every dataset file must be readable.');
        {$endif}
        Require(Files.Count < csWebUIMaxDatasetPictures, 'Too many files in this folder.');
        if Kind = 'image' then Require(Info.Size <= csWebUIMaxUploadBytes,
          'A picture exceeds the image byte limit.');
        Files.Add(Path);
        Inc(Bytes, Info.Size);
      end;
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
  end;
end;

function ScanDataset(const Path, Kind: string; out Bytes: int64): TStringList;
begin
  Bytes := 0;
  Result := TStringList.Create;
  try
    ScanFolder(ServerImportFolder(Path), Kind, Result, Bytes, 0);
    Require(Result.Count > 0, 'No supported files found. Images need one subfolder per class.');
    Result.CaseSensitive := true;
    Result.Sort;
  except
    Result.Free;
    raise;
  end;
end;

// Build the same split at registration and training without moving pictures.
function ExternalImageDataset(const Path: string; Seed: int64;
  Training, HeldOut: TFileNameList;
  OnPicture: TWebUIDatasetPictureEvent = nil): TWebUIDataset;
var
  Files: TStringList;
  Categories: TStringListInt;
  Category, Relative: string;
  FilePos, CategoryPos, PicturePos, HeldCount, StartPos: integer;
  Order: TIntegerDynArray;
  Width, Height: integer;
  Fingerprint: TWebUIDatasetFingerprint;
begin
  Result := Default(TWebUIDataset);
  Result.SplitSeed := Seed;
  Files := ScanDataset(Path, 'image', Result.StoredBytes);
  Categories := TStringListInt.Create;
  try
    Categories.CaseSensitive := true;
    Categories.Sorted := true;
    Fingerprint.Start();
    for FilePos := 0 to Files.Count - 1 do
    begin
      Relative := Copy(Files[FilePos], Length(Path) + 2, MaxInt);
      ReadDatasetPictureSize(Files[FilePos], Width, Height);
      Result.Resolution.Add(Width, Height);
      if Assigned(OnPicture) then OnPicture(Files[FilePos], Width, Height);
      Fingerprint.Add(Files[FilePos], Relative, Width, Height);
      Category := Copy(Relative, 1, Pos(PathDelim, Relative) - 1);
      if Categories.IndexOf(Category) < 0 then
      begin
        Require(Categories.Count < csWebUIMaxDatasetCategories, 'Too many classes.');
        Categories.AddInteger(Category, FilePos);
      end;
    end;
    Result.ExternalFingerprint := Fingerprint.Finish();
    SetLength(Result.Categories, Categories.Count);
    // Full paths can sort "a-/..." before "a/...". List both parts in class order.
    for CategoryPos := 0 to Categories.Count - 1 do
    begin
      Category := Categories[CategoryPos];
      StartPos := Categories.Integers[CategoryPos];
      FilePos := StartPos;
      repeat Inc(FilePos) until (FilePos = Files.Count) or
        not StartsStr(Path + PathDelim + Category + PathDelim, Files[FilePos]);
      Require(FilePos - StartPos >= 2, 'Each class needs at least two images.');
      HeldCount := DatasetHeldOutCount(FilePos - StartPos);
      Result.Categories[CategoryPos].Name := Trim(Category);
      Result.Categories[CategoryPos].PictureCounts[wdpHeldOut] := HeldCount;
      Result.Categories[CategoryPos].PictureCounts[wdpTraining] := FilePos - StartPos - HeldCount;
      if Training = nil then continue;
      Order := ShuffledPositions(FilePos - StartPos, Seed xor CategoryPos);
      for PicturePos := 0 to High(Order) do
        if PicturePos < HeldCount then
          HeldOut.AddInteger(Files[StartPos + Order[PicturePos]], CategoryPos)
        else Training.AddInteger(Files[StartPos + Order[PicturePos]], CategoryPos);
    end;
  finally
    Categories.Free;
    Files.Free;
  end;
end;

function ListExternalPictures(const Dataset: TWebUIDataset;
  Training, HeldOut: TFileNameList;
  OnPicture: TWebUIDatasetPictureEvent): TWebUIDataset;
var
  CategoryPos: integer;
  Part: TWebUIDatasetPart;
const
  csChanged = 'The server folder changed. Add the dataset again before using it.';
begin
  Result := ExternalImageDataset(Dataset.SourceAddress, Dataset.SplitSeed,
    Training, HeldOut, OnPicture);
  Require((Length(Result.Categories) = Length(Dataset.Categories)) and
    (Result.StoredBytes = Dataset.StoredBytes) and
    ((Dataset.ExternalFingerprint = '') or
     (Result.ExternalFingerprint = Dataset.ExternalFingerprint)), csChanged);
  for CategoryPos := 0 to High(Result.Categories) do
  begin
    Require(Result.Categories[CategoryPos].Name = Dataset.Categories[CategoryPos].Name, csChanged);
    for Part := Low(Part) to High(Part) do
      Require(Result.Categories[CategoryPos].PictureCounts[Part] =
        Dataset.Categories[CategoryPos].PictureCounts[Part], csChanged);
  end;
end;

function DatasetImportsRoot(const DataDir: string): string;
begin
  Result := IncludeTrailingPathDelimiter(ExpandFileName(DataDir)) + 'imported-datasets';
end;

function NewDatasetImport(const Name, Kind, Source: string;
  const Id: string): TJSONObject;
var
  Guid: TGUID;
begin
  Require(DatasetNameProblem(Name) = '', DatasetNameProblem(Name));
  Require((Kind = 'text') or (Kind = 'chat'), 'Choose Text or Chat.');
  CreateGUID(Guid);
  Result := TJSONObject.Create(['id', IfThen(Id <> '', Id,
    LowerCase(Copy(GUIDToString(Guid), 2, 36))),
    'name', Trim(Name), 'kind', Kind, 'source', Source, 'external', Source = 'server',
    'added_ms', WebUIUnixMs()]);
end;

procedure PublishDatasetImport(const Root, Stage: string; RecordData: TJSONObject);
begin
  Require(not IsSymbolicLink(Root) and not IsSymbolicLink(Stage),
    'The dataset folder cannot be a link.');
  SaveTextFile(Stage + PathDelim + csRecord, RecordData.AsJSON);
  if not FlushFileToDisk(Stage + PathDelim + csRecord) or
    not RenameFile(Stage, Root + PathDelim + RecordData.Get('id', '')) then
    raise EWebUIDatasetSaveError.Create('Cannot save the dataset.');
  FlushFolderToDisk(Root);
end;

constructor TWebUIFolderImports.CreateAt(const Route, Root: string);
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FSlots := TWebUIBodySlots.Create(1);
  FRoute := Route;
  FRoot := Root;
  FStage := FRoot + PathDelim + 'upload.partial';
  ClearUpload();
end;

constructor TWebUIFolderImports.Create(const DataDir: string; Store: TWebUIDatasetStore;
  Models: TWebUICheckpointCatalogue);
begin
  if Models = nil then CreateAt(csImports, DatasetImportsRoot(DataDir))
  else CreateAt('/api/model-imports',
    IncludeTrailingPathDelimiter(DataDir) + 'model-uploads');
  FStore := Store;
  FModels := Models;
end;

destructor TWebUIFolderImports.Destroy;
begin
  ClearUpload();
  FFinishedItem.Free;
  FLock.Free;
  FSlots.Free;
  inherited Destroy;
end;

procedure TWebUIFolderImports.ClearUpload();
begin
  FreeAndNil(FUpload);
  if not IsSymbolicLink(FRoot) then RemoveFolderTree(FStage);
end;

function TWebUIFolderImports.IsActiveUpload(const Id: string): boolean;
begin
  Result := (FUpload <> nil) and (FUpload.Get('id', '') = Id);
end;

function TWebUIFolderImports.IsFinishedUpload(const Id: string): boolean;
begin
  Result := (Id <> '') and (Id = FFinishedId) and
    DirectoryExists(FRoot + PathDelim + Id);
end;

function TWebUIFolderImports.ItemFieldName(): string;
begin
  if FModels <> nil then Result := 'checkpoint' else Result := 'dataset';
end;

function TWebUIFolderImports.ErrorSubject(): string;
begin
  if FModels <> nil then Result := 'model' else Result := 'dataset';
end;

procedure TWebUIFolderImports.SendList(Response: TFPHTTPConnectionResponse);
begin
  if FModels <> nil then RefuseUnknownUpload();
  SendJSONWithTime(Response, 200, 'datasets', ListImports());
end;

procedure TWebUIFolderImports.DeleteItem(const Id: string);
begin
  Require(IsImportId(Id), 'Invalid dataset id.');
  if IsActiveUpload(Id) then ClearUpload()
  else if FModels <> nil then Require(false, 'Unknown model upload.')
  else Require(RemoveFolderTree(FRoot + PathDelim + Id), 'Cannot remove the dataset.');
end;

procedure TWebUIFolderImports.SendUploadState(Response: TFPHTTPConnectionResponse;
  const Id: string);
var
  Root: TJSONObject;
begin
  if IsActiveUpload(Id) then
  begin
    FLastContactMs := WebUIUnixMs();
    SendJSONWithTime(Response, 200, 'upload', TJSONObject.Create(['id', Id,
      'state', 'receiving', 'index', FFileIndex, 'offset', FOffset,
      'chunk_bytes', csChunkBytes]));
  end
  else if IsFinishedUpload(Id) then
  begin
    Root := TJSONObject.Create(['now_ms', WebUIUnixMs(),
      'upload', TJSONObject.Create(['id', Id, 'state', 'finished'])]);
    Root.Add(ItemFieldName(), FFinishedItem.Clone);
    SendJSON(Response, 200, Root);
  end
  else RefuseUnknownUpload();
end;

procedure TWebUIFolderImports.CancelUnfinished(const Id: string);
begin
  if IsActiveUpload(Id) then ClearUpload()
  else if IsFinishedUpload(Id) then
    raise EWebUIDatasetRefused.Create(409, 'upload_finished',
      'This upload had already finished, so nothing was removed.')
  else RefuseUnknownUpload();
end;

procedure TWebUIFolderImports.RegisterRoutes();
var
  Rule: TWebUIBodyRule;
begin
  if FModels = nil then Handler.AddRoute('GET', FRoute, @Handle);
  Handler.AddRoute('POST', FRoute, @Handle);
  Handler.AddRoute('GET', FRoute + '/', @Handle);
  Handler.AddRoute('DELETE', FRoute + '/', @Handle);
  Rule := WebUIJSONBodyRule();
  Rule.IsBinary := true;
  Rule.Slots := FSlots;
  Rule.MaxBodyBytes := csChunkBytes;
  Rule.MaxBodyMs := csWebUIUploadBodyTimeMs;
  Rule.ContentTypePrefixes[0] := 'application/octet-stream';
  Rule.ContentTypeText := 'application/octet-stream';
  Rule.BusyText := 'Wait for the previous file chunk to arrive.';
  Rule.TooLargeText := 'Send at most 8 MiB per request.';
  Handler.AddRoute('POST', FRoute + '/', @Handle, Rule);
end;

function TWebUIFolderImports.ListImports(): TJSONArray;
var
  Id, FileName: string;
begin
  Result := TJSONArray.Create;
  for Id in ImportFolderIds(FRoot) do
  begin
    FileName := FRoot + PathDelim + Id + PathDelim + csRecord;
    if IsSymbolicLink(FileName) then continue;
    try
      Result.Add(ReadJSONFile(FileName));
    except
      // An unreadable record must not hide the other datasets.
    end;
  end;
end;

procedure RequireDiskSpace(const Folder: string; Bytes: int64);
var
  Available: int64;
begin
  Available := FreeDiskBytes(Folder);
  Require((Available < 0) or (Available > Bytes + 16777216), 'Too little disk space.');
end;

function IsModelFile(const Name: string): boolean;
var
  Position: integer;
begin
  Result := false;
  if (Length(Name) > 240) or (Name = '') or (Name[1] = '.') or
    IsAliasedPathSegment(Name) then exit;
  for Position := 1 to Length(Name) do
    if not (Name[Position] in ['a'..'z','A'..'Z','0'..'9','-','_','.']) then exit;
  Result := MatchStr(ExtractFileExt(Name), ['.json', '.bin', '.safetensors', '.jinja',
    csGGUFExtension]);
end;

// True when the reader found the bytes wrong, not a GGUF feature it lacks.
function IsGGUFDamage(Problem: Exception): boolean;
begin
  Result := (Problem is EReadError) or ((Problem is EGGUFError) and
    (Pos('gguf: ', Problem.Message) = 1) and
    (Pos('supported', Problem.Message) = 0));
end;

// Refuses a .gguf file the chat engine could not load, before it is listed.
procedure RequireReadableGGUF(const GGUFFile: string);
var
  Settings: TGGUFChatSettings;
  Tokenizer: TNeuralHFTokenizer;
  Problem: string;
  TypePos: integer;

  // The engine's sentence names the file by its path on the server.
  procedure TakeProblem(E: Exception);
  begin
    if IsGGUFDamage(E) then
    begin
      WriteLn(MarkControlCharacters(Format('Error: %s is damaged: %s: %s',
        [GGUFFile, E.ClassName, E.Message]), false));
      Require(false, ExtractFileName(GGUFFile) + ' is damaged or incomplete.' +
        ' Copy or download the file again.');
    end;
    Problem := StringReplace(StringReplace(E.Message, ': ' + GGUFFile, '', []),
      ExtractFilePath(GGUFFile), '', [rfReplaceAll]);
  end;

begin
  Problem := '';
  Settings := Default(TGGUFChatSettings);
  try
    Settings := ReadGGUFChatSettings(GGUFFile);
  except
    on E: EOutOfMemory do raise;
    on E: Exception do TakeProblem(E);
  end;
  for TypePos := 0 to High(Settings.MatrixGGMLTypes) do
    Require(GGMLRowStreamable(Settings.MatrixGGMLTypes[TypePos]), Format(
      'This GGUF file uses %s weights, which WebUI cannot read. Choose a' +
      ' Q4_0, Q4_K_M, Q8_0 or F16 file.',
      [GGMLTypeName(Settings.MatrixGGMLTypes[TypePos])]));
  if Problem = '' then
  begin
    Tokenizer := TNeuralHFTokenizer.Create();
    try
      try
        Tokenizer.LoadFromGGUF(GGUFFile);
      except
        on E: EOutOfMemory do raise;
        on E: Exception do TakeProblem(E);
      end;
    finally
      Tokenizer.Free;
    end;
  end;
  Require(Problem = '', Format('%s cannot be used: %s', [
    ExtractFileName(GGUFFile), Problem]));
end;

function TWebUIFolderImports.RegisterModel(const Name, Folder, Id: string;
  Uploaded: boolean): TJSONObject;
var
  Files: TJSONArray;
  Config: TJSONData;
  Layout, FileName, GGUFFile, Prefix, ConfigText, IndexText: string;
  IsGGUF: boolean;
  Shards: neuralhfhub.TStringArray;
  Bytes: int64;
  FilePos: integer;
  Info: TSearchRec;
  function ModelFilePath(const RelativeName: string): string;
  begin
    Require(IsModelFile(RelativeName), 'Choose a model with files in one folder.');
    Result := Prefix + RelativeName;
    Require(not IsSymbolicLink(Result) and (HubLocalFileSize(Result) > 0),
      'Missing, empty or linked model file: ' + RelativeName);
  end;
  function Metadata(const RelativeName: string; MaxMiB: integer = 16): string;
  var
    Path: string;
  begin
    Path := ModelFilePath(RelativeName);
    Require(HubLocalFileSize(Path) <= int64(MaxMiB) * 1024 * 1024,
      Format('%s exceeds %d MiB.', [RelativeName, MaxMiB]));
    Result := ReadFileBytes(Path);
    Require(IsJSONNestingWithin(Result), Format(csJSONNestsTooDeepText + '.',
      [RelativeName, csMaxJSONDepth]));
  end;
begin
  Prefix := IncludeTrailingPathDelimiter(Folder);
  IsGGUF := false;
  try
    IsGGUF := ResolvePretrainedGGUFFile(Folder, GGUFFile);
  except
    on EPretrainedImportError do Require(false, 'This folder has more than' +
      ' one .gguf file. Choose a folder with one.');
  end;
  if IsGGUF then
  begin
    FileName := ExtractFileName(GGUFFile);
    Require(IsModelFile(FileName), 'Rename the .gguf file: use only the' +
      ' letters A to Z, digits, dots, underscores and hyphens.');
    ModelFilePath(FileName);
    RequireReadableGGUF(GGUFFile);
    exit(PublishModel(Name, Folder, Id, TJSONArray.Create([FileName]),
      HubLocalFileSize(GGUFFile), Uploaded));
  end;
  ConfigText := Metadata(HubConfigFileName);
  try
    Config := GetJSON(ConfigText);
  except
    Require(false, 'Cannot read config.json.');
    exit;
  end;
  try
    Require((Config is TJSONObject) and PretrainedModelTypeCanBuildWeightTwin(
      TJSONObject(Config).Get('model_type', '')), 'Unsupported chat model type.');
  finally
    Config.Free;
  end;
  ModelFilePath(HubTokenizerJsonFileName);
  // BuildFromPretrained prefers the SafeTensors index when both layouts exist.
  Layout := HubSafeTensorsFileName + '.index.json';
  if not FileExists(Prefix + Layout) then Layout := '';
  for FilePos := 0 to High(HubModelWeightLayouts) do
    if (Layout = '') and FileExists(Prefix + HubModelWeightLayouts[FilePos]) then
    begin
      Layout := HubModelWeightLayouts[FilePos];
      break;
    end;
  Require(Layout <> '', 'Choose a folder with SafeTensors or PyTorch weights.');
  if HubIsShardIndexName(Layout) then
  begin
    IndexText := Metadata(Layout);
    try
      Shards := HubIndexShardPaths(Layout, IndexText);
    except
      Require(false, 'Cannot read the model weight index.');
    end;
    for FilePos := 0 to High(Shards) do ModelFilePath(Shards[FilePos]);
  end;
  Files := TJSONArray.Create;
  try
    Bytes := 0;
    Require(FindFirst(Prefix + '*', faAnyFile or faSymLink, Info) = 0, 'Cannot read model folder.');
    try
      repeat
        FileName := Info.Name;
        if not IsModelFile(FileName) or
          (ExtractFileExt(FileName) = csGGUFExtension) then continue;
        Require((Info.Attr and (faDirectory or faSymLink)) = 0, 'Choose ordinary model files.');
        if ExtractFileExt(FileName) = '.json' then Metadata(FileName, csMaxModelJSONMiB)
        else ModelFilePath(FileName);
        Require((Files.Count < 4096) and (Info.Size <= csWebUIMaxCatalogueBytes - Bytes),
          'The model exceeds the file or size limit.');
        Files.Add(FileName);
        Inc(Bytes, Info.Size);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
  except
    Files.Free;
    raise;
  end;
  Result := PublishModel(Name, Folder, Id, Files, Bytes, Uploaded);
end;

function TWebUIFolderImports.PublishModel(const Name, Folder, Id: string;
  Files: TJSONArray; Bytes: int64; Uploaded: boolean): TJSONObject;
var
  Item, Source: TJSONObject;
  Entry, Existing: TWebUICheckpointEntry;
  Destination, Description: string;
begin
  Description := 'A chat model from a folder.';
  if (Files.Count = 1) and (ExtractFileExt(Files.Strings[0]) = csGGUFExtension) then
    Description := 'A chat model from a GGUF file.';
  Source := TJSONObject.Create(['repo', 'local/' + Id, 'files', Files]);
  Item := TJSONObject.Create(['name', Trim(Name), 'task', 'chat',
    'family', 'chat-engine', 'description', Description,
    'maker', 'Local', 'sources', TJSONArray.Create([Source]),
    'added_by_user', true, 'added_ms', WebUIUnixMs()]);
  try
    Require(Bytes <= csWebUIMaxCatalogueBytes,
      'The model exceeds the file or size limit.');
    Item.Add('size_bytes', TJSONInt64Number.Create(Bytes));
    if Uploaded then
    begin
      Destination := FRoot + PathDelim + Id;
      Item.Add('uploaded_folder', Id);
      Require(RenameFile(Folder, Destination), 'Cannot save uploaded model.');
    end
    else Item.Add('server_folder', Folder);
    try
      Entry := FModels.AddUserEntry(Item, Existing);
      Require(Entry <> nil, 'This model is already in the list.');
    except
      if Uploaded then RemoveFolderTree(Destination);
      raise;
    end;
    Result := Entry.CatalogueJSON();
  finally
    Item.Free;
  end;
end;

procedure TWebUIFolderImports.BeginImport(Request: TJSONObject;
  Response: TFPHTTPConnectionResponse);
var
  Name, Kind, Path, Stage: string;
  Images, Dataset: TWebUIDataset;
  Categories: Types.TStringDynArray;
  NameError: string;
  Guid: TGUID;
  FilePos: integer;
  Item: TJSONObject;
  Files: TStringList;
  Bytes: int64;
begin
  Name := Request.Get('name', '');
  Kind := Request.Get('kind', '');
  Path := Request.Get('path', '');
  if Request.Find('path') <> nil then Path := ServerImportFolder(Path);
  if FModels <> nil then
  begin
    CreateGUID(Guid);
    if not CheckAddedModelName(Name, NameError) then Require(false, NameError);
    Kind := 'chat';
    if Path <> '' then
    begin
      SendJSONWithTime(Response, 200, ItemFieldName(), RegisterModel(Name, Path,
        LowerCase(Copy(GUIDToString(Guid), 2, 36)), false));
      exit;
    end;
  end
  else Require(DatasetNameProblem(Name) = '', DatasetNameProblem(Name));
  if Kind = 'image' then
  begin
    Images := ExternalImageDataset(Path, WebUIUnixMs(), nil, nil);
    SetLength(Categories, Length(Images.Categories));
    for FilePos := 0 to High(Categories) do
      Categories[FilePos] := Images.Categories[FilePos].Name;
    Dataset := FStore.CreateDataset(Name, Categories, csWebUIDatasetSourceServer,
      Path, '', @Images);
    SendJSONWithTime(Response, 200, 'dataset', DatasetJSON(Dataset, true));
    exit;
  end;
  if Path <> '' then
  begin
    Require(ForceDirectories(FRoot), 'Cannot create the import folder.');
    Item := NewDatasetImport(Name, Kind, 'server');
    try
      Files := ScanDataset(Path, Kind, Bytes);
      try
        Item.Add('file_count', Files.Count);
        Item.Add('stored_bytes', Bytes);
        Item.Add('path', Path);
      finally
        Files.Free;
      end;
      Stage := FRoot + PathDelim + Item.Get('id', '') + '.partial';
      Require(CreateDir(Stage), 'Cannot create the dataset record.');
      try
        PublishDatasetImport(FRoot, Stage, Item);
      finally
        RemoveFolderTree(Stage);
      end;
      SendJSONWithTime(Response, 200, 'dataset', Item.Clone);
    finally
      Item.Free;
    end;
    exit;
  end;
  BeginUpload(Name, Kind, Request, Response);
end;

procedure TWebUIFolderImports.CheckManifest(Manifest: TJSONArray;
  const Kind: string; Bytes: int64);
var
  Name: string;
  ModelNames: TStringList;
  FilePos: integer;
begin
  if FModels = nil then
  begin
    for FilePos := 0 to Manifest.Count - 1 do
      Require(AcceptFile(Manifest.Objects[FilePos].Get('name', ''), Kind),
        'Invalid file type or size.');
    exit;
  end;
  Require(Manifest.Count <= 4096, 'Select at most 4096 model files.');
  ModelNames := TStringList.Create;
  try
    ModelNames.Sorted := true;
    for FilePos := 0 to Manifest.Count - 1 do
    begin
      Name := Manifest.Objects[FilePos].Get('name', '');
      Require(IsModelFile(Name) and (ModelNames.IndexOf(Name) < 0), 'Invalid or duplicate model file.');
      Require((ExtractFileExt(Name) <> csGGUFExtension) or
        (Manifest.Count = 1),
        'Add a GGUF model as one .gguf file, without other files.');
      ModelNames.Add(Name);
    end;
  finally
    ModelNames.Free;
  end;
end;

procedure TWebUIFolderImports.SendUploadStart(Response: TFPHTTPConnectionResponse);
begin
  FLastContactMs := WebUIUnixMs();
  SendJSONWithTime(Response, 200, 'upload', TJSONObject.Create([
    'id', FUpload.Get('id', ''), 'chunk_bytes', csChunkBytes]));
end;

procedure TWebUIFolderImports.SendUploadInProgress(Response: TFPHTTPConnectionResponse);
begin
  SendRefusalWithDetails(Response, 409,
    'Another upload is in progress. Finish or cancel it first.',
    'upload_in_progress', TJSONObject.Create(['upload', TJSONObject.Create([
    'id', FUpload.Get('id', ''), 'name', FUpload.Get('name', ''),
    'idle_seconds', (WebUIUnixMs() - FLastContactMs) div 1000])]));
end;

procedure TWebUIFolderImports.BeginUpload(const Name, Kind: string;
  Request: TJSONObject; Response: TFPHTTPConnectionResponse);
var
  Manifest: TJSONArray;
  InputFile: TJSONObject;
  Id: string;
  FilePos: integer;
  Bytes, FileBytes: int64;
begin
  Require(ForceDirectories(FRoot), 'Cannot create the import folder.');
  Id := '';
  if Request.Find('upload_id') <> nil then
  begin
    if Request.Find('upload_id') is TJSONString then Id := Request.Get('upload_id', '');
    Require(IsImportId(Id), 'Invalid upload id.');
    if IsActiveUpload(Id) then
    begin
      SendUploadStart(Response);
      exit;
    end;
    if (Id = FFinishedId) or DirectoryExists(FRoot + PathDelim + Id) then
      raise EWebUIDatasetRefused.Create(409, 'upload_id_taken',
        'This upload id was used before. Start the upload again.');
  end;
  if FUpload <> nil then
  begin
    SendUploadInProgress(Response);
    exit;
  end;
  Require(Request.Find('files') is TJSONArray, 'Select files to upload.');
  Manifest := Request.Arrays['files'];
  Require((Manifest.Count > 0) and (Manifest.Count <= csWebUIMaxDatasetPictures),
    'Select a folder with files.');
  Bytes := 0;
  for FilePos := 0 to Manifest.Count - 1 do
  begin
    Require(Manifest[FilePos] is TJSONObject, 'Invalid file entry.');
    InputFile := Manifest.Objects[FilePos];
    Require((InputFile.Find('size') is TJSONNumber) and
      IsDecimalDigits(InputFile.Find('size').AsJSON, 19), 'Invalid file size.');
    FileBytes := InputFile.Get('size', int64(-1));
    Require((FileBytes > 0) and (FileBytes <= High(int64) - Bytes - 16777216),
      'Invalid file type or size.');
    Inc(Bytes, FileBytes);
  end;
  CheckManifest(Manifest, Kind, Bytes);
  RequireDiskSpace(FRoot, Bytes);
  FUpload := NewDatasetImport(Name, Kind, 'client', Id);
  try
    Require(CreateDir(FStage), 'Cannot create the upload folder.');
    FUpload.Add('files', Manifest.Clone);
    FUpload.Add('file_count', Manifest.Count);
    FUpload.Add('stored_bytes', Bytes);
    FFileIndex := 0;
    FOffset := 0;
    SendUploadStart(Response);
  except
    ClearUpload();
    raise;
  end;
end;

procedure TWebUIFolderImports.WriteChunk(const FileName: string;
  Body: TMemoryStream);
var
  OutputFile: TFileStream;
begin
  Require(not IsSymbolicLink(FStage) and not IsSymbolicLink(FileName), 'Linked upload file.');
  RequireDiskSpace(FStage, Body.Size);
  if FOffset = 0 then OutputFile := TFileStream.Create(FileName, fmCreate)
  else OutputFile := TFileStream.Create(FileName, fmOpenWrite);
  try
    Require(OutputFile.Size >= FOffset, 'Upload file changed.');
    if OutputFile.Size > FOffset then OutputFile.Size := FOffset;
    OutputFile.Position := FOffset;
    try
      OutputFile.WriteBuffer(Body.Memory^, Body.Size);
    except
      try
        OutputFile.Size := FOffset;
      except
        // The next write cuts the file back; report the write error.
      end;
      raise;
    end;
  finally
    OutputFile.Free;
  end;
end;

function TWebUIFolderImports.StagedFileName(FileIndex: integer;
  const Name: string): string;
begin
  if FModels <> nil then Result := Name
  else Result := IntToStr(FileIndex) + LowerCase(ExtractFileExt(Name));
end;

function TWebUIFolderImports.PublishUpload(const Id: string;
  Upload: TJSONObject): TJSONObject;
begin
  if FModels <> nil then
    exit(RegisterModel(Upload.Get('name', ''), FStage, Id, true));
  PublishDatasetImport(FRoot, FStage, Upload);
  Result := TJSONObject(Upload.Clone);
end;

procedure TWebUIFolderImports.FinishUpload();
var
  Id: string;
  Item: TJSONObject;
begin
  try
    Id := FUpload.Get('id', '');
    FUpload.Delete('files');
    Item := PublishUpload(Id, FUpload);
    FFinishedItem.Free;
    FFinishedItem := Item;
    FFinishedId := Id;
  finally
    ClearUpload();
  end;
end;

procedure TWebUIFolderImports.ReceiveChunk(Request: TFPHTTPConnectionRequest;
  Response: TFPHTTPConnectionResponse; const Id: string);
var
  Body: TMemoryStream;
  InputFile: TJSONObject;
  FileName: string;
  Size: int64;
begin
  if not IsActiveUpload(Id) then
  begin
    if not IsFinishedUpload(Id) then RefuseUnknownUpload();
    SendJSONWithTime(Response, 200, ItemFieldName(), FFinishedItem.Clone);
    exit;
  end;
  if (Request.QueryFields.Values['index'] <> IntToStr(FFileIndex)) or
    (Request.QueryFields.Values['offset'] <> IntToStr(FOffset)) then
    raise EWebUIDatasetRefused.Create(409, 'upload_position',
      'The server expects another part of this upload. Ask for its position and continue there.');
  Body := TWebUIConnectionRequest(Request).Body;
  InputFile := FUpload.Arrays['files'].Objects[FFileIndex];
  Size := InputFile.Get('size', int64(-1));
  Require((Body <> nil) and (Body.Size > 0) and (Body.Size <= Size - FOffset),
    'Unexpected chunk size.');
  FileName := FStage + PathDelim + StagedFileName(FFileIndex,
    InputFile.Get('name', ''));
  WriteChunk(FileName, Body);
  FLastContactMs := WebUIUnixMs();
  Inc(FOffset, Body.Size);
  // The client may send the next chunk as soon as it receives this reply.
  TWebUIConnectionRequest(Request).ReleaseBody();
  if FOffset = Size then
  begin
    Inc(FFileIndex);
    FOffset := 0;
  end;
  if FFileIndex = FUpload.Arrays['files'].Count then
  begin
    FinishUpload();
    SendJSONWithTime(Response, 200, ItemFieldName(), FFinishedItem.Clone);
  end
  else SendJSONWithTime(Response, 200, 'received', TJSONBoolean.Create(true));
end;

procedure TWebUIFolderImports.Handle(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Request: TJSONObject;
begin
  FLock.Enter;
  try
    try
      Require(not IsSymbolicLink(FRoot), 'The imports folder cannot be a symbolic link.');
      if (FUpload <> nil) and (WebUIUnixMs() - FLastContactMs > csWebUIDatasetIdleMs) then
        ClearUpload();
      if ARequest.Method = 'GET' then
      begin
        if PathRest = '' then SendList(AResponse)
        else SendUploadState(AResponse, PathRest);
      end
      else if (ARequest.Method = 'DELETE') and
        (ARequest.QueryFields.Values['unfinished'] = '1') then
      begin
        CancelUnfinished(PathRest);
        SendJSONWithTime(AResponse, 200, 'deleted', TJSONBoolean.Create(true));
      end
      else if ARequest.Method = 'DELETE' then
      begin
        DeleteItem(PathRest);
        SendJSONWithTime(AResponse, 200, 'deleted', TJSONBoolean.Create(true));
      end
      else if PathRest <> '' then ReceiveChunk(ARequest, AResponse, PathRest)
      else if ParseRequestObject(ARequest, AResponse, Request) then
      try
        BeginImport(Request, AResponse);
      finally
        Request.Free;
      end;
    except
      on E: EWebUIDatasetRefused do
        if E.Code = csInvalidImport then
          SendError(AResponse, E.Status, E.Message, ErrorSubject() +
            '_import_invalid')
        else SendError(AResponse, E.Status, E.Message, E.Code);
      on E: Exception do
        SendError(AResponse, 500, 'Cannot save ' + ErrorSubject() + '. Check' +
          ' files, permissions and disk space.', ErrorSubject() + '_not_saved');
    end;
  finally
    FLock.Leave;
  end;
end;

end.
