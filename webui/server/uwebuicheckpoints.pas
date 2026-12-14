unit uwebuicheckpoints;

(*
uwebuicheckpoints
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

// uwebuicheckpoints -- the checkpoint catalogue of WebUIServer
// (webui/checkpoints.json), the state of each entry computed from the
// checkpoint folder, the download job, the delete rules and the routes
// /api/checkpoints, /api/checkpoints/<id>/download, DELETE /api/checkpoints/<id>
// and /api/unload. Later feature units load a checkpoint only through
// BeginCheckpointLoad, which keeps DELETE away from it while it loads.
//
// The catalogue is read once at start and never changes, so any thread may
// read it. Files live where neuralhfhub puts them: {cache}/{repo}/{rev}/{file}.

{$mode objfpc}{$H+}
// faSymLink: FolderByteCount skips symbolic links (Unix only).
{$WARN SYMBOL_PLATFORM OFF}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, jsonparser, fphttpserver,
  neuralchathttp, neuralmusicgensession, neuralpretrained, neuralhfhub,
  uwebuioptions, uwebuijobs, uwebuihttp;

const
  csWebUITaskNames: array[0..3] of string = ('chat', 'speech', 'music', 'image');
  // "sources_from" value: MusicGenSessionFiles(DefaultMusicGenRepos) at run time.
  csWebUIMusicGenSourcesName = 'musicgen';
  // At most this many image size presets per entry (the design shows three).
  csWebUIMaxSizePresets = 3;
  // The catalogue "family" of the Chat feature (uwebuichat).
  csWebUIChatFamily = 'chat-engine';
  // The catalogue "family" of the Speak feature (uwebuispeech).
  csWebUISpeechFamily = 'kokoro';
  // Speech requests (POST /api/speech checks them; "limits" sends them).
  csWebUISpeechMaxTextChars = 2000;
  csWebUISpeechMinSpeed = 0.5;
  csWebUISpeechMaxSpeed = 2.0;
  // The catalogue "family" of the Music feature (uwebuimusic).
  csWebUIMusicFamily = 'musicgen';
  // Music requests (POST /api/music checks them; "limits" sends them).
  csWebUIMusicMaxPromptChars = 500;
  csWebUIMusicMinSeconds = 5;
  csWebUIMusicMaxSeconds = 30;
  csWebUIMusicDefaultSeconds = 10;
  csWebUIMusicMinGuidance = 1.0;     // 1 = no guidance
  csWebUIMusicMaxGuidance = 10.0;
  csWebUIMusicMinTopK = 0;           // 0 = always the likeliest code
  csWebUIMusicMaxTopK = 2048;
  csWebUIMusicMinTemperature = 0.1;
  csWebUIMusicMaxTemperature = 2.0;
  // The highest seed of a music or image request (a positive 32-bit integer).
  csWebUIMaxSeed = 2147483647;
  // The catalogue "families" of the Image feature (uwebuiimage).
  csWebUIStableDiffusionFamily = 'stable-diffusion';
  csWebUIQwenImageFamily = 'qwen-image-2.1';
  // Image requests (POST /api/image checks them; "limits" sends them).
  csWebUIImageMaxPromptChars = 1000;
  // The largest side of a size preset of an entry whose family is not an
  // image family (Qwen-Image README: /size); image families use their table.
  csWebUIImageMaxSide = 8192;
  csWebUIImageMaxSteps = 100;
  csWebUIImageMinGuidance = 1.0;     // 1 = no guidance
  csWebUIImageMaxGuidance = 20.0;

type
  EWebUICatalogueError = class(Exception);

  // What differs between the image families before any checkpoint is read.
  TWebUIImageFamilyInfo = record
    Family: string;
    // Sides are multiples of this; Stable Diffusion's comes from its VAE
    // config when the checkpoint is on disk (VaeScaleFactor).
    SizeMultiple: integer;
    MinSteps, DefaultSteps: integer;
    DefaultGuidance: double;
    // The negative prompt acts only when guidance is above 1.
    IsNegativeGuided: boolean;
    // Guidance above 1 runs the image network twice per step (shown as a hint).
    IsGuidanceTwoPasses: boolean;
    // The side the family's checkpoints are trained at (Stable Diffusion's
    // comes from its UNet config when on disk); a side may be MaxSideScale
    // times it and the pixel count MaxPixelScale times its square.
    NativeSide, MaxSideScale, MaxPixelScale: integer;
  end;

  // A file fetched from a full URL into the source's snapshot folder.
  TWebUIUrlFile = record
    URL: string;
    FileName: string;     // repo path ('/'-separated) below the snapshot folder
  end;

  // One Hub repository of a checkpoint and the files of it the loader reads.
  TWebUICheckpointSource = record
    RepoId: string;
    Revision: string;
    // config.json, optional tokenizer.json and HubModelWeightLayouts
    // (THubFetcher.FetchModel semantics).
    IsModelRepo: boolean;
    FileNames: TStringArray;          // required
    OptionalFileNames: TStringArray;  // a 404 is skipped
    // <stem>.safetensors.index.json with its shards, else <stem>.safetensors.
    WeightStems: TStringArray;
    UrlFiles: array of TWebUIUrlFile;
  end;

  TWebUICheckpointItemKind = (wciRequired, wciOptional, wciUrl, wciWeights);

  // One download step of an entry.
  TWebUICheckpointItem = record
    Kind: TWebUICheckpointItemKind;
    SourcePos: integer;
    FileName: string;          // repo path; '' for wciWeights
    URL: string;               // wciUrl only
    Layouts: TStringArray;     // wciWeights only: tried in order
  end;
  TWebUICheckpointItems = array of TWebUICheckpointItem;

  TWebUIDiskState = (wdsMissing, wdsPartial, wdsOnDisk);

  TWebUICheckpointEntry = class(TObject)
  public
    Id, Name, Task, Family, Description: string;
    IsRecommended: boolean;
    Licence: string;              // '' = no licence note
    SizeBytes: int64;             // for display, progress and the space check
    RamBytes: int64;              // 0 = unknown
    IsRamLowerBound: boolean;     // RamBytes counts only part of the use
    // ImageGeometry's cache, guarded by its lock: the disk stamp it was read
    // at (-2: never), the side multiple and the native side.
    ImageGeometryStamp: int64;
    ImageMultiple, ImageNativeSide: integer;
    Sources: array of TWebUICheckpointSource;
    DefaultVoice: string;         // speech: voices/<id>.pt of source 0
    VoiceIds: TStringArray;
    Sizes: TJSONArray;            // image size presets; owned, may be nil
    Defaults: TJSONObject;        // generation defaults; owned, may be nil
    constructor Create;
    destructor Destroy; override;
    // Download steps: per source the required files, URL files, weights
    // groups, then the optional files; a name appears once per source.
    function Items(): TWebUICheckpointItems;
    function SnapshotDir(SourcePos: integer): string;
    function ItemPath(const Item: TWebUICheckpointItem): string;
    // From the checkpoint folder; '.part' files do not count. PresentFiles
    // (may be nil) receives the absolute paths of the entry's files present.
    function DiskState(PresentFiles: TStrings; out BytesOnDisk: int64):
      TWebUIDiskState;
    // Absolute paths of every file the entry may have, present or not.
    procedure AddPossibleFiles(Files: TStrings);
    // True when VoiceId is one of VoiceIds.
    function HasVoice(const VoiceId: string): boolean;
  end;

  // What a loader needs: the entry and its snapshot folder per source.
  TWebUICheckpointLocal = record
    Entry: TWebUICheckpointEntry;
    SourceDirs: TStringArray;     // in catalogue source order
  end;

  // Loads and DELETE of checkpoint files take FilesLock, so a delete never
  // removes files that a load is about to read.
  TWebUICheckpointCatalogue = class(TObject)
  private
    FEntries: TFPList;
    FFileName: string;
    FFilesLock: TCriticalSection;
    FReservedIds: TStringList;    // one line per reservation; guarded by FFilesLock
    procedure ClearEntries(Entries: TFPList);
  public
    constructor Create;
    destructor Destroy; override;
    // Replaces the entries; raises EWebUICatalogueError naming the entry and
    // the field (SourceName names the file in the message).
    procedure LoadFromJSONText(const Text, SourceName: string);
    procedure LoadFromFile(const FileName: string);
    function Count(): integer;
    function EntryAt(EntryPos: integer): TWebUICheckpointEntry;
    function FindById(const Id: string): TWebUICheckpointEntry;
    function Recommended(const Task: string): TWebUICheckpointEntry;
    // The snapshot folders of an on-disk entry; false + a two-sentence
    // ErrorText for an unknown id or files that are not all downloaded.
    function ResolveLocal(const Id: string; out Local: TWebUICheckpointLocal;
      out ErrorText: string): boolean;
    // Deletes Entry's files but ProtectedFiles, then the folders left empty;
    // deletes nothing and gives UnsafePath for a file outside or behind a link.
    function DeleteEntryFiles(Entry: TWebUICheckpointEntry;
      ProtectedFiles: TStrings; out FreedBytes: int64;
      out UnsafePath: string): boolean;
    // Reserve under FilesLock; IsReserved / Unreserve take it themselves.
    procedure Reserve(const Id: string);
    procedure Unreserve(const Id: string);
    function IsReserved(const Id: string): boolean;
    property FilesLock: TCriticalSection read FFilesLock;
    property FileName: string read FFileName;
  end;

  // Builds the loaded checkpoint of Local on the compute lane (steps 7 to 10).
  TWebUICheckpointLoader = function(Job: TWebUIJob;
    const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint of object;

  // Downloads every file of one entry on the download lane. Completed files
  // stay on cancel or failure, so the next download resumes after them.
  TWebUICheckpointDownloadJob = class(TWebUIJob)
  private
    FEntry: TWebUICheckpointEntry;
    FHubEndpoint: string;
    FFetcher: THubFetcher;
    FPlannedFileCount: integer;
    FCompletedFileCount: integer;
    FCompletedBytes: int64;
    FTransferredBytes: int64;
    FCurrentFileName: string;
    FCurrentFileBytes: int64;
    FCurrentFileTotal: int64;
    FIsCurrentTransfer: boolean;     // false: a file found in the cache
    FIsCurrentCompleted: boolean;
    FIsInWeights: boolean;
    FIsWeightsCounted: boolean;      // the group's files are in the plan
    FIsAwaitingShardCount: boolean;
    FPublishedFraction: double;      // progress never goes back
    procedure FetcherProgress(Sender: TObject; const Progress: THubFetchProgress;
      var Cancel: boolean);
    procedure PublishProgress();
    procedure FetchItem(const Item: TWebUICheckpointItem);
  protected
    procedure Execute(); override;
  public
    // AHubEndpoint '' = huggingface.co; else a test server (see TestHubURL).
    constructor Create(AEntry: TWebUICheckpointEntry; const AHubEndpoint: string);
    property Entry: TWebUICheckpointEntry read FEntry;
  end;

  // Empties the checkpoint slot on the compute lane.
  TWebUIUnloadJob = class(TWebUIJob)
  private
    FSlot: TWebUICheckpointSlot;
  protected
    procedure Execute(); override;
  public
    constructor Create(ASlot: TWebUICheckpointSlot);
  end;

  // GET /api/checkpoints, POST /api/checkpoints/<id>/download,
  // DELETE /api/checkpoints/<id>, POST /api/unload.
  TWebUICheckpointFeature = class(TWebUIFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FHubEndpoint: string;
    FLock: TCriticalSection;
    FDownloadJobs: TWebUIHeldJobs;   // entry id -> held download job
    FDownloadErrors: TStringList;    // entry id=failure sentence
    // Caller holds FLock: files and folders a DELETE of Entry must keep.
    procedure CollectProtectedFiles(Entry: TWebUICheckpointEntry;
      ProtectedFiles: TStrings);
    // Caller holds FLock: releases finished jobs and records their failure.
    procedure ForgetFinishedDownloads();
    procedure NoteFinishedDownload(const EntryId: string; Job: TWebUIJob);
    // Caller holds FLock: the queued or running download of Id, or nil.
    function ActiveDownload(const Id: string): TWebUIJob;
    function EntryJSON(Entry: TWebUICheckpointEntry;
      const SlotState, SlotId: string): TJSONObject;
    function FindEntryOr404(const Id: string;
      AResponse: TFPHTTPConnectionResponse): TWebUICheckpointEntry;
    procedure HandleList(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleAction(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleDelete(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleUnload(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    // The catalogue is not owned and must outlive the job system.
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      const AHubEndpoint: string = '');
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
    // The GET /api/checkpoints object without now_ms.
    function ListJSON(): TJSONObject;
    property Catalogue: TWebUICheckpointCatalogue read FCatalogue;
  end;

const
  csWebUIDiskStateNames: array[TWebUIDiskState] of string =
    ('missing', 'partial', 'on_disk');

// URL as the test server serves it: <Endpoint>/__url/<host>/<path>.
function TestHubURL(const Endpoint, URL: string): string;
// True when Path is a symbolic link; on Windows any reparse point (a junction
// too). The link itself is tested, never its target.
function IsSymbolicLink(const Path: string): boolean;
// True when Path lies below Root (both absolute) and no folder between them
// is a symbolic link (IsSymbolicLink); else ProblemPath is that link, or Path.
function IsSafeCheckpointPath(const Root, Path: string;
  out ProblemPath: string): boolean;
// Bytes of the regular files below Folder (symbolic links not followed).
function FolderByteCount(const Folder: string): int64;
// Free bytes for this user on the file system that holds Folder; -1 unknown.
function FreeDiskBytes(const Folder: string): int64;
// voices/<VoiceId>.pt as a repo path (KokoroVoiceFileName's layout).
function KokoroVoiceRepoPath(const VoiceId: string): string;
// Display parts of a Kokoro voice id: af_heart -> Heart, American, female;
// '' for an accent or gender letter the Kokoro README does not name.
procedure KokoroVoiceDisplay(const VoiceId: string; out Name, Accent,
  Gender: string);
// True when voices/<VoiceId>.pt of Entry's first source is on disk.
function IsVoiceOnDisk(Entry: TWebUICheckpointEntry; const VoiceId: string):
  boolean;
// The "voices" list of a speech entry: id, name, accent, gender, on_disk.
function SpeechVoicesJSON(Entry: TWebUICheckpointEntry): TJSONArray;
// The "limits" of a speech entry: max_text_chars, speed_min, speed_max.
function SpeechLimitsJSON(): TJSONObject;
// True when Node is a JSON number from Low to High, whole when IsWhole.
function IsWebUINumberIn(Node: TJSONData; Low, High: double;
  IsWhole: boolean): boolean;
// True for a catalogue entry the Speak feature loads.
function IsWebUISpeechEntry(Entry: TWebUICheckpointEntry): boolean;
// The "family" values Task accepts, quoted and joined with "or" for a message.
function WebUITaskFamiliesText(const Task: string): string;
// True for a catalogue entry the Music feature loads.
function IsWebUIMusicEntry(Entry: TWebUICheckpointEntry): boolean;
// True for a catalogue entry the Image feature loads.
function IsWebUIImageEntry(Entry: TWebUICheckpointEntry): boolean;
// The family record of an image Family; false when it is not one.
function FindWebUIImageFamily(const Family: string;
  out Info: TWebUIImageFamilyInfo): boolean;
// The side multiple and the native side of an image entry: from the
// checkpoint's configs when on disk, else the family's; read once per disk state.
procedure ImageGeometry(Entry: TWebUICheckpointEntry;
  out Multiple, NativeSide: integer);
function ImageSizeMultiple(Entry: TWebUICheckpointEntry): integer;
// The largest side (a multiple of ImageSizeMultiple) and pixel count a
// request of an image entry may ask.
procedure ImageMaxSize(Entry: TWebUICheckpointEntry;
  out MaxSide, MaxPixels: integer);
// The steps and guidance a request without them runs: the entry's defaults
// (the loader checked their range), else the family's.
function ImageDefaultSteps(Entry: TWebUICheckpointEntry): integer;
function ImageDefaultGuidance(Entry: TWebUICheckpointEntry): double;
// The first size preset, else a square of the family's default side.
procedure ImageDefaultSize(Entry: TWebUICheckpointEntry;
  out Width, Height: integer);
// {"max_prompt_chars", "negative_prompt", ... "seed_max"} of an image entry.
function ImageLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// The entry's "defaults" with steps, guidance, width and height resolved.
function ImageDefaultsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// The entry's defaults.seconds (the loader checked its range), else 10.
function MusicDefaultSeconds(Entry: TWebUICheckpointEntry): double;
// The request of a music entry with nothing set: guidance, top-k, temperature
// from its generation_config.json if valid, else MusicGen's; MusicDefaultSeconds.
function MusicCheckpointRequest(Entry: TWebUICheckpointEntry): TMusicGenRequest;
// {"max_prompt_chars", "seconds_min", ... "seed_max"} for GET /api/checkpoints.
function MusicLimitsJSON(): TJSONObject;
// The entry's "defaults" with seconds, guidance, top_k and temperature resolved.
function MusicDefaultsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// Value rounded to 4 decimals: a single-precision setting as the user typed it.
function WebUISettingNumber(Value: double): double;
// The job error when the loader of Name raised Reason.
function CheckpointLoadFailureText(const Name, Reason: string): string;
// The two-sentence failure text of a download of Entry that raised E while
// FileName was being fetched.
function DownloadFailureText(Entry: TWebUICheckpointEntry;
  const FileName: string; E: Exception): string;
// Every catalogue load, on the compute lane: reserves Id (DELETE gets 409), then
// Slot.EnsureLoaded with Loader, Settings and Kinds; a sentence when not on disk.
function BeginCheckpointLoad(Job: TWebUIJob;
  Catalogue: TWebUICheckpointCatalogue; Slot: TWebUICheckpointSlot;
  const Id: string; Loader: TWebUICheckpointLoader;
  const Settings: TWebUIEngineSettingValues;
  Kinds: TWebUIEngineSettingSet): TWebUILoadedCheckpoint;

implementation

uses
  {$IFDEF UNIX}Unix,{$ENDIF}
  Math;

var
  // Guards the ImageGeometry cache of every entry (HTTP threads read it).
  ImageGeometryLock: TCriticalSection;

const
  csIdChars = ['a'..'z', '0'..'9', '.', '_', '-'];
  csVoiceIdChars = ['a'..'z', '0'..'9', '_'];
  csMaxIdLength = 64;
  csEntryFields: array[0..14] of string = ('id', 'name', 'task', 'family',
    'description', 'recommended', 'size_bytes', 'ram_bytes',
    'ram_bytes_is_lower_bound', 'licence',
    'sources', 'sources_from', 'voices', 'sizes', 'defaults');
  csRootFields: array[0..1] of string = ('version', 'checkpoints');
  csCatalogueVersion = 1;
  // Sizes above 100 TB are typing mistakes.
  csMaxCatalogueBytes = int64(100) * 1000 * 1000 * 1000 * 1000;
  csSourceFields: array[0..6] of string = ('repo', 'revision', 'model_repo',
    'files', 'optional_files', 'weights', 'url_files');

function KokoroVoiceRepoPath(const VoiceId: string): string;
begin
  // KokoroVoiceFileName('/', Id) = '/voices/<id>.pt'.
  Result := StringReplace(Copy(KokoroVoiceFileName('/', VoiceId), 2, MaxInt),
    DirectorySeparator, '/', [rfReplaceAll]);
end;

procedure KokoroVoiceDisplay(const VoiceId: string; out Name, Accent,
  Gender: string);
begin
  Name := UpperCase(Copy(VoiceId, 4, 1)) + Copy(VoiceId, 5, MaxInt);
  Accent := '';
  Gender := '';
  if Length(VoiceId) < 2 then exit;
  case VoiceId[1] of
    'a': Accent := 'American';
    'b': Accent := 'British';
  end;
  case VoiceId[2] of
    'f': Gender := 'female';
    'm': Gender := 'male';
  end;
end;

function IsVoiceOnDisk(Entry: TWebUICheckpointEntry; const VoiceId: string):
  boolean;
begin
  Result := (Length(Entry.Sources) > 0) and
    FileExists(HubLocalPath(Entry.Sources[0].RepoId,
    KokoroVoiceRepoPath(VoiceId), Entry.Sources[0].Revision));
end;

function SpeechLimitsJSON(): TJSONObject;
begin
  Result := TJSONObject.Create(['max_text_chars', csWebUISpeechMaxTextChars,
    'speed_min', csWebUISpeechMinSpeed, 'speed_max', csWebUISpeechMaxSpeed]);
end;

function IsWebUINumberIn(Node: TJSONData; Low, High: double;
  IsWhole: boolean): boolean;
begin
  Result := (Node is TJSONNumber) and (Node.AsFloat >= Low) and
    (Node.AsFloat <= High) and ((not IsWhole) or (Frac(Node.AsFloat) = 0));
end;

const
  // The "family" values of each task: the loaders of the four features.
  csWebUITaskFamilies: array[0..4, 0..1] of string = (
    ('chat', csWebUIChatFamily), ('speech', csWebUISpeechFamily),
    ('music', csWebUIMusicFamily), ('image', csWebUIStableDiffusionFamily),
    ('image', csWebUIQwenImageFamily));

function WebUITaskFamiliesText(const Task: string): string;
var
  FamilyPos: integer;
begin
  Result := '';
  for FamilyPos := 0 to High(csWebUITaskFamilies) do
    if csWebUITaskFamilies[FamilyPos, 0] = Task then
    begin
      if Result <> '' then Result := Result + ' or ';
      Result := Result + '"' + csWebUITaskFamilies[FamilyPos, 1] + '"';
    end;
end;

// True when Family is one of the "family" values of Task.
function IsWebUITaskFamily(const Task, Family: string): boolean;
var
  FamilyPos: integer;
begin
  for FamilyPos := 0 to High(csWebUITaskFamilies) do
    if (csWebUITaskFamilies[FamilyPos, 0] = Task) and
      (csWebUITaskFamilies[FamilyPos, 1] = Family) then Exit(true);
  Result := false;
end;

function IsWebUISpeechEntry(Entry: TWebUICheckpointEntry): boolean;
begin
  Result := (Entry <> nil) and (Entry.Task = 'speech') and
    (Entry.Family = csWebUISpeechFamily);
end;

function IsWebUIMusicEntry(Entry: TWebUICheckpointEntry): boolean;
begin
  Result := (Entry <> nil) and (Entry.Task = 'music') and
    (Entry.Family = csWebUIMusicFamily);
end;

function MusicDefaultSeconds(Entry: TWebUICheckpointEntry): double;
var
  Node: TJSONData;
begin
  Result := csWebUIMusicDefaultSeconds;
  if Entry.Defaults = nil then exit;
  Node := Entry.Defaults.Find('seconds');
  if Node is TJSONNumber then Result := Node.AsFloat;
end;

function MusicCheckpointRequest(Entry: TWebUICheckpointEntry): TMusicGenRequest;
var
  Recipe: TMusicGenRequest;
begin
  Recipe := CheckpointMusicGenRequest(Default(TGenerationDefaults));
  Result := CheckpointMusicGenRequest(ReadGenerationDefaultsFromDir(
    Entry.SnapshotDir(0)));
  // A generation_config.json value outside the limits gives way to the recipe.
  if not ((Result.GuidanceScale >= csWebUIMusicMinGuidance) and
    (Result.GuidanceScale <= csWebUIMusicMaxGuidance)) then
    Result.GuidanceScale := Recipe.GuidanceScale;
  if (Result.TopK < csWebUIMusicMinTopK) or (Result.TopK > csWebUIMusicMaxTopK)
  then
    Result.TopK := Recipe.TopK;
  if not ((Result.Temperature >= csWebUIMusicMinTemperature) and
    (Result.Temperature <= csWebUIMusicMaxTemperature)) then
    Result.Temperature := Recipe.Temperature;
  Result.Seconds := MusicDefaultSeconds(Entry);
end;

function WebUISettingNumber(Value: double): double;
begin
  Result := Round(Value * 10000) / 10000;
end;

function MusicLimitsJSON(): TJSONObject;
begin
  Result := TJSONObject.Create([
    'max_prompt_chars', csWebUIMusicMaxPromptChars,
    'seconds_min', csWebUIMusicMinSeconds,
    'seconds_max', csWebUIMusicMaxSeconds,
    'guidance_min', csWebUIMusicMinGuidance,
    'guidance_max', csWebUIMusicMaxGuidance,
    'top_k_min', csWebUIMusicMinTopK,
    'top_k_max', csWebUIMusicMaxTopK,
    'temperature_min', csWebUIMusicMinTemperature,
    'temperature_max', csWebUIMusicMaxTemperature,
    'seed_max', csWebUIMaxSeed]);
end;

const
  // Steps and guidance: the defaults of examples/StableDiffusion and
  // examples/QwenImage; Qwen-Image's README: "--steps 1 fails".
  // Native sides: Stable Diffusion 1.x's 512 (2.x's 768 comes from its UNet
  // config on disk); Qwen-Image's README: the default 1024x1024.
  csWebUIImageFamilies: array[0..1] of TWebUIImageFamilyInfo = (
    (Family: csWebUIStableDiffusionFamily; SizeMultiple: 8; MinSteps: 1;
     DefaultSteps: 25; DefaultGuidance: 7.5; IsNegativeGuided: true;
     IsGuidanceTwoPasses: false; NativeSide: 512; MaxSideScale: 2; MaxPixelScale: 2),
    (Family: csWebUIQwenImageFamily;
     SizeMultiple: csQwenImage21ImageSideMultiple; MinSteps: 2;
     DefaultSteps: 18; DefaultGuidance: 1.0; IsNegativeGuided: true;
     IsGuidanceTwoPasses: true; NativeSide: 1024; MaxSideScale: 2; MaxPixelScale: 2));
  // A square of this side when an entry has no size presets.
  csWebUIImageDefaultSide = 512;

function FindWebUIImageFamily(const Family: string;
  out Info: TWebUIImageFamilyInfo): boolean;
var
  FamilyPos: integer;
begin
  Info := Default(TWebUIImageFamilyInfo);
  for FamilyPos := 0 to High(csWebUIImageFamilies) do
    if csWebUIImageFamilies[FamilyPos].Family = Family then
    begin
      Info := csWebUIImageFamilies[FamilyPos];
      Exit(true);
    end;
  Result := false;
end;

function IsWebUIImageEntry(Entry: TWebUICheckpointEntry): boolean;
var
  Info: TWebUIImageFamilyInfo;
begin
  Result := (Entry <> nil) and (Entry.Task = 'image') and
    FindWebUIImageFamily(Entry.Family, Info);
end;

procedure ImageGeometry(Entry: TWebUICheckpointEntry;
  out Multiple, NativeSide: integer);
var
  Info: TWebUIImageFamilyInfo;
  BytesOnDisk, Stamp: int64;
  Pipeline: TStableDiffusionPipeline;
begin
  FindWebUIImageFamily(Entry.Family, Info);
  Stamp := -1;
  if Entry.DiskState(nil, BytesOnDisk) = wdsOnDisk then Stamp := BytesOnDisk;
  ImageGeometryLock.Enter;
  try
    if Entry.ImageGeometryStamp <> Stamp then
    begin
      Entry.ImageMultiple := Info.SizeMultiple;
      Entry.ImageNativeSide := Info.NativeSide;
      if (Entry.Family = csWebUIStableDiffusionFamily) and (Stamp >= 0) then
      try
        // The constructor reads the JSON configs only.
        Pipeline := TStableDiffusionPipeline.Create(Entry.SnapshotDir(0));
        try
          if Pipeline.VaeScaleFactor > 0 then
            Entry.ImageMultiple := Pipeline.VaeScaleFactor;
          if Pipeline.DefaultImageSize > 0 then
            Entry.ImageNativeSide := Pipeline.DefaultImageSize;
        finally
          Pipeline.Free;
        end;
      except
        on E: Exception do ; // the load reports a damaged checkpoint
      end;
      Entry.ImageGeometryStamp := Stamp;
    end;
    Multiple := Entry.ImageMultiple;
    NativeSide := Entry.ImageNativeSide;
  finally
    ImageGeometryLock.Leave;
  end;
end;

function ImageSizeMultiple(Entry: TWebUICheckpointEntry): integer;
var
  NativeSide: integer;
begin
  ImageGeometry(Entry, Result, NativeSide);
end;

procedure ImageMaxSize(Entry: TWebUICheckpointEntry;
  out MaxSide, MaxPixels: integer);
var
  Info: TWebUIImageFamilyInfo;
  Multiple, NativeSide: integer;
begin
  FindWebUIImageFamily(Entry.Family, Info);
  ImageGeometry(Entry, Multiple, NativeSide);
  MaxSide := Max(Multiple, NativeSide * Info.MaxSideScale div Multiple *
    Multiple);
  MaxPixels := NativeSide * NativeSide * Info.MaxPixelScale;
end;

function ImageDefaultSteps(Entry: TWebUICheckpointEntry): integer;
var
  Info: TWebUIImageFamilyInfo;
begin
  FindWebUIImageFamily(Entry.Family, Info);
  Result := Info.DefaultSteps;
  if Entry.Defaults <> nil then Result := Entry.Defaults.Get('steps', Result);
end;

function ImageDefaultGuidance(Entry: TWebUICheckpointEntry): double;
var
  Info: TWebUIImageFamilyInfo;
  Node: TJSONData;
begin
  FindWebUIImageFamily(Entry.Family, Info);
  Result := Info.DefaultGuidance;
  if Entry.Defaults = nil then exit;
  Node := Entry.Defaults.Find('guidance');
  if Node is TJSONNumber then Result := Node.AsFloat;
end;

procedure ImageDefaultSize(Entry: TWebUICheckpointEntry;
  out Width, Height: integer);
begin
  Width := csWebUIImageDefaultSide;
  Height := csWebUIImageDefaultSide;
  if (Entry.Sizes = nil) or (Entry.Sizes.Count = 0) then exit;
  Width := Entry.Sizes.Objects[0].Get('width', Width);
  Height := Entry.Sizes.Objects[0].Get('height', Height);
end;

function ImageLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
var
  Info: TWebUIImageFamilyInfo;
  Multiple, MaxSide, MaxPixels: integer;
begin
  FindWebUIImageFamily(Entry.Family, Info);
  Multiple := ImageSizeMultiple(Entry);
  ImageMaxSize(Entry, MaxSide, MaxPixels);
  Result := TJSONObject.Create([
    'max_prompt_chars', csWebUIImageMaxPromptChars,
    'negative_prompt', true,
    'negative_prompt_needs_guidance', Info.IsNegativeGuided,
    'size_multiple', Multiple,
    'side_min', Multiple,
    'side_max', MaxSide,
    'pixels_max', MaxPixels,
    'steps_min', Info.MinSteps,
    'steps_max', csWebUIImageMaxSteps,
    'guidance_min', csWebUIImageMinGuidance,
    'guidance_max', csWebUIImageMaxGuidance,
    'guidance_doubles_step_time', Info.IsGuidanceTwoPasses,
    'seed_max', csWebUIMaxSeed]);
end;

function ImageDefaultsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
var
  Width, Height: integer;
  Defaults: TJSONObject;

  procedure SetValue(const Name: string; Value: TJSONData);
  begin
    Defaults.Delete(Name);
    Defaults.Add(Name, Value);
  end;

begin
  if Entry.Defaults <> nil then Defaults := TJSONObject(Entry.Defaults.Clone)
  else Defaults := TJSONObject.Create();
  Result := Defaults;
  ImageDefaultSize(Entry, Width, Height);
  SetValue('steps', TJSONIntegerNumber.Create(ImageDefaultSteps(Entry)));
  SetValue('guidance', TJSONFloatNumber.Create(
    WebUISettingNumber(ImageDefaultGuidance(Entry))));
  SetValue('width', TJSONIntegerNumber.Create(Width));
  SetValue('height', TJSONIntegerNumber.Create(Height));
end;

function MusicDefaultsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
var
  Request: TMusicGenRequest;
  Defaults: TJSONObject;

  procedure SetValue(const Name: string; Value: TJSONData);
  begin
    Defaults.Delete(Name);
    Defaults.Add(Name, Value);
  end;

begin
  Request := MusicCheckpointRequest(Entry);
  if Entry.Defaults <> nil then Defaults := TJSONObject(Entry.Defaults.Clone)
  else Defaults := TJSONObject.Create();
  SetValue('seconds', TJSONFloatNumber.Create(WebUISettingNumber(Request.Seconds)));
  SetValue('guidance', TJSONFloatNumber.Create(
    WebUISettingNumber(Request.GuidanceScale)));
  SetValue('top_k', TJSONIntegerNumber.Create(Request.TopK));
  SetValue('temperature', TJSONFloatNumber.Create(
    WebUISettingNumber(Request.Temperature)));
  Result := Defaults;
end;

function SpeechVoicesJSON(Entry: TWebUICheckpointEntry): TJSONArray;
var
  VoicePos: integer;
  VoiceId, VoiceName, Accent, Gender: string;
begin
  Result := TJSONArray.Create();
  for VoicePos := 0 to High(Entry.VoiceIds) do
  begin
    VoiceId := Entry.VoiceIds[VoicePos];
    KokoroVoiceDisplay(VoiceId, VoiceName, Accent, Gender);
    Result.Add(TJSONObject.Create(['id', VoiceId, 'name', VoiceName,
      'accent', Accent, 'gender', Gender,
      'on_disk', IsVoiceOnDisk(Entry, VoiceId)]));
  end;
end;

function CheckpointLoadFailureText(const Name, Reason: string): string;
begin
  Result := Format('%s could not be loaded (%s). If its files are damaged,' +
    ' delete it on the Models screen and download it again.', [Name, Reason]);
end;

function TestHubURL(const Endpoint, URL: string): string;
var
  SchemeEnd: integer;
begin
  SchemeEnd := Pos('://', URL);
  Result := Endpoint + '/__url/' + Copy(URL, SchemeEnd + 3, MaxInt);
end;

function AppendString(const Items: TStringArray; const Item: string):
  TStringArray;
var
  ItemPos: integer;
begin
  Result := nil;
  SetLength(Result, Length(Items) + 1);
  for ItemPos := 0 to High(Items) do Result[ItemPos] := Items[ItemPos];
  Result[High(Result)] := Item;
end;

function ContainsString(const Items: TStringArray; const Item: string): boolean;
var
  ItemPos: integer;
begin
  for ItemPos := 0 to High(Items) do
    if Items[ItemPos] = Item then Exit(true);
  Result := false;
end;

function IsSymbolicLink(const Path: string): boolean;
var
  PathAttr: longint;
begin
  PathAttr := FileGetAttr(Path);
  Result := (PathAttr <> -1) and ((PathAttr and faSymLink) <> 0);
end;

function IsSafeCheckpointPath(const Root, Path: string;
  out ProblemPath: string): boolean;
var
  RootPrefix, Folder: string;
begin
  ProblemPath := Path;
  RootPrefix := IncludeTrailingPathDelimiter(ExpandFileName(Root));
  Result := (Length(Path) > Length(RootPrefix)) and
    (Copy(ExpandFileName(Path), 1, Length(RootPrefix)) = RootPrefix) and
    (ExpandFileName(Path) = Path);
  if not Result then exit;
  ProblemPath := '';
  Folder := ExcludeTrailingPathDelimiter(ExtractFileDir(Path));
  while Length(Folder) >= Length(RootPrefix) do
  begin
    if IsSymbolicLink(Folder) then
    begin
      ProblemPath := Folder;
      Exit(false);
    end;
    Folder := ExcludeTrailingPathDelimiter(ExtractFileDir(Folder));
  end;
end;

function FolderByteCount(const Folder: string): int64;
var
  Info: TSearchRec;
  Prefix: string;
begin
  Result := 0;
  Prefix := IncludeTrailingPathDelimiter(Folder);
  if FindFirst(Prefix + '*', faAnyFile or faSymLink, Info) <> 0 then exit;
  try
    repeat
      if (Info.Name = '.') or (Info.Name = '..') then continue;
      if (Info.Attr and faSymLink) <> 0 then continue;
      if (Info.Attr and faDirectory) <> 0 then
        Inc(Result, FolderByteCount(Prefix + Info.Name))
      else
        Inc(Result, Info.Size);
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
  end;
end;

function FreeDiskBytes(const Folder: string): int64;
var
  ExistingFolder: string;
  {$IFDEF UNIX}
  Info: TStatfs;
  {$ENDIF}
begin
  Result := -1;
  ExistingFolder := ExcludeTrailingPathDelimiter(ExpandFileName(Folder));
  while (ExistingFolder <> '') and not DirectoryExists(ExistingFolder) do
  begin
    if ExtractFileDir(ExistingFolder) = ExistingFolder then break;
    ExistingFolder := ExtractFileDir(ExistingFolder);
  end;
  {$IFDEF UNIX}
  if fpStatFS(PChar(ExistingFolder), @Info) = 0 then
    Result := int64(Info.bavail) * int64(Info.bsize);
  {$ENDIF}
  {$IFDEF MSWINDOWS}
  // DiskFree takes a drive number (1 = A:); a UNC path stays -1.
  if (Length(ExistingFolder) >= 2) and (ExistingFolder[2] = ':') then
    Result := DiskFree(Ord(UpCase(ExistingFolder[1])) - Ord('A') + 1);
  {$ENDIF}
end;

// Removes Folder and its parents while they are empty, stopping at Root and
// at any folder listed in KeptFolders.
procedure RemoveEmptyFolders(const Root, Folder: string; KeptFolders: TStrings);
var
  RootPrefix, CurrentFolder: string;
begin
  RootPrefix := IncludeTrailingPathDelimiter(ExpandFileName(Root));
  CurrentFolder := ExcludeTrailingPathDelimiter(Folder);
  while (Length(CurrentFolder) > Length(RootPrefix)) and
    (Copy(CurrentFolder, 1, Length(RootPrefix)) = RootPrefix) and
    (KeptFolders.IndexOf(CurrentFolder) < 0) and RemoveDir(CurrentFolder) do
    CurrentFolder := ExcludeTrailingPathDelimiter(ExtractFileDir(CurrentFolder));
end;

// "a, b or c".
function JoinWithOr(const Names: TStringArray): string;
var
  NamePos: integer;
begin
  Result := '';
  for NamePos := 0 to High(Names) do
  begin
    if NamePos = High(Names) then
    begin
      if NamePos > 0 then Result := Result + ' or ';
    end
    else if NamePos > 0 then Result := Result + ', ';
    Result := Result + Names[NamePos];
  end;
end;

function DownloadFailureText(Entry: TWebUICheckpointEntry;
  const FileName: string; E: Exception): string;
var
  Status: integer;
  FileText: string;
begin
  Status := HubStatusNotHttp;
  if E is EHubError then Status := EHubError(E).Status;
  FileText := FileName;
  if FileText = '' then FileText := 'a file';
  if E is EHubNoWeights then
    FileText := JoinWithOr(EHubNoWeights(E).TriedNames);
  if (E is EHubDiskError) or (E is EStreamError) or (E is EInOutError) then
    Result := Format('The download of %s stopped because %s could not be' +
      ' written in %s. Free some disk space, then press Continue download.',
      [Entry.Name, FileText, ExcludeTrailingPathDelimiter(HubGetCacheDir)])
  else if Status = 404 then
    Result := Format('The download of %s stopped because the download server' +
      ' has no file %s. The model list of this program may be out of date;' +
      ' choose another model on the Models screen.', [Entry.Name, FileText])
  else if (Status = 401) or (Status = 403) then
    Result := Format('The download server refused the file %s of %s.' +
      ' This model may need a Hugging Face token: set HF_TOKEN, start the' +
      ' program again, then press Download.', [FileText, Entry.Name])
  else if Status >= 500 then
    Result := Format('The download server had a problem (it could not send' +
      ' %s of %s). Wait a few minutes, then press Continue download.',
      [FileText, Entry.Name])
  else if Status = HubStatusConnection then
    Result := Format('The download of %s stopped because the connection to' +
      ' the download server failed. Check the internet connection, then press' +
      ' Continue download.', [Entry.Name])
  else if Status > 0 then
    Result := Format('The download server had a problem (it did not send %s' +
      ' of %s). Press Download to try again.', [FileText, Entry.Name])
  else
    Result := Format('The download of %s stopped (%s). Press Download to' +
      ' try again.', [Entry.Name, E.Message]);
end;

// True when Node is a JSON integer from Low to High.
function IsWholeNumberIn(Node: TJSONData; Low, High: int64): boolean;
begin
  Result := (Node is TJSONIntegerNumber) or (Node is TJSONInt64Number);
  if Result then
    Result := (Node.AsInt64 >= Low) and (Node.AsInt64 <= High);
end;

{ TWebUICheckpointEntry }

constructor TWebUICheckpointEntry.Create;
begin
  inherited Create;
  ImageGeometryStamp := -2;
end;

destructor TWebUICheckpointEntry.Destroy;
begin
  Sizes.Free;
  Defaults.Free;
  inherited Destroy;
end;

function TWebUICheckpointEntry.Items(): TWebUICheckpointItems;
var
  SourcePos, NamePos, ItemCount: integer;
  Source: TWebUICheckpointSource;
  RequiredNames, OptionalNames: TStringArray;
  ItemList: TWebUICheckpointItems;

  function AddItem(Kind: TWebUICheckpointItemKind): integer;
  begin
    if ItemCount >= Length(ItemList) then SetLength(ItemList, ItemCount * 2 + 8);
    ItemList[ItemCount] := Default(TWebUICheckpointItem);
    ItemList[ItemCount].Kind := Kind;
    ItemList[ItemCount].SourcePos := SourcePos;
    Result := ItemCount;
    Inc(ItemCount);
  end;

  procedure AddWeights(const Layouts: array of string);
  var
    ItemPos, LayoutPos: integer;
  begin
    ItemPos := AddItem(wciWeights);
    SetLength(ItemList[ItemPos].Layouts, Length(Layouts));
    for LayoutPos := 0 to High(Layouts) do
      ItemList[ItemPos].Layouts[LayoutPos] := Layouts[LayoutPos];
  end;

var
  ItemPos: integer;
begin
  ItemList := nil;
  ItemCount := 0;
  for SourcePos := 0 to High(Sources) do
  begin
    Source := Sources[SourcePos];
    RequiredNames := nil;
    if Source.IsModelRepo then
      RequiredNames := AppendString(RequiredNames, HubConfigFileName);
    for NamePos := 0 to High(Source.FileNames) do
      if not ContainsString(RequiredNames, Source.FileNames[NamePos]) then
        RequiredNames := AppendString(RequiredNames, Source.FileNames[NamePos]);
    // AddItem may move ItemList: take the position first.
    for NamePos := 0 to High(RequiredNames) do
    begin
      ItemPos := AddItem(wciRequired);
      ItemList[ItemPos].FileName := RequiredNames[NamePos];
    end;
    for NamePos := 0 to High(Source.UrlFiles) do
    begin
      ItemPos := AddItem(wciUrl);
      ItemList[ItemPos].FileName := Source.UrlFiles[NamePos].FileName;
      ItemList[ItemPos].URL := Source.UrlFiles[NamePos].URL;
    end;
    if Source.IsModelRepo then AddWeights(HubModelWeightLayouts);
    for NamePos := 0 to High(Source.WeightStems) do
      AddWeights([Source.WeightStems[NamePos] + '.safetensors.index.json',
        Source.WeightStems[NamePos] + '.safetensors']);
    OptionalNames := nil;
    if Source.IsModelRepo then
      OptionalNames := AppendString(OptionalNames, HubTokenizerJsonFileName);
    for NamePos := 0 to High(Source.OptionalFileNames) do
      OptionalNames := AppendString(OptionalNames,
        Source.OptionalFileNames[NamePos]);
    for NamePos := 0 to High(OptionalNames) do
      if not ContainsString(RequiredNames, OptionalNames[NamePos]) and
        not ContainsString(Copy(OptionalNames, 0, NamePos),
        OptionalNames[NamePos]) then
      begin
        ItemPos := AddItem(wciOptional);
        ItemList[ItemPos].FileName := OptionalNames[NamePos];
      end;
  end;
  SetLength(ItemList, ItemCount);
  Result := ItemList;
end;

function TWebUICheckpointEntry.SnapshotDir(SourcePos: integer): string;
begin
  Result := ExtractFileDir(HubLocalPath(Sources[SourcePos].RepoId,
    HubConfigFileName, Sources[SourcePos].Revision));
end;

function TWebUICheckpointEntry.ItemPath(const Item: TWebUICheckpointItem): string;
begin
  Result := HubLocalPath(Sources[Item.SourcePos].RepoId, Item.FileName,
    Sources[Item.SourcePos].Revision);
end;

// Adds a weights group's files to Files: every layout's (OnlyExisting false) or
// the present ones; true when one layout is complete. Reads each index once.
function AddWeightGroupFiles(const Source: TWebUICheckpointSource;
  const Layouts: TStringArray; OnlyExisting: boolean; Files: TStrings): boolean;
var
  LayoutPos, FilePos: integer;
  LayoutFiles: TStringArray;
  IsLayoutComplete: boolean;
  FileLocalPath: string;
begin
  Result := false;
  for LayoutPos := 0 to High(Layouts) do
  begin
    LayoutFiles := HubLocalLayoutFiles(Source.RepoId, Layouts[LayoutPos],
      IsLayoutComplete, Source.Revision);
    if IsLayoutComplete then Result := true;
    for FilePos := 0 to High(LayoutFiles) do
    begin
      FileLocalPath := HubLocalPath(Source.RepoId, LayoutFiles[FilePos],
        Source.Revision);
      if (not OnlyExisting) or FileExists(FileLocalPath) then
        Files.Add(FileLocalPath);
    end;
  end;
end;

function TWebUICheckpointEntry.DiskState(PresentFiles: TStrings;
  out BytesOnDisk: int64): TWebUIDiskState;
var
  ItemList: TWebUICheckpointItems;
  ItemPos, FilePos: integer;
  Found: TStringList;
  IsComplete: boolean;
begin
  ItemList := Items();
  IsComplete := true;
  Found := TStringList.Create;
  try
    Found.Sorted := true;
    Found.Duplicates := dupIgnore;
    for ItemPos := 0 to High(ItemList) do
    begin
      if ItemList[ItemPos].Kind = wciWeights then
      begin
        if not AddWeightGroupFiles(Sources[ItemList[ItemPos].SourcePos],
          ItemList[ItemPos].Layouts, true, Found) then IsComplete := false;
      end
      else if FileExists(ItemPath(ItemList[ItemPos])) then
        Found.Add(ItemPath(ItemList[ItemPos]))
      else if ItemList[ItemPos].Kind <> wciOptional then
        IsComplete := false;
    end;
    BytesOnDisk := 0;
    for FilePos := 0 to Found.Count - 1 do
      Inc(BytesOnDisk, Max(0, HubLocalFileSize(Found[FilePos])));
    if PresentFiles <> nil then PresentFiles.AddStrings(Found);
    if IsComplete then Result := wdsOnDisk
    else if Found.Count > 0 then Result := wdsPartial
    else Result := wdsMissing;
  finally
    Found.Free;
  end;
end;

function TWebUICheckpointEntry.HasVoice(const VoiceId: string): boolean;
begin
  Result := ContainsString(VoiceIds, VoiceId);
end;

procedure TWebUICheckpointEntry.AddPossibleFiles(Files: TStrings);
var
  ItemList: TWebUICheckpointItems;
  ItemPos: integer;
begin
  ItemList := Items();
  for ItemPos := 0 to High(ItemList) do
    if ItemList[ItemPos].Kind = wciWeights then
      AddWeightGroupFiles(Sources[ItemList[ItemPos].SourcePos],
        ItemList[ItemPos].Layouts, false, Files)
    else
      Files.Add(ItemPath(ItemList[ItemPos]));
end;

{ TWebUICheckpointCatalogue }

constructor TWebUICheckpointCatalogue.Create;
begin
  inherited Create;
  FEntries := TFPList.Create;
  FFilesLock := TCriticalSection.Create;
  FReservedIds := TStringList.Create;
end;

destructor TWebUICheckpointCatalogue.Destroy;
begin
  ClearEntries(FEntries);
  FEntries.Free;
  FReservedIds.Free;
  FFilesLock.Free;
  inherited Destroy;
end;

procedure TWebUICheckpointCatalogue.ClearEntries(Entries: TFPList);
var
  EntryPos: integer;
begin
  for EntryPos := 0 to Entries.Count - 1 do
    TWebUICheckpointEntry(Entries[EntryPos]).Free;
  Entries.Clear;
end;

function TWebUICheckpointCatalogue.Count(): integer;
begin
  Result := FEntries.Count;
end;

function TWebUICheckpointCatalogue.EntryAt(EntryPos: integer): TWebUICheckpointEntry;
begin
  Result := TWebUICheckpointEntry(FEntries[EntryPos]);
end;

function TWebUICheckpointCatalogue.FindById(const Id: string): TWebUICheckpointEntry;
var
  EntryPos: integer;
begin
  for EntryPos := 0 to FEntries.Count - 1 do
    if EntryAt(EntryPos).Id = Id then Exit(EntryAt(EntryPos));
  Result := nil;
end;

function TWebUICheckpointCatalogue.Recommended(const Task: string):
  TWebUICheckpointEntry;
var
  EntryPos: integer;
begin
  for EntryPos := 0 to FEntries.Count - 1 do
    if (EntryAt(EntryPos).Task = Task) and EntryAt(EntryPos).IsRecommended then
      Exit(EntryAt(EntryPos));
  Result := nil;
end;

procedure TWebUICheckpointCatalogue.LoadFromFile(const FileName: string);
var
  Lines: TStringList;
begin
  Lines := TStringList.Create;
  try
    try
      Lines.LoadFromFile(FileName);
    except
      on E: Exception do
        raise EWebUICatalogueError.Create('Cannot read the model list ' +
          FileName + ' (' + E.Message + '). Check the file, or pass another' +
          ' with --catalogue.');
    end;
    LoadFromJSONText(Lines.Text, FileName);
    FFileName := FileName;
  finally
    Lines.Free;
  end;
end;

procedure TWebUICheckpointCatalogue.LoadFromJSONText(const Text,
  SourceName: string);
var
  Root: TJSONData;
  EntryList: TJSONArray;
  NewEntries: TFPList;
  EntryPos: integer;
  EntryObject: TJSONObject;
  Entry: TWebUICheckpointEntry;
  ContextText: string;

  procedure Fail(const What: string);
  begin
    raise EWebUICatalogueError.Create(SourceName + ': ' + ContextText + What +
      ' Fix the file, or pass another with --catalogue.');
  end;

  procedure CheckKnownFields(Obj: TJSONObject; const Known: array of string;
    const Where: string);
  var
    FieldPos, KnownPos: integer;
    IsKnown: boolean;
  begin
    for FieldPos := 0 to Obj.Count - 1 do
    begin
      IsKnown := false;
      for KnownPos := 0 to High(Known) do
        if Obj.Names[FieldPos] = Known[KnownPos] then IsKnown := true;
      if not IsKnown then
        Fail(Format('%sfield "%s" is not known.', [Where, Obj.Names[FieldPos]]));
    end;
  end;

  function NeedString(Obj: TJSONObject; const Field, Where: string;
    IsRequired: boolean): string;
  var
    Node: TJSONData;
  begin
    Result := '';
    Node := Obj.Find(Field);
    if Node = nil then
    begin
      if IsRequired then Fail(Format('%sfield "%s" is missing.', [Where, Field]));
      exit;
    end;
    if Node.JSONType <> jtString then
      Fail(Format('%sfield "%s" must be a text.', [Where, Field]));
    Result := Node.AsString;
    if IsRequired and (Trim(Result) = '') then
      Fail(Format('%sfield "%s" is empty.', [Where, Field]));
  end;

  function NeedBoolean(Obj: TJSONObject; const Field, Where: string): boolean;
  var
    Node: TJSONData;
  begin
    Result := false;
    Node := Obj.Find(Field);
    if Node = nil then exit;
    if Node.JSONType <> jtBoolean then
      Fail(Format('%sfield "%s" must be true or false.', [Where, Field]));
    Result := Node.AsBoolean;
  end;

  function NeedBytes(Obj: TJSONObject; const Field: string;
    IsRequired: boolean): int64;
  var
    Node: TJSONData;
  begin
    Result := 0;
    Node := Obj.Find(Field);
    if Node = nil then
    begin
      if IsRequired then Fail(Format('field "%s" is missing.', [Field]));
      exit;
    end;
    if not IsWholeNumberIn(Node, 1, csMaxCatalogueBytes) then
      Fail(Format('field "%s" must be a whole number of bytes from 1 to' +
        ' 100 TB.', [Field]));
    Result := Node.AsInt64;
  end;

  // Refuses a file name a source lists twice (files, optional_files, weights,
  // url_files, voices; config.json and the weights layouts of model_repo).
  procedure CheckDuplicateTargets(const Source: TWebUICheckpointSource;
    SourcePos: integer);
  var
    Targets: TStringList;
    NamePos: integer;

    procedure AddTarget(const FileName: string);
    begin
      if Targets.IndexOf(FileName) >= 0 then
        Fail(Format('sources item %d lists the file "%s" twice.',
          [SourcePos + 1, FileName]));
      Targets.Add(FileName);
    end;

  begin
    Targets := TStringList.Create;
    try
      if Source.IsModelRepo then
      begin
        AddTarget(HubConfigFileName);
        for NamePos := 0 to High(HubModelWeightLayouts) do
          AddTarget(HubModelWeightLayouts[NamePos]);
      end;
      for NamePos := 0 to High(Source.FileNames) do
        AddTarget(Source.FileNames[NamePos]);
      for NamePos := 0 to High(Source.OptionalFileNames) do
        AddTarget(Source.OptionalFileNames[NamePos]);
      for NamePos := 0 to High(Source.WeightStems) do
      begin
        AddTarget(Source.WeightStems[NamePos] + '.safetensors.index.json');
        AddTarget(Source.WeightStems[NamePos] + '.safetensors');
      end;
      for NamePos := 0 to High(Source.UrlFiles) do
        AddTarget(Source.UrlFiles[NamePos].FileName);
    finally
      Targets.Free;
    end;
  end;

  // A list of repo paths (each checked with HubLocalPath).
  function NeedPathList(Obj: TJSONObject; const Field, Where, RepoId,
    Revision: string): TStringArray;
  var
    Node: TJSONData;
    ItemPos: integer;
  begin
    Result := nil;
    Node := Obj.Find(Field);
    if Node = nil then exit;
    if Node.JSONType <> jtArray then
      Fail(Format('%sfield "%s" must be a list of file names.', [Where, Field]));
    SetLength(Result, Node.Count);
    for ItemPos := 0 to Node.Count - 1 do
    begin
      if Node.Items[ItemPos].JSONType <> jtString then
        Fail(Format('%sfield "%s", item %d must be a file name.',
          [Where, Field, ItemPos + 1]));
      Result[ItemPos] := Node.Items[ItemPos].AsString;
      try
        HubLocalPath(RepoId, Result[ItemPos], Revision);
      except
        on E: EHubError do
          Fail(Format('%sfield "%s", item %d: "%s" is not a usable file name.',
            [Where, Field, ItemPos + 1, Result[ItemPos]]));
      end;
    end;
  end;

  procedure ReadSources(Obj: TJSONObject);
  var
    Node, SourceList: TJSONData;
    SourceObject, UrlObject: TJSONObject;
    SourcePos, UrlPos: integer;
    Where: string;
    Source: TWebUICheckpointSource;
  begin
    SourceList := Obj.Find('sources');
    if not (SourceList is TJSONArray) or (SourceList.Count = 0) then
      Fail('field "sources" must be a list with at least one repository.');
    SetLength(Entry.Sources, SourceList.Count);
    for SourcePos := 0 to SourceList.Count - 1 do
    begin
      Where := Format('sources item %d, ', [SourcePos + 1]);
      if not (SourceList.Items[SourcePos] is TJSONObject) then
        Fail(Where + 'must be an object.');
      SourceObject := TJSONObject(SourceList.Items[SourcePos]);
      CheckKnownFields(SourceObject, csSourceFields, Where);
      Source := Default(TWebUICheckpointSource);
      Source.RepoId := NeedString(SourceObject, 'repo', Where, true);
      Source.Revision := NeedString(SourceObject, 'revision', Where, false);
      if Source.Revision = '' then Source.Revision := 'main';
      try
        HubLocalPath(Source.RepoId, HubConfigFileName, Source.Revision);
      except
        on E: EHubError do
          Fail(Where + 'field "repo" or "revision" is not a usable name.');
      end;
      Source.IsModelRepo := NeedBoolean(SourceObject, 'model_repo', Where);
      Source.FileNames := NeedPathList(SourceObject, 'files', Where,
        Source.RepoId, Source.Revision);
      Source.OptionalFileNames := NeedPathList(SourceObject, 'optional_files',
        Where, Source.RepoId, Source.Revision);
      Source.WeightStems := NeedPathList(SourceObject, 'weights', Where,
        Source.RepoId, Source.Revision);
      Node := SourceObject.Find('url_files');
      if Node <> nil then
      begin
        if Node.JSONType <> jtArray then
          Fail(Where + 'field "url_files" must be a list of {"url", "file"}.');
        SetLength(Source.UrlFiles, Node.Count);
        for UrlPos := 0 to Node.Count - 1 do
        begin
          if not (Node.Items[UrlPos] is TJSONObject) then
            Fail(Format('%sfield "url_files", item %d must be {"url", "file"}.',
              [Where, UrlPos + 1]));
          UrlObject := TJSONObject(Node.Items[UrlPos]);
          Source.UrlFiles[UrlPos].URL := NeedString(UrlObject, 'url',
            Where + Format('url_files item %d, ', [UrlPos + 1]), true);
          if not HubIsHttpsURL(Source.UrlFiles[UrlPos].URL) then
            Fail(Format('%sfield "url_files", item %d: the url must start with' +
              ' https://.', [Where, UrlPos + 1]));
          Source.UrlFiles[UrlPos].FileName := NeedString(UrlObject, 'file',
            Where + Format('url_files item %d, ', [UrlPos + 1]), true);
          try
            HubLocalPath(Source.RepoId, Source.UrlFiles[UrlPos].FileName,
              Source.Revision);
          except
            on E: EHubError do
              Fail(Format('%sfield "url_files", item %d: "%s" is not a usable' +
                ' file name.', [Where, UrlPos + 1,
                Source.UrlFiles[UrlPos].FileName]));
          end;
        end;
      end;
      if not Source.IsModelRepo and (Length(Source.FileNames) = 0) and
        (Length(Source.WeightStems) = 0) and (Length(Source.UrlFiles) = 0) then
        Fail(Where + 'it lists no file: give "model_repo", "files", "weights"' +
          ' or "url_files".');
      Entry.Sources[SourcePos] := Source;
    end;
  end;

  procedure ReadMusicGenSources();
  var
    RepoFiles: TMusicGenRepoFilesArray;
    RepoPos, NamePos: integer;
  begin
    RepoFiles := MusicGenSessionFiles(DefaultMusicGenRepos());
    SetLength(Entry.Sources, Length(RepoFiles));
    for RepoPos := 0 to High(RepoFiles) do
    begin
      Entry.Sources[RepoPos] := Default(TWebUICheckpointSource);
      Entry.Sources[RepoPos].RepoId := RepoFiles[RepoPos].RepoId;
      Entry.Sources[RepoPos].Revision := 'main';
      for NamePos := 0 to High(RepoFiles[RepoPos].FileNames) do
        Entry.Sources[RepoPos].FileNames := AppendString(
          Entry.Sources[RepoPos].FileNames, RepoFiles[RepoPos].FileNames[NamePos]);
      for NamePos := 0 to High(RepoFiles[RepoPos].OptionalFileNames) do
        Entry.Sources[RepoPos].OptionalFileNames := AppendString(
          Entry.Sources[RepoPos].OptionalFileNames,
          RepoFiles[RepoPos].OptionalFileNames[NamePos]);
    end;
  end;

  procedure ReadVoices(Obj: TJSONObject);
  var
    Node: TJSONData;
    VoiceObject: TJSONObject;
    VoicePos, CharPos: integer;
    VoiceId: string;
  begin
    Node := Obj.Find('voices');
    if Node = nil then exit;
    if Entry.Task <> 'speech' then
      Fail('field "voices" belongs to a "speech" entry only.');
    if not (Node is TJSONObject) then
      Fail('field "voices" must be {"default": .., "ids": [..]}.');
    VoiceObject := TJSONObject(Node);
    Entry.DefaultVoice := NeedString(VoiceObject, 'default', 'voices, ', true);
    Node := VoiceObject.Find('ids');
    if not (Node is TJSONArray) or (Node.Count = 0) then
      Fail('voices, field "ids" must be a list of voice names.');
    for VoicePos := 0 to Node.Count - 1 do
    begin
      if Node.Items[VoicePos].JSONType <> jtString then
        Fail(Format('voices, field "ids", item %d must be a voice name.',
          [VoicePos + 1]));
      VoiceId := Node.Items[VoicePos].AsString;
      if (Length(VoiceId) < 4) or (VoiceId[3] <> '_') then
        Fail(Format('voices, field "ids", item %d: "%s" is not a Kokoro voice' +
          ' name such as af_heart.', [VoicePos + 1, VoiceId]));
      for CharPos := 1 to Length(VoiceId) do
        if not (VoiceId[CharPos] in csVoiceIdChars) then
          Fail(Format('voices, field "ids", item %d: "%s" may hold only a-z,' +
            ' 0-9 and _.', [VoicePos + 1, VoiceId]));
      Entry.VoiceIds := AppendString(Entry.VoiceIds, VoiceId);
    end;
    if not ContainsString(Entry.VoiceIds, Entry.DefaultVoice) then
      Fail('voices, field "default" must be one of the "ids".');
    // The default voice is required, the others are optional (a 404 skips).
    for VoicePos := 0 to High(Entry.VoiceIds) do
      if Entry.VoiceIds[VoicePos] = Entry.DefaultVoice then
        Entry.Sources[0].FileNames := AppendString(Entry.Sources[0].FileNames,
          KokoroVoiceRepoPath(Entry.VoiceIds[VoicePos]))
      else
        Entry.Sources[0].OptionalFileNames := AppendString(
          Entry.Sources[0].OptionalFileNames,
          KokoroVoiceRepoPath(Entry.VoiceIds[VoicePos]));
  end;

  procedure ReadSizes(Obj: TJSONObject);
  var
    Node: TJSONData;
    SizeObject: TJSONObject;
    SizePos: integer;
    Where: string;
    FamilyInfo: TWebUIImageFamilyInfo;
    IsImageFamily: boolean;
    MaxSide, MaxPixels: integer;
  begin
    Node := Obj.Find('sizes');
    if Node = nil then exit;
    if Entry.Task <> 'image' then
      Fail('field "sizes" belongs to an "image" entry only.');
    if not (Node is TJSONArray) or (Node.Count = 0) or
      (Node.Count > csWebUIMaxSizePresets) then
      Fail(Format('field "sizes" must be a list of 1 to %d sizes.',
        [csWebUIMaxSizePresets]));
    IsImageFamily := FindWebUIImageFamily(Entry.Family, FamilyInfo);
    MaxSide := csWebUIImageMaxSide;
    MaxPixels := MaxSide * MaxSide;
    if IsImageFamily then
    begin
      MaxSide := FamilyInfo.NativeSide * FamilyInfo.MaxSideScale;
      MaxPixels := FamilyInfo.NativeSide * FamilyInfo.NativeSide *
        FamilyInfo.MaxPixelScale;
    end;
    for SizePos := 0 to Node.Count - 1 do
    begin
      Where := Format('sizes item %d, ', [SizePos + 1]);
      if not (Node.Items[SizePos] is TJSONObject) then
        Fail(Where + 'must be {"name", "width", "height"}.');
      SizeObject := TJSONObject(Node.Items[SizePos]);
      NeedString(SizeObject, 'name', Where, true);
      if not IsWholeNumberIn(SizeObject.Find('width'), 16, MaxSide)
        or not IsWholeNumberIn(SizeObject.Find('height'), 16, MaxSide) then
        Fail(Where + Format('fields "width" and "height" must be whole numbers' +
          ' from 16 to %d.', [MaxSide]));
      if SizeObject.Integers['width'] * SizeObject.Integers['height'] >
        MaxPixels then
        Fail(Where + Format('"width" times "height" must be at most %d.',
          [MaxPixels]));
      if IsImageFamily and ((SizeObject.Integers['width'] mod FamilyInfo.SizeMultiple <> 0) or
        (SizeObject.Integers['height'] mod FamilyInfo.SizeMultiple <> 0)) then
        Fail(Where + Format('fields "width" and "height" must be multiples of' +
          ' %d for family "%s".', [FamilyInfo.SizeMultiple, Entry.Family]));
    end;
    Entry.Sizes := TJSONArray(Node.Clone);
  end;

  procedure ReadEntry();
  var
    CharPos, SourcePos: integer;
    Node: TJSONData;
    SourcesFrom: string;
    FamilyInfo: TWebUIImageFamilyInfo;
  begin
    CheckKnownFields(EntryObject, csEntryFields, '');
    Entry.Id := NeedString(EntryObject, 'id', '', true);
    if Length(Entry.Id) > csMaxIdLength then
      Fail(Format('field "id" is longer than %d characters.', [csMaxIdLength]));
    for CharPos := 1 to Length(Entry.Id) do
      if not (Entry.Id[CharPos] in csIdChars) then
        Fail('field "id" may hold only a-z, 0-9, ".", "_" and "-".');
    if (Entry.Id = '.') or (Entry.Id = '..') then
      Fail('field "id" must not be "." or "..".');
    ContextText := Format('entry %d ("%s"), ', [EntryPos + 1, Entry.Id]);
    Entry.Name := NeedString(EntryObject, 'name', '', true);
    Entry.Task := NeedString(EntryObject, 'task', '', true);
    if (Entry.Task <> csWebUITaskNames[0]) and (Entry.Task <> csWebUITaskNames[1])
      and (Entry.Task <> csWebUITaskNames[2]) and
      (Entry.Task <> csWebUITaskNames[3]) then
      Fail('field "task" must be "chat", "speech", "music" or "image".');
    Entry.Family := NeedString(EntryObject, 'family', '', true);
    if not IsWebUITaskFamily(Entry.Task, Entry.Family) then
      Fail(Format('field "family" must be %s for task "%s".',
        [WebUITaskFamiliesText(Entry.Task), Entry.Task]));
    Entry.Description := NeedString(EntryObject, 'description', '', true);
    Entry.Licence := NeedString(EntryObject, 'licence', '', false);
    Entry.IsRecommended := NeedBoolean(EntryObject, 'recommended', '');
    Entry.SizeBytes := NeedBytes(EntryObject, 'size_bytes', true);
    Entry.RamBytes := NeedBytes(EntryObject, 'ram_bytes', false);
    Entry.IsRamLowerBound := (EntryObject.Find('ram_bytes_is_lower_bound') <> nil)
      and NeedBoolean(EntryObject, 'ram_bytes_is_lower_bound', '');
    SourcesFrom := NeedString(EntryObject, 'sources_from', '', false);
    if (SourcesFrom <> '') and (EntryObject.Find('sources') <> nil) then
      Fail('give either "sources" or "sources_from", not both.');
    if SourcesFrom = csWebUIMusicGenSourcesName then ReadMusicGenSources()
    else if SourcesFrom <> '' then
      Fail(Format('field "sources_from" must be "%s".',
        [csWebUIMusicGenSourcesName]))
    else ReadSources(EntryObject);
    ReadVoices(EntryObject);
    if (Entry.Task = 'speech') and (Entry.DefaultVoice = '') then
      Fail('a "speech" entry needs the field "voices".');
    for SourcePos := 0 to High(Entry.Sources) do
      CheckDuplicateTargets(Entry.Sources[SourcePos], SourcePos);
    ReadSizes(EntryObject);
    Node := EntryObject.Find('defaults');
    if Node <> nil then
    begin
      if not (Node is TJSONObject) then
        Fail('field "defaults" must be an object.');
      if (Entry.Task = 'music') and
        (TJSONObject(Node).Find('seconds') <> nil) and
        not IsWebUINumberIn(TJSONObject(Node).Find('seconds'),
        csWebUIMusicMinSeconds, csWebUIMusicMaxSeconds, false) then
        Fail(Format('field "defaults", "seconds" must be a number from %d to' +
          ' %d.', [csWebUIMusicMinSeconds, csWebUIMusicMaxSeconds]));
      if (Entry.Task = 'image') and
        FindWebUIImageFamily(Entry.Family, FamilyInfo) then
      begin
        if (TJSONObject(Node).Find('steps') <> nil) and
          not IsWholeNumberIn(TJSONObject(Node).Find('steps'),
          FamilyInfo.MinSteps, csWebUIImageMaxSteps) then
          Fail(Format('field "defaults", "steps" must be a whole number from' +
            ' %d to %d.', [FamilyInfo.MinSteps, csWebUIImageMaxSteps]));
        if (TJSONObject(Node).Find('guidance') <> nil) and
          not IsWebUINumberIn(TJSONObject(Node).Find('guidance'),
          csWebUIImageMinGuidance, csWebUIImageMaxGuidance, false) then
          Fail(Format('field "defaults", "guidance" must be a number from %g' +
            ' to %g.', [csWebUIImageMinGuidance, csWebUIImageMaxGuidance]));
      end;
      Entry.Defaults := TJSONObject(Node.Clone);
    end;
  end;

var
  TaskPos, RecommendedCount, OtherPos: integer;
begin
  ContextText := '';
  try
    Root := GetJSON(Text);
  except
    on E: Exception do
      raise EWebUICatalogueError.Create(SourceName + ' is not valid JSON (' +
        E.Message + '). Fix the file, or pass another with --catalogue.');
  end;
  NewEntries := TFPList.Create;
  try
    try
      if not (Root is TJSONObject) or
        not (TJSONObject(Root).Find('checkpoints') is TJSONArray) then
        Fail('the file must be an object with a "checkpoints" list.');
      CheckKnownFields(TJSONObject(Root), csRootFields, 'top level, ');
      if not IsWholeNumberIn(TJSONObject(Root).Find('version'),
        csCatalogueVersion, csCatalogueVersion) then
        Fail(Format('top level, field "version" must be %d.',
          [csCatalogueVersion]));
      EntryList := TJSONArray(TJSONObject(Root).Find('checkpoints'));
      for EntryPos := 0 to EntryList.Count - 1 do
      begin
        ContextText := Format('entry %d, ', [EntryPos + 1]);
        if not (EntryList.Items[EntryPos] is TJSONObject) then
          Fail('must be an object.');
        EntryObject := TJSONObject(EntryList.Items[EntryPos]);
        Entry := TWebUICheckpointEntry.Create;
        NewEntries.Add(Entry);
        ReadEntry();
        for OtherPos := 0 to NewEntries.Count - 2 do
          if TWebUICheckpointEntry(NewEntries[OtherPos]).Id = Entry.Id then
            Fail('field "id" is used by an earlier entry too.');
      end;
      for TaskPos := 0 to High(csWebUITaskNames) do
      begin
        RecommendedCount := 0;
        for EntryPos := 0 to NewEntries.Count - 1 do
          if (TWebUICheckpointEntry(NewEntries[EntryPos]).Task =
            csWebUITaskNames[TaskPos]) and
            TWebUICheckpointEntry(NewEntries[EntryPos]).IsRecommended then
            Inc(RecommendedCount);
        ContextText := '';
        if RecommendedCount <> 1 then
          Fail(Format('task "%s" has %d entries marked "recommended"; it needs' +
            ' exactly one.', [csWebUITaskNames[TaskPos], RecommendedCount]));
      end;
    except
      ClearEntries(NewEntries);
      NewEntries.Free;
      raise;
    end;
    ClearEntries(FEntries);
    FEntries.Free;
    FEntries := NewEntries;
  finally
    Root.Free;
  end;
end;

function TWebUICheckpointCatalogue.ResolveLocal(const Id: string;
  out Local: TWebUICheckpointLocal; out ErrorText: string): boolean;
var
  Entry: TWebUICheckpointEntry;
  BytesOnDisk: int64;
  SourcePos: integer;
begin
  Local := Default(TWebUICheckpointLocal);
  ErrorText := '';
  Entry := FindById(Id);
  if Entry = nil then
  begin
    ErrorText := Format('There is no model "%s" in the model list. Choose a' +
      ' model on the Models screen.', [Id]);
    Exit(false);
  end;
  case Entry.DiskState(nil, BytesOnDisk) of
    wdsMissing:
      ErrorText := Format('%s is not downloaded yet. Press Download, then try' +
        ' again when the download has finished.', [Entry.Name]);
    wdsPartial:
      ErrorText := Format('%s is only partly downloaded. Press Continue' +
        ' download to finish it, then try again.', [Entry.Name]);
  end;
  if ErrorText <> '' then Exit(false);
  Local.Entry := Entry;
  SetLength(Local.SourceDirs, Length(Entry.Sources));
  for SourcePos := 0 to High(Entry.Sources) do
    Local.SourceDirs[SourcePos] := Entry.SnapshotDir(SourcePos);
  Result := true;
end;

function TWebUICheckpointCatalogue.DeleteEntryFiles(
  Entry: TWebUICheckpointEntry; ProtectedFiles: TStrings; out FreedBytes: int64;
  out UnsafePath: string): boolean;
var
  OwnFiles, KeptFolders: TStringList;
  Root, OwnFile, Folder: string;
  FilePos: integer;
  BytesOnDisk, FileBytes: int64;
begin
  FreedBytes := 0;
  UnsafePath := '';
  Root := ExcludeTrailingPathDelimiter(ExpandFileName(HubGetCacheDir));
  OwnFiles := TStringList.Create;
  KeptFolders := TStringList.Create;
  try
    OwnFiles.Sorted := true;
    OwnFiles.Duplicates := dupIgnore;
    KeptFolders.Sorted := true;
    KeptFolders.Duplicates := dupIgnore;
    Entry.DiskState(OwnFiles, BytesOnDisk);
    // Every possible file too, for its leftover .part file.
    Entry.AddPossibleFiles(OwnFiles);
    for FilePos := 0 to OwnFiles.Count - 1 do
      if not IsSafeCheckpointPath(Root, OwnFiles[FilePos], UnsafePath) then
        Exit(false);
    // A folder that holds a protected file, or will hold one, stays.
    for FilePos := 0 to ProtectedFiles.Count - 1 do
    begin
      Folder := ExcludeTrailingPathDelimiter(ExtractFileDir(ProtectedFiles[FilePos]));
      while Length(Folder) > Length(Root) do
      begin
        KeptFolders.Add(Folder);
        Folder := ExcludeTrailingPathDelimiter(ExtractFileDir(Folder));
      end;
    end;
    for FilePos := 0 to OwnFiles.Count - 1 do
    begin
      OwnFile := OwnFiles[FilePos];
      if ProtectedFiles.IndexOf(OwnFile) >= 0 then continue;
      if FileExists(OwnFile) then
      begin
        FileBytes := Max(0, HubLocalFileSize(OwnFile));
        if DeleteFile(OwnFile) then Inc(FreedBytes, FileBytes);
      end;
      if FileExists(OwnFile + '.part') then DeleteFile(OwnFile + '.part');
      RemoveEmptyFolders(Root, ExtractFileDir(OwnFile), KeptFolders);
    end;
    Result := true;
  finally
    KeptFolders.Free;
    OwnFiles.Free;
  end;
end;

procedure TWebUICheckpointCatalogue.Reserve(const Id: string);
begin
  FReservedIds.Add(Id);
end;

procedure TWebUICheckpointCatalogue.Unreserve(const Id: string);
var
  ReservationPos: integer;
begin
  FFilesLock.Enter;
  try
    ReservationPos := FReservedIds.IndexOf(Id);
    if ReservationPos >= 0 then FReservedIds.Delete(ReservationPos);
  finally
    FFilesLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.IsReserved(const Id: string): boolean;
begin
  FFilesLock.Enter;
  try
    Result := FReservedIds.IndexOf(Id) >= 0;
  finally
    FFilesLock.Leave;
  end;
end;

type
  // Adapts a TWebUICheckpointLoader to the slot's factory signature.
  TWebUILoaderAdapter = class(TObject)
  public
    Local: TWebUICheckpointLocal;
    Loader: TWebUICheckpointLoader;
    function Build(Job: TWebUIJob; const CheckpointId: string):
      TWebUILoadedCheckpoint;
  end;

function TWebUILoaderAdapter.Build(Job: TWebUIJob;
  const CheckpointId: string): TWebUILoadedCheckpoint;
begin
  Result := Loader(Job, Local);
end;

function BeginCheckpointLoad(Job: TWebUIJob;
  Catalogue: TWebUICheckpointCatalogue; Slot: TWebUICheckpointSlot;
  const Id: string; Loader: TWebUICheckpointLoader;
  const Settings: TWebUIEngineSettingValues;
  Kinds: TWebUIEngineSettingSet): TWebUILoadedCheckpoint;
var
  Adapter: TWebUILoaderAdapter;
  ErrorText: string;
  IsResolved: boolean;
begin
  Adapter := TWebUILoaderAdapter.Create;
  try
    Adapter.Loader := Loader;
    Catalogue.FilesLock.Enter;
    try
      Catalogue.Reserve(Id);
      IsResolved := Catalogue.ResolveLocal(Id, Adapter.Local, ErrorText);
    finally
      Catalogue.FilesLock.Leave;
    end;
    try
      if not IsResolved then raise Exception.Create(ErrorText);
      Result := Slot.EnsureLoaded(Job, Id, @Adapter.Build, Settings, Kinds);
    finally
      Catalogue.Unreserve(Id);
    end;
  finally
    Adapter.Free;
  end;
end;

{ TWebUICheckpointDownloadJob }

constructor TWebUICheckpointDownloadJob.Create(AEntry: TWebUICheckpointEntry;
  const AHubEndpoint: string);
begin
  inherited Create('download', 'Download ' + AEntry.Name, wjlDownload);
  FEntry := AEntry;
  FHubEndpoint := AHubEndpoint;
end;

procedure TWebUICheckpointDownloadJob.PublishProgress();
var
  BytesDone, BytesTotal: int64;
  Fraction: double;
  FileNumber: integer;
begin
  BytesDone := FCompletedBytes + FCurrentFileBytes;
  BytesTotal := FCompletedBytes + Max(FCurrentFileTotal, FCurrentFileBytes);
  if FEntry.SizeBytes > BytesTotal then BytesTotal := FEntry.SizeBytes;
  Fraction := 0;
  if BytesTotal > 0 then Fraction := BytesDone / BytesTotal;
  // 1 only when the job is done: sizes are approximate.
  if Fraction > 0.99 then Fraction := 0.99;
  if Fraction < FPublishedFraction then Fraction := FPublishedFraction;
  FPublishedFraction := Fraction;
  FileNumber := FCompletedFileCount;
  if not FIsCurrentCompleted then Inc(FileNumber);
  if FileNumber > FPlannedFileCount then FileNumber := FPlannedFileCount;
  if FileNumber < 1 then FileNumber := 1;
  ReportProgress(Fraction, 0, 0, Format('File %d of %d: %s',
    [FileNumber, FPlannedFileCount, FCurrentFileName]));
  ReportTransfer(BytesDone, BytesTotal, FTransferredBytes);
end;

procedure TWebUICheckpointDownloadJob.FetcherProgress(Sender: TObject;
  const Progress: THubFetchProgress; var Cancel: boolean);
begin
  if Progress.FileName <> FCurrentFileName then
  begin
    // The first shard of an index just fetched: the plan grows by the shards.
    if FIsAwaitingShardCount then Inc(FPlannedFileCount, Progress.FileCount);
    FIsAwaitingShardCount := false;
    FCurrentFileName := Progress.FileName;
    FCurrentFileBytes := 0;
    FCurrentFileTotal := 0;
    // A transfer starts with (0, -1); a file found in the cache reports its size.
    FIsCurrentTransfer := Progress.FileBytesTotal < 0;
    FIsCurrentCompleted := false;
  end;
  if FIsCurrentCompleted then exit;
  if FIsCurrentTransfer and (Progress.FileBytesReceived > FCurrentFileBytes) then
    Inc(FTransferredBytes, Progress.FileBytesReceived - FCurrentFileBytes);
  FCurrentFileBytes := Progress.FileBytesReceived;
  if Progress.FileBytesTotal >= 0 then FCurrentFileTotal := Progress.FileBytesTotal;
  if (Progress.FileBytesTotal >= 0) and
    (Progress.FileBytesReceived >= Progress.FileBytesTotal) then
  begin
    FIsCurrentCompleted := true;
    Inc(FCompletedFileCount);
    Inc(FCompletedBytes, Progress.FileBytesReceived);
    FCurrentFileBytes := 0;
    FCurrentFileTotal := 0;
    if FIsInWeights and not FIsWeightsCounted and
      HubIsShardIndexName(Progress.FileName) then
      FIsAwaitingShardCount := true;
  end;
  PublishProgress();
end;

procedure TWebUICheckpointDownloadJob.FetchItem(const Item: TWebUICheckpointItem);
var
  Source: TWebUICheckpointSource;
  LocalPath, URL: string;
begin
  Source := FEntry.Sources[Item.SourcePos];
  FFetcher.Revision := Source.Revision;
  FCurrentFileName := '';
  case Item.Kind of
    wciRequired: FFetcher.FetchFile(Source.RepoId, Item.FileName);
    wciOptional:
      if not FFetcher.TryFetchFile(Source.RepoId, Item.FileName, LocalPath) then
      begin
        Dec(FPlannedFileCount);
        FIsCurrentCompleted := true;
        PublishProgress();
      end;
    wciUrl:
      begin
        URL := Item.URL;
        if FHubEndpoint <> '' then URL := TestHubURL(FHubEndpoint, URL);
        FFetcher.FetchURL(URL, Source.RepoId, Item.FileName);
      end;
    wciWeights:
      begin
        FIsInWeights := true;
        try
          FFetcher.FetchWeights(Source.RepoId, Item.Layouts);
        finally
          FIsInWeights := false;
          FIsAwaitingShardCount := false;
        end;
      end;
  end;
end;

procedure TWebUICheckpointDownloadJob.Execute();
var
  ItemList: TWebUICheckpointItems;
  ItemPos: integer;
  Source: TWebUICheckpointSource;
  LocalWeightFiles: TStringArray;
  BytesOnDisk, FreeBytes: int64;
  IsLocalWeights: array of boolean;
begin
  ItemList := FEntry.Items();
  FPlannedFileCount := Length(ItemList);
  // A weights group already complete in the cache counts its real files.
  SetLength(IsLocalWeights, Length(ItemList));
  for ItemPos := 0 to High(ItemList) do
  begin
    Source := FEntry.Sources[ItemList[ItemPos].SourcePos];
    IsLocalWeights[ItemPos] := (ItemList[ItemPos].Kind = wciWeights) and
      HubLocalWeightFiles(Source.RepoId, ItemList[ItemPos].Layouts,
      LocalWeightFiles, Source.Revision);
    if IsLocalWeights[ItemPos] then
      Inc(FPlannedFileCount, Length(LocalWeightFiles) - 1);
  end;
  FEntry.DiskState(nil, BytesOnDisk);
  FreeBytes := FreeDiskBytes(HubGetCacheDir);
  if (FreeBytes >= 0) and (FreeBytes < FEntry.SizeBytes - BytesOnDisk) then
    raise Exception.CreateFmt('There is not enough free disk space for %s: it' +
      ' needs about %d MB more, and %d MB are free in %s. Free some disk space' +
      ' or delete a model you do not use, then press Download again.',
      [FEntry.Name, (FEntry.SizeBytes - BytesOnDisk) div (1024 * 1024),
      FreeBytes div (1024 * 1024), ExcludeTrailingPathDelimiter(HubGetCacheDir)]);
  FFetcher := THubFetcher.Create;
  try
    if FHubEndpoint <> '' then FFetcher.Endpoint := FHubEndpoint;
    FFetcher.OnProgress := @FetcherProgress;
    SetCancelTarget(@FFetcher.Cancel);
    try
      try
        PublishProgress();
        for ItemPos := 0 to High(ItemList) do
        begin
          CheckCancelled();
          FIsWeightsCounted := IsLocalWeights[ItemPos];
          FetchItem(ItemList[ItemPos]);
        end;
      except
        on E: EHubCancelled do
          raise EWebUIJobCancelled.Create('cancelled');
        on E: EWebUIJobCancelled do raise;
        on E: Exception do
        begin
          // The status number and class stay on stdout, not in the page.
          WriteLn(Format('Download of %s failed at %s: %s: %s', [FEntry.Id,
            FCurrentFileName, E.ClassName, E.Message]));
          raise Exception.Create(DownloadFailureText(FEntry, FCurrentFileName, E));
        end;
      end;
    finally
      ClearCancelTarget();
    end;
  finally
    FreeAndNil(FFetcher);
  end;
  FIsCurrentCompleted := true;
  FCurrentFileName := '';
  ReportProgress(1, 0, 0, Format('%d files', [FCompletedFileCount]));
  SetResultValue('checkpoint_id', TJSONString.Create(FEntry.Id));
end;

{ TWebUIUnloadJob }

constructor TWebUIUnloadJob.Create(ASlot: TWebUICheckpointSlot);
begin
  inherited Create('unload', 'Free memory', wjlCompute);
  FSlot := ASlot;
end;

procedure TWebUIUnloadJob.Execute();
var
  UnloadedName: string;
begin
  UnloadedName := '';
  if FSlot.Current <> nil then UnloadedName := FSlot.Current.DisplayName;
  FSlot.Unload();
  if UnloadedName <> '' then
  begin
    AddPhase('Unloaded ' + UnloadedName);
    SetResultValue('unloaded', TJSONString.Create(UnloadedName));
  end
  else
    SetResultValue('unloaded', TJSONNull.Create());
end;

{ TWebUICheckpointFeature }

constructor TWebUICheckpointFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  const AHubEndpoint: string);
begin
  inherited Create;
  FCatalogue := ACatalogue;
  FHubEndpoint := AHubEndpoint;
  FLock := TCriticalSection.Create;
  FDownloadJobs := TWebUIHeldJobs.Create;
  FDownloadErrors := TStringList.Create;
end;

destructor TWebUICheckpointFeature.Destroy;
begin
  FDownloadJobs.Free;
  FDownloadErrors.Free;
  FLock.Free;
  inherited Destroy;
end;

procedure TWebUICheckpointFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', '/api/checkpoints', @HandleList);
  Handler.AddRoute('POST', '/api/checkpoints/', @HandleAction);
  Handler.AddRoute('DELETE', '/api/checkpoints/', @HandleDelete);
  Handler.AddRoute('POST', '/api/unload', @HandleUnload);
end;

procedure TWebUICheckpointFeature.NoteFinishedDownload(const EntryId: string;
  Job: TWebUIJob);
var
  ErrorPos: integer;
begin
  ErrorPos := FDownloadErrors.IndexOfName(EntryId);
  if ErrorPos >= 0 then FDownloadErrors.Delete(ErrorPos);
  if Job.State = wjsFailed then
    FDownloadErrors.Add(EntryId + '=' + Job.ErrorText());
end;

procedure TWebUICheckpointFeature.ForgetFinishedDownloads();
begin
  FDownloadJobs.ReleaseFinished(@NoteFinishedDownload);
end;

function TWebUICheckpointFeature.ActiveDownload(const Id: string): TWebUIJob;
begin
  Result := FDownloadJobs.Active(Id, false);
end;

function TWebUICheckpointFeature.EntryJSON(Entry: TWebUICheckpointEntry;
  const SlotState, SlotId: string): TJSONObject;
var
  DiskState: TWebUIDiskState;
  BytesOnDisk: int64;
  Job: TWebUIJob;
  StateText: string;
  Folders: TJSONArray;
  SourcePos: integer;
begin
  DiskState := Entry.DiskState(nil, BytesOnDisk);
  Job := ActiveDownload(Entry.Id);
  StateText := csWebUIDiskStateNames[DiskState];
  if (SlotId = Entry.Id) and ((SlotState = 'loading') or (SlotState = 'loaded')) then
    StateText := SlotState;
  if Job <> nil then StateText := 'downloading';
  Result := TJSONObject.Create([
    'id', Entry.Id,
    'name', Entry.Name,
    'task', Entry.Task,
    'family', Entry.Family,
    'description', Entry.Description,
    'recommended', Entry.IsRecommended,
    'state', StateText,
    'disk_state', csWebUIDiskStateNames[DiskState],
    'download_error', FDownloadErrors.Values[Entry.Id]]);
  if Entry.Licence <> '' then Result.Add('licence', Entry.Licence)
  else Result.Add('licence', TJSONNull.Create());
  Result.Add('size_bytes', TJSONInt64Number.Create(Entry.SizeBytes));
  if Entry.RamBytes > 0 then
    Result.Add('ram_bytes', TJSONInt64Number.Create(Entry.RamBytes))
  else Result.Add('ram_bytes', TJSONNull.Create());
  Result.Add('ram_bytes_is_lower_bound', Entry.IsRamLowerBound);
  Result.Add('bytes_on_disk', TJSONInt64Number.Create(BytesOnDisk));
  if Job <> nil then Result.Add('job_id', Job.Id)
  else Result.Add('job_id', TJSONNull.Create());
  Folders := TJSONArray.Create();
  for SourcePos := 0 to High(Entry.Sources) do
    Folders.Add(Entry.SnapshotDir(SourcePos));
  Result.Add('folders', Folders);
  if Entry.DefaultVoice <> '' then
  begin
    Result.Add('default_voice', Entry.DefaultVoice);
    Result.Add('voices', SpeechVoicesJSON(Entry));
    Result.Add('limits', SpeechLimitsJSON());
  end;
  if Entry.Sizes <> nil then Result.Add('sizes', Entry.Sizes.Clone);
  if IsWebUIMusicEntry(Entry) then
  begin
    Result.Add('limits', MusicLimitsJSON());
    Result.Add('defaults', MusicDefaultsJSON(Entry));
  end
  else if IsWebUIImageEntry(Entry) then
  begin
    Result.Add('limits', ImageLimitsJSON(Entry));
    Result.Add('defaults', ImageDefaultsJSON(Entry));
  end
  else if Entry.Defaults <> nil then Result.Add('defaults', Entry.Defaults.Clone);
end;

function TWebUICheckpointFeature.ListJSON(): TJSONObject;
var
  Entries: TJSONArray;
  EntryPos: integer;
  SlotState, SlotId, Folder: string;
begin
  Handler.JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
  Folder := ExcludeTrailingPathDelimiter(HubGetCacheDir);
  Entries := TJSONArray.Create();
  FLock.Enter;
  try
    ForgetFinishedDownloads();
    for EntryPos := 0 to FCatalogue.Count - 1 do
      Entries.Add(EntryJSON(FCatalogue.EntryAt(EntryPos), SlotState, SlotId));
  finally
    FLock.Leave;
  end;
  Result := TJSONObject.Create(['folder', Folder]);
  Result.Add('folder_bytes', TJSONInt64Number.Create(FolderByteCount(Folder)));
  if FreeDiskBytes(Folder) >= 0 then
    Result.Add('free_bytes', TJSONInt64Number.Create(FreeDiskBytes(Folder)))
  else Result.Add('free_bytes', TJSONNull.Create());
  Result.Add('loaded_checkpoint', Handler.JobSystem.CheckpointSlot.SnapshotJSON());
  Result.Add('checkpoints', Entries);
end;

function TWebUICheckpointFeature.FindEntryOr404(const Id: string;
  AResponse: TFPHTTPConnectionResponse): TWebUICheckpointEntry;
begin
  Result := FCatalogue.FindById(Id);
  if Result = nil then
    SendError(AResponse, 404, Format('There is no model "%s" in the model' +
      ' list. Reload the page to see the current list.', [Id]));
end;

procedure TWebUICheckpointFeature.HandleList(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Reply: TJSONObject;
begin
  Reply := ListJSON();
  Reply.Add('now_ms', TJSONInt64Number.Create(WebUIUnixMs()));
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUICheckpointFeature.HandleAction(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
const
  csDownloadSuffix = '/download';
var
  Entry: TWebUICheckpointEntry;
  Job: TWebUIJob;
  ErrorPos: integer;
  SlotState, SlotId: string;
  Reply: TJSONObject;
begin
  if (Length(PathRest) <= Length(csDownloadSuffix)) or
    (Copy(PathRest, Length(PathRest) - Length(csDownloadSuffix) + 1,
    MaxInt) <> csDownloadSuffix) then
  begin
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  Entry := FindEntryOr404(Copy(PathRest, 1, Length(PathRest) -
    Length(csDownloadSuffix)), AResponse);
  if Entry = nil then exit;
  Handler.JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
  FLock.Enter;
  try
    ForgetFinishedDownloads();
    Job := ActiveDownload(Entry.Id);
    if Job = nil then
    begin
      ErrorPos := FDownloadErrors.IndexOfName(Entry.Id);
      if ErrorPos >= 0 then FDownloadErrors.Delete(ErrorPos);
      Job := Handler.JobSystem.SubmitHeld(TWebUICheckpointDownloadJob.Create(
        Entry, FHubEndpoint));
      FDownloadJobs.Add(Entry.Id, Job);
    end;
    Reply := TJSONObject.Create(['now_ms', WebUIUnixMs()]);
    Reply.Add('job', Handler.JobSystem.Jobs.SnapshotJSON(Job.Id));
    Reply.Add('checkpoint', EntryJSON(Entry, SlotState, SlotId));
  finally
    FLock.Leave;
  end;
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUICheckpointFeature.CollectProtectedFiles(
  Entry: TWebUICheckpointEntry; ProtectedFiles: TStrings);
var
  Other: TWebUICheckpointEntry;
  EntryPos: integer;
  OtherBytes: int64;
begin
  // Files another entry has on disk, or may get from its running download.
  for EntryPos := 0 to FCatalogue.Count - 1 do
  begin
    Other := FCatalogue.EntryAt(EntryPos);
    if Other = Entry then continue;
    if ActiveDownload(Other.Id) <> nil then Other.AddPossibleFiles(ProtectedFiles)
    else Other.DiskState(ProtectedFiles, OtherBytes);
  end;
end;

procedure TWebUICheckpointFeature.HandleDelete(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Entry: TWebUICheckpointEntry;
  ProtectedFiles: TStringList;
  SlotState, SlotId, UnsafePath, Root: string;
  FreedBytes: int64;
  Reply: TJSONObject;
begin
  Entry := FindEntryOr404(PathRest, AResponse);
  if Entry = nil then exit;
  Reply := nil;
  ProtectedFiles := TStringList.Create;
  // FilesLock first: a load reserves its id under it (BeginCheckpointLoad).
  FCatalogue.FilesLock.Enter;
  FLock.Enter;
  try
    Handler.JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
    if FCatalogue.IsReserved(Entry.Id) or ((SlotId = Entry.Id) and
      ((SlotState = 'loading') or (SlotState = 'loaded'))) then
    begin
      SendError(AResponse, 409, Format('%s is in use right now, so it cannot' +
        ' be deleted. Wait until it is no longer busy (see Activity), then' +
        ' press Delete again.', [Entry.Name]));
      exit;
    end;
    ForgetFinishedDownloads();
    if ActiveDownload(Entry.Id) <> nil then
    begin
      SendError(AResponse, 409, Format('%s is downloading. Press Cancel' +
        ' download first, then delete it.', [Entry.Name]));
      exit;
    end;
    ProtectedFiles.Sorted := true;
    ProtectedFiles.Duplicates := dupIgnore;
    CollectProtectedFiles(Entry, ProtectedFiles);
    if not FCatalogue.DeleteEntryFiles(Entry, ProtectedFiles, FreedBytes,
      UnsafePath) then
    begin
      Root := ExcludeTrailingPathDelimiter(ExpandFileName(HubGetCacheDir));
      SendError(AResponse, 409, Format('%s was not deleted: %s is a link to' +
        ' another place or lies outside %s, and this program deletes only' +
        ' files inside that folder. Delete the files by hand.',
        [Entry.Name, UnsafePath, Root]));
      exit;
    end;
    Reply := TJSONObject.Create(['now_ms', WebUIUnixMs()]);
    Reply.Add('freed_bytes', TJSONInt64Number.Create(FreedBytes));
    Reply.Add('checkpoint', EntryJSON(Entry, SlotState, SlotId));
  finally
    FLock.Leave;
    FCatalogue.FilesLock.Leave;
    ProtectedFiles.Free;
  end;
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUICheckpointFeature.HandleUnload(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  JobId: integer;
begin
  JobId := Handler.JobSystem.Submit(TWebUIUnloadJob.Create(
    Handler.JobSystem.CheckpointSlot));
  SendJSONWithTime(AResponse, 200, 'job',
    Handler.JobSystem.Jobs.SnapshotJSON(JobId));
end;

initialization
  ImageGeometryLock := TCriticalSection.Create;
finalization
  ImageGeometryLock.Free;
end.
