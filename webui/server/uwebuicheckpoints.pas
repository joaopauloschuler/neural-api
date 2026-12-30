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

// uwebuicheckpoints -- the checkpoint catalogue of WebUIServer (the folder
// webui/catalogue, or one catalogue file), the disk state of each entry read
// from the checkpoint folder and stored, the download job, the delete rules and
// the routes /api/catalogue, /api/checkpoint-states, /api/checkpoints/<id>,
// /api/checkpoints/<id>/download, DELETE /api/checkpoints/<id> and /api/unload.
// Later feature units load a checkpoint only through BeginCheckpointLoad, which
// keeps DELETE away from it while it loads.
//
// The catalogue path is read once, before the server starts; the models the
// user adds (<data>/added-models.json) change the lists while it runs, which
// swap as a whole (TWebUICheckpointCatalogue). An entry never changes once
// listed; its stored disk state is guarded by the catalogue's state lock.
// Files live where neuralhfhub puts them: {cache}/{repo}/{rev}/{file}.

{$mode objfpc}{$H+}
// faSymLink: FolderByteCount skips symbolic links (Unix only).
{$WARN SYMBOL_PLATFORM OFF}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, jsonparser, fphttpserver,
  neuralchathttp, neuralmusicgensession, neuralpretrained, neuralhfhub,
  neuraldiffusion, uwebuioptions, uwebuijobs, uwebuihttp, uwebuisettings;

const
  // Also the task folders of the catalogue folder, read in this order.
  csWebUITaskNames: array[0..15] of string = ('chat', 'speech', 'music', 'image',
    'upscale', 'transcribe', 'cutout', 'colorize', 'blur', 'detect', 'erase',
    'translate', 'search', 'photo-search', 'describe', 'classify');
  // Per task: true when the catalogue may have no entry of it.
  csWebUITaskIsOptional: array[0..High(csWebUITaskNames)] of boolean = (false,
    false, false, false, true, true, true, true, true, true, true, true, true,
    true, true, true);
  // The task of the Describe Pictures feature (uwebuidescribe), also the kind of
  // its outputs and jobs, and its catalogue "family".
  csWebUIDescribeTask = 'describe';
  csWebUIBlipFamily = 'blip';
  // The task and catalogue "family" of Search by Meaning (uwebuisearchtexts).
  csWebUISearchTask = 'search';
  csWebUIBertEmbeddingFamily = 'bert-embedding';
  // The task and catalogue "family" of the photo search (uwebuifindphotos).
  csWebUIPhotoSearchTask = 'photo-search';
  csWebUIClipFamily = 'clip';
  // The task and catalogue "family" of the Translate feature (uwebuitranslate).
  csWebUITranslateTask = 'translate';
  csWebUIMarianFamily = 'marian';
  // The task and catalogue "family" of the image classifiers the user trains
  // (uwebuiclassifiers).
  csWebUIClassifyTask = 'classify';
  csWebUIImageClassifierFamily = 'cai-image-classifier';
  // <data>/classifiers/<folder id>/ holds one trained classifier; its network
  // file (TNNet.SaveToFile) is csWebUIClassifierModelFile.
  csWebUIClassifiersFolder = 'classifiers';
  csWebUIClassifierModelFile = 'classifier.nn';
  // "licence_kind" values of a version 2 catalogue file.
  csWebUILicenceKinds: array[0..3] of string = ('open', 'non-commercial',
    'research', 'other');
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
  // A rescan asked for within this time of the last one reuses its result.
  csWebUIRescanMinIntervalMs = 2000;
  // The highest seed of a music or image request (a positive 32-bit integer).
  csWebUIMaxSeed = 2147483647;
  // The catalogue "families" of the Image feature (uwebuiimage).
  csWebUIStableDiffusionFamily = 'stable-diffusion';
  csWebUIQwenImageFamily = 'qwen-image-2.1';
  // The catalogue "family" of the Image Enlarge feature (uwebuiupscale).
  csWebUICAISuperResolutionFamily = 'cai-super-resolution';
  // The catalogue "family" of the Transcribe feature (uwebuitranscribe).
  csWebUIWhisperFamily = 'whisper';
  // The catalogue "families" of the Cut Out feature (uwebuicutout).
  csWebUIRVMFamily = 'rvm';
  csWebUIBiRefNetFamily = 'birefnet';
  csWebUICLIPSegFamily = 'clipseg';
  // The catalogue "family" of the Colorize feature (uwebuicolorize).
  csWebUIDDColorFamily = 'ddcolor';
  // The catalogue "family" of the Blur Background feature (uwebuiblur).
  csWebUIDepthAnythingV2Family = 'depth_anything_v2';
  // The catalogue "families" of the Find Objects feature (uwebuidetect).
  csWebUIRtDetrFamily = 'rt_detr';
  csWebUIOwlViTFamily = 'owlvit';
  csWebUIRetinaFaceFamily = 'retinaface';
  // The catalogue "family" of the Erase feature (uwebuierase).
  csWebUILaMaFamily = 'lama';
  // Image requests (POST /api/image checks them; "limits" sends them).
  csWebUIImageMaxPromptChars = 1000;
  // The largest side of a size preset of an entry whose family is not an
  // image family (Qwen-Image README: /size); image families use their table.
  csWebUIImageMaxSide = 8192;
  csWebUIImageMaxSteps = 100;
  csWebUIImageMinGuidance = 1.0;     // 1 = no guidance
  csWebUIImageMaxGuidance = 20.0;
  // defaults.edit_pixels of an entry that edits: the area of the edited
  // picture, from 32 x 32 to 2048 x 2048 pixels.
  csWebUIImageMinEditPixels = 1024;
  csWebUIImageMaxEditPixels = 4194304;
  // Ids (and groups) of the models the user adds start with this; the
  // catalogue path may not use it, so a later catalogue never collides.
  csWebUIAddedIdPrefix = 'added.';
  // The models the user adds, in the data folder; "version" of that file.
  csWebUIAddedModelsFile = 'added-models.json';
  csWebUIAddedModelsVersion = 1;
  // The display name of a model the user adds, in characters.
  csWebUIMaxAddedNameLength = 80;
  // Beside the place of an optional file: an empty file that says the
  // repository did not have it when a download asked.
  csAbsentFileSuffix = '.absent';
  // The optional files asked for in the repository of a chat model the user
  // adds: chat format, stop tokens, and the picture settings a Qwen3.5 vision
  // tower needs, in either file. Models added before a name joined this list
  // are offered a new check (IsFileListOutdated).
  csWebUIChatOptionalFiles: array[0..4] of string = ('tokenizer_config.json',
    'chat_template.jinja', 'generation_config.json',
    'preprocessor_config.json', 'processor_config.json');
  // The largest missing optional file a download takes for a model on disk.
  // They are settings and tokenizer files; the page never showed their sizes
  // when the repository changed or an added model's file list was read again.
  csWebUIMaxMissingFileBytes = int64(64) * 1024 * 1024;
  // The largest size_bytes of a catalogue entry (100 TB).
  csWebUIMaxCatalogueBytes = int64(100) * 1000 * 1000 * 1000 * 1000;
  // added-models.json larger than this is not read at start.
  csWebUIMaxAddedModelsFileBytes = 32 * 1024 * 1024;

type
  EWebUICatalogueError = class(Exception);
  // <data>/added-models.json could not be written; the list did not change.
  EWebUIAddedModelsSaveError = class(Exception);
  // A missing file above csWebUIMaxMissingFileBytes; Message is for the page.
  EWebUIMissingFileTooLarge = class(Exception);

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
    // A request may choose the sampler (csWebUIOfferedSamplerIds).
    HasSamplers: boolean;
    // A request may ask for the high res fix ("highres_fix"); the enlarged
    // size obeys the side limit only.
    HasHighResFix: boolean;
    // POST /api/image may start from a picture ("strength").
    HasStartImage: boolean;
    // A request may name a style, a LoRA file of <data>/image-styles ("style").
    HasStyles: boolean;
    // The pipeline changes a picture by an instruction (POST /api/image-edit).
    CanEdit: boolean;
  end;

  // What an image entry's configs say (the family's values while it is not
  // on disk), read once per disk state by ImageConfigFacts.
  TWebUIImageConfigFacts = record
    Multiple, NativeSide: integer;  // side multiple, native side
    ModelSamplerPos: integer;       // the scheduler config's; -1: not read
    IsModelKarras: boolean;         // its use_karras_sigmas
    ModelSamplerNotice: string;     // SamplerNotice: what the sampler does not do
  end;

  // A file fetched from a full URL into the source's snapshot folder.
  TWebUIUrlFile = record
    URL: string;
    FileName: string;     // repo path ('/'-separated) below the snapshot folder
  end;

  // One Hub repository of a checkpoint and the files of it the loader reads,
  // or (LocalFilePath) the one file that is part of this program or was trained.
  TWebUICheckpointSource = record
    RepoId: string;
    Revision: string;
    // config.json, optional tokenizer.json and HubModelWeightLayouts
    // (THubFetcher.FetchModel semantics).
    IsModelRepo: boolean;
    FileNames: TStringArray;          // required
    OptionalFileNames: TStringArray;  // a 404 is skipped
    // An added model: the names of csWebUIChatOptionalFiles its repository did
    // not have when its file list was made.
    AbsentFileNames: TStringArray;
    // <stem>.safetensors.index.json with its shards, else <stem>.safetensors.
    WeightStems: TStringArray;
    UrlFiles: array of TWebUIUrlFile;
    // The absolute path of a "bundled_file" beside the catalogue file or of a
    // trained classifier's network file; '' for a Hub source. Such a source is
    // the entry's only one and has no RepoId.
    LocalFilePath: string;
    TrainedFolderName: string;    // a "trained_classifier" source's folder; ''
  end;

  // wciLocalFile: a file that is never downloaded (TWebUICheckpointSource.LocalFilePath).
  TWebUICheckpointItemKind = (wciRequired, wciOptional, wciUrl, wciWeights,
    wciLocalFile);

  // One download step of an entry.
  TWebUICheckpointItem = record
    Kind: TWebUICheckpointItemKind;
    SourcePos: integer;
    FileName: string;          // repo path; '' for wciWeights
    URL: string;               // wciUrl only
    Layouts: TStringArray;     // wciWeights only: tried in order
  end;
  TWebUICheckpointItems = array of TWebUICheckpointItem;

  // wdsUnusable: the file that is part of this program is missing or has not
  // the catalogue's size_bytes (only a bundled entry has this state).
  TWebUIDiskState = (wdsMissing, wdsPartial, wdsOnDisk, wdsUnusable);

  TWebUICheckpointEntry = class(TObject)
  public
    Id, Name, Task, Family, Description: string;
    // A version 1 entry is its own group: GroupId = Id, GroupName = Name.
    GroupId, GroupName: string;
    Variant: string;              // '' = the group names no variant
    Maker: string;                // '' = not stated (version 1)
    LicenceKind: string;          // one of csWebUILicenceKinds; '' = not stated
    ModelFolder: string;
    IsUploadedModel: boolean;
    IsAddedByUser: boolean;       // false: read from the catalogue path
    AddedMs: int64;               // when the user added it (Unix ms)
    SourceName: string;           // the catalogue file the entry came from
    // The last disk state read, guarded by the catalogue's state lock.
    StoredDiskState: TWebUIDiskState;
    StoredBytesOnDisk: int64;
    StoredMissingFiles: TStringArray;  // MissingFiles() of an on-disk entry
    StateGeneration: int64;       // the catalogue's generation when stored
    IsRecommended: boolean;
    CanEdit: boolean;             // catalogue "can_edit": the model edits pictures
    // Catalogue "attachments": what a chat message may carry to the model,
    // items of csWebUIAttachmentKindNames (uwebuiuploads).
    AttachmentKinds: TStringArray;
    Licence: string;              // '' = no licence note
    SizeBytes: int64;             // for display, progress and the space check
    RamBytes: int64;              // 0 = unknown
    IsRamLowerBound: boolean;     // RamBytes counts only part of the use
    RamBytesFP32: int64;          // chat: at --fp32; 0 = unknown
    // ImageConfigFacts's cache, guarded by its lock: the disk stamp it was
    // read at (-2: never) and the facts.
    ImageFactsStamp: int64;
    ImageFacts: TWebUIImageConfigFacts;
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
    // From the checkpoint folder; a part counts only when it can resume.
    // PresentFiles (may be nil) receives the paths of the finished files present.
    function DiskState(PresentFiles: TStrings; out BytesOnDisk: int64):
      TWebUIDiskState;
    // The optional files the entry names that are neither on disk nor marked
    // absent (csAbsentFileSuffix); empty for a model never downloaded.
    function MissingFiles(): TStringArray;
    // The bytes of FileCount missing files of an entry with BytesOnDisk; 0 when
    // unknown: the repository's other files have another size than those on disk.
    function MissingBytes(FileCount: integer; BytesOnDisk: int64): int64;
    // Removes the absent marks, so that the repository is asked again.
    procedure ForgetAbsentFiles();
    // True for an added model whose file list was made before this program
    // asked repositories for one of csWebUIChatOptionalFiles.
    function IsFileListOutdated(): boolean;
    // Absolute paths of every file the entry may have, present or not.
    procedure AddPossibleFiles(Files: TStrings);
    // True when VoiceId is one of VoiceIds.
    function HasVoice(const VoiceId: string): boolean;
    // True when the entry's file is part of this program (a "bundled_file"
    // source): never downloaded nor deleted.
    function IsBundled(): boolean;
    // True for a classifier the user trained (a "trained_classifier" source).
    function IsTrainedByUser(): boolean;
    // csBundledSourceField or csTrainedSourceField for an entry with such a
    // source, else ''.
    function LocalSourceField(): string;
    // The GET /api/catalogue object of the entry: no state, no disk access.
    function CatalogueJSON(): TJSONObject;
  public
    // CatalogueJSON as compressed text; set before the entry is listed.
    CatalogueObjectText: string;
  end;
  TWebUICheckpointEntryArray = array of TWebUICheckpointEntry;

  // What a loader needs: the entry and its snapshot folder per source.
  TWebUICheckpointLocal = record
    Entry: TWebUICheckpointEntry;
    SourceDirs: TStringArray;     // in catalogue source order
  end;

  // Test hook of TWebUICheckpointCatalogue.RescanAll (see OnScanRead).
  TWebUICatalogueHook = procedure;

  // The lists (entries, indexes, version, GET /api/catalogue body) change only
  // as a whole: a change of the models the user adds holds the scan lock, then
  // swaps them under the state and list locks; readers copy what they need
  // under the list lock. An entry leaving the list is freed only with the
  // catalogue, so jobs may keep entry pointers. Loads and DELETE of checkpoint
  // files take FilesLock, so a delete never removes files that a load is about
  // to read. Lock order: FilesLock, then a feature's lock, then the scan lock,
  // then the state lock, then the list lock (all three taken inside methods).
  // Whether a generation feature can use a catalogue entry of its task.
  TWebUIEntryTest = function(Entry: TWebUICheckpointEntry): boolean;

  TWebUICheckpointCatalogue = class(TObject)
  private
    // Never changed once listed, but for a rename (RenameUserEntry).
    FEntries: TWebUICheckpointEntryArray;
    FRetiredEntries: TFPList;     // entries taken out of the list
    // The names a rename replaced: kept, so a thread that read Name or
    // GroupName just before the rename still holds a live string.
    FRetiredNames: TStringList;
    FIdIndex: TStringList;        // sorted ids; Objects = the entry
    // Sorted lower-case "repo@revision"; Objects = TWebUISnapshotFolder, with
    // the entries that have a source there (only they can share files).
    FRepoIndex: TStringList;
    FVersion: string;
    FShippedVersion: string;      // the hash of the catalogue path's files
    FCatalogueText: string;
    // Guards the reads of the lists above; changes hold the scan lock too.
    FListLock: TCriticalSection;
    FAddedFileName: string;       // '' until LoadAddedModels
    // Why changes cannot be saved ('' = they can): the file could not be read.
    FAddedSaveProblem: string;
    FAddedObjects: TJSONArray;    // the listed added entries as saved
    FKeptAddedItems: TJSONArray;  // skipped items, saved back as they are
    FFilesLock: TCriticalSection;
    FReservedIds: TStringList;    // one line per reservation; guarded by FFilesLock
    // One RescanAll at a time; also serializes the changes of the lists.
    FScanLock: TCriticalSection;
    FRescanMinIntervalMs: integer;
    FOnScanRead: TWebUICatalogueHook;
    // Guards the stored disk states and the fields below.
    FStateLock: TCriticalSection;
    FIsScanned: boolean;
    FScannedMs: int64;
    FScanFinishedTick: QWord;
    FFolderBytes: int64;
    FEntryScanCount: int64;
    FGeneration: int64;           // grows with each refresh
    // Takes NewEntries and IdIndex (also on failure): checks the rules over
    // every file, then replaces the entries. HashText: every file read.
    procedure Commit(NewEntries: TFPList; IdIndex: TStringList;
      const SourceName, HashText: string);
    function IsScanned(): boolean;
    // FShippedVersion, or a hash of it and Objects (the added entries).
    function ListVersion(Objects: TJSONArray): string;
    // An entry from item ItemPos of added-models.json; EWebUICatalogueError.
    function ReadUserEntry(ItemObject: TJSONObject;
      ItemPos: integer): TWebUICheckpointEntry;
    // Caller holds FScanLock: writes Objects and FKeptAddedItems to
    // FAddedFileName; raises EWebUIAddedModelsSaveError.
    procedure SaveAddedModels(Objects: TJSONArray);
    // Caller holds FScanLock: lists Added (may be nil) after the entries,
    // unlists Removed (may be nil), takes NewObjects; rebuilds the version,
    // the indexes and the GET /api/catalogue body. With both, Added's one entry
    // takes Removed's place in the list.
    procedure PublishUserEntries(Added: TFPList; Removed: TWebUICheckpointEntry;
      NewObjects: TJSONArray);
    // Caller holds FScanLock: a new unique id for RepoId at Revision.
    function NewUserEntryId(const RepoId, Revision: string): string;
    // Caller holds FScanLock: Base (id characters), cut and numbered so no
    // listed or kept item has it.
    function UniqueUserEntryId(const Base: string): string;
    // Caller holds FScanLock: lists ItemObject with "id" Id after the entries
    // and saves the file.
    function ListUserEntry(ItemObject: TJSONObject;
      const Id: string): TWebUICheckpointEntry;
    // The added-models.json item of Id in FAddedObjects; -1.
    function AddedObjectPos(const Id: string): integer;
    function GetVersion(): string;
    function GetCatalogueText(): string;
  public
    constructor Create;
    destructor Destroy; override;
    // Replaces the entries with those of one version 1 file; raises
    // EWebUICatalogueError naming SourceName, the entry and the field.
    procedure LoadFromJSONText(const Text, SourceName: string);
    procedure LoadFromFile(const FileName: string);
    // Every <task>/<group>.json below Folder (docs/CATALOGUE.md gives the order).
    procedure LoadFromFolder(const Folder: string);
    // LoadFromFolder for a folder, else LoadFromFile. Drops the added entries:
    // call LoadAddedModels after it.
    procedure LoadFromPath(const Path: string);
    // Lists the models of FileName (<data>/added-models.json) after the
    // catalogue path's; one line per problem (docs/CATALOGUE.md "added-models.json").
    function LoadAddedModels(const FileName: string): string;
    // True when added-models.json may name a model that is not listed: the file
    // was left unread at its place, or an item of it is left out.
    function MayHideAddedModels(): boolean;
    function Count(): integer;
    // The entries in list order; the array never changes (a change swaps it).
    function Entries(): TWebUICheckpointEntryArray;
    function FindById(const Id: string): TWebUICheckpointEntry;
    // The entry whose first source is RepoId at Revision, letter case aside.
    function FindByRepo(const RepoId, Revision: string): TWebUICheckpointEntry;
    // The entry of Task marked "recommended" when it passes IsUsable, else
    // (only with IsUsable) the first entry of Task that passes; nil if none.
    function Recommended(const Task: string;
      IsUsable: TWebUIEntryTest = nil): TWebUICheckpointEntry;
    // Lists an added-models.json item (without "id": it gets a new one) and
    // saves the file; nil with Existing when its repository is listed already.
    function AddUserEntry(ItemObject: TJSONObject;
      out Existing: TWebUICheckpointEntry): TWebUICheckpointEntry;
    // Lists an added-models.json item of a classifier trained into
    // <data>/classifiers/<FolderName> (its source is set here) and saves the file.
    function AddTrainedEntry(ItemObject: TJSONObject;
      const FolderName: string): TWebUICheckpointEntry;
    // Renames the added entry Id in place (the same object) and saves the
    // file; nil when Id is not an added entry.
    function RenameUserEntry(const Id, NewName: string): TWebUICheckpointEntry;
    // Gives the added entry Id the optional files its repository has now, those
    // it lacks and the size of all its files, and saves the file. The entry
    // listed then is a new object unless nothing changed; nil when Id is not
    // an added entry with a repository.
    function RefreshUserEntry(const Id: string; const OptionalFiles,
      AbsentFiles: TStringArray; SizeBytes: int64): TWebUICheckpointEntry;
    // Unlists the added entry Id and saves the file; false when it is not one.
    function RemoveUserEntry(const Id: string): boolean;
    // Saves the added models unchanged: raises EWebUIAddedModelsSaveError when
    // RemoveUserEntry could not save, before the caller deletes any file.
    procedure RequireAddedModelsSavable();
    // The snapshot folders of an on-disk entry; false + a two-sentence
    // ErrorText for an unknown id or files that are not all downloaded.
    function ResolveLocal(const Id: string; out Local: TWebUICheckpointLocal;
      out ErrorText: string): boolean;
    // False with UnsafePath when a file Entry has or may have lies outside the
    // checkpoint folder or behind a link (IsSafeCheckpointPath).
    function AreEntryFilesSafe(Entry: TWebUICheckpointEntry;
      out UnsafePath: string): boolean;
    // Deletes Entry's files but ProtectedFiles, then the folders left empty;
    // false with UnsafePath (nothing deleted) or FirstUndeletedPath.
    function DeleteEntryFiles(Entry: TWebUICheckpointEntry;
      ProtectedFiles: TStrings; out FreedBytes: int64;
      out UnsafePath, FirstUndeletedPath: string): boolean;
    // Reserve under FilesLock; IsReserved / Unreserve take it themselves.
    procedure Reserve(const Id: string);
    procedure Unreserve(const Id: string);
    function IsReserved(const Id: string): boolean;
    // Entry and every entry with a source in one of its snapshot folders.
    function EntriesSharingFiles(Entry: TWebUICheckpointEntry):
      TWebUICheckpointEntryArray;
    // The stored disk state; the first call of any state method reads every
    // entry's files and the folder size once.
    function StoredDiskState(Entry: TWebUICheckpointEntry;
      out BytesOnDisk: int64): TWebUIDiskState;
    // MissingFiles() as last stored; empty unless every required file is there.
    function StoredMissingFiles(Entry: TWebUICheckpointEntry): TStringArray;
    // Re-reads Entry, EntriesSharingFiles(Entry) and the bytes of Entry's
    // snapshot folders. Called after each downloaded file, delete and load check.
    procedure RefreshEntryDiskStates(Entry: TWebUICheckpointEntry);
    // Re-reads every entry and walks the folder outside the state lock; false
    // when a scan ended less than RescanMinIntervalMs ago (its result stands).
    function RescanAll(): boolean;
    // Stored bytes below the checkpoint folder and when RescanAll last ran.
    procedure ReadScanTotals(out FolderBytes, ScannedMs: int64);
    // Entry disk reads since start (the scale check counts them).
    function EntryScanCount(): int64;
    property FilesLock: TCriticalSection read FFilesLock;
    // Default csWebUIRescanMinIntervalMs; the selftest sets 0 or more.
    property RescanMinIntervalMs: integer read FRescanMinIntervalMs
      write FRescanMinIntervalMs;
    // Selftest only: runs between a scan's disk reads and storing them.
    property OnScanRead: TWebUICatalogueHook read FOnScanRead write FOnScanRead;
    // A hash of every catalogue file read, in load order, and of the added
    // entries: changes whenever any field of any entry may have changed.
    property Version: string read GetVersion;
    // The GET /api/catalogue body, built once per change of the lists.
    property CatalogueText: string read GetCatalogueText;
    // Version and CatalogueText of the same change (one lock section).
    procedure ReadCatalogue(out AVersion, AText: string);
  end;

  // Builds the loaded checkpoint of Local on the compute lane (steps 7 to 10).
  TWebUICheckpointLoader = function(Job: TWebUIJob;
    const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint of object;

  // Downloads every file of one entry on the download lane. Completed files
  // stay on cancel or failure, so the next download resumes after them. Of an
  // entry on disk it fetches the missing optional files only.
  TWebUICheckpointDownloadJob = class(TWebUIJob)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FEntry: TWebUICheckpointEntry;
    FHubEndpoint: string;
    FSlot: TWebUICheckpointSlot;     // may be nil
    FIsMissingOnly: boolean;         // the entry is on disk but for optional files
    FExpectedBytes: int64;           // of the whole download, by the catalogue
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
    // Refreshes ACatalogue's stored states after each file and at the end;
    // ASlot learns of files a loaded model did not have.
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AEntry: TWebUICheckpointEntry; const AHubEndpoint: string;
      ASlot: TWebUICheckpointSlot = nil);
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

  // GET /api/catalogue, GET /api/checkpoint-states, GET /api/checkpoints/<id>,
  // POST /api/checkpoints/<id>/download, DELETE /api/checkpoints/<id>, POST /api/unload.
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
    // Caller holds FLock: adds state, disk_state, bytes_on_disk, job_id and
    // download_error of Entry (from its stored disk state) to Target, and
    // missing_files, missing_bytes and file_list_outdated where they apply.
    procedure AddEntryState(Target: TJSONObject; Entry: TWebUICheckpointEntry;
      const SlotState, SlotId: string);
    // Caller holds FLock: every field of Entry (GET /api/checkpoints/<id>);
    // Details: the registered fields, read before the lock (nil: read here).
    function EntryJSON(Entry: TWebUICheckpointEntry;
      const SlotState, SlotId: string; Details: TJSONObject = nil): TJSONObject;
    // folder, folder_bytes, free_bytes, scanned_ms and loaded_checkpoint.
    function FolderStateJSON(): TJSONObject;
    // Caller holds FilesLock and FLock: false with Status, ErrorCode and
    // ErrorText while Entry is in use or downloading, or (IsDeletingFiles) one
    // of its files is unsafe. Changes nothing. Verb: "deleted", "removed";
    // ButtonLabel: the button the in_use sentence asks to press again.
    function CheckFilesIdle(Entry: TWebUICheckpointEntry;
      IsDeletingFiles: boolean; const Verb, ButtonLabel: string;
      out Status: integer; out ErrorCode, ErrorText: string): boolean;
    // Caller holds FilesLock and FLock, after CheckFilesIdle: deletes Entry's
    // files that no other entry keeps; false as CheckFilesIdle. FailedVerb: "deleted completely".
    function DeleteIdleEntryFiles(Entry: TWebUICheckpointEntry;
      const FailedVerb: string; out FreedBytes: int64; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
    procedure HandleCatalogue(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleStates(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleDetail(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleAction(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleDelete(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleUnload(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // Deletes the folder of a trained classifier or uploaded model, then unlists it.
    function RemoveOwnedEntry(Entry: TWebUICheckpointEntry;
      IsKeepingFiles: boolean; out FreedBytes: int64; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
  public
    // The catalogue is not owned and must outlive the job system.
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      const AHubEndpoint: string = '');
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
    // catalogue_version.
    procedure AddSystemFields(Reply: TJSONObject); override;
    // The GET /api/checkpoint-states object without now_ms: the entries whose
    // state is not missing or that have a download_error.
    function StatesJSON(): TJSONObject;
    // The listed entry Id; nil after sending a 404.
    function FindEntryOr404(const Id: string;
      AResponse: TFPHTTPConnectionResponse): TWebUICheckpointEntry;
    // The "checkpoint" of GET /api/checkpoints/<id>; reads Entry's files first.
    function DetailJSON(Entry: TWebUICheckpointEntry): TJSONObject;
    // The id of Entry's queued or running download job, else of a new one.
    function StartDownload(Entry: TWebUICheckpointEntry): integer;
    // TWebUICheckpointCatalogue.RefreshUserEntry unless Id is downloading;
    // false with Status, ErrorCode and ErrorText (nothing changed then).
    function RefreshAddedEntry(const Id: string; const OptionalFiles,
      AbsentFiles: TStringArray; SizeBytes: int64;
      out Entry: TWebUICheckpointEntry; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
    // Under DELETE's rules deletes the added entry Id's files, unless
    // IsKeepingFiles, then unlists it; false (still listed) with the error.
    function RemoveAddedEntry(const Id: string; IsKeepingFiles: boolean;
      out FreedBytes: int64; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
    property Catalogue: TWebUICheckpointCatalogue read FCatalogue;
  end;

const
  csWebUIDiskStateNames: array[TWebUIDiskState] of string =
    ('missing', 'partial', 'on_disk', 'unusable');
  // The request id of the model's own sampler (its scheduler config's).
  csWebUIModelSamplerId = 'auto';
  // The csNNetSamplerOptions a request may choose, in page order. The others
  // are only named in records: Euler a and DPM++ 2M SDE made broken pictures
  // (owner's decision, tasklist.md), LCM needs an LCM-distilled model.
  csWebUIOfferedSamplerIds: array[0..3] of string =
    ('dpm++2m', 'euler', 'ddim', 'pndm');
  // The high res fix (TStableDiffusionPipeline.HighResScale): the scales the
  // page offers, the largest a request may ask.
  csWebUIImageHighResScales: array[0..1] of double = (1.5, 2);
  csWebUIImageMaxHighResScale = 4.0;
  csWebUIImageDefaultHighResScale = 1.5;
  csWebUIImageDefaultHighResStrength = 0.5;
  // How much an image changes the picture it starts from, 0 to 1.
  csWebUIImageDefaultStartStrength = 0.6;
  // How strongly a style acts: 1 is the LoRA file as its maker trained it.
  csWebUIImageMinStyleStrength = 0.1;
  csWebUIImageMaxStyleStrength = 2.0;
  csWebUIImageDefaultStyleStrength = 1.0;

// URL as the test server serves it: <Endpoint>/__url/<host>/<path>.
function TestHubURL(const Endpoint, URL: string): string;
// True when Path is a symbolic link; on Windows any reparse point (a junction
// too). The link itself is tested, never its target.
function IsSymbolicLink(const Path: string): boolean;
// True only when the system answers that nothing has this name; false when it
// could not look (rights, a disk error) and for a link whose target is gone.
function IsFileMissing(const FileName: string): boolean;
// Deletes Folder (absolute, not a root) and everything below it; a link is
// removed, never followed. True when nothing is left at Folder.
function RemoveFolderTree(const Folder: string): boolean;
// The first file left below Folder after a failed RemoveFolderTree; Folder
// itself when no file is left.
function FirstRemainingPath(const Folder: string): string;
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
// The task names for a message: quoted and joined with "or" (IsQuoted), else
// plain and joined with "and".
function WebUITaskListText(IsQuoted: boolean): string;
// True for a catalogue entry the Music feature loads.
function IsWebUIMusicEntry(Entry: TWebUICheckpointEntry): boolean;
// True for a catalogue entry the Image feature loads.
function IsWebUIImageEntry(Entry: TWebUICheckpointEntry): boolean;
// True for an entry the video features (uwebuivideo) load: Image Enlarge's
// models, Robust Video Matting and RetinaFace; "takes_video" of the catalogue reply.
function IsWebUIVideoEntry(Entry: TWebUICheckpointEntry): boolean;
// True for an entry that needs the request's "words", which name what to cut
// out or to find; "takes_words" of the catalogue reply.
function IsWebUIWordsEntry(Entry: TWebUICheckpointEntry): boolean;
// The family record of an image Family; false when it is not one.
function FindWebUIImageFamily(const Family: string;
  out Info: TWebUIImageFamilyInfo): boolean;
// The facts of an image entry's configs: from the checkpoint when on disk,
// else the family's; read once per disk state (a cache on the entry).
function ImageConfigFacts(Entry: TWebUICheckpointEntry): TWebUIImageConfigFacts;
// The largest side (a multiple of Facts.Multiple) and pixel count a
// request of an image entry may ask.
procedure ImageMaxSize(Entry: TWebUICheckpointEntry;
  const Facts: TWebUIImageConfigFacts; out MaxSide, MaxPixels: integer);
// The steps and guidance a request without them runs: the entry's defaults
// (the loader checked their range), else the family's.
function ImageDefaultSteps(Entry: TWebUICheckpointEntry): integer;
function ImageDefaultGuidance(Entry: TWebUICheckpointEntry): double;
// The csNNetSamplerOptions position of an offered sampler Id; -1 for
// csWebUIModelSamplerId, -2 for any other text.
function FindWebUIImageSampler(const Id: string): integer;
// The offered samplers for a message, joined with "," and "or": quoted ids
// ("auto" first) or, with IsNames, names; IsKarrasOnly: those using Karras.
function WebUIImageSamplerListText(IsKarrasOnly, IsNames: boolean): string;
// True when the sampler at SamplerPos (-1: the model's own) runs at Karras
// sigmas when asked; the model's own counts only once its config was read.
function ImageSamplerUsesKarras(const Facts: TWebUIImageConfigFacts;
  SamplerPos: integer): boolean;
// The sampler of Choice (a checked request or settings: "sampler",
// "karras_sigmas"), else the entry's defaults; KarrasChoice -1: the model's own.
procedure ImageSamplerChoice(Entry: TWebUICheckpointEntry; Choice: TJSONObject;
  out SamplerPos, KarrasChoice: integer);
// The first size preset, else a square of the family's default side.
procedure ImageDefaultSize(Entry: TWebUICheckpointEntry;
  out Width, Height: integer);
// {"max_prompt_chars", "negative_prompt", ... "seed_max"} of an image entry.
function ImageLimitsJSON(Entry: TWebUICheckpointEntry;
  const Facts: TWebUIImageConfigFacts): TJSONObject;
// The scale the page's high res fix starts on and the strength of a request
// without one: the entry's defaults.highres_scale / _strength, else the family's.
procedure ImageHighResDefaults(Entry: TWebUICheckpointEntry;
  out Scale, Strength: double);
// The entry's "defaults" with steps, guidance, width and height resolved, and
// the family's sampler, karras_sigmas, highres_scale and highres_strength.
function ImageDefaultsJSON(Entry: TWebUICheckpointEntry;
  const Facts: TWebUIImageConfigFacts): TJSONObject;
// The entry's defaults.seconds (the loader checked its range), else 10.
function MusicDefaultSeconds(Entry: TWebUICheckpointEntry): double;
// The request of a music entry with nothing set: guidance, top-k, temperature
// from its generation_config.json if valid, else MusicGen's; MusicDefaultSeconds.
function MusicCheckpointRequest(Entry: TWebUICheckpointEntry): TMusicGenRequest;
// {"max_prompt_chars", "seconds_min", ... "seed_max"} for GET /api/checkpoints/<id>.
function MusicLimitsJSON(): TJSONObject;
// The entry's "defaults" with seconds, guidance, top_k and temperature resolved.
function MusicDefaultsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// Value rounded to 4 decimals: a single-precision setting as the user typed it.
function WebUISettingNumber(Value: double): double;
// The job error when the loader of Name raised Reason.
function CheckpointLoadFailureText(const Name, Reason: string): string;
// The job error when the loader of Name raised E: too little memory is never
// worded as damaged files. SmallerText: the advice when memory ran out.
function CheckpointLoadExceptionText(const Name: string; E: Exception;
  const SmallerText: string): string;
// The two sentences of a bundled or trained entry whose file is missing or
// damaged (a trained one's record: the registered problem, read again).
function LocalFileUnusableText(Entry: TWebUICheckpointEntry): string;
// "<name> cannot be used: <Problem>. Delete this classifier and train it again."
function TrainedEntryProblemText(Entry: TWebUICheckpointEntry;
  const Problem: string): string;
// CheckpointLoadFailureText for a bundled entry: install again, not download.
function BundledLoadFailureText(Entry: TWebUICheckpointEntry;
  const Reason: string): string;

type
  // Why a trained entry's own files (beside its network file) cannot be used,
  // '' when they can.
  TWebUIEntryProblemFunc = function(Entry: TWebUICheckpointEntry): string;
  // A field of GET /api/checkpoints/<id> for an entry of a registered family;
  // nil leaves the field out.
  TWebUIEntryDetailFunc = function(Entry: TWebUICheckpointEntry): TJSONObject;
  // Adds a feature's fields to the "limits" an entry already has.
  TWebUIEntryLimitsAddProc = procedure(Entry: TWebUICheckpointEntry;
    Limits: TJSONObject);

// Lets the unit of a feature give the field Field of its family's entries.
procedure RegisterWebUIEntryDetail(const Family, Field: string;
  Detail: TWebUIEntryDetailFunc);
// Lets the trained classifiers' unit check their folders: DiskState then gives
// unusable when Problem answers a sentence.
procedure RegisterWebUITrainedEntryProblem(Problem: TWebUIEntryProblemFunc);
// RegisterWebUIEntryDetail of the field "limits".
procedure RegisterWebUIEntryLimits(const Family: string;
  Limits: TWebUIEntryDetailFunc);
// Lets the unit of a second feature of a family add to its entries' "limits"
// (built by the family's own code or RegisterWebUIEntryLimits).
procedure RegisterWebUIEntryLimitsAddition(const Family: string;
  Add: TWebUIEntryLimitsAddProc);
// <DataDir>/classifiers/<FolderName>/: the folder of one trained classifier.
function WebUIClassifierFolder(const DataDir, FolderName: string): string;
// A display name of a model the user adds: valid UTF-8 of 1 to
// csWebUIMaxAddedNameLength characters once trimmed, without control
// characters, text-direction marks or lone surrogates; false with ErrorText.
function CheckAddedModelName(const Name: string; out ErrorText: string): boolean;
// True for valid UTF-8 of 1 to MaxChars characters once trimmed, without
// control characters, text-direction marks or lone surrogates.
function IsWebUIDisplayText(const Text: string; MaxChars: integer): boolean;
// The job error when the engine cannot build the kind of model Name is
// (Reason: the engine's words); unlike the above, no damaged files.
function CheckpointKindFailureText(const Name, Reason: string): string;
// Extract only the OpenSSL loader's message. A Hub error can include a signed URL.
function OpenSSLLoadError(const Detail: string): string;
// The two-sentence failure text of a download of Entry that raised E while
// FileName was being fetched.
function DownloadFailureText(Entry: TWebUICheckpointEntry;
  const FileName: string; E: Exception; IsMissingOnly: boolean = false): string;
// Reserves Id (DELETE gets 409) until the caller's Catalogue.Unreserve and gives
// its folders; raises with a sentence, not reserved, when it is not on disk.
procedure ReserveLocalCheckpoint(Catalogue: TWebUICheckpointCatalogue;
  const Id: string; out Local: TWebUICheckpointLocal);
// Every load into the slot, on the compute lane: ReserveLocalCheckpoint, then
// Slot.EnsureLoaded with Loader, Settings and Kinds.
function BeginCheckpointLoad(Job: TWebUIJob;
  Catalogue: TWebUICheckpointCatalogue; Slot: TWebUICheckpointSlot;
  const Id: string; Loader: TWebUICheckpointLoader;
  const Settings: TWebUIEngineSettingValues;
  Kinds: TWebUIEngineSettingSet): TWebUILoadedCheckpoint;

implementation

uses
  {$IFDEF UNIX}Unix,{$ENDIF}
  Math, md5, uwebuiuploads;

var
  // Guards the ImageGeometry cache of every entry (HTTP threads read it).
  ImageGeometryLock: TCriticalSection;
  // RegisterWebUITrainedEntryProblem's function; nil: none registered.
  TrainedEntryProblem: TWebUIEntryProblemFunc;
  // RegisterWebUIEntryDetail: family names, field names and their functions.
  EntryDetailFamilies, EntryDetailFields: TStringArray;
  EntryDetailFuncs: array of TWebUIEntryDetailFunc;
  // RegisterWebUIEntryLimitsAddition: family names, and their procedures.
  EntryLimitsAddFamilies: TStringArray;
  EntryLimitsAddProcs: array of TWebUIEntryLimitsAddProc;

procedure RegisterWebUIEntryDetail(const Family, Field: string;
  Detail: TWebUIEntryDetailFunc);
begin
  SetLength(EntryDetailFamilies, Length(EntryDetailFamilies) + 1);
  EntryDetailFamilies[High(EntryDetailFamilies)] := Family;
  SetLength(EntryDetailFields, Length(EntryDetailFields) + 1);
  EntryDetailFields[High(EntryDetailFields)] := Field;
  SetLength(EntryDetailFuncs, Length(EntryDetailFuncs) + 1);
  EntryDetailFuncs[High(EntryDetailFuncs)] := Detail;
end;

procedure RegisterWebUITrainedEntryProblem(Problem: TWebUIEntryProblemFunc);
begin
  TrainedEntryProblem := Problem;
end;

procedure RegisterWebUIEntryLimits(const Family: string;
  Limits: TWebUIEntryDetailFunc);
begin
  RegisterWebUIEntryDetail(Family, 'limits', Limits);
end;

procedure RegisterWebUIEntryLimitsAddition(const Family: string;
  Add: TWebUIEntryLimitsAddProc);
begin
  SetLength(EntryLimitsAddFamilies, Length(EntryLimitsAddFamilies) + 1);
  EntryLimitsAddFamilies[High(EntryLimitsAddFamilies)] := Family;
  SetLength(EntryLimitsAddProcs, Length(EntryLimitsAddProcs) + 1);
  EntryLimitsAddProcs[High(EntryLimitsAddProcs)] := Add;
end;

// Runs the registered additions of Entry's family on Limits (nil: none).
procedure AddRegisteredEntryLimits(Entry: TWebUICheckpointEntry;
  Limits: TJSONObject);
var
  FamilyPos: integer;
begin
  if Limits = nil then exit;
  for FamilyPos := 0 to High(EntryLimitsAddFamilies) do
    if EntryLimitsAddFamilies[FamilyPos] = Entry.Family then
      EntryLimitsAddProcs[FamilyPos](Entry, Limits);
end;

// Adds to Target the registered fields of Entry's family that are not nil.
procedure AddRegisteredEntryDetails(Entry: TWebUICheckpointEntry;
  Target: TJSONObject);
var
  DetailPos: integer;
  Detail: TJSONObject;
begin
  for DetailPos := 0 to High(EntryDetailFamilies) do
    if EntryDetailFamilies[DetailPos] = Entry.Family then
    begin
      Detail := EntryDetailFuncs[DetailPos](Entry);
      if Detail <> nil then Target.Add(EntryDetailFields[DetailPos], Detail);
    end;
end;

function WebUIClassifierFolder(const DataDir, FolderName: string): string;
begin
  Result := IncludeTrailingPathDelimiter(DataDir) + csWebUIClassifiersFolder +
    PathDelim + FolderName + PathDelim;
end;

function BundledLoadFailureText(Entry: TWebUICheckpointEntry;
  const Reason: string): string;
begin
  Result := Format('%s could not be loaded (%s). Its file %s is part of this' +
    ' program and may be damaged: install the program again.', [Entry.Name,
    Reason, Entry.Sources[0].LocalFilePath]);
end;

function TrainedEntryProblemText(Entry: TWebUICheckpointEntry;
  const Problem: string): string;
begin
  Result := Format('%s cannot be used: %s', [Entry.Name, Problem]);
  if (Result <> '') and not (Result[Length(Result)] in ['.', '!', '?']) then
    Result := Result + '.';
  Result := Result + ' Delete this classifier and train it again.';
end;

function LocalFileUnusableText(Entry: TWebUICheckpointEntry): string;
var
  Problem: string;
begin
  if Entry.ModelFolder <> '' then
    Exit(Format('The folder for %s is missing or has changed. Check its files and add it again.', [Entry.Name]));
  if Entry.IsTrainedByUser() then
  begin
    Problem := '';
    // The network file is there: the record is what DiskState refused.
    if Assigned(TrainedEntryProblem) and (HubLocalFileSize(
      Entry.Sources[0].LocalFilePath) = Entry.SizeBytes) then
      Problem := TrainedEntryProblem(Entry);
    if Problem <> '' then Exit(TrainedEntryProblemText(Entry, Problem));
    Exit(Format('The file of %s, %s, is missing or damaged. Delete this' +
      ' classifier and train it again.', [Entry.Name,
      Entry.Sources[0].LocalFilePath]));
  end;
  Result := Format('%s is part of this program, but its file %s is missing' +
    ' or damaged. Install the program again to get the file back.',
    [Entry.Name, Entry.Sources[0].LocalFilePath]);
end;

const
  csIdChars = ['a'..'z', '0'..'9', '.', '_', '-'];
  csVoiceIdChars = ['a'..'z', '0'..'9', '_'];
  csMaxIdLength = 64;
  csEntryFields: array[0..17] of string = ('id', 'name', 'task', 'family',
    'description', 'recommended', 'size_bytes', 'ram_bytes',
    'ram_bytes_is_lower_bound', 'ram_bytes_fp32', 'licence',
    'sources', 'sources_from', 'voices', 'sizes', 'defaults', 'can_edit',
    'attachments');
  csRootFields: array[0..1] of string = ('version', 'checkpoints');
  // Version 2: one group per file; a variant's field replaces the group's.
  csGroupFields: array[0..17] of string = ('version', 'group', 'name', 'maker',
    'task', 'family', 'description', 'licence', 'licence_kind',
    'ram_bytes_is_lower_bound', 'sources', 'sources_from', 'voices', 'sizes',
    'defaults', 'variants', 'can_edit', 'attachments');
  csVariantFields: array[0..17] of string = ('id', 'variant', 'name',
    'description', 'recommended', 'size_bytes', 'ram_bytes',
    'ram_bytes_is_lower_bound', 'ram_bytes_fp32', 'licence',
    'licence_kind', 'sources',
    'sources_from', 'voices', 'sizes', 'defaults', 'can_edit', 'attachments');
  // The group fields that are not entry fields.
  csGroupOnlyFields: array[0..4] of string = ('version', 'group', 'name',
    'maker', 'variants');
  // An item of added-models.json: one chat entry or trained classifier with
  // its own group.
  csAddedEntryFields: array[0..12] of string = ('id', 'name', 'task', 'family',
    'description', 'size_bytes', 'licence', 'sources', 'maker',
    'added_by_user', 'added_ms', 'server_folder', 'uploaded_folder');
  csCatalogueFileExtension = '.json';
  // POST /api/checkpoints/<id> + this starts a download.
  csDownloadPathSuffix = '/download';
  // Sizes above 100 TB are typing mistakes.
  csMaxCatalogueBytes = csWebUIMaxCatalogueBytes;
  // Only in added-models.json (AbsentFileNames).
  csAbsentFilesField = 'absent_files';
  csSourceFields: array[0..7] of string = ('repo', 'revision', 'model_repo',
    'files', 'optional_files', csAbsentFilesField, 'weights', 'url_files');
  // A source that is part of this program has this field only.
  csBundledSourceField = 'bundled_file';
  // The source of a classifier the user trained has this field only: the
  // folder below <data>/classifiers, only in added-models.json.
  csTrainedSourceField = 'trained_classifier';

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

// True for a full Git commit id: 40 hexadecimal digits.
function IsWebUICommitId(const Text: string): boolean;
var
  CharPos: integer;
begin
  Result := Length(Text) = 40;
  for CharPos := 1 to Length(Text) do
    if not (Text[CharPos] in ['0'..'9', 'a'..'f', 'A'..'F']) then
      Result := false;
end;

const
  // The "family" values of each task (the loaders of the features) and the
  // source kind each family needs: csBundledSourceField, csTrainedSourceField,
  // or '' for Hub sources.
  csWebUITaskFamilies: array[0..20, 0..2] of string = (
    ('chat', csWebUIChatFamily, ''), ('speech', csWebUISpeechFamily, ''),
    ('music', csWebUIMusicFamily, ''),
    ('image', csWebUIStableDiffusionFamily, ''),
    ('image', csWebUIQwenImageFamily, ''),
    ('upscale', csWebUICAISuperResolutionFamily, csBundledSourceField),
    ('transcribe', csWebUIWhisperFamily, ''), ('cutout', csWebUIRVMFamily, ''),
    ('cutout', csWebUIBiRefNetFamily, ''),
    ('cutout', csWebUICLIPSegFamily, ''),
    ('colorize', csWebUIDDColorFamily, ''),
    ('blur', csWebUIDepthAnythingV2Family, ''),
    ('detect', csWebUIRtDetrFamily, ''), ('detect', csWebUIOwlViTFamily, ''),
    ('detect', csWebUIRetinaFaceFamily, ''),
    ('erase', csWebUILaMaFamily, ''),
    (csWebUITranslateTask, csWebUIMarianFamily, ''),
    (csWebUISearchTask, csWebUIBertEmbeddingFamily, ''),
    (csWebUIPhotoSearchTask, csWebUIClipFamily, ''),
    (csWebUIDescribeTask, csWebUIBlipFamily, ''),
    (csWebUIClassifyTask, csWebUIImageClassifierFamily, csTrainedSourceField));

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

function WebUITaskListText(IsQuoted: boolean): string;
begin
  if IsQuoted then Result := WebUIListText(csWebUITaskNames, true, ' or ')
  else Result := WebUIListText(csWebUITaskNames, false, ' and ');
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

// The source field Family's entries have as their one source
// (csBundledSourceField, csTrainedSourceField), or '' for Hub sources.
function WebUIFamilySourceField(const Family: string): string;
var
  FamilyPos: integer;
begin
  for FamilyPos := 0 to High(csWebUITaskFamilies) do
    if csWebUITaskFamilies[FamilyPos, 1] = Family then
      Exit(csWebUITaskFamilies[FamilyPos, 2]);
  Result := '';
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
     IsGuidanceTwoPasses: false; NativeSide: 512; MaxSideScale: 2; MaxPixelScale: 2;
     HasSamplers: true; HasHighResFix: true; HasStartImage: true;
     HasStyles: true; CanEdit: false),
    (Family: csWebUIQwenImageFamily;
     SizeMultiple: csQwenImage21ImageSideMultiple; MinSteps: 2;
     DefaultSteps: 18; DefaultGuidance: 1.0; IsNegativeGuided: true;
     IsGuidanceTwoPasses: true; NativeSide: 1024; MaxSideScale: 2; MaxPixelScale: 2;
     HasSamplers: false; HasHighResFix: false; HasStartImage: false;
     HasStyles: false; CanEdit: true));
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

function IsWebUIVideoEntry(Entry: TWebUICheckpointEntry): boolean;
begin
  Result := (Entry <> nil) and
    ((Entry.Family = csWebUICAISuperResolutionFamily) or
    (Entry.Family = csWebUIRVMFamily) or
    (Entry.Family = csWebUIRetinaFaceFamily));
end;

function IsWebUIWordsEntry(Entry: TWebUICheckpointEntry): boolean;
begin
  Result := (Entry <> nil) and ((Entry.Family = csWebUICLIPSegFamily) or
    (Entry.Family = csWebUIOwlViTFamily) or (Entry.Family = csWebUIClipFamily));
end;

function ImageConfigFacts(Entry: TWebUICheckpointEntry): TWebUIImageConfigFacts;
var
  Info: TWebUIImageFamilyInfo;
  BytesOnDisk, Stamp: int64;
  Pipeline: TStableDiffusionPipeline;
  Facts: TWebUIImageConfigFacts;
begin
  FindWebUIImageFamily(Entry.Family, Info);
  Stamp := -1;
  if Entry.DiskState(nil, BytesOnDisk) = wdsOnDisk then Stamp := BytesOnDisk;
  ImageGeometryLock.Enter;
  try
    if Entry.ImageFactsStamp <> Stamp then
    begin
      Facts := Default(TWebUIImageConfigFacts);
      Facts.Multiple := Info.SizeMultiple;
      Facts.NativeSide := Info.NativeSide;
      Facts.ModelSamplerPos := -1;
      if (Entry.Family = csWebUIStableDiffusionFamily) and (Stamp >= 0) then
      try
        // The constructor reads the JSON configs only.
        Pipeline := TStableDiffusionPipeline.Create(Entry.SnapshotDir(0));
        try
          if Pipeline.VaeScaleFactor > 0 then
            Facts.Multiple := Pipeline.VaeScaleFactor;
          if Pipeline.DefaultImageSize > 0 then
            Facts.NativeSide := Pipeline.DefaultImageSize;
          Facts.ModelSamplerPos := NNetSamplerOptionOf(Pipeline.Sampler,
            Pipeline.Scheduler.DPMSolverAlgorithm);
          Facts.IsModelKarras := Pipeline.KarrasSigmas;
          Facts.ModelSamplerNotice := Pipeline.SamplerNotice;
        finally
          Pipeline.Free;
        end;
      except
        on E: Exception do ; // the load reports a damaged checkpoint
      end;
      Entry.ImageFacts := Facts;
      Entry.ImageFactsStamp := Stamp;
    end;
    Result := Entry.ImageFacts;
  finally
    ImageGeometryLock.Leave;
  end;
end;

procedure ImageMaxSize(Entry: TWebUICheckpointEntry;
  const Facts: TWebUIImageConfigFacts; out MaxSide, MaxPixels: integer);
var
  Info: TWebUIImageFamilyInfo;
begin
  FindWebUIImageFamily(Entry.Family, Info);
  MaxSide := Max(Facts.Multiple, Facts.NativeSide * Info.MaxSideScale div
    Facts.Multiple * Facts.Multiple);
  MaxPixels := Facts.NativeSide * Facts.NativeSide * Info.MaxPixelScale;
end;

function FindWebUIImageSampler(const Id: string): integer;
var
  OfferedId: string;
begin
  if Id = csWebUIModelSamplerId then Exit(-1);
  for OfferedId in csWebUIOfferedSamplerIds do
    if OfferedId = Id then Exit(FindNNetSamplerOption(Id));
  Result := -2;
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

function WebUIImageSamplerListText(IsKarrasOnly, IsNames: boolean): string;
var
  Items: TStringArray;
  SamplerPos: integer;
  OfferedId: string;
begin
  Items := nil;
  if not (IsKarrasOnly or IsNames) then
    Insert('"' + csWebUIModelSamplerId + '"', Items, Length(Items));
  for OfferedId in csWebUIOfferedSamplerIds do
  begin
    SamplerPos := FindNNetSamplerOption(OfferedId);
    if not IsKarrasOnly or (csNNetSamplerOptions[SamplerPos].Method in
      csNNetKarrasSamplerMethods) then
      if IsNames then
        Insert(csNNetSamplerOptions[SamplerPos].Name, Items, Length(Items))
      else
        Insert('"' + OfferedId + '"', Items, Length(Items));
  end;
  Result := JoinWithOr(Items);
end;

function ImageSamplerUsesKarras(const Facts: TWebUIImageConfigFacts;
  SamplerPos: integer): boolean;
begin
  if SamplerPos < 0 then SamplerPos := Facts.ModelSamplerPos;
  Result := (SamplerPos >= 0) and
    (csNNetSamplerOptions[SamplerPos].Method in csNNetKarrasSamplerMethods);
end;

procedure ImageSamplerChoice(Entry: TWebUICheckpointEntry; Choice: TJSONObject;
  out SamplerPos, KarrasChoice: integer);
var
  DefaultPos: integer;
  Node: TJSONData;
begin
  DefaultPos := -1;
  if Entry.Defaults <> nil then
    DefaultPos := FindWebUIImageSampler(Entry.Defaults.Get('sampler',
      csWebUIModelSamplerId));
  SamplerPos := DefaultPos;
  Node := nil;
  if Choice <> nil then Node := Choice.Find('sampler');
  if Node is TJSONString then SamplerPos := FindWebUIImageSampler(Node.AsString);
  // The Karras default belongs to the default sampler; another one keeps
  // the model's own setting (as examples/StableDiffusion --sampler does).
  KarrasChoice := -1;
  Node := nil;
  if Choice <> nil then Node := Choice.Find('karras_sigmas');
  if (Node = nil) and (SamplerPos = DefaultPos) and (Entry.Defaults <> nil) then
    Node := Entry.Defaults.Find('karras_sigmas');
  if Node is TJSONBoolean then KarrasChoice := Ord(Node.AsBoolean);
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

function ImageLimitsJSON(Entry: TWebUICheckpointEntry;
  const Facts: TWebUIImageConfigFacts): TJSONObject;
var
  Info: TWebUIImageFamilyInfo;
  Multiple, MaxSide, MaxPixels, SamplerPos: integer;
  Samplers, Scales: TJSONArray;
  OfferedId: string;
  HighResScale: double;
begin
  FindWebUIImageFamily(Entry.Family, Info);
  Multiple := Facts.Multiple;
  ImageMaxSize(Entry, Facts, MaxSide, MaxPixels);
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
  if Info.HasHighResFix then
  begin
    Scales := TJSONArray.Create;
    for HighResScale in csWebUIImageHighResScales do
      Scales.Add(WebUISettingNumber(HighResScale));
    Result.Add('highres_fix', TJSONObject.Create(['scales', Scales,
      'scale_max', WebUISettingNumber(csWebUIImageMaxHighResScale)]));
  end;
  if Info.HasStartImage then
    Result.Add('start_image', TJSONObject.Create(['strength_default',
      WebUISettingNumber(csWebUIImageDefaultStartStrength),
      'input_pixels_max', csWebUIMaxUploadPixels,
      'input_side_max', csWebUIMaxUploadSide,
      'upload_bytes_max', csWebUIMaxUploadBytes, 'mask', true]));
  if Info.HasStyles then
    Result.Add('styles', TJSONObject.Create([
      'strength_min', WebUISettingNumber(csWebUIImageMinStyleStrength),
      'strength_max', WebUISettingNumber(csWebUIImageMaxStyleStrength),
      'strength_default', WebUISettingNumber(csWebUIImageDefaultStyleStrength)]));
  Samplers := TJSONArray.Create;
  Result.Add('samplers', Samplers);
  if not Info.HasSamplers then exit;
  for OfferedId in csWebUIOfferedSamplerIds do
  begin
    SamplerPos := FindNNetSamplerOption(OfferedId);
    Samplers.Add(TJSONObject.Create(['id', OfferedId, 'name',
      csNNetSamplerOptions[SamplerPos].Name, 'uses_karras_sigmas',
      ImageSamplerUsesKarras(Facts, SamplerPos)]));
  end;
  SamplerPos := Facts.ModelSamplerPos;
  if SamplerPos < 0 then Result.Add('model_sampler', TJSONNull.Create)
  else
    Result.Add('model_sampler', TJSONObject.Create(['id',
      csNNetSamplerOptions[SamplerPos].Id, 'name',
      csNNetSamplerOptions[SamplerPos].Name, 'karras_sigmas',
      Facts.IsModelKarras, 'notice', Facts.ModelSamplerNotice]));
end;

function ImageDefaultsJSON(Entry: TWebUICheckpointEntry;
  const Facts: TWebUIImageConfigFacts): TJSONObject;
var
  Width, Height, SamplerPos, KarrasChoice: integer;
  HighResScale, HighResStrength: double;
  Defaults: TJSONObject;
  Info: TWebUIImageFamilyInfo;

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
  FindWebUIImageFamily(Entry.Family, Info);
  if Info.HasSamplers then
  begin
    ImageSamplerChoice(Entry, nil, SamplerPos, KarrasChoice);
    if SamplerPos >= 0 then
      SetValue('sampler', TJSONString.Create(
        csNNetSamplerOptions[SamplerPos].Id))
    else SetValue('sampler', TJSONString.Create(csWebUIModelSamplerId));
    SetValue('karras_sigmas', TJSONBoolean.Create(
      ImageSamplerUsesKarras(Facts, SamplerPos) and ((KarrasChoice = 1) or
      ((KarrasChoice < 0) and Facts.IsModelKarras))));
  end;
  if Info.HasHighResFix then
  begin
    ImageHighResDefaults(Entry, HighResScale, HighResStrength);
    SetValue('highres_scale', TJSONFloatNumber.Create(
      WebUISettingNumber(HighResScale)));
    SetValue('highres_strength', TJSONFloatNumber.Create(
      WebUISettingNumber(HighResStrength)));
  end;
end;

procedure ImageHighResDefaults(Entry: TWebUICheckpointEntry;
  out Scale, Strength: double);
begin
  Scale := csWebUIImageDefaultHighResScale;
  Strength := csWebUIImageDefaultHighResStrength;
  if Entry.Defaults = nil then exit;
  Scale := Entry.Defaults.Get('highres_scale', Scale);
  Strength := Entry.Defaults.Get('highres_strength', Strength);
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
  Result := Format('%s could not be loaded (%s). ', [Name, Reason]);
  if Pos('missing tensor', Reason) > 0 then
    Result := Result + 'This program cannot read this kind of model file, so' +
      ' downloading it again is unlikely to help.'
  else
    Result := Result + 'If its files are damaged, delete it on the Models' +
      ' screen and download it again.';
end;

function CheckpointLoadExceptionText(const Name: string; E: Exception;
  const SmallerText: string): string;
begin
  if E is EOutOfMemory then
    Result := 'The server ran out of memory while loading ' + Name + '. ' +
      SmallerText
  else if E is EAccessViolation then
    // Code that does not check an allocation meets a nil pointer.
    Result := Name + ' could not be loaded: the program hit an internal error' +
      ' (Access violation). Too little free memory can cause this. Free some' +
      ' memory or choose a smaller model, then try again.'
  else
    Result := CheckpointLoadFailureText(Name, E.Message);
end;

function IsWebUIDisplayText(const Text: string; MaxChars: integer): boolean;
var
  CharPos, CharCount: integer;
  CodeUnit: word;
  Trimmed: string;
  WideName: UnicodeString;
begin
  Trimmed := Trim(Text);
  WideName := UTF8Decode(Trimmed);
  // Text that is not UTF-8 does not come back the same.
  Result := (Trimmed <> '') and (UTF8Encode(WideName) = Trimmed);
  CharCount := 0;
  CharPos := 1;
  while Result and (CharPos <= Length(WideName)) do
  begin
    CodeUnit := Ord(WideName[CharPos]);
    if (CodeUnit >= $D800) and (CodeUnit <= $DBFF) then
    begin
      // A surrogate pair is one character.
      Result := (CharPos < Length(WideName)) and
        (Ord(WideName[CharPos + 1]) >= $DC00) and
        (Ord(WideName[CharPos + 1]) <= $DFFF);
      Inc(CharPos);
    end
    else
      Result := not ((CodeUnit < 32) or ((CodeUnit >= 127) and
        (CodeUnit < 160)) or ((CodeUnit >= $DC00) and (CodeUnit <= $DFFF)) or
        (CodeUnit = $061C) or (CodeUnit = $200E) or (CodeUnit = $200F) or
        ((CodeUnit >= $202A) and (CodeUnit <= $202E)) or
        ((CodeUnit >= $2066) and (CodeUnit <= $2069)));
    Inc(CharCount);
    Inc(CharPos);
  end;
  Result := Result and (CharCount <= MaxChars);
end;

function CheckAddedModelName(const Name: string; out ErrorText: string): boolean;
begin
  ErrorText := '';
  Result := IsWebUIDisplayText(Name, csWebUIMaxAddedNameLength);
  if not Result then
    ErrorText := Format('The name must have 1 to %d characters, with no line' +
      ' breaks, control characters or text-direction marks. Type another' +
      ' name.', [csWebUIMaxAddedNameLength]);
end;

function CheckpointKindFailureText(const Name, Reason: string): string;
begin
  Result := Format('%s could not be loaded: this program cannot run this kind' +
    ' of model (%s). Choose another model on the Models screen.',
    [Name, Reason]);
end;

// The files_not_deleted sentence; FailedVerb: "deleted completely", "removed".
function FilesNotDeletedText(const Name, FailedVerb, Path: string): string;
begin
  Result := Format('%s was not %s: %s could not be deleted. Check that no' +
    ' other program uses it and the rights of its folder, then try again.',
    [Name, FailedVerb, Path]);
end;

// The unsafe_path sentence; Root: the folder the program deletes in.
function UnsafePathText(const Name, Verb, Path, Root: string): string;
begin
  Result := Format('%s was not %s: %s is a link to another place or lies' +
    ' outside %s, and this program deletes only files inside that folder.' +
    ' Delete the files by hand.', [Name, Verb, Path, Root]);
end;

// The 404 sentence of an id the list does not have.
function NoSuchModelText(const Id: string): string;
begin
  Result := Format('There is no model "%s" in the model list. Reload the page' +
    ' to see the current list.', [Id]);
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

function IsSymbolicLink(const Path: string): boolean;
var
  PathAttr: longint;
begin
  PathAttr := FileGetAttr(Path);
  Result := (PathAttr <> -1) and ((PathAttr and faSymLink) <> 0);
end;

function IsFileMissing(const FileName: string): boolean;
const
  csNoSuchFile = 2; // ENOENT, and ERROR_FILE_NOT_FOUND on Windows
  csNoSuchPath = 3; // ERROR_PATH_NOT_FOUND
var
  ErrorCode: integer;
begin
  Result := FileGetAttr(FileName) = -1;
  if not Result then exit;
  ErrorCode := GetLastOSError();
  Result := (ErrorCode = csNoSuchFile) or (ErrorCode = csNoSuchPath);
end;

function RemoveFolderTree(const Folder: string): boolean;
var
  Info: TSearchRec;
  Path, Prefix: string;
begin
  Path := ExcludeTrailingPathDelimiter(Folder);
  // An empty, relative or root path would delete from somewhere unmeant.
  if (Path = '') or (ExpandFileName(Path) <> Path) or
    (ExtractFileDir(Path) = Path) then Exit(false);
  if IsSymbolicLink(Path) then
  begin
    // A Windows link to a folder goes with RemoveDir, not DeleteFile.
    if not DeleteFile(Path) then RemoveDir(Path);
    Exit(not IsSymbolicLink(Path));
  end;
  Prefix := IncludeTrailingPathDelimiter(Path);
  if FindFirst(Prefix + '*', faAnyFile or faSymLink, Info) = 0 then
  try
    repeat
      if (Info.Name = '.') or (Info.Name = '..') then continue;
      if (Info.Attr and (faDirectory or faSymLink)) <> 0 then
        RemoveFolderTree(Prefix + Info.Name)
      else DeleteFile(Prefix + Info.Name);
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
  end;
  RemoveDir(Path);
  Result := not DirectoryExists(Path) and not FileExists(Path);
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

function FirstRemainingPath(const Folder: string): string;
var
  Info: TSearchRec;
  Prefix: string;
begin
  Result := ExcludeTrailingPathDelimiter(Folder);
  Prefix := IncludeTrailingPathDelimiter(Folder);
  if FindFirst(Prefix + '*', faAnyFile or faSymLink, Info) <> 0 then
  begin
    FindClose(Info);
    exit;
  end;
  try
    repeat
      if (Info.Name = '.') or (Info.Name = '..') then continue;
      if (Info.Attr and (faDirectory or faSymLink)) = faDirectory then
        Exit(FirstRemainingPath(Prefix + Info.Name));
      Exit(Prefix + Info.Name);
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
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

function OpenSSLLoadError(const Detail: string): string;
var
  LowerDetail: string;
begin
  LowerDetail := LowerCase(Detail);
  if Pos('could not initialize openssl library', LowerDetail) > 0 then
    Result := 'Could not initialize OpenSSL library'
  else if Pos('failed to load openssl library', LowerDetail) > 0 then
    Result := 'Failed to load OpenSSL library'
  else Result := '';
end;

function DownloadFailureText(Entry: TWebUICheckpointEntry;
  const FileName: string; E: Exception; IsMissingOnly: boolean = false): string;
var
  Status: integer;
  FileText, LoadError, Resume, Again: string;
begin
  if E is EWebUIMissingFileTooLarge then Exit(E.Message);
  Resume := 'press Continue download';
  Again := 'Press Download to try again';
  // The model itself is whole, so the page's button has another name.
  if IsMissingOnly then
  begin
    Resume := 'try again';
    Again := 'Try again in a few minutes';
  end;
  Status := HubStatusNotHttp;
  if E is EHubError then Status := EHubError(E).Status;
  if (Status = HubStatusConnection) or (E is EInOutError) then
  begin
    LoadError := OpenSSLLoadError(E.Message);
    if LoadError <> '' then Exit(Format('The download of %s stopped. %s.',
      [Entry.Name, LoadError]));
  end;
  FileText := FileName;
  if FileText = '' then FileText := 'a file';
  if E is EHubNoWeights then
    FileText := JoinWithOr(EHubNoWeights(E).TriedNames);
  if (E is EHubDiskError) or (E is EStreamError) or (E is EInOutError) then
    Result := Format('The download of %s stopped because %s could not be' +
      ' written in %s. Free some disk space, then %s.',
      [Entry.Name, FileText, ExcludeTrailingPathDelimiter(HubGetCacheDir),
      Resume])
  else if Status = 404 then
    Result := Format('The download of %s stopped because the download server' +
      ' has no file %s. The model list of this program may be out of date;' +
      ' choose another model on the Models screen.', [Entry.Name, FileText])
  else if (Status = 401) or (Status = 403) then
    Result := Format('The download server refused the file %s of %s.' +
      ' This model may need a Hugging Face token: set HF_TOKEN, start the' +
      ' program again, then %s.', [FileText, Entry.Name,
      BoolToStr(IsMissingOnly, 'try again', 'press Download')])
  else if Status >= 500 then
    Result := Format('The download server had a problem (it could not send' +
      ' %s of %s). Wait a few minutes, then %s.', [FileText, Entry.Name, Resume])
  else if Status = HubStatusConnection then
    Result := Format('The download of %s stopped because the connection to' +
      ' the download server failed. Check the internet connection, then' +
      ' %s.', [Entry.Name, Resume])
  else if Status > 0 then
    Result := Format('The download server had a problem (it did not send %s' +
      ' of %s). %s.', [FileText, Entry.Name, Again])
  else
    Result := Format('The download of %s stopped (%s). %s.', [Entry.Name,
      E.Message, Again]);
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
  ImageFactsStamp := -2;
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
    if Source.LocalFilePath <> '' then
    begin
      ItemPos := AddItem(wciLocalFile);
      ItemList[ItemPos].FileName := ExtractFileName(Source.LocalFilePath);
      continue;
    end;
    RequiredNames := nil;
    if Source.IsModelRepo then
      RequiredNames := AppendString(RequiredNames, HubConfigFileName);
    for NamePos := 0 to High(Source.FileNames) do
      if not IsStringInList(Source.FileNames[NamePos], RequiredNames) then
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
      if not IsStringInList(OptionalNames[NamePos], RequiredNames) and
        not IsStringInList(OptionalNames[NamePos],
        Copy(OptionalNames, 0, NamePos)) then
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
  if ModelFolder <> '' then Exit(ModelFolder);
  if Sources[SourcePos].LocalFilePath <> '' then
    Result := ExtractFileDir(Sources[SourcePos].LocalFilePath)
  else
    Result := ExtractFileDir(HubLocalPath(Sources[SourcePos].RepoId,
      HubConfigFileName, Sources[SourcePos].Revision));
end;

function TWebUICheckpointEntry.ItemPath(const Item: TWebUICheckpointItem): string;
begin
  if ModelFolder <> '' then Exit(IncludeTrailingPathDelimiter(ModelFolder) + Item.FileName);
  if Item.Kind = wciLocalFile then Result := Sources[Item.SourcePos].LocalFilePath
  else
    Result := HubLocalPath(Sources[Item.SourcePos].RepoId, Item.FileName,
      Sources[Item.SourcePos].Revision);
end;

function TWebUICheckpointEntry.IsBundled(): boolean;
begin
  Result := (Length(Sources) = 1) and (Sources[0].LocalFilePath <> '') and
    (Sources[0].TrainedFolderName = '');
end;

function TWebUICheckpointEntry.IsTrainedByUser(): boolean;
begin
  Result := (Length(Sources) = 1) and (Sources[0].TrainedFolderName <> '');
end;

function TWebUICheckpointEntry.LocalSourceField(): string;
begin
  if IsTrainedByUser() then Result := csTrainedSourceField
  else if IsBundled() then Result := csBundledSourceField
  else Result := '';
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
  Found, PossibleFiles: TStringList;
  PartBytes: int64;
  IsComplete, HasPart: boolean;
  ProblemPath: string;
begin
  if ModelFolder <> '' then
  begin
    BytesOnDisk := 0;
    if not IsSafeCheckpointPath(ExtractFileDrive(ModelFolder) + PathDelim,
      ModelFolder + PathDelim + HubConfigFileName, ProblemPath) then Exit(wdsUnusable);
  end;
  if LocalSourceField() <> '' then
  begin
    // Present and of the catalogue's size, else unusable (never partial).
    BytesOnDisk := Max(0, HubLocalFileSize(Sources[0].LocalFilePath));
    if BytesOnDisk = SizeBytes then
    begin
      if PresentFiles <> nil then PresentFiles.Add(Sources[0].LocalFilePath);
      if IsTrainedByUser() and Assigned(TrainedEntryProblem) and
        (TrainedEntryProblem(Self) <> '') then Exit(wdsUnusable);
      Exit(wdsOnDisk);
    end;
    Exit(wdsUnusable);
  end;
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
      else if (ModelFolder <> '') and IsSymbolicLink(ItemPath(ItemList[ItemPos])) then
        IsComplete := false
      else if FileExists(ItemPath(ItemList[ItemPos])) then
        Found.Add(ItemPath(ItemList[ItemPos]))
      else if ItemList[ItemPos].Kind <> wciOptional then
        IsComplete := false;
    end;
    BytesOnDisk := 0;
    for FilePos := 0 to Found.Count - 1 do
      Inc(BytesOnDisk, Max(0, HubLocalFileSize(Found[FilePos])));
    if PresentFiles <> nil then PresentFiles.AddStrings(Found);
    if (ModelFolder <> '') and (not IsComplete or (BytesOnDisk <> SizeBytes)) then Exit(wdsUnusable);
    if IsComplete then Exit(wdsOnDisk);
    HasPart := false;
    PossibleFiles := TStringList.Create;
    try
      PossibleFiles.Sorted := true;
      PossibleFiles.Duplicates := dupIgnore;
      AddPossibleFiles(PossibleFiles);
      for FilePos := 0 to PossibleFiles.Count - 1 do
      begin
        if Found.IndexOf(PossibleFiles[FilePos]) >= 0 then continue;
        PartBytes := HubPartFileSize(PossibleFiles[FilePos]);
        if PartBytes > 0 then HasPart := true;
        Inc(BytesOnDisk, PartBytes);
      end;
    finally
      PossibleFiles.Free;
    end;
    if HasPart or (Found.Count > 0) then Result := wdsPartial
    else Result := wdsMissing;
  finally
    Found.Free;
  end;
end;

function TWebUICheckpointEntry.MissingFiles(): TStringArray;
var
  ItemList: TWebUICheckpointItems;
  ItemPos: integer;
  FilePath: string;
begin
  Result := nil;
  if (ModelFolder <> '') or (LocalSourceField() <> '') then exit;
  ItemList := Items();
  for ItemPos := 0 to High(ItemList) do
  begin
    if ItemList[ItemPos].Kind <> wciOptional then continue;
    FilePath := ItemPath(ItemList[ItemPos]);
    if not FileExists(FilePath) and
      not FileExists(FilePath + csAbsentFileSuffix) then
      Result := AppendString(Result, ItemList[ItemPos].FileName);
  end;
end;

function TWebUICheckpointEntry.MissingBytes(FileCount: integer;
  BytesOnDisk: int64): int64;
begin
  Result := SizeBytes - BytesOnDisk;
  if (Result < 0) or (Result > FileCount * csWebUIMaxMissingFileBytes) then
    Result := 0;
end;

procedure TWebUICheckpointEntry.ForgetAbsentFiles();
var
  ItemList: TWebUICheckpointItems;
  ItemPos: integer;
  MarkPath: string;
begin
  ItemList := Items();
  for ItemPos := 0 to High(ItemList) do
  begin
    if ItemList[ItemPos].Kind <> wciOptional then continue;
    MarkPath := ItemPath(ItemList[ItemPos]) + csAbsentFileSuffix;
    if FileExists(MarkPath) then DeleteFile(MarkPath);
  end;
end;

function TWebUICheckpointEntry.IsFileListOutdated(): boolean;
var
  NamePos: integer;
begin
  Result := false;
  if not IsAddedByUser or (ModelFolder <> '') or (LocalSourceField() <> '') or
    (Task <> csWebUITaskNames[0]) then exit;
  for NamePos := 0 to High(csWebUIChatOptionalFiles) do
    if not IsStringInList(csWebUIChatOptionalFiles[NamePos],
      Sources[0].FileNames) and
      not IsStringInList(csWebUIChatOptionalFiles[NamePos],
      Sources[0].OptionalFileNames) and
      not IsStringInList(csWebUIChatOptionalFiles[NamePos],
      Sources[0].AbsentFileNames) then Exit(true);
end;

function TWebUICheckpointEntry.HasVoice(const VoiceId: string): boolean;
begin
  Result := IsStringInList(VoiceId, VoiceIds);
end;

// Text as a JSON string, null when it is ''.
function TextOrNullJSON(const Text: string): TJSONData;
begin
  if Text = '' then Result := TJSONNull.Create()
  else Result := TJSONString.Create(Text);
end;

function TWebUICheckpointEntry.CatalogueJSON(): TJSONObject;
begin
  Result := TJSONObject.Create([
    'id', Id,
    'group', GroupId,
    'group_name', GroupName]);
  Result.Add('variant', TextOrNullJSON(Variant));
  Result.Add('name', Name);
  Result.Add('task', Task);
  Result.Add('family', Family);
  Result.Add('maker', TextOrNullJSON(Maker));
  Result.Add('description', Description);
  Result.Add('size_bytes', TJSONInt64Number.Create(SizeBytes));
  if RamBytes > 0 then
    Result.Add('ram_bytes', TJSONInt64Number.Create(RamBytes))
  else Result.Add('ram_bytes', TJSONNull.Create());
  Result.Add('ram_bytes_is_lower_bound', IsRamLowerBound);
  if RamBytesFP32 > 0 then
    Result.Add('ram_bytes_fp32', TJSONInt64Number.Create(RamBytesFP32))
  else Result.Add('ram_bytes_fp32', TJSONNull.Create());
  Result.Add('licence', TextOrNullJSON(Licence));
  Result.Add('licence_kind', TextOrNullJSON(LicenceKind));
  Result.Add('recommended', IsRecommended);
  Result.Add('added_by_user', IsAddedByUser);
  Result.Add('bundled', IsBundled());
  Result.Add('trained_by_user', IsTrainedByUser());
  if ModelFolder = '' then Result.Add('repo', TextOrNullJSON(Sources[0].RepoId))
  else
  begin
    Result.Add('repo', TJSONNull.Create());
    Result.Add('model_folder', ModelFolder);
    Result.Add('external', not IsUploadedModel);
  end;
  Result.Add('can_edit', CanEdit);
  Result.Add('takes_video', IsWebUIVideoEntry(Self));
  Result.Add('takes_words', IsWebUIWordsEntry(Self));
  Result.Add('attachments', StringArrayJSON(AttachmentKinds));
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

// Adds the entries of one catalogue file to NewEntries and IdIndex: FolderTask
// '' = a lone file (version 1), else the task folder that holds it (version 2);
// AddedPos >= 0: Text is that item of added-models.json (FolderTask unused).
procedure ReadCatalogueText(const Text, SourceName, FolderTask: string;
  NewEntries: TFPList; IdIndex: TStringList; AddedPos: integer = -1);
var
  Root: TJSONData;
  RootObject, EntryObject: TJSONObject;
  EntryPos: integer;
  Entry: TWebUICheckpointEntry;
  ContextText, ContextWord, NameProblem: string;
  ExpectedVersion: integer;

  // The sentence that ends every error: what the reader of the log may do.
  function FixText(): string;
  begin
    if AddedPos >= 0 then Result := ' The model is left out of the list.'
    else Result := ' Fix the file, or pass another with --catalogue.';
  end;

  procedure Fail(const What: string);
  begin
    raise EWebUICatalogueError.Create(SourceName + ': ' + ContextText + What +
      FixText());
  end;

  procedure CheckKnownFields(Obj: TJSONObject; const Known: array of string;
    const Where: string);
  var
    Unknown: string;
  begin
    Unknown := FirstUnknownField(Obj, Known);
    if Unknown <> '' then
      Fail(Format('%sfield "%s" is not known.', [Where, Unknown]));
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

  // A {"bundled_file": "<name>"} source: a plain file name beside the
  // catalogue file, the entry's only source, never in added-models.json.
  function BundledSource(SourceObject: TJSONObject; const Where: string;
    SourceCount: integer): TWebUICheckpointSource;
  var
    FileName: string;
  begin
    if AddedPos >= 0 then
      Fail(Where + 'field "bundled_file" is only for the catalogue path.');
    if SourceCount <> 1 then
      Fail(Where + 'a "bundled_file" source must be the only source.');
    CheckKnownFields(SourceObject, [csBundledSourceField], Where);
    FileName := NeedString(SourceObject, csBundledSourceField, Where, true);
    if (FileName <> ExtractFileName(FileName)) or (Pos('/', FileName) > 0) or
      (Pos('\', FileName) > 0) or (Pos(':', FileName) > 0) or
      (FileName[1] = '.') then
      Fail(Format('%sfield "%s": "%s" must be the name of a file in the' +
        ' folder of this catalogue file.', [Where, csBundledSourceField,
        FileName]));
    Result := Default(TWebUICheckpointSource);
    Result.LocalFilePath := IncludeTrailingPathDelimiter(ExtractFileDir(
      ExpandFileName(SourceName))) + FileName;
  end;

  // A {"trained_classifier": "<folder>"} source: a folder below
  // <data>/classifiers, the entry's only source, only in added-models.json.
  function TrainedSource(SourceObject: TJSONObject; const Where: string;
    SourceCount: integer): TWebUICheckpointSource;
  var
    FolderName: string;
    CharPos: integer;
  begin
    if AddedPos < 0 then
      Fail(Format('%sfield "%s" is only for added-models.json.', [Where,
        csTrainedSourceField]));
    if SourceCount <> 1 then
      Fail(Format('%sa "%s" source must be the only source.', [Where,
        csTrainedSourceField]));
    CheckKnownFields(SourceObject, [csTrainedSourceField], Where);
    FolderName := NeedString(SourceObject, csTrainedSourceField, Where, true);
    for CharPos := 1 to Length(FolderName) do
      if not (FolderName[CharPos] in ['0'..'9', '-']) or (CharPos > 40) then
        Fail(Format('%sfield "%s": "%s" is not the name of a folder of' +
          ' trained classifiers.', [Where, csTrainedSourceField, FolderName]));
    Result := Default(TWebUICheckpointSource);
    Result.LocalFilePath := WebUIClassifierFolder(ExtractFileDir(
      ExpandFileName(SourceName)), FolderName) + csWebUIClassifierModelFile;
    Result.TrainedFolderName := FolderName;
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
      if SourceObject.Find(csBundledSourceField) <> nil then
      begin
        Entry.Sources[SourcePos] := BundledSource(SourceObject, Where,
          SourceList.Count);
        continue;
      end;
      if SourceObject.Find(csTrainedSourceField) <> nil then
      begin
        Entry.Sources[SourcePos] := TrainedSource(SourceObject, Where,
          SourceList.Count);
        continue;
      end;
      CheckKnownFields(SourceObject, csSourceFields, Where);
      if (AddedPos < 0) and (SourceObject.Find(csAbsentFilesField) <> nil) then
        Fail(Format('%sfield "%s" belongs to added-models.json only.', [Where,
          csAbsentFilesField]));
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
      Source.AbsentFileNames := NeedPathList(SourceObject, csAbsentFilesField,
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
    if not IsStringInList(Entry.DefaultVoice, Entry.VoiceIds) then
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

  // Refuses an id or group name that cannot be a folder or URL segment.
  procedure CheckIdText(const Field, Value, Where: string);
  var
    CharPos: integer;
  begin
    if Length(Value) > csMaxIdLength then
      Fail(Format('%sfield "%s" is longer than %d characters.', [Where, Field,
        csMaxIdLength]));
    for CharPos := 1 to Length(Value) do
      if not (Value[CharPos] in csIdChars) then
        Fail(Format('%sfield "%s" may hold only a-z, 0-9, ".", "_" and "-".',
          [Where, Field]));
    if (Value = '.') or (Value = '..') then
      Fail(Format('%sfield "%s" must not be "." or "..".', [Where, Field]));
    if (AddedPos < 0) and (Copy(Value, 1, Length(csWebUIAddedIdPrefix)) =
      csWebUIAddedIdPrefix) then
      Fail(Format('%sfield "%s" must not start with "%s"; that is kept for the' +
        ' models the user adds.', [Where, Field, csWebUIAddedIdPrefix]));
    if (AddedPos >= 0) and (Copy(Value, 1, Length(csWebUIAddedIdPrefix)) <>
      csWebUIAddedIdPrefix) then
      Fail(Format('%sfield "%s" must start with "%s".', [Where, Field,
        csWebUIAddedIdPrefix]));
  end;

  // defaults.edit_pixels and defaults.edit_steps: both on an entry with
  // "can_edit" true (POST /api/image-edit reads them), on no other;
  // FamilyInfo: the entry's family when it can edit.
  procedure CheckEditDefaults(const FamilyInfo: TWebUIImageFamilyInfo);
  var
    PixelsNode, StepsNode: TJSONData;
  begin
    PixelsNode := nil;
    StepsNode := nil;
    if Entry.Defaults <> nil then
    begin
      PixelsNode := Entry.Defaults.Find('edit_pixels');
      StepsNode := Entry.Defaults.Find('edit_steps');
    end;
    if not Entry.CanEdit then
    begin
      if (PixelsNode <> nil) or (StepsNode <> nil) then
        Fail('fields "defaults", "edit_pixels" and "edit_steps" belong to an' +
          ' entry with "can_edit" true.');
      exit;
    end;
    if (PixelsNode = nil) or (StepsNode = nil) then
      Fail('an entry with "can_edit" true needs "defaults", "edit_pixels"' +
        ' (the pixels of an edited picture) and "edit_steps".');
    if not IsWholeNumberIn(PixelsNode, csWebUIImageMinEditPixels,
      csWebUIImageMaxEditPixels) then
      Fail(Format('field "defaults", "edit_pixels" must be a whole number from' +
        ' %d to %d.', [csWebUIImageMinEditPixels, csWebUIImageMaxEditPixels]));
    if not IsWholeNumberIn(StepsNode, FamilyInfo.MinSteps,
      csWebUIImageMaxSteps) then
      Fail(Format('field "defaults", "edit_steps" must be a whole number from' +
        ' %d to %d.', [FamilyInfo.MinSteps, csWebUIImageMaxSteps]));
  end;

  // defaults.sampler (an offered id or "auto") and defaults.karras_sigmas
  // (true only with a sampler that uses Karras sigmas) of an image entry.
  procedure CheckSamplerDefaults(Defaults: TJSONObject;
    const FamilyInfo: TWebUIImageFamilyInfo);
  var
    SamplerNode, KarrasNode: TJSONData;
    SamplerPos: integer;
  begin
    SamplerNode := Defaults.Find('sampler');
    KarrasNode := Defaults.Find('karras_sigmas');
    if (SamplerNode = nil) and (KarrasNode = nil) then exit;
    if not FamilyInfo.HasSamplers then
      Fail(Format('fields "defaults", "sampler" and "karras_sigmas" do not' +
        ' belong to family "%s", which has no sampler choice.', [Entry.Family]));
    SamplerPos := -1;
    if SamplerNode <> nil then
    begin
      if SamplerNode is TJSONString then
        SamplerPos := FindWebUIImageSampler(SamplerNode.AsString)
      else SamplerPos := -2;
      if SamplerPos = -2 then
        Fail('field "defaults", "sampler" must be ' +
          WebUIImageSamplerListText(false, false) + '.');
    end;
    if (KarrasNode <> nil) and not (KarrasNode is TJSONBoolean) then
      Fail('field "defaults", "karras_sigmas" must be true or false.');
    if (KarrasNode <> nil) and KarrasNode.AsBoolean and ((SamplerPos < 0) or
      not (csNNetSamplerOptions[SamplerPos].Method in
      csNNetKarrasSamplerMethods)) then
      Fail('field "defaults", "karras_sigmas" true needs a "sampler" that uses' +
        ' Karras sigmas: ' + WebUIImageSamplerListText(true, false) + '.');
  end;

  // defaults.highres_scale (a scale the page offers) and
  // defaults.highres_strength ((0, 1]) of an image entry.
  procedure CheckHighResDefaults(Defaults: TJSONObject;
    const FamilyInfo: TWebUIImageFamilyInfo);
  var
    ScaleNode, StrengthNode: TJSONData;
    HighResScale: double;
    IsOffered: boolean;
    ScaleTexts: TStringArray;
  begin
    ScaleNode := Defaults.Find('highres_scale');
    StrengthNode := Defaults.Find('highres_strength');
    if (ScaleNode = nil) and (StrengthNode = nil) then exit;
    if not FamilyInfo.HasHighResFix then
      Fail(Format('fields "defaults", "highres_scale" and "highres_strength"' +
        ' do not belong to family "%s", which has no high res fix.',
        [Entry.Family]));
    if ScaleNode <> nil then
    begin
      IsOffered := false;
      ScaleTexts := nil;
      for HighResScale in csWebUIImageHighResScales do
      begin
        IsOffered := IsOffered or ((ScaleNode is TJSONNumber) and
          (ScaleNode.AsFloat = HighResScale));
        SetLength(ScaleTexts, Length(ScaleTexts) + 1);
        ScaleTexts[High(ScaleTexts)] := Format('%g', [HighResScale]);
      end;
      if not IsOffered then
        Fail('field "defaults", "highres_scale" must be ' +
          JoinWithOr(ScaleTexts) + '.');
    end;
    if (StrengthNode <> nil) and not (IsWebUINumberIn(StrengthNode, 0, 1,
      false) and (StrengthNode.AsFloat > 0)) then
      Fail('field "defaults", "highres_strength" must be a number above 0 and' +
        ' at most 1.');
  end;

  // "attachments": on a chat entry, distinct items of csWebUIAttachmentKindNames.
  procedure ReadAttachmentKinds(Obj: TJSONObject);
  var
    Node: TJSONData;
    ItemPos: integer;
    Kind: string;
  begin
    SetLength(Entry.AttachmentKinds, 0);
    Node := Obj.Find('attachments');
    if Node = nil then exit;
    if Entry.Task <> 'chat' then
      Fail('field "attachments" belongs to a "chat" entry.');
    if not (Node is TJSONArray) then
      Fail('field "attachments" must be a list of "image" and "audio".');
    for ItemPos := 0 to TJSONArray(Node).Count - 1 do
    begin
      if not (TJSONArray(Node).Items[ItemPos] is TJSONString) then
        Fail('field "attachments" must be a list of "image" and "audio".');
      Kind := TJSONArray(Node).Strings[ItemPos];
      if not IsStringInList(Kind, csWebUIAttachmentKindNames) or
        IsStringInList(Kind, Entry.AttachmentKinds) then
        Fail('field "attachments" must be a list of "image" and "audio", each' +
          ' at most once.');
      Entry.AttachmentKinds := Concat(Entry.AttachmentKinds, [Kind]);
    end;
  end;

  procedure ReadEntry();
  var
    SourcePos, KindPos: integer;
    Node: TJSONData;
    SourcesFrom: string;
    FamilyInfo: TWebUIImageFamilyInfo;
    IsKnownKind: boolean;
  begin
    Entry.Id := NeedString(EntryObject, 'id', '', true);
    CheckIdText('id', Entry.Id, '');
    ContextText := Format('%s %d ("%s"), ', [ContextWord, EntryPos + 1, Entry.Id]);
    Entry.Name := NeedString(EntryObject, 'name', '', true);
    Entry.Variant := NeedString(EntryObject, 'variant', '', false);
    Entry.Task := NeedString(EntryObject, 'task', '', true);
    if not IsStringInList(Entry.Task, csWebUITaskNames) then
      Fail('field "task" must be ' + WebUITaskListText(true) + '.');
    Entry.Family := NeedString(EntryObject, 'family', '', true);
    if not IsWebUITaskFamily(Entry.Task, Entry.Family) then
      Fail(Format('field "family" must be %s for task "%s".',
        [WebUITaskFamiliesText(Entry.Task), Entry.Task]));
    Entry.Description := NeedString(EntryObject, 'description', '', true);
    Entry.Licence := NeedString(EntryObject, 'licence', '', false);
    Entry.LicenceKind := NeedString(EntryObject, 'licence_kind', '', false);
    IsKnownKind := Entry.LicenceKind = '';
    for KindPos := 0 to High(csWebUILicenceKinds) do
      if Entry.LicenceKind = csWebUILicenceKinds[KindPos] then IsKnownKind := true;
    if not IsKnownKind then
      Fail('field "licence_kind" must be "open", "non-commercial", "research"' +
        ' or "other".');
    Entry.IsRecommended := NeedBoolean(EntryObject, 'recommended', '');
    Entry.SizeBytes := NeedBytes(EntryObject, 'size_bytes', true);
    Entry.RamBytes := NeedBytes(EntryObject, 'ram_bytes', false);
    Entry.IsRamLowerBound := (EntryObject.Find('ram_bytes_is_lower_bound') <> nil)
      and NeedBoolean(EntryObject, 'ram_bytes_is_lower_bound', '');
    Entry.RamBytesFP32 := NeedBytes(EntryObject, 'ram_bytes_fp32', false);
    if (Entry.RamBytesFP32 > 0) and (Entry.Task <> 'chat') then
      Fail('field "ram_bytes_fp32" belongs to a "chat" entry.');
    SourcesFrom := NeedString(EntryObject, 'sources_from', '', false);
    if (SourcesFrom <> '') and (EntryObject.Find('sources') <> nil) then
      Fail('give either "sources" or "sources_from", not both.');
    if SourcesFrom = csWebUIMusicGenSourcesName then ReadMusicGenSources()
    else if SourcesFrom <> '' then
      Fail(Format('field "sources_from" must be "%s".',
        [csWebUIMusicGenSourcesName]))
    else ReadSources(EntryObject);
    if (Entry.LocalSourceField() <> '') and
      (Entry.LocalSourceField() <> WebUIFamilySourceField(Entry.Family)) then
      Fail(Format('a "%s" source is not for family "%s".',
        [Entry.LocalSourceField(), Entry.Family]));
    if (WebUIFamilySourceField(Entry.Family) <> '') and
      (Entry.LocalSourceField() <> WebUIFamilySourceField(Entry.Family)) then
      Fail(Format('family "%s" needs one "%s" source.', [Entry.Family,
        WebUIFamilySourceField(Entry.Family)]));
    // RVM's makers publish on GitHub only: the Hub copy is someone else's, so
    // the entry names the commit whose bytes were compared with the release.
    if Entry.Family = csWebUIRVMFamily then
      for SourcePos := 0 to High(Entry.Sources) do
        if not IsWebUICommitId(Entry.Sources[SourcePos].Revision) then
          Fail(Format('family "%s" needs "revision": the 40-character commit' +
            ' id of the Hugging Face repository.', [csWebUIRVMFamily]));
    ReadVoices(EntryObject);
    if (Entry.Task = 'speech') and (Entry.DefaultVoice = '') then
      Fail('a "speech" entry needs the field "voices".');
    for SourcePos := 0 to High(Entry.Sources) do
      CheckDuplicateTargets(Entry.Sources[SourcePos], SourcePos);
    ReadSizes(EntryObject);
    ReadAttachmentKinds(EntryObject);
    Entry.CanEdit := NeedBoolean(EntryObject, 'can_edit', '');
    if Entry.CanEdit and not ((Entry.Task = 'image') and
      FindWebUIImageFamily(Entry.Family, FamilyInfo) and FamilyInfo.CanEdit) then
      Fail(Format('field "can_edit" true belongs to an "image" entry of a family' +
        ' that edits pictures, not to family "%s".', [Entry.Family]));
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
        CheckSamplerDefaults(TJSONObject(Node), FamilyInfo);
        CheckHighResDefaults(TJSONObject(Node), FamilyInfo);
      end;
      Entry.Defaults := TJSONObject(Node.Clone);
    end;
    CheckEditDefaults(FamilyInfo);
  end;

  // Reads EntryObject into a new entry of NewEntries and IdIndex.
  procedure AddEntry();
  var
    IndexPos: integer;
    Other: TWebUICheckpointEntry;
  begin
    Entry := TWebUICheckpointEntry.Create;
    Entry.SourceName := SourceName;
    NewEntries.Add(Entry);
    ReadEntry();
    if IdIndex.Find(Entry.Id, IndexPos) then
    begin
      Other := TWebUICheckpointEntry(IdIndex.Objects[IndexPos]);
      if Other.SourceName = SourceName then
        Fail('field "id" is used by an earlier entry too.')
      else Fail(Format('field "id" is used in %s too.', [Other.SourceName]));
    end;
    IdIndex.AddObject(Entry.Id, Entry);
  end;

  procedure ReadVersion1();
  var
    EntryList: TJSONArray;
    ItemPos: integer;
  begin
    if not (RootObject.Find('checkpoints') is TJSONArray) then
      Fail('the file must be an object with a "checkpoints" list.');
    CheckKnownFields(RootObject, csRootFields, 'top level, ');
    ContextWord := 'entry';
    EntryList := TJSONArray(RootObject.Find('checkpoints'));
    for ItemPos := 0 to EntryList.Count - 1 do
    begin
      EntryPos := ItemPos;
      ContextText := Format('entry %d, ', [EntryPos + 1]);
      if not (EntryList.Items[EntryPos] is TJSONObject) then
        Fail('must be an object.');
      EntryObject := TJSONObject(EntryList.Items[EntryPos]);
      CheckKnownFields(EntryObject, csEntryFields, '');
      AddEntry();
      Entry.GroupId := Entry.Id;
      Entry.GroupName := Entry.Name;
    end;
  end;

  // The entry object of a variant: the group's entry fields, then the
  // variant's (its "sources" or "sources_from" replaces both of the group's).
  function MergedVariant(VariantObject: TJSONObject): TJSONObject;
  var
    FieldPos, OnlyPos: integer;
    FieldName: string;
    IsGroupOnly: boolean;
  begin
    Result := TJSONObject.Create;
    for FieldPos := 0 to RootObject.Count - 1 do
    begin
      FieldName := RootObject.Names[FieldPos];
      IsGroupOnly := false;
      for OnlyPos := 0 to High(csGroupOnlyFields) do
        if FieldName = csGroupOnlyFields[OnlyPos] then IsGroupOnly := true;
      if ((FieldName = 'sources') or (FieldName = 'sources_from')) and
        ((VariantObject.Find('sources') <> nil) or
        (VariantObject.Find('sources_from') <> nil)) then IsGroupOnly := true;
      if not IsGroupOnly then
        Result.Add(FieldName, RootObject.Items[FieldPos].Clone);
    end;
    for FieldPos := 0 to VariantObject.Count - 1 do
    begin
      Result.Delete(VariantObject.Names[FieldPos]);
      Result.Add(VariantObject.Names[FieldPos], VariantObject.Items[FieldPos].Clone);
    end;
  end;

  procedure ReadVersion2();
  var
    Variants: TJSONData;
    GroupId, GroupName, Maker, FileStem: string;
    ItemPos: integer;
  begin
    CheckKnownFields(RootObject, csGroupFields, 'top level, ');
    GroupId := NeedString(RootObject, 'group', 'top level, ', true);
    CheckIdText('group', GroupId, 'top level, ');
    FileStem := ExtractFileName(SourceName);
    FileStem := Copy(FileStem, 1, Length(FileStem) -
      Length(ExtractFileExt(FileStem)));
    // Letter case aside, so Linux and Windows accept the same folder.
    if not SameText(GroupId, FileStem) then
      Fail(Format('top level, field "group" must be "%s", the file name' +
        ' without %s.', [LowerCase(FileStem), csCatalogueFileExtension]));
    GroupName := NeedString(RootObject, 'name', 'top level, ', true);
    Maker := NeedString(RootObject, 'maker', 'top level, ', true);
    if NeedString(RootObject, 'task', 'top level, ', true) <> FolderTask then
      Fail(Format('top level, field "task" must be "%s", the name of its' +
        ' folder.', [FolderTask]));
    Variants := RootObject.Find('variants');
    if not (Variants is TJSONArray) or (Variants.Count = 0) then
      Fail('top level, field "variants" must be a list with at least one' +
        ' variant.');
    ContextWord := 'variant';
    for ItemPos := 0 to Variants.Count - 1 do
    begin
      EntryPos := ItemPos;
      ContextText := Format('variant %d, ', [EntryPos + 1]);
      if not (Variants.Items[EntryPos] is TJSONObject) then
        Fail('must be an object.');
      CheckKnownFields(TJSONObject(Variants.Items[EntryPos]), csVariantFields, '');
      EntryObject := MergedVariant(TJSONObject(Variants.Items[EntryPos]));
      try
        AddEntry();
      finally
        FreeAndNil(EntryObject);
      end;
      Entry.GroupId := GroupId;
      Entry.GroupName := GroupName;
      Entry.Maker := Maker;
      if Entry.LicenceKind = '' then
        Fail('field "licence_kind" is missing (give it on the group or on' +
          ' the variant).');
    end;
  end;

  // One model the user added: a chat entry or a trained classifier, in a
  // group of its own.
  procedure ReadAddedModel();
  var
    Node: TJSONData;
  begin
    ContextWord := 'model';
    EntryPos := AddedPos;
    ContextText := Format('model %d, ', [AddedPos + 1]);
    if not (Root is TJSONObject) then Fail('must be an object.');
    EntryObject := RootObject;
    CheckKnownFields(EntryObject, csAddedEntryFields, '');
    AddEntry();
    if (Entry.Task <> csWebUITaskNames[0]) and
      (Entry.Task <> csWebUIClassifyTask) then
      Fail(Format('field "task" must be "%s" or "%s".', [csWebUITaskNames[0],
        csWebUIClassifyTask]));
    if not CheckAddedModelName(Entry.Name, NameProblem) then
      Fail(Format('field "name" must have 1 to %d characters, with no' +
        ' control characters or text-direction marks.',
        [csWebUIMaxAddedNameLength]));
    Entry.GroupId := Entry.Id;
    Entry.GroupName := Entry.Name;
    Entry.Maker := NeedString(EntryObject, 'maker', '',
      not Entry.IsTrainedByUser());
    Entry.IsAddedByUser := NeedBoolean(EntryObject, 'added_by_user', '');
    if not Entry.IsAddedByUser then Fail('field "added_by_user" must be true.');
    Node := EntryObject.Find('added_ms');
    if not IsWholeNumberIn(Node, 0, High(int64)) then
      Fail('field "added_ms" must be a whole number of milliseconds.');
    Entry.AddedMs := Node.AsInt64;
    Entry.ModelFolder := NeedString(EntryObject, 'server_folder', '', false);
    Entry.IsUploadedModel := EntryObject.Find('uploaded_folder') <> nil;
    if Entry.IsUploadedModel then
    begin
      if Entry.ModelFolder <> '' then Fail('choose one folder.');
      Entry.ModelFolder := NeedString(EntryObject, 'uploaded_folder', '', true);
      if (Length(Entry.ModelFolder) <> 36) or
        (ExtractFileName(Entry.ModelFolder) <> Entry.ModelFolder) or
        (Pos(':', Entry.ModelFolder) > 0) or (Pos(#0, Entry.ModelFolder) > 0) then
        Fail('invalid upload folder.');
      Entry.ModelFolder := ExpandFileName(ExtractFilePath(SourceName) +
        'model-uploads' + PathDelim + Entry.ModelFolder);
    end;
    if (Entry.ModelFolder <> '') and ((Entry.Task <> 'chat') or
      (Length(Entry.Sources) <> 1) or Entry.Sources[0].IsModelRepo or
      (Entry.ModelFolder <> ExpandFileName(Entry.ModelFolder))) then
      Fail('invalid model folder.');
  end;

begin
  ContextText := '';
  ContextWord := 'entry';
  EntryObject := nil;
  try
    Root := GetJSON(Text);
  except
    on E: Exception do
      raise EWebUICatalogueError.Create(SourceName + ' is not valid JSON (' +
        E.Message + ').' + FixText());
  end;
  try
    if AddedPos >= 0 then
    begin
      RootObject := TJSONObject(Root);
      ReadAddedModel();
      exit;
    end;
    if FolderTask = '' then ExpectedVersion := 1 else ExpectedVersion := 2;
    if not (Root is TJSONObject) then
      Fail(Format('the file must be a JSON object with "version": %d.',
        [ExpectedVersion]));
    RootObject := TJSONObject(Root);
    if (FolderTask = '') and IsWholeNumberIn(RootObject.Find('version'), 2, 2) then
      raise EWebUICatalogueError.Create(SourceName + ': this is a version 2' +
        ' file (one group), which is read only inside a catalogue folder' +
        ' (<task>/<group>.json). Pass that folder with --catalogue, or a file' +
        ' of version 1.');
    if not IsWholeNumberIn(RootObject.Find('version'), ExpectedVersion,
      ExpectedVersion) then
    begin
      if FolderTask = '' then Fail('top level, field "version" must be 1.');
      Fail('top level, field "version" must be 2 in a catalogue folder (one' +
        ' group per file).');
    end;
    if FolderTask = '' then ReadVersion1() else ReadVersion2();
  finally
    Root.Free;
  end;
end;

// Frees Entries and the entries in it.
procedure FreeEntryList(Entries: TFPList);
var
  EntryPos: integer;
begin
  for EntryPos := 0 to Entries.Count - 1 do
    TWebUICheckpointEntry(Entries[EntryPos]).Free;
  Entries.Free;
end;

// Sets the CatalogueObjectText of Entry.
procedure StoreCatalogueObjectText(Entry: TWebUICheckpointEntry);
var
  EntryObject: TJSONObject;
begin
  EntryObject := Entry.CatalogueJSON();
  try
    Entry.CatalogueObjectText := EntryObject.FormatJSON(AsCompressedJSON);
  finally
    EntryObject.Free;
  end;
end;

// The GET /api/catalogue body: the CatalogueObjectText of Entries, one copy.
function CatalogueBodyText(const Version: string;
  const Entries: TWebUICheckpointEntryArray): string;
var
  Head: string;
  TextLength, EntryPos, WritePos: integer;

  procedure Put(const Part: string);
  begin
    if Part <> '' then Move(Part[1], Result[WritePos], Length(Part));
    Inc(WritePos, Length(Part));
  end;

begin
  Head := '{"catalogue_version":"' + Version + '","checkpoints":[';
  TextLength := Length(Head) + 2 + Max(0, Length(Entries) - 1);
  for EntryPos := 0 to High(Entries) do
    Inc(TextLength, Length(Entries[EntryPos].CatalogueObjectText));
  SetLength(Result, TextLength);
  WritePos := 1;
  Put(Head);
  for EntryPos := 0 to High(Entries) do
  begin
    if EntryPos > 0 then Put(',');
    Put(Entries[EntryPos].CatalogueObjectText);
  end;
  Put(']}');
end;

// An empty sorted, case-sensitive id list in byte order (ids and keys are
// ASCII; the locale's order would cost far more per comparison).
function NewIdIndex(): TStringList;
begin
  Result := TStringList.Create;
  Result.CaseSensitive := true;
  Result.UseLocale := false;
  Result.Sorted := true;
end;

// The text of a catalogue file; EWebUICatalogueError naming it when unreadable.
function ReadCatalogueFile(const FileName: string): string;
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
    Result := Lines.Text;
  finally
    Lines.Free;
  end;
end;

// Byte order (CompareStr), whatever the locale.
function CompareFileNames(List: TStringList; Index1, Index2: integer): integer;
begin
  Result := CompareStr(List[Index1], List[Index2]);
end;

// The FRepoIndex key of a source: its snapshot folder (lower case, Windows).
function RepoIndexKey(const Source: TWebUICheckpointSource): string;
begin
  Result := LowerCase(Source.RepoId + '@' + Source.Revision);
end;

// True for a name a catalogue folder ignores: hidden files and folders
// (".git", "._x.json", ".#x.json", ".DS_Store") and "__MACOSX".
function IsIgnoredCatalogueName(const Name: string): boolean;
begin
  Result := (Copy(Name, 1, 1) = '.') or SameText(Name, '__MACOSX');
end;

type
  // One snapshot folder of the catalogue ("repo@revision"): the entries with
  // a source there and the bytes of their files in it, parts included.
  TWebUISnapshotFolder = class(TObject)
  public
    Entries: TFPList;
    Dirs: TStringList;            // the folder as each source names it
    StoredBytes: int64;           // guarded by the catalogue's state lock
    Generation: int64;            // likewise: when StoredBytes was stored
    constructor Create;
    destructor Destroy; override;
    // Reads the disk now; no lock needed.
    function FileBytes(): int64;
  end;

constructor TWebUISnapshotFolder.Create;
begin
  inherited Create;
  Entries := TFPList.Create;
  Dirs := TStringList.Create;
  Dirs.Sorted := true;
  Dirs.Duplicates := dupIgnore;
end;

destructor TWebUISnapshotFolder.Destroy;
begin
  Entries.Free;
  Dirs.Free;
  inherited Destroy;
end;

function TWebUISnapshotFolder.FileBytes(): int64;
var
  Files: TStringList;
  EntryPos, FilePos, DirPos: integer;
  FileName: string;
begin
  Result := 0;
  Files := TStringList.Create;
  try
    Files.Sorted := true;
    Files.Duplicates := dupIgnore;
    for EntryPos := 0 to Entries.Count - 1 do
      TWebUICheckpointEntry(Entries[EntryPos]).AddPossibleFiles(Files);
    for FilePos := 0 to Files.Count - 1 do
    begin
      FileName := Files[FilePos];
      for DirPos := 0 to Dirs.Count - 1 do
        if Copy(FileName, 1, Length(Dirs[DirPos]) + 1) =
          IncludeTrailingPathDelimiter(Dirs[DirPos]) then
        begin
          // From the folder, as FolderByteCount: a running download locks its part.
          Inc(Result, StoredFileBytes(FileName) + StoredFileBytes(FileName +
            '.part') + StoredFileBytes(FileName + '.part.info'));
          break;
        end;
    end;
  finally
    Files.Free;
  end;
end;

// A sorted id list of Entries; Objects = the entry.
function BuildIdIndex(const Entries: TWebUICheckpointEntryArray): TStringList;
var
  EntryPos: integer;
begin
  Result := TStringList.Create;
  Result.CaseSensitive := true;
  Result.UseLocale := false;
  Result.Capacity := Length(Entries);
  for EntryPos := 0 to High(Entries) do
    Result.AddObject(Entries[EntryPos].Id, Entries[EntryPos]);
  Result.Sorted := true;
end;

// The FRepoIndex of Entries: one TWebUISnapshotFolder per "repo@revision",
// its entries in list order. StoredBytes and Generation are 0.
function BuildRepoIndex(const Entries: TWebUICheckpointEntryArray): TStringList;
var
  Pairs: TStringList;
  EntryPos, SourcePos, PairPos: integer;
  Key, LastKey: string;
  Entry: TWebUICheckpointEntry;
  Snapshot: TWebUISnapshotFolder;
begin
  Result := NewIdIndex();
  Pairs := TStringList.Create;
  try
    Pairs.CaseSensitive := true;
    // Key, #0, then the list position, so the sort keeps the list order.
    for EntryPos := 0 to High(Entries) do
      for SourcePos := 0 to High(Entries[EntryPos].Sources) do
        // A bundled file is in no snapshot folder and shares it with no entry.
        if Entries[EntryPos].Sources[SourcePos].LocalFilePath = '' then
          Pairs.AddObject(RepoIndexKey(Entries[EntryPos].Sources[SourcePos]) +
          #0 + IntToHex(EntryPos, 8) + IntToHex(SourcePos, 4), Entries[EntryPos]);
    Pairs.CustomSort(@CompareFileNames);
    Result.Sorted := false;
    LastKey := '';
    Snapshot := nil;
    for PairPos := 0 to Pairs.Count - 1 do
    begin
      Key := Copy(Pairs[PairPos], 1, Pos(#0, Pairs[PairPos]) - 1);
      Entry := TWebUICheckpointEntry(Pairs.Objects[PairPos]);
      if (Snapshot = nil) or (Key <> LastKey) then
      begin
        Snapshot := TWebUISnapshotFolder.Create;
        Result.AddObject(Key, Snapshot);
        LastKey := Key;
      end;
      if Snapshot.Entries.IndexOf(Entry) < 0 then Snapshot.Entries.Add(Entry);
      SourcePos := StrToInt('$' + Copy(Pairs[PairPos], Length(Pairs[PairPos]) - 3, 4));
      Snapshot.Dirs.Add(Entry.SnapshotDir(SourcePos));
    end;
    Result.Sorted := true;
  finally
    Pairs.Free;
  end;
end;

// Frees a repo index and its snapshot folders.
procedure FreeRepoIndex(RepoIndex: TStringList);
var
  KeyPos: integer;
begin
  if RepoIndex = nil then exit;
  for KeyPos := 0 to RepoIndex.Count - 1 do RepoIndex.Objects[KeyPos].Free;
  RepoIndex.Free;
end;

{ TWebUICheckpointCatalogue }

constructor TWebUICheckpointCatalogue.Create;
begin
  inherited Create;
  FEntries := nil;
  FRetiredEntries := TFPList.Create;
  FRetiredNames := TStringList.Create;
  FIdIndex := NewIdIndex();
  FRepoIndex := NewIdIndex();
  FListLock := TCriticalSection.Create;
  FAddedObjects := TJSONArray.Create;
  FKeptAddedItems := TJSONArray.Create;
  FFilesLock := TCriticalSection.Create;
  FReservedIds := TStringList.Create;
  FScanLock := TCriticalSection.Create;
  FStateLock := TCriticalSection.Create;
  FRescanMinIntervalMs := csWebUIRescanMinIntervalMs;
  FAddedSaveProblem := 'The models you add cannot be saved: the program has' +
    ' no file for them.';
end;

destructor TWebUICheckpointCatalogue.Destroy;
var
  EntryPos: integer;
begin
  FreeRepoIndex(FRepoIndex);
  for EntryPos := 0 to High(FEntries) do FEntries[EntryPos].Free;
  FEntries := nil;
  FreeEntryList(FRetiredEntries);
  FRetiredNames.Free;
  FIdIndex.Free;
  FAddedObjects.Free;
  FKeptAddedItems.Free;
  FReservedIds.Free;
  FFilesLock.Free;
  FScanLock.Free;
  FStateLock.Free;
  FListLock.Free;
  inherited Destroy;
end;

function TWebUICheckpointCatalogue.Count(): integer;
begin
  Result := Length(Entries());
end;

function TWebUICheckpointCatalogue.Entries(): TWebUICheckpointEntryArray;
begin
  FListLock.Enter;
  try
    Result := FEntries;
  finally
    FListLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.GetVersion(): string;
begin
  FListLock.Enter;
  try
    Result := FVersion;
  finally
    FListLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.GetCatalogueText(): string;
begin
  FListLock.Enter;
  try
    Result := FCatalogueText;
  finally
    FListLock.Leave;
  end;
end;

procedure TWebUICheckpointCatalogue.ReadCatalogue(out AVersion, AText: string);
begin
  FListLock.Enter;
  try
    AVersion := FVersion;
    AText := FCatalogueText;
  finally
    FListLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.FindById(const Id: string): TWebUICheckpointEntry;
var
  IndexPos: integer;
begin
  Result := nil;
  FListLock.Enter;
  try
    if FIdIndex.Find(Id, IndexPos) then
      Result := TWebUICheckpointEntry(FIdIndex.Objects[IndexPos]);
  finally
    FListLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.FindByRepo(const RepoId, Revision: string):
  TWebUICheckpointEntry;
var
  List: TWebUICheckpointEntryArray;
  EntryPos: integer;
begin
  List := Entries();
  for EntryPos := 0 to High(List) do
    if SameText(List[EntryPos].Sources[0].RepoId, RepoId) and
      SameText(List[EntryPos].Sources[0].Revision, Revision) then
      Exit(List[EntryPos]);
  Result := nil;
end;

function TWebUICheckpointCatalogue.Recommended(const Task: string;
  IsUsable: TWebUIEntryTest): TWebUICheckpointEntry;
var
  List: TWebUICheckpointEntryArray;
  EntryPos: integer;
begin
  Result := nil;
  List := Entries();
  for EntryPos := 0 to High(List) do
    if (List[EntryPos].Task = Task) and
      (not Assigned(IsUsable) or IsUsable(List[EntryPos])) then
    begin
      if List[EntryPos].IsRecommended then Exit(List[EntryPos]);
      if Assigned(IsUsable) and (Result = nil) then Result := List[EntryPos];
    end;
end;

procedure TWebUICheckpointCatalogue.LoadFromFile(const FileName: string);
begin
  LoadFromJSONText(ReadCatalogueFile(FileName), FileName);
end;

procedure TWebUICheckpointCatalogue.LoadFromJSONText(const Text,
  SourceName: string);
var
  NewEntries: TFPList;
  IdIndex: TStringList;
begin
  NewEntries := TFPList.Create;
  IdIndex := NewIdIndex();
  try
    ReadCatalogueText(Text, SourceName, '', NewEntries, IdIndex);
  except
    FreeEntryList(NewEntries);
    IdIndex.Free;
    raise;
  end;
  Commit(NewEntries, IdIndex, SourceName, Text);
end;

procedure TWebUICheckpointCatalogue.LoadFromFolder(const Folder: string);
var
  NewEntries: TFPList;
  IdIndex, FileNames, GroupIds: TStringList;
  Info: TSearchRec;
  Prefix, TaskFolder, CatalogueFileName, FileText, GroupId, HashText: string;
  TaskPos, FilePos, FirstNewPos, GroupPos: integer;
  TaskFolderNames: array[0..High(csWebUITaskNames)] of string;

  procedure FailFolder(const What: string);
  begin
    raise EWebUICatalogueError.Create(ExcludeTrailingPathDelimiter(Folder) +
      ': ' + What + ' Fix the folder, or pass another with --catalogue.');
  end;

  // The csWebUITaskNames position of a folder name, letter case aside; -1.
  function TaskNamePos(const Name: string): integer;
  begin
    for Result := 0 to High(csWebUITaskNames) do
      if SameText(Name, csWebUITaskNames[Result]) then exit;
    Result := -1;
  end;

begin
  Prefix := IncludeTrailingPathDelimiter(Folder);
  NewEntries := TFPList.Create;
  IdIndex := NewIdIndex();
  FileNames := TStringList.Create;
  GroupIds := NewIdIndex();
  HashText := '';
  for TaskPos := 0 to High(TaskFolderNames) do TaskFolderNames[TaskPos] := '';
  try
    try
      if FindFirst(Prefix + '*', faAnyFile or faDirectory, Info) = 0 then
      try
        repeat
          if (Info.Name = '.') or (Info.Name = '..') or
            IsIgnoredCatalogueName(Info.Name) then continue;
          if (Info.Attr and faDirectory) <> 0 then
          begin
            TaskPos := TaskNamePos(Info.Name);
            if TaskPos < 0 then
              FailFolder(Format('the folder "%s" is not a task; the task' +
                ' folders are %s.', [Info.Name, WebUITaskListText(false)]));
            if TaskFolderNames[TaskPos] <> '' then
              FailFolder(Format('the folders "%s" and "%s" are both the task' +
                ' %s; keep one.', [TaskFolderNames[TaskPos], Info.Name,
                csWebUITaskNames[TaskPos]]));
            TaskFolderNames[TaskPos] := Info.Name;
          end
          else if LowerCase(ExtractFileExt(Info.Name)) = csCatalogueFileExtension then
            FailFolder(Format('the file "%s" must be in a task folder' +
              ' (<task>/<group>.json).', [Info.Name]));
        until FindNext(Info) <> 0;
      finally
        FindClose(Info);
      end;
      for TaskPos := 0 to High(csWebUITaskNames) do
      begin
        if TaskFolderNames[TaskPos] = '' then continue;
        TaskFolder := Prefix + TaskFolderNames[TaskPos] + DirectorySeparator;
        FileNames.Clear;
        if FindFirst(TaskFolder + '*', faAnyFile, Info) = 0 then
        try
          repeat
            if ((Info.Attr and faDirectory) = 0) and
              not IsIgnoredCatalogueName(Info.Name) and
              (LowerCase(ExtractFileExt(Info.Name)) = csCatalogueFileExtension) then
              FileNames.Add(Info.Name);
          until FindNext(Info) <> 0;
        finally
          FindClose(Info);
        end;
        FileNames.CustomSort(@CompareFileNames);
        for FilePos := 0 to FileNames.Count - 1 do
        begin
          CatalogueFileName := TaskFolder + FileNames[FilePos];
          FileText := ReadCatalogueFile(CatalogueFileName);
          HashText := HashText + FileNames[FilePos] + #0 + FileText + #0;
          FirstNewPos := NewEntries.Count;
          ReadCatalogueText(FileText, CatalogueFileName,
            csWebUITaskNames[TaskPos], NewEntries, IdIndex);
          GroupId := TWebUICheckpointEntry(NewEntries[FirstNewPos]).GroupId;
          if GroupIds.Find(GroupId, GroupPos) then
            FailFolder(Format('the group "%s" is in %s and in %s; a group' +
              ' belongs to one task.', [GroupId,
              TWebUICheckpointEntry(GroupIds.Objects[GroupPos]).SourceName,
              CatalogueFileName]));
          GroupIds.AddObject(GroupId, TWebUICheckpointEntry(NewEntries[FirstNewPos]));
        end;
      end;
    except
      FreeEntryList(NewEntries);
      IdIndex.Free;
      raise;
    end;
  finally
    FileNames.Free;
    GroupIds.Free;
  end;
  Commit(NewEntries, IdIndex, ExcludeTrailingPathDelimiter(Folder), HashText);
end;

procedure TWebUICheckpointCatalogue.LoadFromPath(const Path: string);
begin
  if DirectoryExists(Path) then LoadFromFolder(Path)
  else LoadFromFile(Path);
end;

procedure TWebUICheckpointCatalogue.Commit(NewEntries: TFPList;
  IdIndex: TStringList; const SourceName, HashText: string);
var
  TaskPos, EntryPos, RecommendedCount, TaskEntryCount: integer;
  Entry: TWebUICheckpointEntry;
  RecommendedText, NewVersion, NewText: string;
  NewList, OldList: TWebUICheckpointEntryArray;
  OldIdIndex, NewRepoIndex, OldRepoIndex: TStringList;
begin
  try
    for TaskPos := 0 to High(csWebUITaskNames) do
    begin
      RecommendedCount := 0;
      RecommendedText := '';
      TaskEntryCount := 0;
      for EntryPos := 0 to NewEntries.Count - 1 do
      begin
        Entry := TWebUICheckpointEntry(NewEntries[EntryPos]);
        if Entry.Task = csWebUITaskNames[TaskPos] then Inc(TaskEntryCount);
        if (Entry.Task <> csWebUITaskNames[TaskPos]) or not Entry.IsRecommended then
          continue;
        Inc(RecommendedCount);
        if RecommendedText <> '' then RecommendedText := RecommendedText + ', ';
        RecommendedText := RecommendedText + Format('"%s" in %s', [Entry.Id,
          Entry.SourceName]);
      end;
      if RecommendedCount > 1 then
        RecommendedText := ' (' + RecommendedText + ')'
      else RecommendedText := '';
      // An optional task without entries is allowed: its feature refuses
      // unknown_model.
      if (RecommendedCount <> 1) and ((TaskEntryCount > 0) or
        not csWebUITaskIsOptional[TaskPos]) then
        raise EWebUICatalogueError.Create(Format('%s: task "%s" has %d entries' +
          ' marked "recommended"%s; it needs exactly one. Fix the model list,' +
          ' or pass another with --catalogue.', [SourceName,
          csWebUITaskNames[TaskPos], RecommendedCount, RecommendedText]));
    end;
  except
    FreeEntryList(NewEntries);
    IdIndex.Free;
    raise;
  end;
  SetLength(NewList, NewEntries.Count);
  for EntryPos := 0 to NewEntries.Count - 1 do
  begin
    NewList[EntryPos] := TWebUICheckpointEntry(NewEntries[EntryPos]);
    StoreCatalogueObjectText(NewList[EntryPos]);
  end;
  NewEntries.Free;
  NewRepoIndex := BuildRepoIndex(NewList);
  NewVersion := Copy(MD5Print(MD5String(HashText)), 1, 16);
  NewText := CatalogueBodyText(NewVersion, NewList);
  FScanLock.Enter;
  try
    FStateLock.Enter;
    try
      FListLock.Enter;
      try
        OldList := FEntries;
        OldIdIndex := FIdIndex;
        OldRepoIndex := FRepoIndex;
        FEntries := NewList;
        FIdIndex := IdIndex;
        FRepoIndex := NewRepoIndex;
        FShippedVersion := NewVersion;
        FVersion := NewVersion;
        FCatalogueText := NewText;
        FAddedFileName := '';
        FAddedSaveProblem := 'The models you add cannot be saved: the' +
          ' program has no file for them.';
        FAddedObjects.Clear;
        FKeptAddedItems.Clear;
      finally
        FListLock.Leave;
      end;
      FIsScanned := false;
    finally
      FStateLock.Leave;
    end;
  finally
    FScanLock.Leave;
  end;
  // Before the server starts: nothing else holds the old entries.
  for EntryPos := 0 to High(OldList) do OldList[EntryPos].Free;
  OldIdIndex.Free;
  FreeRepoIndex(OldRepoIndex);
end;

function TWebUICheckpointCatalogue.ListVersion(Objects: TJSONArray): string;
begin
  if Objects.Count = 0 then Result := FShippedVersion
  else Result := Copy(MD5Print(MD5String(FShippedVersion + #0 +
    Objects.AsJSON)), 1, 16);
end;

function TWebUICheckpointCatalogue.ReadUserEntry(ItemObject: TJSONObject;
  ItemPos: integer): TWebUICheckpointEntry;
var
  NewEntries: TFPList;
  IdIndex: TStringList;
  SourceName: string;
begin
  NewEntries := TFPList.Create;
  IdIndex := NewIdIndex();
  try
    try
      if FAddedFileName <> '' then SourceName := FAddedFileName
      else SourceName := csWebUIAddedModelsFile;
      ReadCatalogueText(ItemObject.AsJSON, SourceName, '', NewEntries,
        IdIndex, ItemPos);
    except
      FreeEntryList(NewEntries);
      NewEntries := nil;
      raise;
    end;
    Result := TWebUICheckpointEntry(NewEntries[0]);
    StoreCatalogueObjectText(Result);
  finally
    NewEntries.Free;
    IdIndex.Free;
  end;
end;

procedure TWebUICheckpointCatalogue.SaveAddedModels(Objects: TJSONArray);
var
  Root: TJSONObject;
  Models: TJSONArray;
  ItemPos: integer;
  IsSaved: boolean;
begin
  if FAddedSaveProblem <> '' then
    raise EWebUIAddedModelsSaveError.Create(FAddedSaveProblem);
  Models := TJSONArray.Create;
  Root := TJSONObject.Create(['version', csWebUIAddedModelsVersion,
    'models', Models]);
  try
    for ItemPos := 0 to Objects.Count - 1 do
      Models.Add(Objects.Items[ItemPos].Clone);
    for ItemPos := 0 to FKeptAddedItems.Count - 1 do
      Models.Add(FKeptAddedItems.Items[ItemPos].Clone);
    IsSaved := WriteFileReplacing(FAddedFileName, Root.FormatJSON());
  finally
    Root.Free;
  end;
  if not IsSaved then
    raise EWebUIAddedModelsSaveError.Create('The change could not be saved to ' +
      FAddedFileName + ', so the model list did not change. Free some disk' +
      ' space or check the folder''s rights, then try again.');
end;

// Caller holds the state lock, or Entry is not listed yet.
procedure StoreDiskState(Entry: TWebUICheckpointEntry; State: TWebUIDiskState;
  BytesOnDisk: int64; const MissingFiles: TStringArray);
begin
  Entry.StoredDiskState := State;
  Entry.StoredBytesOnDisk := BytesOnDisk;
  if State = wdsOnDisk then Entry.StoredMissingFiles := MissingFiles
  else Entry.StoredMissingFiles := nil;
end;

procedure TWebUICheckpointCatalogue.PublishUserEntries(Added: TFPList;
  Removed: TWebUICheckpointEntry; NewObjects: TJSONArray);
var
  NewList: TWebUICheckpointEntryArray;
  NewIdIndex, NewRepoIndex, OldIdIndex, OldRepoIndex: TStringList;
  OldObjects: TJSONArray;
  NewVersion, NewText: string;
  EntryPos, AddedPos, KeyPos, OldKeyPos, SourcePos, ListPos: integer;
  Entry: TWebUICheckpointEntry;
  Snapshot, OldSnapshot: TWebUISnapshotFolder;
  IsNewKey: array of boolean;
  BytesOnDisk: int64;
begin
  NewList := nil;
  SetLength(NewList, Length(FEntries) + 1);
  if Added <> nil then SetLength(NewList, Length(FEntries) + Added.Count);
  ListPos := 0;
  for EntryPos := 0 to High(FEntries) do
  begin
    Entry := FEntries[EntryPos];
    if Entry = Removed then
    begin
      if Added = nil then continue;
      Entry := TWebUICheckpointEntry(Added[0]);
    end;
    NewList[ListPos] := Entry;
    Inc(ListPos);
  end;
  if Added <> nil then
    for AddedPos := 0 to Added.Count - 1 do
    begin
      Entry := TWebUICheckpointEntry(Added[AddedPos]);
      // Not listed yet: no other thread reads it.
      StoreDiskState(Entry, Entry.DiskState(nil, BytesOnDisk), BytesOnDisk,
        Entry.MissingFiles());
      if Removed <> nil then break;
      NewList[ListPos] := Entry;
      Inc(ListPos);
    end;
  SetLength(NewList, ListPos);
  NewIdIndex := BuildIdIndex(NewList);
  NewRepoIndex := BuildRepoIndex(NewList);
  // FRepoIndex changes only under FScanLock, which the caller holds.
  SetLength(IsNewKey, NewRepoIndex.Count);
  for KeyPos := 0 to NewRepoIndex.Count - 1 do
  begin
    IsNewKey[KeyPos] := not FRepoIndex.Find(NewRepoIndex[KeyPos], OldKeyPos);
    if IsNewKey[KeyPos] then
      TWebUISnapshotFolder(NewRepoIndex.Objects[KeyPos]).StoredBytes :=
        TWebUISnapshotFolder(NewRepoIndex.Objects[KeyPos]).FileBytes();
  end;
  NewVersion := ListVersion(NewObjects);
  NewText := CatalogueBodyText(NewVersion, NewList);
  FStateLock.Enter;
  try
    for KeyPos := 0 to NewRepoIndex.Count - 1 do
    begin
      Snapshot := TWebUISnapshotFolder(NewRepoIndex.Objects[KeyPos]);
      if IsNewKey[KeyPos] then
        Snapshot.Generation := FGeneration
      else if FRepoIndex.Find(NewRepoIndex[KeyPos], OldKeyPos) then
      begin
        OldSnapshot := TWebUISnapshotFolder(FRepoIndex.Objects[OldKeyPos]);
        Snapshot.StoredBytes := OldSnapshot.StoredBytes;
        Snapshot.Generation := OldSnapshot.Generation;
      end;
    end;
    if Removed <> nil then
      // A folder another entry still uses now counts fewer files.
      for SourcePos := 0 to High(Removed.Sources) do
        if NewRepoIndex.Find(RepoIndexKey(Removed.Sources[SourcePos]),
          KeyPos) then
        begin
          Snapshot := TWebUISnapshotFolder(NewRepoIndex.Objects[KeyPos]);
          Snapshot.StoredBytes := Snapshot.FileBytes();
          Snapshot.Generation := FGeneration;
        end;
    FListLock.Enter;
    try
      FEntries := NewList;
      OldIdIndex := FIdIndex;
      FIdIndex := NewIdIndex;
      OldRepoIndex := FRepoIndex;
      FRepoIndex := NewRepoIndex;
      OldObjects := FAddedObjects;
      FAddedObjects := NewObjects;
      FVersion := NewVersion;
      FCatalogueText := NewText;
    finally
      FListLock.Leave;
    end;
  finally
    FStateLock.Leave;
  end;
  OldIdIndex.Free;
  FreeRepoIndex(OldRepoIndex);
  OldObjects.Free;
  // Jobs and requests may still hold it: freed with the catalogue.
  if Removed <> nil then FRetiredEntries.Add(Removed);
end;

function TWebUICheckpointCatalogue.AddedObjectPos(const Id: string): integer;
begin
  for Result := 0 to FAddedObjects.Count - 1 do
    if TJSONObject(FAddedObjects.Items[Result]).Get('id', '') = Id then exit;
  Result := -1;
end;

function TWebUICheckpointCatalogue.NewUserEntryId(const RepoId,
  Revision: string): string;
var
  Base: string;
  ItemPos: integer;
begin
  // The repository's characters are a subset of the id's once lower case.
  Base := LowerCase(csWebUIAddedIdPrefix + StringReplace(RepoId, '/', '.', []));
  if Revision <> 'main' then Base := Base + '.' + LowerCase(Revision);
  for ItemPos := 1 to Length(Base) do
    if not (Base[ItemPos] in csIdChars) then Base[ItemPos] := '-';
  Result := UniqueUserEntryId(Base);
end;

function TWebUICheckpointCatalogue.UniqueUserEntryId(const Base: string): string;
var
  Suffix: string;
  Number: integer;

  function IsTaken(const Id: string): boolean;
  var
    KeptPos: integer;
  begin
    Result := FindById(Id) <> nil;
    for KeptPos := 0 to FKeptAddedItems.Count - 1 do
      if (FKeptAddedItems.Items[KeptPos] is TJSONObject) and
        (TJSONObject(FKeptAddedItems.Items[KeptPos]).Get('id', '') = Id) then
        Result := true;
  end;

begin
  Result := Copy(Base, 1, csMaxIdLength);
  Number := 1;
  while IsTaken(Result) do
  begin
    Inc(Number);
    Suffix := '-' + IntToStr(Number);
    Result := Copy(Base, 1, csMaxIdLength - Length(Suffix)) + Suffix;
  end;
end;

function TWebUICheckpointCatalogue.LoadAddedModels(const FileName: string): string;
var
  Lines, LoadedIds, LoadedRepos: TStringList;
  FileStream: TFileStream;
  FileText, ReadProblem, ParseProblem, UnreadableName, RepoKey,
    SourceWords: string;
  Root, Models: TJSONData;
  NewObjects: TJSONArray;
  Added: TFPList;
  ItemPos, IdPos, Number: integer;
  FileSize: int64;
  Entry: TWebUICheckpointEntry;

  // Keeps item ItemPos for the file with "id" renamed "duplicate_id": left
  // out at every start, even once the earlier model is removed.
  procedure KeepAsDuplicate();
  var
    Kept: TJSONObject;
    KeptId: string;
  begin
    Kept := TJSONObject(Models.Items[ItemPos].Clone);
    KeptId := Kept.Get('id', '');
    Kept.Delete('id');
    Kept.Add('duplicate_id', KeptId);
    FKeptAddedItems.Add(Kept);
  end;

begin
  Lines := TStringList.Create;
  Added := TFPList.Create;
  LoadedIds := NewIdIndex();
  LoadedRepos := NewIdIndex();
  NewObjects := TJSONArray.Create;
  Root := nil;
  FScanLock.Enter;
  try
    FAddedFileName := FileName;
    FAddedSaveProblem := '';
    FKeptAddedItems.Clear;
    if not IsFileMissing(FileName) then
    begin
      ReadProblem := '';
      ParseProblem := '';
      FileText := '';
      FileSize := HubLocalFileSize(FileName);
      if FileSize < 0 then ReadProblem := 'it cannot be opened'
      else if FileSize > csWebUIMaxAddedModelsFileBytes then
        ReadProblem := Format('it is larger than %d MB',
          [csWebUIMaxAddedModelsFileBytes div (1024 * 1024)])
      else
        try
          FileStream := TFileStream.Create(FileName, fmOpenRead or
            fmShareDenyWrite);
          try
            SetLength(FileText, FileStream.Size);
            if FileText <> '' then
              FileStream.ReadBuffer(FileText[1], Length(FileText));
          finally
            FileStream.Free;
          end;
        except
          on E: Exception do ReadProblem := E.Message;
        end;
      if ReadProblem = '' then
      begin
        if not IsJSONNestingWithin(FileText) then
          ParseProblem := Format('its lists and objects nest deeper than %d' +
            ' levels', [csWebUIMaxJSONDepth])
        else
          try
            Root := GetJSON(FileText);
          except
            on E: Exception do ParseProblem := E.Message;
          end;
        if ParseProblem <> '' then
        else if not (Root is TJSONObject) then
          ParseProblem := 'it is not a JSON object'
        else if not IsWholeNumberIn(TJSONObject(Root).Find('version'),
          csWebUIAddedModelsVersion, csWebUIAddedModelsVersion) then
          ParseProblem := Format('its "version" is not %d',
            [csWebUIAddedModelsVersion])
        else if not (TJSONObject(Root).Find('models') is TJSONArray) then
          ParseProblem := 'it has no "models" list';
      end;
      if ReadProblem <> '' then
      begin
        // Perhaps only for now (rights, another program): left where it is.
        FAddedSaveProblem := Format('The models you add cannot be saved: %s' +
          ' could not be read at start (%s). Check the file and the rights' +
          ' of its folder, then start the program again.', [FileName,
          ReadProblem]);
        Lines.Add(Format('%s could not be read (%s), so the models you added' +
          ' are not listed and changes to them cannot be saved. The file is' +
          ' left as it is: check it and the rights of its folder, then start' +
          ' the program again.', [FileName, ReadProblem]));
      end
      else if ParseProblem <> '' then
      begin
        // Never over an earlier one.
        UnreadableName := FileName + '.unreadable';
        Number := 1;
        while FileExists(UnreadableName) and (Number < 1000) do
        begin
          Inc(Number);
          UnreadableName := FileName + '.unreadable-' + IntToStr(Number);
        end;
        if not FileExists(UnreadableName) and
          RenameFile(FileName, UnreadableName) then
          Lines.Add(Format('%s cannot be read (%s). It is kept as %s; the' +
            ' next change starts a new one. The models you added from Hugging' +
            ' Face or a folder are not listed.', [FileName, ParseProblem,
            UnreadableName]))
        else
        begin
          FAddedSaveProblem := Format('The models you add cannot be saved:' +
            ' %s could not be read at start (%s). Move that file away, then' +
            ' start the program again.', [FileName, ParseProblem]);
          Lines.Add(Format('%s cannot be read (%s), so the models you added' +
            ' are not listed and new ones cannot be saved. Move the file' +
            ' away, then start the program again.', [FileName, ParseProblem]));
        end;
      end
      else
      begin
        Models := TJSONObject(Root).Find('models');
        for ItemPos := 0 to Models.Count - 1 do
        begin
          if not (Models.Items[ItemPos] is TJSONObject) then
          begin
            Lines.Add(Format('%s: model %d must be an object. The model is' +
              ' left out of the list.', [FileName, ItemPos + 1]));
            FKeptAddedItems.Add(Models.Items[ItemPos].Clone);
            continue;
          end;
          try
            Entry := ReadUserEntry(TJSONObject(Models.Items[ItemPos]), ItemPos);
          except
            on E: EWebUICatalogueError do
            begin
              Lines.Add(E.Message);
              FKeptAddedItems.Add(Models.Items[ItemPos].Clone);
              continue;
            end;
          end;
          SourceWords := 'repository and revision';
          RepoKey := RepoIndexKey(Entry.Sources[0]);
          if Entry.IsTrainedByUser() then
          begin
            SourceWords := 'trained folder';
            RepoKey := csTrainedSourceField + ':' +
              Entry.Sources[0].TrainedFolderName;
          end;
          if (FindById(Entry.Id) <> nil) or LoadedIds.Find(Entry.Id, IdPos) then
            Lines.Add(Format('%s: model %d ("%s"), field "id" is used by an' +
              ' earlier model too. The model is left out of the list and' +
              ' kept in the file with "duplicate_id".', [FileName, ItemPos + 1,
              Entry.Id]))
          else if LoadedRepos.Find(RepoKey, IdPos) then
            Lines.Add(Format('%s: model %d ("%s") has the %s of an earlier' +
              ' model (%s). The model is left out of the list and kept in the' +
              ' file with "duplicate_id".', [FileName, ItemPos + 1, Entry.Id,
              SourceWords, RepoKey]))
          else
          begin
            LoadedIds.Add(Entry.Id);
            LoadedRepos.Add(RepoKey);
            Added.Add(Entry);
            NewObjects.Add(Models.Items[ItemPos].Clone);
            continue;
          end;
          Entry.Free;
          KeepAsDuplicate();
        end;
        Lines.Add(Format('Models you added: %d, listed from %s.',
          [Added.Count, FileName]));
      end;
    end;
    PublishUserEntries(Added, nil, NewObjects);
    NewObjects := nil;
    Result := Lines.Text;
  finally
    FScanLock.Leave;
    NewObjects.Free;
    Root.Free;
    Added.Free;
    LoadedIds.Free;
    LoadedRepos.Free;
    Lines.Free;
  end;
end;

function TWebUICheckpointCatalogue.MayHideAddedModels(): boolean;
begin
  FScanLock.Enter;
  try
    Result := (FAddedSaveProblem <> '') or (FKeptAddedItems.Count > 0);
  finally
    FScanLock.Leave;
  end;
end;

// The "repo" and "revision" of the first source of an added-models.json item.
procedure ReadItemRepo(ItemObject: TJSONObject; out RepoId, Revision: string);
var
  Sources: TJSONData;
begin
  RepoId := '';
  Revision := 'main';
  Sources := ItemObject.Find('sources');
  if (Sources is TJSONArray) and (Sources.Count > 0) and
    (Sources.Items[0] is TJSONObject) then
  begin
    RepoId := TJSONObject(Sources.Items[0]).Get('repo', '');
    Revision := TJSONObject(Sources.Items[0]).Get('revision', 'main');
  end;
end;

function TWebUICheckpointCatalogue.ListUserEntry(ItemObject: TJSONObject;
  const Id: string): TWebUICheckpointEntry;
var
  Item: TJSONObject;
  NewObjects: TJSONArray;
  Added: TFPList;
  FieldPos: integer;
begin
  Result := nil;
  Item := TJSONObject.Create(['id', Id]);
  for FieldPos := 0 to ItemObject.Count - 1 do
    if ItemObject.Names[FieldPos] <> 'id' then
      Item.Add(ItemObject.Names[FieldPos], ItemObject.Items[FieldPos].Clone);
  NewObjects := TJSONArray(FAddedObjects.Clone);
  NewObjects.Add(Item);
  Added := TFPList.Create;
  try
    try
      Result := ReadUserEntry(Item, NewObjects.Count - 1);
      Added.Add(Result);
      SaveAddedModels(NewObjects);
    except
      Result.Free;
      NewObjects.Free;
      raise;
    end;
    PublishUserEntries(Added, nil, NewObjects);
  finally
    Added.Free;
  end;
end;

function TWebUICheckpointCatalogue.AddUserEntry(ItemObject: TJSONObject;
  out Existing: TWebUICheckpointEntry): TWebUICheckpointEntry;
var
  RepoId, Revision: string;
begin
  Result := nil;
  FScanLock.Enter;
  try
    ReadItemRepo(ItemObject, RepoId, Revision);
    Existing := FindByRepo(RepoId, Revision);
    if Existing <> nil then exit;
    Result := ListUserEntry(ItemObject, NewUserEntryId(RepoId, Revision));
  finally
    FScanLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.AddTrainedEntry(ItemObject: TJSONObject;
  const FolderName: string): TWebUICheckpointEntry;
var
  Item: TJSONObject;
begin
  Item := TJSONObject(ItemObject.Clone);
  FScanLock.Enter;
  try
    Item.Delete('sources');
    Item.Add('sources', TJSONArray.Create([TJSONObject.Create(
      [csTrainedSourceField, FolderName])]));
    Result := ListUserEntry(Item, UniqueUserEntryId(csWebUIAddedIdPrefix +
      'trained-' + FolderName));
  finally
    FScanLock.Leave;
    Item.Free;
  end;
end;

function TWebUICheckpointCatalogue.RenameUserEntry(const Id,
  NewName: string): TWebUICheckpointEntry;
var
  NewObjects: TJSONArray;
  Renamed: TWebUICheckpointEntry;
  ItemPos: integer;
begin
  FScanLock.Enter;
  try
    ItemPos := AddedObjectPos(Id);
    Result := FindById(Id);
    if (ItemPos < 0) or (Result = nil) then Exit(nil);
    NewObjects := TJSONArray(FAddedObjects.Clone);
    TJSONObject(NewObjects.Items[ItemPos]).Strings['name'] := NewName;
    Renamed := nil;
    try
      // Checks the item as a start would; only its name and text are taken.
      Renamed := ReadUserEntry(TJSONObject(NewObjects.Items[ItemPos]), ItemPos);
      SaveAddedModels(NewObjects);
    except
      Renamed.Free;
      NewObjects.Free;
      raise;
    end;
    // In place: jobs and requests that hold the entry see the new name, and
    // no entry object is retired. Only the names change, each in one store;
    // the old strings stay referenced, so a reader never gets a freed one.
    // CatalogueObjectText is read under FScanLock only, which this holds.
    FRetiredNames.Add(Result.Name);
    FRetiredNames.Add(Result.GroupName);
    WriteBarrier();
    Result.Name := Renamed.Name;
    Result.GroupName := Renamed.GroupName;
    Result.CatalogueObjectText := Renamed.CatalogueObjectText;
    Renamed.Free;
    PublishUserEntries(nil, nil, NewObjects);
  finally
    FScanLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.RefreshUserEntry(const Id: string;
  const OptionalFiles, AbsentFiles: TStringArray;
  SizeBytes: int64): TWebUICheckpointEntry;
var
  NewObjects: TJSONArray;
  Item, Source: TJSONObject;
  Listed: TWebUICheckpointEntry;
  Added: TFPList;
  KeptFiles: TStringArray;
  ItemPos, NamePos: integer;
  OldText: string;
begin
  FScanLock.Enter;
  try
    ItemPos := AddedObjectPos(Id);
    Listed := FindById(Id);
    if (ItemPos < 0) or (Listed = nil) or (Listed.ModelFolder <> '') or
      (Listed.LocalSourceField() <> '') then Exit(nil);
    // A listed file that is on disk stays listed, so Delete still finds it.
    KeptFiles := Copy(OptionalFiles);
    for NamePos := 0 to High(Listed.Sources[0].OptionalFileNames) do
      if not IsStringInList(Listed.Sources[0].OptionalFileNames[NamePos],
        KeptFiles) and FileExists(HubLocalPath(Listed.Sources[0].RepoId,
        Listed.Sources[0].OptionalFileNames[NamePos],
        Listed.Sources[0].Revision)) then
        KeptFiles := AppendString(KeptFiles,
          Listed.Sources[0].OptionalFileNames[NamePos]);
    NewObjects := TJSONArray(FAddedObjects.Clone);
    Added := TFPList.Create;
    Result := nil;
    try
      try
        Item := TJSONObject(NewObjects.Items[ItemPos]);
        OldText := Item.AsJSON;
        Source := Item.Arrays['sources'].Objects[0];
        Source.Delete('optional_files');
        Source.Add('optional_files', StringArrayJSON(KeptFiles));
        Source.Delete(csAbsentFilesField);
        Source.Add(csAbsentFilesField, StringArrayJSON(AbsentFiles));
        Item.Int64s['size_bytes'] := SizeBytes;
        if Item.AsJSON <> OldText then
        begin
          Result := ReadUserEntry(Item, ItemPos);
          Added.Add(Result);
          SaveAddedModels(NewObjects);
        end;
      except
        Result.Free;
        NewObjects.Free;
        raise;
      end;
      Listed.ForgetAbsentFiles();
      if Result = nil then
      begin
        NewObjects.Free;
        Result := Listed;
      end
      else
      begin
        Result.ForgetAbsentFiles();
        PublishUserEntries(Added, Listed, NewObjects);
      end;
    finally
      Added.Free;
    end;
  finally
    FScanLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.RemoveUserEntry(const Id: string): boolean;
var
  NewObjects: TJSONArray;
  ItemPos: integer;
begin
  FScanLock.Enter;
  try
    ItemPos := AddedObjectPos(Id);
    Result := ItemPos >= 0;
    if not Result then exit;
    NewObjects := TJSONArray(FAddedObjects.Clone);
    NewObjects.Delete(ItemPos);
    try
      SaveAddedModels(NewObjects);
    except
      NewObjects.Free;
      raise;
    end;
    PublishUserEntries(nil, FindById(Id), NewObjects);
  finally
    FScanLock.Leave;
  end;
end;

procedure TWebUICheckpointCatalogue.RequireAddedModelsSavable();
begin
  FScanLock.Enter;
  try
    SaveAddedModels(FAddedObjects);
  finally
    FScanLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.EntriesSharingFiles(
  Entry: TWebUICheckpointEntry): TWebUICheckpointEntryArray;
var
  SourcePos, KeyPos, SharingPos, ResultPos: integer;
  SharingEntries: TFPList;
  IsListed: boolean;
begin
  Result := nil;
  SetLength(Result, 1);
  Result[0] := Entry;
  FListLock.Enter;
  try
    for SourcePos := 0 to High(Entry.Sources) do
    begin
      if not FRepoIndex.Find(RepoIndexKey(Entry.Sources[SourcePos]), KeyPos) then
        continue;
      SharingEntries := TWebUISnapshotFolder(FRepoIndex.Objects[KeyPos]).Entries;
      for SharingPos := 0 to SharingEntries.Count - 1 do
      begin
        IsListed := false;
        for ResultPos := 0 to High(Result) do
          if Pointer(Result[ResultPos]) = SharingEntries[SharingPos] then
            IsListed := true;
        if IsListed then continue;
        SetLength(Result, Length(Result) + 1);
        Result[High(Result)] := TWebUICheckpointEntry(SharingEntries[SharingPos]);
      end;
    end;
  finally
    FListLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.IsScanned(): boolean;
begin
  FStateLock.Enter;
  try
    Result := FIsScanned;
  finally
    FStateLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.RescanAll(): boolean;
var
  ScanStart, WalkedBytes: int64;
  States: array of TWebUIDiskState;
  EntryBytes, SnapshotBytes: array of int64;
  EntryMissing: array of TStringArray;
  EntryPos, KeyPos: integer;
  Entry: TWebUICheckpointEntry;
  Snapshot: TWebUISnapshotFolder;
  List: TWebUICheckpointEntryArray;
begin
  // The lists change only under FScanLock, so they hold still while it is held.
  FScanLock.Enter;
  try
    List := FEntries;
    FStateLock.Enter;
    try
      // Also a request that waited for the scan that just ended.
      if FIsScanned and (GetTickCount64() - FScanFinishedTick <
        QWord(Max(0, FRescanMinIntervalMs))) then Exit(false);
      ScanStart := FGeneration;
    finally
      FStateLock.Leave;
    end;
    SetLength(States, Length(List));
    SetLength(EntryBytes, Length(List));
    SetLength(EntryMissing, Length(List));
    for EntryPos := 0 to High(List) do
    begin
      States[EntryPos] := List[EntryPos].DiskState(nil, EntryBytes[EntryPos]);
      if States[EntryPos] = wdsOnDisk then
        EntryMissing[EntryPos] := List[EntryPos].MissingFiles();
    end;
    SetLength(SnapshotBytes, FRepoIndex.Count);
    for KeyPos := 0 to FRepoIndex.Count - 1 do
      SnapshotBytes[KeyPos] :=
        TWebUISnapshotFolder(FRepoIndex.Objects[KeyPos]).FileBytes();
    WalkedBytes := FolderByteCount(ExcludeTrailingPathDelimiter(HubGetCacheDir));
    if Assigned(FOnScanRead) then FOnScanRead();
    FStateLock.Enter;
    try
      // A refresh after ScanStart read the disk later than this scan did.
      for EntryPos := 0 to High(List) do
      begin
        Entry := List[EntryPos];
        if Entry.StateGeneration > ScanStart then continue;
        StoreDiskState(Entry, States[EntryPos], EntryBytes[EntryPos],
          EntryMissing[EntryPos]);
      end;
      for KeyPos := 0 to FRepoIndex.Count - 1 do
      begin
        Snapshot := TWebUISnapshotFolder(FRepoIndex.Objects[KeyPos]);
        if Snapshot.Generation <= ScanStart then
          Snapshot.StoredBytes := SnapshotBytes[KeyPos];
      end;
      Inc(FEntryScanCount, Length(List));
      FFolderBytes := WalkedBytes;
      FScannedMs := WebUIUnixMs();
      FScanFinishedTick := GetTickCount64();
      FIsScanned := true;
    finally
      FStateLock.Leave;
    end;
    Result := true;
  finally
    FScanLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.StoredDiskState(Entry: TWebUICheckpointEntry;
  out BytesOnDisk: int64): TWebUIDiskState;
begin
  if not IsScanned() then RescanAll();
  FStateLock.Enter;
  try
    Result := Entry.StoredDiskState;
    BytesOnDisk := Entry.StoredBytesOnDisk;
  finally
    FStateLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.StoredMissingFiles(
  Entry: TWebUICheckpointEntry): TStringArray;
begin
  if not IsScanned() then RescanAll();
  FStateLock.Enter;
  try
    Result := Entry.StoredMissingFiles;
  finally
    FStateLock.Leave;
  end;
end;

procedure TWebUICheckpointCatalogue.RefreshEntryDiskStates(
  Entry: TWebUICheckpointEntry);
var
  Sharing: TWebUICheckpointEntryArray;
  SharingPos, SourcePos, KeyPos: integer;
  Refreshed: TFPList;
  Snapshot: TWebUISnapshotFolder;
  BytesOnDisk, NewBytes: int64;
begin
  if not IsScanned() then
  begin
    RescanAll();
    exit;
  end;
  Sharing := EntriesSharingFiles(Entry);
  Refreshed := TFPList.Create;
  FStateLock.Enter;
  try
    Inc(FGeneration);
    for SharingPos := 0 to High(Sharing) do
    begin
      StoreDiskState(Sharing[SharingPos],
        Sharing[SharingPos].DiskState(nil, BytesOnDisk), BytesOnDisk,
        Sharing[SharingPos].MissingFiles());
      Sharing[SharingPos].StateGeneration := FGeneration;
      Inc(FEntryScanCount);
    end;
    // Folder bytes change by every file of the snapshot folders read again,
    // each file counted once however many entries list it.
    for SourcePos := 0 to High(Entry.Sources) do
    begin
      if not FRepoIndex.Find(RepoIndexKey(Entry.Sources[SourcePos]), KeyPos) then
        continue;
      Snapshot := TWebUISnapshotFolder(FRepoIndex.Objects[KeyPos]);
      if Refreshed.IndexOf(Snapshot) >= 0 then continue;
      Refreshed.Add(Snapshot);
      NewBytes := Snapshot.FileBytes();
      FFolderBytes := Max(0, FFolderBytes + NewBytes - Snapshot.StoredBytes);
      Snapshot.StoredBytes := NewBytes;
      Snapshot.Generation := FGeneration;
    end;
  finally
    FStateLock.Leave;
    Refreshed.Free;
  end;
end;

procedure TWebUICheckpointCatalogue.ReadScanTotals(out FolderBytes,
  ScannedMs: int64);
begin
  if not IsScanned() then RescanAll();
  FStateLock.Enter;
  try
    FolderBytes := FFolderBytes;
    ScannedMs := FScannedMs;
  finally
    FStateLock.Leave;
  end;
end;

function TWebUICheckpointCatalogue.EntryScanCount(): int64;
begin
  FStateLock.Enter;
  try
    Result := FEntryScanCount;
  finally
    FStateLock.Leave;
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
  RefreshEntryDiskStates(Entry);
  case StoredDiskState(Entry, BytesOnDisk) of
    wdsMissing:
      ErrorText := Format('%s is not downloaded yet. Press Download, then try' +
        ' again when the download has finished.', [Entry.Name]);
    wdsPartial:
      ErrorText := Format('%s is only partly downloaded. Press Continue' +
        ' download to finish it, then try again.', [Entry.Name]);
    wdsUnusable:
      ErrorText := LocalFileUnusableText(Entry);
  end;
  if ErrorText <> '' then Exit(false);
  Local.Entry := Entry;
  SetLength(Local.SourceDirs, Length(Entry.Sources));
  for SourcePos := 0 to High(Entry.Sources) do
    Local.SourceDirs[SourcePos] := Entry.SnapshotDir(SourcePos);
  Result := true;
end;

function TWebUICheckpointCatalogue.AreEntryFilesSafe(
  Entry: TWebUICheckpointEntry; out UnsafePath: string): boolean;
var
  OwnFiles: TStringList;
  Root: string;
  FilePos: integer;
  BytesOnDisk: int64;
begin
  UnsafePath := '';
  Root := ExcludeTrailingPathDelimiter(ExpandFileName(HubGetCacheDir));
  OwnFiles := TStringList.Create;
  try
    Entry.DiskState(OwnFiles, BytesOnDisk);
    Entry.AddPossibleFiles(OwnFiles);
    for FilePos := 0 to OwnFiles.Count - 1 do
      if not IsSafeCheckpointPath(Root, OwnFiles[FilePos], UnsafePath) then
        Exit(false);
    Result := true;
  finally
    OwnFiles.Free;
  end;
end;

function TWebUICheckpointCatalogue.DeleteEntryFiles(
  Entry: TWebUICheckpointEntry; ProtectedFiles: TStrings; out FreedBytes: int64;
  out UnsafePath, FirstUndeletedPath: string): boolean;
var
  OwnFiles, KeptFolders: TStringList;
  Root, OwnFile, Folder: string;
  FilePos: integer;
  BytesOnDisk, FileBytes: int64;

  procedure NoteUndeleted(const Path: string);
  begin
    if FirstUndeletedPath = '' then FirstUndeletedPath := Path;
  end;

begin
  FreedBytes := 0;
  FirstUndeletedPath := '';
  if not AreEntryFilesSafe(Entry, UnsafePath) then Exit(false);
  Root := ExcludeTrailingPathDelimiter(ExpandFileName(HubGetCacheDir));
  OwnFiles := TStringList.Create;
  KeptFolders := TStringList.Create;
  try
    OwnFiles.Sorted := true;
    OwnFiles.Duplicates := dupIgnore;
    KeptFolders.Sorted := true;
    KeptFolders.Duplicates := dupIgnore;
    Entry.DiskState(OwnFiles, BytesOnDisk);
    // Every possible file too, for its part.
    Entry.AddPossibleFiles(OwnFiles);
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
        if DeleteFile(OwnFile) then Inc(FreedBytes, FileBytes)
        else if FileExists(OwnFile) then NoteUndeleted(OwnFile);
      end;
      FileBytes := StoredFileBytes(OwnFile + '.part');
      if HubDeletePartFiles(OwnFile) then Inc(FreedBytes, FileBytes)
      else if FileExists(OwnFile + '.part') then NoteUndeleted(OwnFile + '.part')
      else NoteUndeleted(OwnFile + '.part.info');
      if FileExists(OwnFile + csAbsentFileSuffix) and
        not DeleteFile(OwnFile + csAbsentFileSuffix) then
        NoteUndeleted(OwnFile + csAbsentFileSuffix);
      RemoveEmptyFolders(Root, ExtractFileDir(OwnFile), KeptFolders);
    end;
    RefreshEntryDiskStates(Entry);
    Result := FirstUndeletedPath = '';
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

procedure ReserveLocalCheckpoint(Catalogue: TWebUICheckpointCatalogue;
  const Id: string; out Local: TWebUICheckpointLocal);
var
  ErrorText: string;
  IsResolved: boolean;
begin
  Catalogue.FilesLock.Enter;
  try
    Catalogue.Reserve(Id);
    IsResolved := Catalogue.ResolveLocal(Id, Local, ErrorText);
  finally
    Catalogue.FilesLock.Leave;
  end;
  if IsResolved then exit;
  Catalogue.Unreserve(Id);
  raise Exception.Create(ErrorText);
end;

function BeginCheckpointLoad(Job: TWebUIJob;
  Catalogue: TWebUICheckpointCatalogue; Slot: TWebUICheckpointSlot;
  const Id: string; Loader: TWebUICheckpointLoader;
  const Settings: TWebUIEngineSettingValues;
  Kinds: TWebUIEngineSettingSet): TWebUILoadedCheckpoint;
var
  Adapter: TWebUILoaderAdapter;
begin
  Adapter := TWebUILoaderAdapter.Create;
  try
    Adapter.Loader := Loader;
    ReserveLocalCheckpoint(Catalogue, Id, Adapter.Local);
    try
      Result := Slot.EnsureLoaded(Job, Id, @Adapter.Build, Settings, Kinds);
    finally
      Catalogue.Unreserve(Id);
    end;
  finally
    Adapter.Free;
  end;
end;

{ TWebUICheckpointDownloadJob }

constructor TWebUICheckpointDownloadJob.Create(
  ACatalogue: TWebUICheckpointCatalogue; AEntry: TWebUICheckpointEntry;
  const AHubEndpoint: string; ASlot: TWebUICheckpointSlot);
var
  JobTitle: string;
  BytesOnDisk: int64;
begin
  JobTitle := 'Download ' + AEntry.Name;
  if (AEntry.DiskState(nil, BytesOnDisk) = wdsOnDisk) and
    (Length(AEntry.MissingFiles()) > 0) then
    JobTitle := 'Download the missing files of ' + AEntry.Name;
  inherited Create('download', JobTitle, wjlDownload);
  FSlot := ASlot;
  FCatalogue := ACatalogue;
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
  if FExpectedBytes > BytesTotal then BytesTotal := FExpectedBytes;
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
var
  BytesBefore: int64;
begin
  if Progress.FileName <> FCurrentFileName then
  begin
    // The file before is in place now (renamed from .part): every shard counts.
    if FCurrentFileName <> '' then FCatalogue.RefreshEntryDiskStates(FEntry);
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
  if FIsMissingOnly and FIsCurrentTransfer and (Max(Progress.FileBytesTotal,
    Progress.FileBytesReceived) > csWebUIMaxMissingFileBytes) then
    raise EWebUIMissingFileTooLarge.CreateFmt('The file %s of %s is larger' +
      ' than %d MB on the download server, too large for a settings file, so' +
      ' it was not downloaded. The model works as before.',
      [Progress.FileName, FEntry.Name, csWebUIMaxMissingFileBytes div (1024 * 1024)]);
  // Resumed bytes were not transferred now: the speed must not count them.
  BytesBefore := Max(FCurrentFileBytes, Progress.FileBytesResumed);
  if FIsCurrentTransfer and (Progress.FileBytesReceived > BytesBefore) then
    Inc(FTransferredBytes, Progress.FileBytesReceived - BytesBefore);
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
        // Not offered as missing again; without the mark it only would be.
        WriteFileReplacing(FEntry.ItemPath(Item) + csAbsentFileSuffix, '');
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
  MissingFiles: TStringArray;
  Sharing: TWebUICheckpointEntryArray;
  MissingCount: integer;
begin
  ItemList := FEntry.Items();
  MissingFiles := FEntry.MissingFiles();
  FIsMissingOnly := (Length(MissingFiles) > 0) and
    (FEntry.DiskState(nil, BytesOnDisk) = wdsOnDisk);
  FExpectedBytes := FEntry.SizeBytes;
  if FIsMissingOnly then
  begin
    FExpectedBytes := FEntry.MissingBytes(Length(MissingFiles), BytesOnDisk);
    MissingCount := 0;
    for ItemPos := 0 to High(ItemList) do
      if (ItemList[ItemPos].Kind = wciOptional) and
        IsStringInList(ItemList[ItemPos].FileName, MissingFiles) then
      begin
        ItemList[MissingCount] := ItemList[ItemPos];
        Inc(MissingCount);
      end;
    SetLength(ItemList, MissingCount);
  end;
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
  // Not for missing files: small, and the repository's weights may have
  // another size by now than those on disk.
  if not FIsMissingOnly and (FreeBytes >= 0) and
    (FreeBytes < FEntry.SizeBytes - BytesOnDisk) then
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
          FCatalogue.RefreshEntryDiskStates(FEntry);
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
          raise Exception.Create(DownloadFailureText(FEntry, FCurrentFileName, E,
            FIsMissingOnly));
        end;
      end;
    finally
      ClearCancelTarget();
      // The files of a step cut short (a cancel or a failure) count too.
      FCatalogue.RefreshEntryDiskStates(FEntry);
      if (FSlot <> nil) and FIsMissingOnly and (FCompletedFileCount > 0) then
      begin
        Sharing := FCatalogue.EntriesSharingFiles(FEntry);
        for ItemPos := 0 to High(Sharing) do FSlot.NoteNewFiles(Sharing[ItemPos].Id);
      end;
    end;
  finally
    FreeAndNil(FFetcher);
  end;
  FIsCurrentCompleted := true;
  FCurrentFileName := '';
  if FIsMissingOnly then
    ReportTransfer(FCompletedBytes, FCompletedBytes, FTransferredBytes);
  if FCompletedFileCount = 1 then ReportProgress(1, 0, 0, '1 file')
  else ReportProgress(1, 0, 0, Format('%d files', [FCompletedFileCount]));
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
  Handler.AddRoute('GET', '/api/catalogue', @HandleCatalogue);
  Handler.AddRoute('GET', '/api/checkpoint-states', @HandleStates);
  Handler.AddRoute('GET', '/api/checkpoints/', @HandleDetail);
  Handler.AddRoute('POST', '/api/checkpoints/', @HandleAction);
  Handler.AddRoute('DELETE', '/api/checkpoints/', @HandleDelete);
  Handler.AddRoute('POST', '/api/unload', @HandleUnload);
end;

procedure TWebUICheckpointFeature.AddSystemFields(Reply: TJSONObject);
begin
  Reply.Add('catalogue_version', FCatalogue.Version);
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

// True when the checkpoint slot is loading or holds Entry.
function IsEntryInSlot(Entry: TWebUICheckpointEntry;
  const SlotState, SlotId: string): boolean;
begin
  Result := (SlotId = Entry.Id) and ((SlotState = 'loading') or
    (SlotState = 'loaded'));
end;

// The entry id of PathRest "<id>/download"; false for any other path.
function SplitDownloadPath(const PathRest: string; out Id: string): boolean;
begin
  Id := Copy(PathRest, 1, Length(PathRest) - Length(csDownloadPathSuffix));
  Result := (Id <> '') and (Copy(PathRest, Length(Id) + 1, MaxInt) =
    csDownloadPathSuffix);
end;

procedure TWebUICheckpointFeature.AddEntryState(Target: TJSONObject;
  Entry: TWebUICheckpointEntry; const SlotState, SlotId: string);
var
  DiskState: TWebUIDiskState;
  BytesOnDisk: int64;
  Job: TWebUIJob;
  StateText: string;
  MissingFiles: TStringArray;
begin
  DiskState := FCatalogue.StoredDiskState(Entry, BytesOnDisk);
  Job := ActiveDownload(Entry.Id);
  StateText := csWebUIDiskStateNames[DiskState];
  if IsEntryInSlot(Entry, SlotState, SlotId) then StateText := SlotState;
  if Job <> nil then StateText := 'downloading';
  Target.Add('state', StateText);
  Target.Add('disk_state', csWebUIDiskStateNames[DiskState]);
  Target.Add('bytes_on_disk', TJSONInt64Number.Create(BytesOnDisk));
  if Job <> nil then Target.Add('job_id', Job.Id)
  else Target.Add('job_id', TJSONNull.Create());
  Target.Add('download_error', FDownloadErrors.Values[Entry.Id]);
  if DiskState = wdsUnusable then
    Target.Add('unusable_message', LocalFileUnusableText(Entry));
  if DiskState <> wdsOnDisk then exit;
  MissingFiles := FCatalogue.StoredMissingFiles(Entry);
  if Length(MissingFiles) > 0 then
  begin
    Target.Add('missing_files', StringArrayJSON(MissingFiles));
    BytesOnDisk := Entry.MissingBytes(Length(MissingFiles), BytesOnDisk);
    if BytesOnDisk > 0 then
      Target.Add('missing_bytes', TJSONInt64Number.Create(BytesOnDisk))
    else Target.Add('missing_bytes', TJSONNull.Create());
  end;
  if Entry.IsFileListOutdated() then Target.Add('file_list_outdated', true);
end;

function TWebUICheckpointFeature.EntryJSON(Entry: TWebUICheckpointEntry;
  const SlotState, SlotId: string; Details: TJSONObject): TJSONObject;
var
  Folders: TJSONArray;
  SourcePos: integer;
  Facts: TWebUIImageConfigFacts;
  DetailName: string;
begin
  Result := Entry.CatalogueJSON();
  AddEntryState(Result, Entry, SlotState, SlotId);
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
  if Details = nil then AddRegisteredEntryDetails(Entry, Result)
  else
    while Details.Count > 0 do
    begin
      DetailName := Details.Names[0];
      Result.Add(DetailName, Details.Extract(0));
    end;
  if IsWebUIMusicEntry(Entry) then
  begin
    Result.Add('limits', MusicLimitsJSON());
    Result.Add('defaults', MusicDefaultsJSON(Entry));
  end
  else if IsWebUIImageEntry(Entry) then
  begin
    Facts := ImageConfigFacts(Entry);
    Result.Add('limits', ImageLimitsJSON(Entry, Facts));
    Result.Add('defaults', ImageDefaultsJSON(Entry, Facts));
  end
  else if Entry.Defaults <> nil then Result.Add('defaults', Entry.Defaults.Clone);
  if Result.Find('limits') is TJSONObject then
    AddRegisteredEntryLimits(Entry, TJSONObject(Result.Find('limits')));
end;

function TWebUICheckpointFeature.FolderStateJSON(): TJSONObject;
var
  Folder: string;
  FolderBytes, ScannedMs, FreeBytes: int64;
begin
  Folder := ExcludeTrailingPathDelimiter(HubGetCacheDir);
  FCatalogue.ReadScanTotals(FolderBytes, ScannedMs);
  FreeBytes := FreeDiskBytes(Folder);
  Result := TJSONObject.Create(['folder', Folder]);
  Result.Add('folder_bytes', TJSONInt64Number.Create(FolderBytes));
  if FreeBytes >= 0 then
    Result.Add('free_bytes', TJSONInt64Number.Create(FreeBytes))
  else Result.Add('free_bytes', TJSONNull.Create());
  Result.Add('scanned_ms', TJSONInt64Number.Create(ScannedMs));
  Result.Add('loaded_checkpoint', Handler.JobSystem.CheckpointSlot.SnapshotJSON());
end;

function TWebUICheckpointFeature.StatesJSON(): TJSONObject;
var
  Entries: TJSONArray;
  EntryObject: TJSONObject;
  Entry: TWebUICheckpointEntry;
  List: TWebUICheckpointEntryArray;
  EntryPos: integer;
  SlotState, SlotId: string;
  BytesOnDisk: int64;
begin
  Handler.JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
  Entries := TJSONArray.Create();
  List := FCatalogue.Entries();
  FLock.Enter;
  try
    ForgetFinishedDownloads();
    for EntryPos := 0 to High(List) do
    begin
      Entry := List[EntryPos];
      if (FCatalogue.StoredDiskState(Entry, BytesOnDisk) = wdsMissing) and
        not IsEntryInSlot(Entry, SlotState, SlotId) and
        (ActiveDownload(Entry.Id) = nil) and
        (FDownloadErrors.IndexOfName(Entry.Id) < 0) then continue;
      EntryObject := TJSONObject.Create(['id', Entry.Id]);
      Entries.Add(EntryObject);
      AddEntryState(EntryObject, Entry, SlotState, SlotId);
    end;
  finally
    FLock.Leave;
  end;
  Result := FolderStateJSON();
  Result.Add('checkpoints', Entries);
end;

function TWebUICheckpointFeature.FindEntryOr404(const Id: string;
  AResponse: TFPHTTPConnectionResponse): TWebUICheckpointEntry;
begin
  Result := FCatalogue.FindById(Id);
  if Result = nil then SendError(AResponse, 404, NoSuchModelText(Id));
end;

procedure TWebUICheckpointFeature.HandleCatalogue(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  ETag, Version, Body: string;
begin
  FCatalogue.ReadCatalogue(Version, Body);
  ETag := '"' + Version + '"';
  AResponse.SetCustomHeader('ETag', ETag);
  AResponse.CacheControl := 'no-cache';
  if Pos(ETag, ARequest.GetFieldByName('If-None-Match')) > 0 then
  begin
    AResponse.Code := 304;
    exit;
  end;
  AResponse.Code := 200;
  AResponse.ContentType := 'application/json';
  AResponse.Content := Body;
end;

procedure TWebUICheckpointFeature.HandleStates(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RescanText: string;
  Reply: TJSONObject;
begin
  RescanText := ARequest.QueryFields.Values['rescan'];
  if (RescanText <> '') and (RescanText <> '1') then
  begin
    SendError(AResponse, 400, '"rescan" must be 1. Leave it out to get the' +
      ' stored states.');
    exit;
  end;
  if RescanText = '1' then FCatalogue.RescanAll();
  Reply := StatesJSON();
  Reply.Add('now_ms', TJSONInt64Number.Create(WebUIUnixMs()));
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUICheckpointFeature.HandleDetail(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Entry: TWebUICheckpointEntry;
  Id: string;
  Reply: TJSONObject;
begin
  if Pos('/', PathRest) > 0 then
  begin
    if SplitDownloadPath(PathRest, Id) then
      SendMethodNotAllowed(ARequest, AResponse, 'POST')
    else
      SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
        RequestPath(ARequest) + '.');
    exit;
  end;
  Entry := FindEntryOr404(PathRest, AResponse);
  if Entry = nil then exit;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs()]);
  Reply.Add('checkpoint', DetailJSON(Entry));
  SendJSON(AResponse, 200, Reply);
end;

function TWebUICheckpointFeature.DetailJSON(
  Entry: TWebUICheckpointEntry): TJSONObject;
var
  SlotState, SlotId: string;
  Details: TJSONObject;
begin
  // One entry: read its files now, so the detail is never staler than the states.
  FCatalogue.RefreshEntryDiskStates(Entry);
  Handler.JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
  // The registered fields may read files: not under FLock.
  Details := TJSONObject.Create;
  try
    AddRegisteredEntryDetails(Entry, Details);
    FLock.Enter;
    try
      ForgetFinishedDownloads();
      Result := EntryJSON(Entry, SlotState, SlotId, Details);
    finally
      FLock.Leave;
    end;
  finally
    Details.Free;
  end;
end;

function TWebUICheckpointFeature.StartDownload(
  Entry: TWebUICheckpointEntry): integer;
var
  Job: TWebUIJob;
  ErrorPos: integer;
  BytesOnDisk: int64;
begin
  FLock.Enter;
  try
    // The listed entry of that id: a rename lists a new one, a remove none.
    Entry := FCatalogue.FindById(Entry.Id);
    if (Entry = nil) or (Entry.ModelFolder <> '') then Exit(0);
    ForgetFinishedDownloads();
    Job := ActiveDownload(Entry.Id);
    if Job = nil then
    begin
      ErrorPos := FDownloadErrors.IndexOfName(Entry.Id);
      if ErrorPos >= 0 then FDownloadErrors.Delete(ErrorPos);
      // Asked for although nothing is known to be missing: the files the
      // repository did not have may be there now.
      if (Length(Entry.MissingFiles()) = 0) and
        (Entry.DiskState(nil, BytesOnDisk) = wdsOnDisk) then
        Entry.ForgetAbsentFiles();
      Job := Handler.JobSystem.SubmitHeld(TWebUICheckpointDownloadJob.Create(
        FCatalogue, Entry, FHubEndpoint, Handler.JobSystem.CheckpointSlot));
      FDownloadJobs.Add(Entry.Id, Job);
    end;
    Result := Job.Id;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUICheckpointFeature.HandleAction(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Entry: TWebUICheckpointEntry;
  JobId: integer;
  SlotState, SlotId, Id: string;
  Reply: TJSONObject;
begin
  if not SplitDownloadPath(PathRest, Id) then
  begin
    SendError(AResponse, 404, 'No such address: ' + ARequest.Method + ' ' +
      RequestPath(ARequest) + '.');
    exit;
  end;
  Entry := FindEntryOr404(Id, AResponse);
  if Entry = nil then exit;
  if Entry.ModelFolder <> '' then
  begin
    SendError(AResponse, 409, 'Remove the folder from Models instead.', 'folder_model');
    exit;
  end;
  if Entry.IsBundled() then
  begin
    SendError(AResponse, 409, Format('%s is part of this program, so there' +
      ' is nothing to download.', [Entry.Name]), 'bundled');
    exit;
  end;
  if Entry.IsTrainedByUser() then
  begin
    SendError(AResponse, 409, Format('%s is a classifier trained here, so' +
      ' there is nothing to download.', [Entry.Name]), 'trained_by_user');
    exit;
  end;
  JobId := StartDownload(Entry);
  if JobId = 0 then
  begin
    FindEntryOr404(Id, AResponse);
    exit;
  end;
  Handler.JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
  FLock.Enter;
  try
    Reply := TJSONObject.Create(['now_ms', WebUIUnixMs()]);
    Reply.Add('job', Handler.JobSystem.Jobs.SnapshotJSON(JobId));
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
  Sharing: TWebUICheckpointEntryArray;
  EntryPos: integer;
  OtherBytes: int64;
begin
  // Files another entry has on disk, or may get from its running download;
  // only an entry with a source in one of Entry's snapshot folders can.
  Sharing := FCatalogue.EntriesSharingFiles(Entry);
  for EntryPos := 1 to High(Sharing) do
  begin
    Other := Sharing[EntryPos];
    if ActiveDownload(Other.Id) <> nil then Other.AddPossibleFiles(ProtectedFiles)
    else Other.DiskState(ProtectedFiles, OtherBytes);
  end;
end;

function TWebUICheckpointFeature.CheckFilesIdle(
  Entry: TWebUICheckpointEntry; IsDeletingFiles: boolean;
  const Verb, ButtonLabel: string; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  SlotState, SlotId, UnsafePath, Root: string;
begin
  Result := false;
  Status := 409;
  ErrorCode := '';
  ErrorText := '';
  Handler.JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
  if FCatalogue.IsReserved(Entry.Id) or
    IsEntryInSlot(Entry, SlotState, SlotId) then
  begin
    ErrorCode := 'in_use';
    ErrorText := Format('%s is in use right now, so it cannot be %s. Wait' +
      ' until it is no longer busy (see Activity), then press %s again.',
      [Entry.Name, Verb, ButtonLabel]);
    exit;
  end;
  ForgetFinishedDownloads();
  if ActiveDownload(Entry.Id) <> nil then
  begin
    ErrorCode := 'downloading';
    // Verb without its "d": "delete", "remove".
    ErrorText := Format('%s is downloading. Press Cancel download first, then' +
      ' %s it.', [Entry.Name, Copy(Verb, 1, Length(Verb) - 1)]);
    exit;
  end;
  if IsDeletingFiles and not FCatalogue.AreEntryFilesSafe(Entry, UnsafePath) then
  begin
    Root := ExcludeTrailingPathDelimiter(ExpandFileName(HubGetCacheDir));
    ErrorCode := 'unsafe_path';
    ErrorText := UnsafePathText(Entry.Name, Verb, UnsafePath, Root);
    exit;
  end;
  Result := true;
end;

function TWebUICheckpointFeature.DeleteIdleEntryFiles(
  Entry: TWebUICheckpointEntry; const FailedVerb: string;
  out FreedBytes: int64; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  ProtectedFiles: TStringList;
  UnsafePath, UndeletedPath: string;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  ProtectedFiles := TStringList.Create;
  try
    ProtectedFiles.Sorted := true;
    ProtectedFiles.Duplicates := dupIgnore;
    CollectProtectedFiles(Entry, ProtectedFiles);
    Result := FCatalogue.DeleteEntryFiles(Entry, ProtectedFiles, FreedBytes,
      UnsafePath, UndeletedPath);
  finally
    ProtectedFiles.Free;
  end;
  if Result then exit;
  if UnsafePath <> '' then
  begin
    // A link that appeared since CheckFilesIdle.
    Status := 409;
    ErrorCode := 'unsafe_path';
    ErrorText := UnsafePathText(Entry.Name, FailedVerb, UnsafePath,
      ExcludeTrailingPathDelimiter(ExpandFileName(HubGetCacheDir)));
    exit;
  end;
  Status := 500;
  ErrorCode := 'files_not_deleted';
  ErrorText := FilesNotDeletedText(Entry.Name, FailedVerb, UndeletedPath);
end;

function TWebUICheckpointFeature.RemoveOwnedEntry(
  Entry: TWebUICheckpointEntry; IsKeepingFiles: boolean; out FreedBytes: int64;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Folder, DataDir, UnsafePath, OwnedFile: string;
  FolderBytes: int64;
  IsFolderRemoved: boolean;
begin
  FreedBytes := 0;
  Result := false;
  Status := 409;
  ErrorCode := 'trained_by_user';
  if IsKeepingFiles then
  begin
    if Entry.IsUploadedModel then
    begin
      ErrorCode := 'folder_model';
      ErrorText := 'Removing the uploaded model also removes its files.';
      exit;
    end;
    ErrorText := Format('%s is a classifier trained here: its files go with' +
      ' it, so they cannot be kept.', [Entry.Name]);
    exit;
  end;
  if not CheckFilesIdle(Entry, false, 'removed', 'Remove from list', Status,
    ErrorCode, ErrorText) then exit;
  // Only folders the program owns, below classifiers or model-uploads.
  Folder := Entry.SnapshotDir(0);
  DataDir := ExtractFileDir(ExtractFileDir(Folder));
  if Entry.IsUploadedModel then OwnedFile := Folder + PathDelim + HubConfigFileName
  else OwnedFile := Entry.Sources[0].LocalFilePath;
  if not IsSafeCheckpointPath(DataDir, OwnedFile,
    UnsafePath) then
  begin
    ErrorCode := 'unsafe_path';
    ErrorText := UnsafePathText(Entry.Name, 'removed', UnsafePath, DataDir);
    exit;
  end;
  try
    // First: when the list cannot be saved, the files are still there.
    FCatalogue.RequireAddedModelsSavable();
    FolderBytes := FolderByteCount(Folder);
    IsFolderRemoved := RemoveFolderTree(Folder);
    // Also after a full deletion: the entry stays when the save below fails.
    FCatalogue.RefreshEntryDiskStates(Entry);
    if not IsFolderRemoved then
    begin
      Status := 500;
      ErrorCode := 'files_not_deleted';
      ErrorText := FilesNotDeletedText(Entry.Name, 'removed',
        FirstRemainingPath(Folder));
      exit;
    end;
    Result := FCatalogue.RemoveUserEntry(Entry.Id);
  except
    on E: EWebUIAddedModelsSaveError do
    begin
      Status := 500;
      ErrorCode := 'added_models_not_saved';
      ErrorText := E.Message;
      Exit(false);
    end;
  end;
  if not Result then
  begin
    Status := 404;
    ErrorCode := '';
    ErrorText := NoSuchModelText(Entry.Id);
    exit;
  end;
  FreedBytes := FolderBytes;
end;

function TWebUICheckpointFeature.RefreshAddedEntry(const Id: string;
  const OptionalFiles, AbsentFiles: TStringArray; SizeBytes: int64;
  out Entry: TWebUICheckpointEntry; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Entry := nil;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  FLock.Enter;
  try
    ForgetFinishedDownloads();
    if ActiveDownload(Id) <> nil then
    begin
      Status := 409;
      ErrorCode := 'downloading';
      ErrorText := Format('%s is downloading. Wait until it has finished, then' +
        ' try again.', [FCatalogue.FindById(Id).Name]);
      Exit(false);
    end;
    try
      Entry := FCatalogue.RefreshUserEntry(Id, OptionalFiles, AbsentFiles,
        SizeBytes);
    except
      on E: EWebUIAddedModelsSaveError do
      begin
        Status := 500;
        ErrorCode := 'added_models_not_saved';
        ErrorText := E.Message;
        Exit(false);
      end;
    end;
    if Entry = nil then
    begin
      Status := 404;
      ErrorText := NoSuchModelText(Id);
    end;
    Result := Entry <> nil;
  finally
    FLock.Leave;
  end;
end;

function TWebUICheckpointFeature.RemoveAddedEntry(const Id: string;
  IsKeepingFiles: boolean; out FreedBytes: int64; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Entry: TWebUICheckpointEntry;
  ErrorPos: integer;
begin
  FreedBytes := 0;
  // FilesLock first: a load reserves its id under it (BeginCheckpointLoad).
  FCatalogue.FilesLock.Enter;
  FLock.Enter;
  try
    // The entry listed under Id now, not one a request found earlier.
    Entry := FCatalogue.FindById(Id);
    if (Entry = nil) or not Entry.IsAddedByUser then
    begin
      Status := 404;
      ErrorCode := '';
      ErrorText := NoSuchModelText(Id);
      Exit(false);
    end;
    if Entry.IsUploadedModel or Entry.IsTrainedByUser() then
    begin
      Result := RemoveOwnedEntry(Entry, IsKeepingFiles, FreedBytes, Status,
        ErrorCode, ErrorText);
      exit;
    end;
    if Entry.ModelFolder <> '' then IsKeepingFiles := true;
    Result := CheckFilesIdle(Entry, not IsKeepingFiles, 'removed',
      'Remove from list', Status, ErrorCode, ErrorText);
    if not Result then exit;
    try
      if not IsKeepingFiles then
      begin
        // First: when the list cannot be saved, the files are still there.
        FCatalogue.RequireAddedModelsSavable();
        if not DeleteIdleEntryFiles(Entry, 'removed', FreedBytes, Status,
          ErrorCode, ErrorText) then Exit(false);
      end;
      Result := FCatalogue.RemoveUserEntry(Id);
    except
      on E: EWebUIAddedModelsSaveError do
      begin
        Status := 500;
        ErrorCode := 'added_models_not_saved';
        ErrorText := E.Message;
        Exit(false);
      end;
    end;
    if not Result then
    begin
      Status := 404;
      ErrorText := NoSuchModelText(Id);
      exit;
    end;
    ErrorPos := FDownloadErrors.IndexOfName(Id);
    if ErrorPos >= 0 then FDownloadErrors.Delete(ErrorPos);
  finally
    FLock.Leave;
    FCatalogue.FilesLock.Leave;
  end;
end;

procedure TWebUICheckpointFeature.HandleDelete(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Entry: TWebUICheckpointEntry;
  SlotState, SlotId, ErrorCode, ErrorText: string;
  FreedBytes: int64;
  Status: integer;
  Reply: TJSONObject;
begin
  Entry := FindEntryOr404(PathRest, AResponse);
  if Entry = nil then exit;
  if Entry.ModelFolder <> '' then
  begin
    SendError(AResponse, 409, 'Remove the folder from Models instead.', 'folder_model');
    exit;
  end;
  if Entry.IsBundled() then
  begin
    SendError(AResponse, 409, Format('%s is part of this program, so it' +
      ' cannot be deleted.', [Entry.Name]), 'bundled');
    exit;
  end;
  if Entry.IsTrainedByUser() then
  begin
    SendError(AResponse, 409, Format('%s is a classifier trained here: remove' +
      ' it from the list to delete its files.', [Entry.Name]), 'trained_by_user');
    exit;
  end;
  Reply := nil;
  // FilesLock first: a load reserves its id under it (BeginCheckpointLoad).
  FCatalogue.FilesLock.Enter;
  FLock.Enter;
  try
    if not CheckFilesIdle(Entry, true, 'deleted', 'Delete', Status, ErrorCode,
      ErrorText) or not DeleteIdleEntryFiles(Entry, 'deleted completely',
      FreedBytes, Status, ErrorCode, ErrorText) then
    begin
      SendError(AResponse, Status, ErrorText, ErrorCode);
      exit;
    end;
    Handler.JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
    Reply := TJSONObject.Create(['now_ms', WebUIUnixMs()]);
    Reply.Add('freed_bytes', TJSONInt64Number.Create(FreedBytes));
    Reply.Add('checkpoint', EntryJSON(Entry, SlotState, SlotId));
  finally
    FLock.Leave;
    FCatalogue.FilesLock.Leave;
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
