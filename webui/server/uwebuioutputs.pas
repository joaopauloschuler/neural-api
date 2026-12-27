unit uwebuioutputs;

(*
uwebuioutputs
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

// uwebuioutputs -- what the Speak, Music and Image features share:
//   TWebUIOutputStore    the generated files under <data>/outputs/<kind>/:
//                        <id>.<ext> plus the sidecar <id>.json, written as
//                        .tmp files and published by rename;
//   TWebUIOutputsFeature GET /api/outputs/<kind>[/<id>],
//                        DELETE /api/outputs/<kind>/<id> and
//                        POST /api/outputs/<kind>/<id>/keep and .../name
//                        for every kind;
//   TWebUIOpenCLSession  the base of a loaded session: the OpenCL device the
//                        engine settings choose, or the CPU and why;
//   TWebUIOutputJob      a compute job that writes one output into a
//                        temporary file with progress and cancel, then
//                        publishes it and puts the output in its result
//                        (Synth needs no model: it is one directly);
//   TWebUIGenerateJob    an output job that first loads its catalogue
//                        checkpoint through BeginCheckpointLoad;
//   TWebUIOutputFeature  the POST route of an output job: checks the request
//                        on the HTTP thread, submits the job, answers it;
//   TWebUIGenerateFeature the same for a job of a catalogue entry.
// The store is used by HTTP threads (list, delete) and the compute lane
// (publish), so every method takes its lock.

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, jsonparser, fphttpserver, neuralnetwork,
  {$IFDEF OpenCL}cl, neuralopencl,{$ENDIF}
  neuralchathttp, neuralvolume, neuralhftokenizer, uwebuioptions, uwebuijobs,
  uwebuihttp, uwebuicheckpoints, uwebuisettings;

const
  // The most characters of a request's "words".
  csWebUIMaxWordsChars = 200;
  csWebUISynthRenderKind = 'synth_render';
  // The kind of the Translate feature (uwebuitranslate).
  csWebUITranslationKind = 'translation';
  csWebUIOutputKinds: array[0..41] of string = ('speech', 'music', 'image',
    'upscale', 'transcript', 'cutout', 'colorize', 'blur', 'detect', 'erase',
    csWebUIDescribeTask, 'classify', 'video_upscale', 'video_cutout', 'video_detect', 'video_subtitle', 'synth', 'synth_sound', csWebUISynthRenderKind,
    'sound_check', 'sound_loudness', csWebUITranslationKind, 'sort_texts', 'text_table',
    'column_prediction', 'forecast', 'find_duplicates', 'match_tables',
    'text_labels', 'group_rows', 'unusual_rows',
    'similar_photos', 'text_search', 'animated_gif', 'table_totals', 'sound_mix',
    'sound_noise', 'moving_photo', 'stack_tables', 'photo_search',
    'sound_cut', 'sound_effect');
  // Publish keeps the newest this many outputs per kind, except studio previews (byte limit).
  csWebUIMaxOutputsPerKind = 200;
  // GET /api/outputs/<kind> lists this many by default, at most the maximum.
  csWebUIOutputListDefault = 50;
  // The compute of a session whose first net did not take the OpenCL program
  // (the words of TKokoroSession too).
  csWebUIOpenCLNotBuiltText = 'CPU (the OpenCL program did not build)';
  csWebUIOutputListMax = 200;
  // The most text, in bytes, that GET /api/outputs/transcript?texts=1 answers with.
  csWebUIOutputTextsMaxBytes = 4 * 1024 * 1024;
  csWebUIMaxOutputIdLength = 64;
  // The sidecar field of the name the user gives a result.
  csWebUINameByUserField = 'name_by_user';
  // The most characters of the name the user gives a result.
  csWebUIMaxOutputNameChars = 80;
  // The most characters of a description the user writes.
  csWebUIMaxDescriptionChars = 500;
  // The URL root of <data>/outputs (TWebUIHTTPHandler serves it).
  csWebUIFilesURL = '/files/';
  // The second sentence of a refused Advanced number of a generation request.
  csWebUIAdvancedNumberAdvice = ' Change it under Advanced, or empty the box' +
    ' to use the model''s default.';

type
  // Raised with a sentence for the user: TWebUIGenerateJob shows it as is.
  EWebUIOutputError = class(Exception);

  TWebUIIsIdTaken = function(const Id: string): boolean is nested;

  // A second file of an output, <id>.<Extension>, written by the job beside
  // the output; the item names it in "companions" and gives "<Name>_url".
  TWebUIOutputCompanion = record
    Name: string;        // a-z and '_'
    Extension: string;   // 'input.png'
  end;
  TWebUIOutputCompanions = array of TWebUIOutputCompanion;

  // A corrected file of an output, for ReplaceItemFiles.
  TWebUICorrectedFile = record
    Name: string;        // the companion's name; '' for the main file
    Extension, Text: string;
  end;
  TWebUICorrectedFiles = array of TWebUICorrectedFile;
  // wcrStale: the output's revision is not the one asked for.
  TWebUICorrectionResult = (wcrDone, wcrUnknownOutput, wcrStale, wcrNotSaved);

  // The generated files of every kind below one outputs folder.
  TWebUIOutputStore = class(TObject)
  private
    FLock: TCriticalSection;
    FOutputsDir: string;
    FMaxItemsPerKind: integer;
    FPendingIds: TStringList;      // "<kind>/<id>" allocated, not yet published
    // Caller holds FLock.
    function IsIdTaken(const Kind, Id: string): boolean;
    // The sidecar as stored, or nil when it or its file is missing or unusable.
    function ReadStoredSidecar(const Kind, Id: string): TJSONObject;
    // ReadStoredSidecar as the item clients get: with "url" and "<name>_url".
    function ReadSidecar(const Kind, Id: string): TJSONObject;
    // Adds "<name>_url" for each present file of the sidecar's "companions".
    procedure AddCompanionURLs(Sidecar: TJSONObject; const Kind, Id: string);
    // Deletes the companions, the main file, then the sidecar; true when no <id>.* is left. While a
    // sidecar lists the item, stops at the first file that stays. Caller holds FLock.
    function DeleteItemFiles(const Kind, Id: string; const ExpectedFiles: TStringArray = nil): boolean;
    // The readable sidecars of Kind, newest first; the sections of a recording all have its Keep mark and its
    // name, that of the newest named section. Free them with FreeSidecars. Caller holds FLock.
    function ReadAllSidecars(const Kind: string): TFPList;
    // Gives Item, a section of a recording, the Keep mark and the name of the recording's stored
    // sections, if any; leaves another item alone. Caller holds FLock.
    procedure CopyRecordingFields(const Kind: string; Item: TJSONObject);
    // The ids of all sections of Id's recording, else only Id; none when Id is not listed. IsKept: whether
    // these are marked Keep; KeptTotal: the marked items of Kind. Caller holds FLock.
    function SectionIdsOf(const Kind, Id: string; out IsKept: boolean; out KeptTotal: integer): TStringArray;
    // Whether the user turned Keep off for one of Ids: its sidecar stores false. Caller holds FLock.
    function IsKeepTurnedOff(const Kind: string; const Ids: TStringArray): boolean;
    // SectionIdsOf for an edit by the user. IsToMark: the edit marks them Keep, which it does unless they are kept,
    // the user turned Keep off, or IsKeepLimitReached. Caller holds FLock.
    function SectionIdsForEdit(const Kind, Id: string; out IsToMark, IsKeepLimitReached: boolean): TStringArray;
    // Copies each of Fields to the sidecar of every id (null: removes it), in one write per sidecar; when one
    // cannot be written, puts the others back and returns false. Caller holds FLock.
    function WriteFieldsToItems(const Kind: string; const Ids: TStringArray; Fields: TJSONObject): boolean;
    // WriteFieldsToItems of the Keep mark; false is stored too, for IsKeepTurnedOff. Caller holds FLock.
    function WriteKeepMark(const Kind: string; const Ids: TStringArray; IsKept: boolean): boolean;
    // Gives the item and all sections of its recording the text Value ('': removes it), a new one also the Keep
    // mark (SectionIdsForEdit); false with NotSavedCode or the refusal of an unknown output. Caller holds FLock.
    function SaveTextByUser(const Kind, Id, Name, Value, NotSavedCode, What: string; out Item: TJSONObject;
      out IsKeepLimitReached: boolean; out Status: integer; out ErrorCode, ErrorText: string): boolean;
    // Deletes the oldest items and recordings beyond the cap, each recording whole, never that of
    // PublishedId nor one the user marked Keep. Caller holds FLock.
    procedure DeleteBeyondCap(const Kind, PublishedId: string);
  public
    constructor Create(const AOutputsDir: string;
      AMaxItemsPerKind: integer = csWebUIMaxOutputsPerKind);
    destructor Destroy; override;
    function KindDir(const Kind: string): string;
    // A new id for Kind ("20261213-141502-123", "-2" .. on a clash); creates
    // the kind folder. Publish or Discard it.
    function AllocateId(const Kind: string): string;
    // <kind folder>/<id>.<Extension>.tmp: where a job writes the output.
    function TempFileName(const Kind, Id, Extension: string): string;
    // <kind folder>/<id>.<Extension>: a file of the output (its own, a companion
    // or one made later from it, such as the MP3 of a WAV).
    function ItemFileName(const Kind, Id, Extension: string): string;
    // Renames TempFileName to ItemFileName while the published item Kind/Id
    // exists; else deletes the temporary file and returns false.
    function PublishItemFile(const Kind, Id, Extension: string): boolean;
    // Renames <id>.<Extension>.tmp and the companions' .tmp, writes <id>.json (Settings, Info, the Keep mark,
    // also above the limit, and name of its recording), applies the cap; returns the item JSON (caller frees).
    function Publish(const Kind, Id, Extension, CheckpointId,
      CheckpointName: string; Settings, Info: TJSONObject;
      const Companions: TWebUIOutputCompanions = nil): TJSONObject;
    // Deletes the temporary files (<id>.*.tmp) of an id that was not published.
    procedure Discard(const Kind, Id: string);
    // Items of Kind, newest first: at most MaxCount from position Offset;
    // Total is the number of listed items of Kind.
    function ListJSON(const Kind: string; Offset, MaxCount: integer;
      out Total: integer): TJSONArray; overload;
    // The same; KeptByUserTotal counts the listed items marked Keep.
    function ListJSON(const Kind: string; Offset, MaxCount: integer;
      out Total, KeptByUserTotal: integer): TJSONArray; overload;
    // One published item (its "file" a plain name "<id>.*"), or nil.
    function ItemJSON(const Kind, Id: string): TJSONObject;
    // Marks the item, with all sections of its recording, Keep or removes the mark; true
    // with the item JSON (caller frees), else false with the refusal.
    function SetKeptByUser(const Kind, Id: string; IsKept: boolean;
      out Item: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
    // Names the item, with all sections of its recording, Name (trimmed), or removes the name when that is
    // empty; true with the item JSON (caller frees), else false with the refusal. A new name also marks Keep.
    function SetNameByUser(const Kind, Id, Name: string; out Item: TJSONObject;
      out IsKeepLimitReached: boolean; out Status: integer; out ErrorCode, ErrorText: string): boolean;
    // Puts the text Value (trimmed) beside the model's own text of the "describe" item Id; JSON null or the
    // model's own text removes it. A new text also marks Keep. Otherwise as SetNameByUser.
    function SetDescriptionByUser(const Id: string; Value: TJSONData; out Item: TJSONObject;
      out IsKeepLimitReached: boolean; out Status: integer; out ErrorCode, ErrorText: string): boolean;
    // The item with the texts of the main file and of its companion CompanionName ('' when it has none), all
    // of one revision. Its Keep mark and name are only those in its own sidecar.
    function ItemWithTexts(const Kind, Id, CompanionName: string;
      out MainText, CompanionText: string): TJSONObject; overload;
    // The same for several companions, CompanionTexts in the order of CompanionNames.
    function ItemWithTexts(const Kind, Id: string; const CompanionNames: array of string;
      out MainText: string; out CompanionTexts: TStringArray): TJSONObject; overload;
    // Adds "text", the main file, to the listed Outputs of Kind, up to MaxBytes in total; drops deleted ones.
    // Returns how many got none: over MaxBytes, or not readable.
    function AddMainTexts(const Kind: string; Outputs: TJSONArray; MaxBytes: int64): integer;
    // Makes Files (all of the item) and InfoFields the item's; without Files its original ones, also of the fields
    // InfoFields names. wcrDone with Item (caller frees). A correction also marks it Keep, see SectionIdsForEdit.
    function ReplaceItemFiles(const Kind, Id: string; Revision: integer;
      const Files: TWebUICorrectedFiles; InfoFields: TJSONObject;
      out Item: TJSONObject; out IsKeepLimitReached: boolean): TWebUICorrectionResult;
    // The most items of one kind the user can mark Keep: half the cap. Each section counts.
    function MaxKeptByUser(): integer;
    // Deletes every file of the item; false when no such published item or a file is left.
    // With ExpectedFiles, skip the output if it has gained or lost files.
    function Delete(const Kind, Id: string; const ExpectedFiles: TStringArray = nil): boolean; overload;
    // The same; false with the refusal.
    function Delete(const Kind, Id: string; const ExpectedFiles: TStringArray;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; overload;
    // Deletes <id>.<Extension> of a published item (not its main file nor its sidecar); false when not deleted.
    function DeleteItemFile(const Kind, Id, Extension: string): boolean;
    // Deletes every *.tmp file of every kind (left by a stopped program);
    // returns how many. Call it before the job system starts.
    function RemoveStaleTempFiles(): integer;
    // Deletes every file of a kind folder whose id has no <id>.json (a
    // program stopped between the two renames); returns how many.
    function RemoveOrphanFiles(): integer;
    property OutputsDir: string read FOutputsDir;
    property MaxItemsPerKind: integer read FMaxItemsPerKind;
  end;

  // GET /api/outputs/<kind>[?limit=N][&texts=1], GET /api/outputs/<kind>/<id>,
  // DELETE /api/outputs/<kind>/<id>, POST /api/outputs/<kind>/<id>/keep and .../name.
  // The store is not owned.
  TWebUIOutputsFeature = class(TWebUIFeature)
  private
    FStore: TWebUIOutputStore;
    FMp3Handler: TWebUIRouteHandler;
    // Splits "<kind>[/<id>]"; false after it sent 404.
    function ParsePath(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string;
      out Kind, Id: string): boolean;
    procedure HandleGet(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleDelete(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    // FieldName: "keep" or "name", the last part of the path and the field of the body.
    procedure HandleKeepOrName(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const Kind, Id, FieldName: string);
    // The only POST route below /api/outputs/: FindRoute never reaches a second
    // one of the same prefix. All but "keep" and "name" goes to Mp3Handler.
    procedure HandlePost(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
    // Set by TWebUIFfmpegFeature; nil: every other POST is 404.
    property Mp3Handler: TWebUIRouteHandler write FMp3Handler;
  end;

  // A session whose nets run on the OpenCL device Choice selects; the CPU when
  // Choice is off, the build has no OpenCL or the device cannot be used.
  TWebUIOpenCLSession = class(TObject)
  private
    {$IFDEF OpenCL}
    FOpenCLDevices: TEasyOpenCL;     // nil: on the CPU
    FPlatformIndex, FDeviceIndex: integer;
    {$ENDIF}
    FHasArmedNet: boolean;
    FIsComputeReported: boolean;
  protected
    // 'CPU', 'OpenCL on <platform> / <device>' or 'CPU (<why>)'.
    FComputeDescription: string;
  public
    constructor Create(const Choice: TWebUIOpenCLChoice);
    destructor Destroy; override;
    function IsOnOpenCL(): boolean;
    // Net.EnableOpenCL on the device (in Owner's context when given, Owner
    // armed first); a net left unarmed makes this a CPU session. After SetTrainable.
    procedure EnableOpenCLOn(Net: TNNet; Owner: TNNet = nil);
    // True when IsOnOpenCL and ComputeDescription are final: on the CPU, or a
    // net took the OpenCL program.
    function IsComputeKnown(): boolean;
    {$IFDEF OpenCL}
    function PlatformId(): cl_platform_id;
    function DeviceId(): cl_device_id;
    {$ENDIF}
    property ComputeDescription: string read FComputeDescription;
    // Set by TWebUIGenerateJob.ReportSessionCompute.
    property IsComputeReported: boolean read FIsComputeReported
      write FIsComputeReported;
  end;

  // A loaded checkpoint that owns one session object, taken by AdoptSession.
  TWebUIOwningCheckpoint = class(TWebUILoadedCheckpoint)
  public
    procedure AdoptSession(ASession: TObject); virtual; abstract;
  end;
  TWebUIOwningCheckpointClass = class of TWebUIOwningCheckpoint;

  // A loaded checkpoint that owns one session object (speech, music, image).
  generic TWebUISessionCheckpoint<TSession: class> = class(TWebUIOwningCheckpoint)
  public
    Session: TSession;
    destructor Destroy; override;
    procedure Unload(); override;
    // Session := ASession, which must be a TSession.
    procedure AdoptSession(ASession: TObject); override;
  end;

  // Builds a model's net for one frame size (TWebUIMatter.Build).
  TWebUISizeBuild = procedure(Width, Height: integer) of object;

  // A compute job that writes one output of its kind: Execute runs WriteOutput
  // into a temporary file, publishes it and sets result.output to the item;
  // result.stage is "generating". Subclasses supply WriteOutput.
  // Coded by Claude (AI).
  TWebUIOutputJob = class(TWebUIJob)
  private
    FStore: TWebUIOutputStore;
    FSettings: TJSONObject;        // owned: the request settings
    FInfo: TJSONObject;            // owned: what WriteOutput measured
    FExtension: string;
    FCompanions: TWebUIOutputCompanions;
    FOutputId: string;             // '' until MakeOutput allocates it
    FStepDelayMs: integer;
  protected
    // What WriteOutput does and what makes it smaller, for the out-of-memory
    // sentence: 'making the image', 'Choose a smaller size or a smaller model.'
    FDoingText, FSmallerText: string;
    function OutOfMemoryText(const Doing: string): string;
    // Writes the output to FileName (a .tmp name) and fills Info with the
    // numbers the UI shows. Report steps through ReportStep.
    procedure WriteOutput(const FileName: string; Info: TJSONObject); virtual; abstract;
    // The job's error when WriteOutput raised Reason (not on a cancel, a write
    // error, running out of memory or an EWebUIOutputError).
    function GenerateFailureText(const Reason: string): string; virtual;
    // GenerateFailureText(E.Message); a subclass may word E otherwise.
    function OutputFailureText(E: Exception): string; virtual;
    // True while WriteOutput reads its own input (weights): a stream error
    // then is no write failure of the output folder. Default false.
    function IsReadingInput(): boolean; virtual;
    // The "checkpoint" {id, name} of the published item; '' leaves it out.
    function OutputCheckpointId(): string; virtual;
    function OutputCheckpointName(): string; virtual;
    // ReportProgress, then the test delay (--test-step-delay), then
    // CheckCancelled: call it once per step.
    procedure ReportStep(Fraction: double; StepIndex, StepCount: integer;
      const Detail: string);
    // Sets result.generating_started_ms to now: call it at the first step
    // when Generate first rebuilt networks, so the ETA counts only steps.
    procedure RestartGeneratingClock();
    // WriteOutput must write CompanionTempName(Extension), published as <id>.<Extension>
    // with "<Name>_url". Call by the end of WriteOutput, for an optional file once written.
    procedure AddCompanion(const Name, Extension: string);
    // Where WriteOutput writes the companion of Extension (a .tmp name).
    function CompanionTempName(const Extension: string): string;
    // Allocates the id, runs WriteOutput, publishes, sets result.output.
    procedure MakeOutput();
    // Stage "generating", the generating clock, MakeOutput.
    procedure Execute(); override;
    property Settings: TJSONObject read FSettings;
    property StepDelayMs: integer read FStepDelayMs;
    // The output's id from MakeOutput on ('' before).
    property OutputId: string read FOutputId;
  public
    // Takes ownership of ASettings. The job kind is the output kind.
    constructor Create(const AKind, ATitle: string; AStore: TWebUIOutputStore;
      ASettings: TJSONObject; const AExtension: string; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // An output job of a catalogue entry: loads the entry when needed, then
  // runs Generate on the loaded checkpoint. result.stage is "loading" while a
  // load runs, then "generating". Subclasses supply LoadCheckpoint and Generate.
  TWebUIGenerateJob = class(TWebUIOutputJob)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FSlot: TWebUICheckpointSlot;
    FEntry: TWebUICheckpointEntry;
    FLoaded: TWebUILoadedCheckpoint;  // not owned: the slot's, while Execute runs
    FEngineSettings: TWebUIEngineSettings;   // not owned; nil: none
    FEngineValues: TWebUIEngineSettingValues; // in force when the job started
    function LoadThroughSubclass(Job: TWebUIJob;
      const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
  protected
    // True while the subclass reads weights from disk: a failure then gets
    // the load's text (the files may be damaged), not GenerateFailureText.
    FIsReadingWeights: boolean;
    // Builds the loaded checkpoint; this class adds the phases "Loading
    // <name>" before and "Loaded <name>" after, and words what it raises.
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; virtual; abstract;
    // Writes the output to FileName (a .tmp name) and fills Info with the
    // numbers the UI shows. Report steps through ReportStep.
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); virtual; abstract;
    // Generate on the checkpoint Execute loaded.
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    // The load's text while FIsReadingWeights, else GenerateFailureText.
    function OutputFailureText(E: Exception): string; override;
    function IsReadingInput(): boolean; override;
    function OutputCheckpointId(): string; override;
    function OutputCheckpointName(): string; override;
    // Build(Width, Height) in the phase "Preparing the model for this size",
    // reading weights meanwhile (a failure gets the load's text).
    procedure BuildModelForSize(Build: TWebUISizeBuild; Width, Height: integer);
    // The engine settings LoadCheckpoint builds with (default: none).
    function EngineSettingKinds(): TWebUIEngineSettingSet; virtual;
    // Frees the checkpoint in the slot (compute thread; not while Generate
    // still uses it): the next job loads it again.
    procedure UnloadCheckpoint();
    // The OpenCL choice of the engine settings in force when the job started
    // (off without EngineSettings), and the report of what the load found.
    function OpenCLChoice(): TWebUIOpenCLChoice;
    procedure NoteOpenCLOutcome(IsOnOpenCL: boolean; const Detail: string);
    // The phase "Running on <ComputeDescription>" and, when the job asked for
    // OpenCL, NoteOpenCLOutcome.
    procedure ReportCompute(IsOnOpenCL: boolean; const ComputeDescription: string);
    // ReportCompute of Session once per session, when IsComputeKnown.
    procedure ReportSessionCompute(Session: TWebUIOpenCLSession);
    // Loads the entry (stage "loading" when needed), then inherited Execute.
    procedure Execute(); override;
    property Entry: TWebUICheckpointEntry read FEntry;
  public
    // Takes ownership of ASettings. The job kind is the output kind.
    constructor Create(const AKind, ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; const AExtension: string; AStepDelayMs: integer);
    property EngineSettings: TWebUIEngineSettings write FEngineSettings;
  end;

  // POST <Endpoint> of one output feature: AcceptRequest on the HTTP thread
  // makes the job, which is submitted; answers {"now_ms", "job"} or the refusal.
  // Coded by Claude (AI).
  TWebUIOutputFeature = class(TWebUIFeature)
  private
    procedure HandleGenerate(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  protected
    FStore: TWebUIOutputStore;
    FEndpoint: string;
    // True with the job to submit, else false with Status, ErrorCode
    // (error.code) and ErrorText; Details (owned by the caller, nil when
    // none) is added to the error object.
    function AcceptRequest(RequestObject: TJSONObject; out Job: TWebUIOutputJob;
      out Status: integer; out ErrorCode, ErrorText: string;
      out Details: TJSONObject): boolean; virtual; abstract;
    // Called after an accepted request's job was submitted (or failed to be).
    procedure Submitted(); virtual;
  public
    // The store is not owned.
    constructor Create(AStore: TWebUIOutputStore; const AEndpoint: string);
    procedure RegisterRoutes(); override;
  end;

  // POST <Endpoint> of one generation feature: CheckRequest on the HTTP
  // thread, then CreateJob's job of the catalogue entry.
  TWebUIGenerateFeature = class(TWebUIOutputFeature)
  protected
    FCatalogue: TWebUICheckpointCatalogue;
    // True with Entry and Settings (the job owns them), else false with
    // Status, ErrorCode (error.code) and ErrorText.
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean;
      virtual; abstract;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; virtual; abstract;
    // CheckRequest, then CreateJob with the program's engine settings
    // (Submitted runs when CreateJob raises).
    function AcceptRequest(RequestObject: TJSONObject; out Job: TWebUIOutputJob;
      out Status: integer; out ErrorCode, ErrorText: string;
      out Details: TJSONObject): boolean; override;
  public
    // The catalogue and the store are not owned.
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; const AEndpoint: string);
  end;

function IsWebUIOutputKind(const Kind: string): boolean;
// How often the files of an item were replaced or restored; IsCorrected: they
// are not the original ones now.
function OutputRevision(Item: TJSONObject; out IsCorrected: boolean): integer;
// settings.recording.id of a transcript made from a section of a recording, else ''.
function RecordingIdOf(Item: TJSONObject): string;
// The 404 of a POST below /api/outputs/ that no feature answers.
procedure SendNoSuchOutputPost(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse);
// The refusal 404 unknown_output of an output that does not exist (WebUIRefuse).
function RefuseUnknownOutput(out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// Answers an edit of an output with {"now_ms", "output"}, "row" (when given) and "keep_limit_reached" (only
// when true); frees Item and Row.
procedure SendChangedOutput(AResponse: TFPHTTPConnectionResponse; Item: TJSONObject;
  IsKeepLimitReached: boolean; Row: TJSONObject = nil);
// The Id of a path rest "<Id>/<LastPart>"; false after it sent 404.
function ParseOutputPartPath(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest, LastPart: string;
  out Id: string): boolean;
// The size of FileName in bytes, -1 when it cannot be read.
function FileByteSize(const FileName: string): int64;
// Sets the refusal of a request check and returns false:
// Exit(WebUIRefuse(400, 'code', 'Sentence.', Status, ErrorCode, ErrorText)).
function WebUIRefuse(AStatus: integer; const ACode, AText: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// The field Name of a request; nil when absent or null (the default applies).
function FindRequestValue(RequestObject: TJSONObject; const Name: string):
  TJSONData;
// True when a number too large for a double (1e999) was parsed: its node holds
// a stray value, and x87 raises only at its next operation.
function HasPendingMathError(): boolean;
// Decodes Node, a base64 text; false when it is none.
function DecodeBase64Node(Node: TJSONData; out Bytes: string): boolean;
// The entry of a generation request's "model" (absent or null: the
// recommended entry of Task, else its first IsUsable one); false with the refusal.
function FindGenerateEntry(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; const Task, ModelWord: string;
  out Entry: TWebUICheckpointEntry; out Status: integer;
  out ErrorCode, ErrorText: string;
  IsUsable: TWebUIEntryTest = nil): boolean;
// The text field Field: false with <Field>_empty (EmptyText) or, beyond
// MaxChars characters, <Field>_too_long (TooLongFormat of the count and MaxChars).
function CheckRequestPrompt(RequestObject: TJSONObject; const Field, EmptyText,
  TooLongFormat: string; MaxChars: integer; out Prompt: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// The trimmed "words" ('' for an entry that takes none); false with words_missing,
// words_invalid or words_not_supported. Action is theirs: 'cut out', 'find'.
function CheckRequestWords(RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry; const Action: string; out Words: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// Words as the TokenCount ids of a CLIP text net, a typed "<|endoftext|>" as
// plain text; false when Words has more tokens.
function EncodeRequestWords(Tokenizer: TNeuralHFTokenizer; const Words: string;
  TokenIds: TNNetVolume; TokenCount: integer): boolean;
// The two sentences of an empty or too long description of What ('music').
function DescriptionEmptyText(const What: string): string;
function DescriptionTooLongFormat(): string;
// The optional Advanced number Name: true with Node nil (absent or null) or
// within Low..High; else "<Name>_out_of_range" naming Caption and the range.
function CheckAdvancedNumber(RequestObject: TJSONObject; const Name,
  Caption: string; Low, High: double; IsWhole: boolean; out Node: TJSONData;
  out Status: integer; out ErrorCode, ErrorText: string;
  const Advice: string = csWebUIAdvancedNumberAdvice): boolean;
// The optional "seed" (absent, null or "random": Seed -1), else a whole
// number 0..csWebUIMaxSeed; false with seed_invalid.
function CheckRequestSeed(RequestObject: TJSONObject; out Seed: int64;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// A seed for a request that gave none; call it on the compute thread, which
// owns RandSeed.
function PickWebUISeed(): int64;
// The sentence for an output that could not be written into Folder.
function WebUIOutputWriteFailureText(const Folder: string): string;
// Writes Text's bytes as they are to FileName (created or emptied).
procedure SaveTextFile(const FileName, Text: string);
// The bytes of FileName as they are; raises when it cannot be read.
function ReadFileBytes(const FileName: string): string;
// GetJSON of ReadFileBytes(FileName); raises when unreadable or not JSON.
function ReadJSONFile(const FileName: string): TJSONData;
// SendError's envelope plus the fields of Details ("problems"; nil: none),
// which it frees.
procedure SendRefusalWithDetails(AResponse: TFPHTTPConnectionResponse; Status: integer;
  const ErrorText, ErrorCode: string; Details: TJSONObject);
// 1..csWebUIMaxOutputIdLength characters of a-z, 0-9 and '-'.
function IsWebUIOutputId(const Id: string): boolean;
// The local time as an id ("20261213-141502-123"), with "-2", "-3", ... while
// IsTaken says the id is in use.
function NewWebUITimeId(IsTaken: TWebUIIsIdTaken): string;
// True for an id NewWebUITimeId can return: yyyymmdd-hhnnss-zzz[-n].
function IsWebUITimeId(const Id: string): boolean;

function IsRegularFile(const FileName: string): boolean;

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  Math, base64;

// Whether FileName is a regular file itself (a link, a FIFO or a device is not).
function IsRegularFile(const FileName: string): boolean;
{$IFDEF UNIX}
var
  Info: Stat;
begin
  Result := (FpLStat(FileName, Info) = 0) and FpS_ISREG(Info.st_mode);
end;
{$ELSE}
begin
  Result := FileExists(FileName) and ((FileGetAttr(FileName) and faSymLink) = 0);
end;
{$ENDIF}

{ TWebUIOpenCLSession }

constructor TWebUIOpenCLSession.Create(const Choice: TWebUIOpenCLChoice);
{$IFDEF OpenCL}
var
  Problem: string;
{$ENDIF}
begin
  inherited Create;
  FComputeDescription := 'CPU';
  {$IFDEF OpenCL}
  if not Choice.IsEnabled then exit;
  FPlatformIndex := Choice.PlatformIndex;
  FDeviceIndex := Choice.DeviceIndex;
  FOpenCLDevices := TEasyOpenCL.Create();
  if FOpenCLDevices.SelectPlatformAndDevice(FPlatformIndex, FDeviceIndex,
    Problem) then
    FComputeDescription := 'OpenCL on ' +
      FOpenCLDevices.PlatformNames[FPlatformIndex] + ' / ' +
      FOpenCLDevices.DeviceNames[FDeviceIndex]
  else
  begin
    FreeAndNil(FOpenCLDevices);
    FComputeDescription := 'CPU (' + Problem + ')';
  end;
  {$ELSE}
  if Choice.IsEnabled then FComputeDescription := 'CPU (built without OpenCL)';
  {$ENDIF}
end;

destructor TWebUIOpenCLSession.Destroy;
begin
  {$IFDEF OpenCL}
  FOpenCLDevices.Free;
  {$ENDIF}
  inherited Destroy;
end;

function TWebUIOpenCLSession.IsOnOpenCL(): boolean;
begin
  Result := {$IFDEF OpenCL}FOpenCLDevices <> nil{$ELSE}false{$ENDIF};
end;

procedure TWebUIOpenCLSession.EnableOpenCLOn(Net: TNNet; Owner: TNNet);
begin
  {$IFDEF OpenCL}
  if FOpenCLDevices = nil then exit;
  if Owner <> nil then Net.EnableOpenCLInContextOf(Owner)
  else Net.EnableOpenCL(PlatformId(), DeviceId());
  // EnableOpenCL does not raise when neural.cl cannot be found or built.
  if Net.OpenCLEnabled() then FHasArmedNet := true
  else
  begin
    FreeAndNil(FOpenCLDevices);
    FComputeDescription := csWebUIOpenCLNotBuiltText;
  end;
  {$ENDIF}
end;

function TWebUIOpenCLSession.IsComputeKnown(): boolean;
begin
  Result := FHasArmedNet or not IsOnOpenCL();
end;

{$IFDEF OpenCL}
function TWebUIOpenCLSession.PlatformId(): cl_platform_id;
begin
  Result := FOpenCLDevices.PlatformIds[FPlatformIndex];
end;

function TWebUIOpenCLSession.DeviceId(): cl_device_id;
begin
  Result := FOpenCLDevices.Devices[FDeviceIndex];
end;
{$ENDIF}

const
  csSidecarExtension = '.json';
  csTempExtension = '.tmp';
  csKeptByUserField = 'kept_by_user';
  csDescriptionByUserField = 'description_by_user';
  // {"revision", "original": {"file", "companions", "bytes"} and the corrected
  // fields of "info"}; "original" is absent while the item has its original files.
  csCorrectionField = 'correction';

function IsWebUIOutputKind(const Kind: string): boolean;
var
  KindPos: integer;
begin
  for KindPos := 0 to High(csWebUIOutputKinds) do
    if csWebUIOutputKinds[KindPos] = Kind then Exit(true);
  Result := false;
end;

function WebUIOutputWriteFailureText(const Folder: string): string;
begin
  Result := Format('The output could not be written to %s. Free some disk' +
    ' space or check the folder''s rights, then try again.',
    [ExcludeTrailingPathDelimiter(Folder)]);
end;

function WebUIRefuse(AStatus: integer; const ACode, AText: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Status := AStatus;
  ErrorCode := ACode;
  ErrorText := AText;
  Result := false;
end;

function RefuseUnknownOutput(out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := WebUIRefuse(404, 'unknown_output', 'There is no such output; it' +
    ' may be deleted already. Reload the page to see the current list.',
    Status, ErrorCode, ErrorText);
end;

procedure SendChangedOutput(AResponse: TFPHTTPConnectionResponse; Item: TJSONObject;
  IsKeepLimitReached: boolean; Row: TJSONObject);
var
  Reply: TJSONObject;
begin
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'output', Item]);
  if Row <> nil then Reply.Add('row', Row);
  if IsKeepLimitReached then Reply.Add('keep_limit_reached', true);
  SendJSON(AResponse, 200, Reply);
end;

function RefuseInvalidName(out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := WebUIRefuse(400, 'name_invalid', Format('The name can have at most %d' +
    ' characters, with no line breaks, control characters or text-direction marks.' +
    ' Type another name, or leave it empty to remove it.', [csWebUIMaxOutputNameChars]),
    Status, ErrorCode, ErrorText);
end;

procedure SendNoSuchOutputPost(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse);
begin
  SendError(AResponse, 404, 'No such address: POST ' + RequestPath(ARequest) +
    '.');
end;

function ParseOutputPartPath(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest, LastPart: string;
  out Id: string): boolean;
var
  Parts: TStringArray;
begin
  Id := '';
  Parts := PathRest.Split(['/']);
  Result := (Length(Parts) = 2) and (Parts[1] = LastPart);
  if Result then Id := Parts[0]
  else SendError(AResponse, 404, Format('No such address: %s %s.',
    [ARequest.Method, RequestPath(ARequest)]));
end;

function FindRequestValue(RequestObject: TJSONObject; const Name: string):
  TJSONData;
begin
  Result := RequestObject.Find(Name);
  if Result is TJSONNull then Result := nil;
end;

function HasPendingMathError(): boolean;
begin
  Result := false;
  try
    ClearExceptions(true);
  except
    on E: EMathError do Result := true;
  end;
end;

function DecodeBase64Node(Node: TJSONData; out Bytes: string): boolean;
begin
  Bytes := '';
  if not (Node is TJSONString) or (Length(Node.AsString) mod 4 <> 0) then
    Exit(false);
  try
    Bytes := DecodeStringBase64(Node.AsString, true);
    Result := true;
  except
    on E: EBase64DecodingException do Result := false;
  end;
end;

function FindGenerateEntry(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; const Task, ModelWord: string;
  out Entry: TWebUICheckpointEntry; out Status: integer;
  out ErrorCode, ErrorText: string; IsUsable: TWebUIEntryTest): boolean;
var
  Node: TJSONData;
  Local: TWebUICheckpointLocal;
  Reason, ModelPhrase: string;
begin
  // "a music model", "an image model".
  if (ModelWord <> '') and (UpCase(ModelWord[1]) in ['A', 'E', 'I', 'O', 'U'])
    then ModelPhrase := 'an ' + ModelWord
    else ModelPhrase := 'a ' + ModelWord;
  Entry := nil;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Reason := '';
  Node := FindRequestValue(RequestObject, 'model');
  if (Node <> nil) and not (Node is TJSONString) then
    Exit(WebUIRefuse(400, 'invalid_model', Format('"model" must be the id of' +
      ' %s. Choose a model on the Models screen.', [ModelPhrase]), Status,
      ErrorCode, ErrorText));
  if Node = nil then Entry := Catalogue.Recommended(Task, IsUsable)
  else Entry := Catalogue.FindById(Node.AsString);
  if Entry = nil then
  begin
    if Node = nil then
      Exit(WebUIRefuse(404, 'unknown_model', Format('There is no %s in the' +
        ' model list. Add one to the model list (%s), then restart the' +
        ' program.', [ModelWord, csWebUICatalogueRelativePath]), Status,
        ErrorCode, ErrorText));
    Catalogue.ResolveLocal(Node.AsString, Local, Reason);
    Exit(WebUIRefuse(404, 'unknown_model', Reason, Status, ErrorCode,
      ErrorText));
  end;
  // The catalogue loader allows only the families of the entry's task.
  if (Entry.Task <> Task) or (Assigned(IsUsable) and not IsUsable(Entry)) then
  begin
    Reason := Format('%s is not %s. Choose %s on the Models screen.',
      [Entry.Name, ModelPhrase, ModelPhrase]);
    Entry := nil;
    Exit(WebUIRefuse(400, 'wrong_model', Reason, Status, ErrorCode, ErrorText));
  end;
  if not Catalogue.ResolveLocal(Entry.Id, Local, Reason) then
  begin
    Entry := nil;
    Exit(WebUIRefuse(409, 'model_not_downloaded', Reason, Status, ErrorCode,
      ErrorText));
  end;
  Result := true;
end;

function CheckRequestPrompt(RequestObject: TJSONObject; const Field, EmptyText,
  TooLongFormat: string; MaxChars: integer; out Prompt: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  CharCount: integer;
begin
  Prompt := '';
  Node := RequestObject.Find(Field);
  if (Node = nil) or not (Node is TJSONString) or (Trim(Node.AsString) = '') then
    Exit(WebUIRefuse(400, Field + '_empty', EmptyText, Status, ErrorCode,
      ErrorText));
  CharCount := CodePointCount(Node.AsString);
  if CharCount > MaxChars then
    Exit(WebUIRefuse(400, Field + '_too_long', Format(TooLongFormat,
      [CharCount, MaxChars]), Status, ErrorCode, ErrorText));
  Prompt := Node.AsString;
  Result := true;
end;

function CheckRequestWords(RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry; const Action: string; out Words: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  WordsNode: TJSONData;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Words := '';
  Result := true;
  WordsNode := FindRequestValue(RequestObject, 'words');
  if not IsWebUIWordsEntry(Entry) then
  begin
    if WordsNode <> nil then
      Result := WebUIRefuse(400, 'words_not_supported', Entry.Name + ' does' +
        ' not take words. Leave out "words", or choose a model that takes' +
        ' them.', Status, ErrorCode, ErrorText);
    exit;
  end;
  if (WordsNode <> nil) and not (WordsNode is TJSONString) then
    Exit(WebUIRefuse(400, 'words_invalid', '"words" must be a text.', Status,
      ErrorCode, ErrorText));
  if WordsNode <> nil then Words := Trim(WordsNode.AsString);
  if Words = '' then
    Exit(WebUIRefuse(400, 'words_missing', 'Type what to ' + Action + '.',
      Status, ErrorCode, ErrorText));
  if CodePointCount(Words) > csWebUIMaxWordsChars then
    Exit(WebUIRefuse(400, 'words_invalid', Format('The words have %d' +
      ' characters; the limit is %d. Name what to %s in fewer words.',
      [CodePointCount(Words), csWebUIMaxWordsChars, Action]), Status, ErrorCode,
      ErrorText));
end;

function EncodeRequestWords(Tokenizer: TNeuralHFTokenizer; const Words: string;
  TokenIds: TNNetVolume; TokenCount: integer): boolean;
begin
  Result := Tokenizer.EncodeCLIPText(StringReplace(Words, '<|', '< |',
    [rfReplaceAll]), TokenIds, TokenCount) <= TokenCount;
end;

function DescriptionEmptyText(const What: string): string;
begin
  Result := Format('There is no description of the %s. Describe the %s, then' +
    ' press Generate.', [What, What]);
end;

function DescriptionTooLongFormat(): string;
begin
  Result := 'The description has %d characters; the limit is %d. Shorten it' +
    ' and press Generate again.';
end;

function CheckAdvancedNumber(RequestObject: TJSONObject; const Name,
  Caption: string; Low, High: double; IsWhole: boolean; out Node: TJSONData;
  out Status: integer; out ErrorCode, ErrorText: string;
  const Advice: string): boolean;
const
  csWholeWords: array[boolean] of string = ('', 'whole ');
  csPlainDecimal = '0.##########';
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Node := FindRequestValue(RequestObject, Name);
  if (Node = nil) or IsWebUINumberIn(Node, Low, High, IsWhole) then Exit(true);
  // Plain decimals: %g would print 0.000001 as 1E-6.
  Result := WebUIRefuse(400, Name + '_out_of_range', Format('%s must be a %snumber' +
    ' from %s to %s.', [Caption, csWholeWords[IsWhole],
    FormatFloat(csPlainDecimal, Low), FormatFloat(csPlainDecimal, High)]) +
    Advice, Status, ErrorCode, ErrorText);
end;

function CheckRequestSeed(RequestObject: TJSONObject; out Seed: int64;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
begin
  Seed := -1;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Node := FindRequestValue(RequestObject, 'seed');
  if (Node = nil) or ((Node is TJSONString) and (Node.AsString = 'random')) then
    Exit(true);
  if not IsWebUINumberIn(Node, 0, csWebUIMaxSeed, true) then
    Exit(WebUIRefuse(400, 'seed_invalid', Format('The seed must be a whole' +
      ' number from 0 to %d. Change it under Advanced, or choose Random.',
      [csWebUIMaxSeed]), Status, ErrorCode, ErrorText));
  Seed := Node.AsInt64;
  Result := true;
end;

function PickWebUISeed(): int64;
begin
  Randomize();
  Result := Random(csWebUIMaxSeed);
end;

function IsWebUIOutputId(const Id: string): boolean;
var
  CharPos: integer;
begin
  Result := (Id <> '') and (Length(Id) <= csWebUIMaxOutputIdLength);
  if not Result then exit;
  for CharPos := 1 to Length(Id) do
    if not (Id[CharPos] in ['a'..'z', '0'..'9', '-']) then Exit(false);
end;

// Newest first: created_ms, then id, both descending.
function CompareSidecarsNewestFirst(Item1, Item2: Pointer): integer;
var
  Created1, Created2: int64;
begin
  Created1 := TJSONObject(Item1).Get('created_ms', int64(0));
  Created2 := TJSONObject(Item2).Get('created_ms', int64(0));
  if Created1 > Created2 then Result := -1
  else if Created1 < Created2 then Result := 1
  else Result := -CompareStr(TJSONObject(Item1).Get('id', ''),
    TJSONObject(Item2).Get('id', ''));
end;

function FileByteSize(const FileName: string): int64;
var
  Info: TSearchRec;
begin
  Result := -1;
  if FindFirst(FileName, faAnyFile, Info) = 0 then
  begin
    Result := Info.Size;
    FindClose(Info);
  end;
end;

procedure SaveTextFile(const FileName, Text: string);
var
  Stream: TFileStream;
begin
  Stream := TFileStream.Create(FileName, fmCreate);
  try
    if Text <> '' then Stream.WriteBuffer(Text[1], Length(Text));
  finally
    Stream.Free;
  end;
end;

function ReadFileBytes(const FileName: string): string;
var
  Stream: TFileStream;
begin
  Stream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    SetLength(Result, Stream.Size);
    if Result <> '' then Stream.ReadBuffer(Result[1], Length(Result));
  finally
    Stream.Free;
  end;
end;

function ReadJSONFile(const FileName: string): TJSONData;
begin
  Result := GetJSON(ReadFileBytes(FileName));
end;

procedure SendRefusalWithDetails(AResponse: TFPHTTPConnectionResponse; Status: integer;
  const ErrorText, ErrorCode: string; Details: TJSONObject);
var
  ErrorObject: TJSONObject;
  DetailPos: integer;
begin
  if Details = nil then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  ErrorObject := TJSONObject.Create(['message', ErrorText, 'type',
    'invalid_request_error', 'code', ErrorCode]);
  for DetailPos := 0 to Details.Count - 1 do
    ErrorObject.Add(Details.Names[DetailPos], Details.Items[DetailPos].Clone);
  Details.Free;
  WriteLn('[error ', Status, '] ', ErrorText);
  SendJSON(AResponse, Status, TJSONObject.Create(['error', ErrorObject]));
end;

{ TWebUIOutputStore }

constructor TWebUIOutputStore.Create(const AOutputsDir: string;
  AMaxItemsPerKind: integer);
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FOutputsDir := IncludeTrailingPathDelimiter(ExpandFileName(AOutputsDir));
  FMaxItemsPerKind := AMaxItemsPerKind;
  FPendingIds := TStringList.Create;
end;

destructor TWebUIOutputStore.Destroy;
begin
  FPendingIds.Free;
  FLock.Free;
  inherited Destroy;
end;

function TWebUIOutputStore.KindDir(const Kind: string): string;
begin
  Result := FOutputsDir + Kind + DirectorySeparator;
end;

function TWebUIOutputStore.IsIdTaken(const Kind, Id: string): boolean;
var
  Info: TSearchRec;
begin
  Result := FPendingIds.IndexOf(Kind + '/' + Id) >= 0;
  if Result then exit;
  Result := FindFirst(KindDir(Kind) + Id + '.*', faAnyFile, Info) = 0;
  FindClose(Info);
end;

function NewWebUITimeId(IsTaken: TWebUIIsIdTaken): string;
var
  Stem: string;
  Suffix: integer;
begin
  Stem := FormatDateTime('yyyymmdd"-"hhnnss"-"zzz', Now);
  Result := Stem;
  Suffix := 1;
  while IsTaken(Result) do
  begin
    Inc(Suffix);
    Result := Stem + '-' + IntToStr(Suffix);
  end;
end;

function IsWebUITimeId(const Id: string): boolean;
const
  csShape = '99999999-999999-999';
var
  CharPos: integer;
begin
  Result := (Length(Id) >= Length(csShape)) and (Length(Id) <= 32);
  if not Result then exit;
  for CharPos := 1 to Length(Id) do
    if CharPos <= Length(csShape) then
    begin
      if (csShape[CharPos] = '9') <> (Id[CharPos] in ['0'..'9']) then
        Exit(false);
      if (csShape[CharPos] = '-') and (Id[CharPos] <> '-') then Exit(false);
    end
    else if CharPos = Length(csShape) + 1 then
    begin
      if (Id[CharPos] <> '-') or (Length(Id) = CharPos) then Exit(false);
    end
    else if not (Id[CharPos] in ['0'..'9']) then Exit(false);
end;

function TWebUIOutputStore.AllocateId(const Kind: string): string;

  function IsKindIdTaken(const Id: string): boolean;
  begin
    Result := IsIdTaken(Kind, Id);
  end;

begin
  if not IsWebUIOutputKind(Kind) then
    raise Exception.CreateFmt('"%s" is not an output kind.', [Kind]);
  if not ForceDirectories(KindDir(Kind)) then
    raise Exception.CreateFmt('The folder %s could not be created. Check' +
      ' that the data folder is writable, then try again.', [KindDir(Kind)]);
  FLock.Enter;
  try
    Result := NewWebUITimeId(@IsKindIdTaken);
    FPendingIds.Add(Kind + '/' + Result);
  finally
    FLock.Leave;
  end;
end;

function TWebUIOutputStore.TempFileName(const Kind, Id, Extension: string): string;
begin
  Result := KindDir(Kind) + Id + '.' + Extension + csTempExtension;
end;

function TWebUIOutputStore.ItemFileName(const Kind, Id, Extension: string): string;
begin
  Result := KindDir(Kind) + Id + '.' + Extension;
end;

function TWebUIOutputStore.PublishItemFile(const Kind, Id,
  Extension: string): boolean;
begin
  FLock.Enter;
  try
    Result := IsWebUIOutputKind(Kind) and IsWebUIOutputId(Id) and
      FileExists(KindDir(Kind) + Id + csSidecarExtension) and
      RenameFile(TempFileName(Kind, Id, Extension), ItemFileName(Kind, Id,
      Extension));
    if not Result then DeleteFile(TempFileName(Kind, Id, Extension));
  finally
    FLock.Leave;
  end;
end;

// True when FileName is a plain file name of item Id: "<Id>.<rest>".
function IsItemFileName(const Id, FileName: string): boolean;
begin
  Result := (Copy(FileName, 1, Length(Id) + 1) = Id + '.') and
    (ExtractFileName(FileName) = FileName);
end;

// True for a companion name: 1 to 32 of a-z and '_'.
function IsCompanionName(const Name: string): boolean;
var
  CharPos: integer;
begin
  Result := (Name <> '') and (Length(Name) <= 32);
  for CharPos := 1 to Length(Name) do
    if not (Name[CharPos] in ['a'..'z', '_']) then Exit(false);
end;

procedure TWebUIOutputStore.AddCompanionURLs(Sidecar: TJSONObject;
  const Kind, Id: string);
var
  Companions: TJSONData;
  CompanionPos: integer;
  Name, FileName: string;
begin
  Companions := Sidecar.Find('companions');
  if not (Companions is TJSONObject) then exit;
  for CompanionPos := 0 to Companions.Count - 1 do
  begin
    Name := TJSONObject(Companions).Names[CompanionPos];
    if not IsCompanionName(Name) or
      not (Companions.Items[CompanionPos] is TJSONString) then continue;
    FileName := Companions.Items[CompanionPos].AsString;
    // Only a file of this item, in its kind folder.
    if not IsItemFileName(Id, FileName) or
      not FileExists(KindDir(Kind) + FileName) then continue;
    Sidecar.Delete(Name + '_url');
    Sidecar.Add(Name + '_url', csWebUIFilesURL + Kind + '/' + FileName);
  end;
end;

// Whether the user marked the item of Sidecar Keep (only a JSON true counts).
function IsKeptByUser(Sidecar: TJSONObject): boolean;
var
  Node: TJSONData;
begin
  Node := Sidecar.Find(csKeptByUserField);
  Result := (Node is TJSONBoolean) and Node.AsBoolean;
end;

// Whether Sidecar has a text in Name that the user could have written: a record
// changed by hand can hold anything.
function HasTextByUser(Sidecar: TJSONObject; const Name: string; MaxChars: integer): boolean;
var
  Node: TJSONData;
begin
  Node := Sidecar.Find(Name);
  Result := (Node is TJSONString) and IsWebUIDisplayText(Node.AsString, MaxChars);
end;

// Whether the user gave the item of Sidecar a name (only a valid text counts).
function IsNamedByUser(Sidecar: TJSONObject): boolean;
begin
  Result := HasTextByUser(Sidecar, csWebUINameByUserField, csWebUIMaxOutputNameChars);
end;

// Target's Name becomes a copy of Source's, or absent when Source has none.
procedure CopyField(Source, Target: TJSONObject; const Name: string);
begin
  if Source = Target then exit;
  Target.Delete(Name);
  if Source.Find(Name) <> nil then Target.Add(Name, Source.Find(Name).Clone);
end;

function RecordingIdOf(Item: TJSONObject): string;
var
  Recording: TJSONObject;
begin
  Result := '';
  if Item.Get('kind', '') <> 'transcript' then exit;
  Recording := Item.Get('settings', TJSONObject(nil));
  if Recording <> nil then Recording := Recording.Get('recording', TJSONObject(nil));
  if (Recording <> nil) and (Recording.Find('id') is TJSONString) then
    Result := Recording.Get('id', '');
end;

procedure FreeSidecars(Sidecars: TFPList);
var
  ItemPos: integer;
begin
  for ItemPos := 0 to Sidecars.Count - 1 do TJSONObject(Sidecars[ItemPos]).Free;
  Sidecars.Free;
end;

function CountKeptByUser(Sidecars: TFPList): integer;
var
  ItemPos: integer;
begin
  Result := 0;
  for ItemPos := 0 to Sidecars.Count - 1 do
    if IsKeptByUser(TJSONObject(Sidecars[ItemPos])) then Inc(Result);
end;

function TWebUIOutputStore.ReadStoredSidecar(const Kind, Id: string): TJSONObject;
var
  Lines: TStringList;
  Parsed: TJSONData;
  FileName: string;
begin
  Result := nil;
  FileName := KindDir(Kind) + Id + csSidecarExtension;
  if not FileExists(FileName) or ((Kind = csWebUISynthRenderKind) and not IsRegularFile(FileName)) then exit;
  Parsed := nil;
  Lines := TStringList.Create;
  try
    try
      Lines.LoadFromFile(FileName);
      Parsed := GetJSON(Lines.Text);
    except
      // An unreadable sidecar hides its item; Delete still removes it.
      exit;
    end;
  finally
    Lines.Free;
  end;
  if (Parsed is TJSONObject) and (TJSONObject(Parsed).Get('id', '') = Id) and
    IsItemFileName(Id, TJSONObject(Parsed).Get('file', '')) and
    FileExists(KindDir(Kind) + TJSONObject(Parsed).Get('file', '')) then
    Result := TJSONObject(Parsed)
  else Parsed.Free;
end;

function TWebUIOutputStore.ReadSidecar(const Kind, Id: string): TJSONObject;
begin
  Result := ReadStoredSidecar(Kind, Id);
  if Result = nil then exit;
  if not IsKeptByUser(Result) then Result.Delete(csKeptByUserField);
  if not IsNamedByUser(Result) then Result.Delete(csWebUINameByUserField);
  if not HasTextByUser(Result, csDescriptionByUserField, csWebUIMaxDescriptionChars) then
    Result.Delete(csDescriptionByUserField);
  Result.Delete('url');
  Result.Add('url', csWebUIFilesURL + Kind + '/' + Result.Get('file', ''));
  AddCompanionURLs(Result, Kind, Id);
end;

function TWebUIOutputStore.ReadAllSidecars(const Kind: string): TFPList;
var
  Info: TSearchRec;
  Id: string;
  Sidecar: TJSONObject;
  KeptRecordings: TStringList;
  NamedRecordings: TStringList;   // the objects: the named sections, newest first
  ItemPos, NamedPos: integer;
begin
  Result := TFPList.Create;
  if FindFirst(KindDir(Kind) + '*' + csSidecarExtension, faAnyFile, Info) = 0 then
  try
    repeat
      Id := Copy(Info.Name, 1, Length(Info.Name) - Length(csSidecarExtension));
      if not IsWebUIOutputId(Id) then continue;
      Sidecar := ReadSidecar(Kind, Id);
      if Sidecar <> nil then Result.Add(Sidecar);
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
  end;
  Result.Sort(@CompareSidecarsNewestFirst);
  KeptRecordings := TStringList.Create;
  NamedRecordings := TStringList.Create;
  try
    for ItemPos := 0 to Result.Count - 1 do
    begin
      Sidecar := TJSONObject(Result[ItemPos]);
      if RecordingIdOf(Sidecar) = '' then continue;
      if IsKeptByUser(Sidecar) then KeptRecordings.Add(RecordingIdOf(Sidecar));
      if IsNamedByUser(Sidecar) then
        NamedRecordings.AddObject(RecordingIdOf(Sidecar), Sidecar);
    end;
    for ItemPos := 0 to Result.Count - 1 do
    begin
      Sidecar := TJSONObject(Result[ItemPos]);
      if not IsKeptByUser(Sidecar) and
        (KeptRecordings.IndexOf(RecordingIdOf(Sidecar)) >= 0) then
        Sidecar.Add(csKeptByUserField, true);
      NamedPos := NamedRecordings.IndexOf(RecordingIdOf(Sidecar));
      if NamedPos >= 0 then
        CopyField(TJSONObject(NamedRecordings.Objects[NamedPos]), Sidecar, csWebUINameByUserField);
    end;
  finally
    NamedRecordings.Free;
    KeptRecordings.Free;
  end;
end;

procedure TWebUIOutputStore.CopyRecordingFields(const Kind: string; Item: TJSONObject);
var
  Sidecars: TFPList;
  ItemPos: integer;
  RecordingId: string;
begin
  RecordingId := RecordingIdOf(Item);
  if RecordingId = '' then exit;
  Sidecars := ReadAllSidecars(Kind);
  for ItemPos := 0 to Sidecars.Count - 1 do
    if RecordingIdOf(TJSONObject(Sidecars[ItemPos])) = RecordingId then
    begin
      CopyField(TJSONObject(Sidecars[ItemPos]), Item, csKeptByUserField);
      CopyField(TJSONObject(Sidecars[ItemPos]), Item, csWebUINameByUserField);
      break;
    end;
  FreeSidecars(Sidecars);
end;

function TWebUIOutputStore.SectionIdsOf(const Kind, Id: string; out IsKept: boolean;
  out KeptTotal: integer): TStringArray;
var
  Sidecars: TFPList;
  ItemPos: integer;
  RecordingId: string;
begin
  Result := nil;
  IsKept := false;
  RecordingId := '';
  Sidecars := ReadAllSidecars(Kind);
  KeptTotal := CountKeptByUser(Sidecars);
  for ItemPos := 0 to Sidecars.Count - 1 do
    if TJSONObject(Sidecars[ItemPos]).Get('id', '') = Id then
    begin
      Result := [Id];
      IsKept := IsKeptByUser(TJSONObject(Sidecars[ItemPos]));
      RecordingId := RecordingIdOf(TJSONObject(Sidecars[ItemPos]));
    end;
  if RecordingId <> '' then
  begin
    Result := nil;
    for ItemPos := 0 to Sidecars.Count - 1 do
      if RecordingIdOf(TJSONObject(Sidecars[ItemPos])) = RecordingId then
        Insert(TJSONObject(Sidecars[ItemPos]).Get('id', ''), Result, Length(Result));
  end;
  FreeSidecars(Sidecars);
end;

function TWebUIOutputStore.IsKeepTurnedOff(const Kind: string; const Ids: TStringArray): boolean;
var
  Sidecar: TJSONObject;
  Id: string;
begin
  Result := false;
  for Id in Ids do
  begin
    Sidecar := ReadStoredSidecar(Kind, Id);
    if Sidecar = nil then continue;
    Result := (Sidecar.Find(csKeptByUserField) is TJSONBoolean) and not IsKeptByUser(Sidecar);
    Sidecar.Free;
    if Result then exit;
  end;
end;

function TWebUIOutputStore.SectionIdsForEdit(const Kind, Id: string; out IsToMark,
  IsKeepLimitReached: boolean): TStringArray;
var
  IsKept, IsKeepWanted: boolean;
  KeptTotal: integer;
begin
  Result := SectionIdsOf(Kind, Id, IsKept, KeptTotal);
  IsKeepWanted := not IsKept and not IsKeepTurnedOff(Kind, Result);
  IsKeepLimitReached := IsKeepWanted and (KeptTotal + Length(Result) > MaxKeptByUser());
  IsToMark := IsKeepWanted and not IsKeepLimitReached;
end;

function TWebUIOutputStore.WriteFieldsToItems(const Kind: string; const Ids: TStringArray;
  Fields: TJSONObject): boolean;
var
  OldTexts: TStringArray;   // of the sidecars written; '' for one left alone
  Sidecar: TJSONObject;
  OldText: string;
  IdPos, FieldPos: integer;

  function Write(const Id, Text: string): boolean;
  begin
    Result := WriteFileReplacing(KindDir(Kind) + Id + csSidecarExtension, Text);
  end;

begin
  Result := true;
  OldTexts := nil;
  SetLength(OldTexts, Length(Ids));
  for IdPos := 0 to High(Ids) do
  begin
    Sidecar := ReadStoredSidecar(Kind, Ids[IdPos]);
    if Sidecar = nil then continue;
    try
      OldText := Sidecar.FormatJSON();
      for FieldPos := 0 to Fields.Count - 1 do
        if Fields.Items[FieldPos] is TJSONNull then Sidecar.Delete(Fields.Names[FieldPos])
        else if (Sidecar.Find(Fields.Names[FieldPos]) = nil) or
          (Sidecar.Find(Fields.Names[FieldPos]).AsJSON <> Fields.Items[FieldPos].AsJSON) then
          CopyField(Fields, Sidecar, Fields.Names[FieldPos]);
      if Sidecar.FormatJSON() = OldText then continue;
      Result := Write(Ids[IdPos], Sidecar.FormatJSON());
    finally
      Sidecar.Free;
    end;
    if not Result then break;
    OldTexts[IdPos] := OldText;
  end;
  if Result then exit;
  for IdPos := 0 to High(Ids) do
    if OldTexts[IdPos] <> '' then Write(Ids[IdPos], OldTexts[IdPos]);
end;

function TWebUIOutputStore.SaveTextByUser(const Kind, Id, Name, Value, NotSavedCode,
  What: string; out Item: TJSONObject; out IsKeepLimitReached: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  SectionIds: TStringArray;
  Fields: TJSONObject;
  IsToMark, IsWithoutKeep: boolean;
begin
  IsKeepLimitReached := false;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Item := ItemJSON(Kind, Id);
  if Item = nil then Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  // The same text again is no edit.
  if Item.Get(Name, '') = Value then Exit(true);
  FreeAndNil(Item);
  SectionIds := SectionIdsForEdit(Kind, Id, IsToMark, IsWithoutKeep);
  Fields := TJSONObject.Create;
  try
    if Value = '' then Fields.Add(Name, TJSONNull.Create)
    else
    begin
      Fields.Add(Name, Value);
      if IsToMark then Fields.Add(csKeptByUserField, true);
    end;
    if not WriteFieldsToItems(Kind, SectionIds, Fields) then
      Exit(WebUIRefuse(500, NotSavedCode, Format('%s could not be saved in' +
        ' %s. Free some disk space or check the folder''s rights, then try again.',
        [What, ExcludeTrailingPathDelimiter(KindDir(Kind))]), Status, ErrorCode, ErrorText));
  finally
    Fields.Free;
  end;
  IsKeepLimitReached := IsWithoutKeep and (Value <> '');
  Item := ItemJSON(Kind, Id);
  Result := Item <> nil;
  if not Result then RefuseUnknownOutput(Status, ErrorCode, ErrorText);
end;

function TWebUIOutputStore.WriteKeepMark(const Kind: string; const Ids: TStringArray;
  IsKept: boolean): boolean;
var
  Fields: TJSONObject;
begin
  Fields := TJSONObject.Create([csKeptByUserField, IsKept]);
  try
    Result := WriteFieldsToItems(Kind, Ids, Fields);
  finally
    Fields.Free;
  end;
end;

function TWebUIOutputStore.DeleteItemFiles(const Kind, Id: string; const ExpectedFiles: TStringArray): boolean;
var
  Info: TSearchRec;
  Names: TStringList;
  Sidecar: TJSONObject;
  SidecarName, FileName: string;
  NamePos: integer;
  HasFolder, IsListed: boolean;

  procedure MoveToEnd(const Name: string);
  begin
    if Names.IndexOf(Name) >= 0 then Names.Move(Names.IndexOf(Name), Names.Count - 1);
  end;

begin
  Result := false;
  HasFolder := false;
  SidecarName := Id + csSidecarExtension;
  Names := TStringList.Create;
  try
    if FindFirst(KindDir(Kind) + Id + '.*', faAnyFile, Info) = 0 then
    try
      repeat
        if (ExpectedFiles <> nil) and (not IsStringInList(Info.Name, ExpectedFiles) or
          not IsRegularFile(KindDir(Kind) + Info.Name)) then exit;
        if (Info.Attr and faDirectory) = 0 then Names.Add(Info.Name)
        else HasFolder := true;
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
    IsListed := Names.IndexOf(SidecarName) >= 0;
    if (ExpectedFiles <> nil) and ((Names.Count <> Length(ExpectedFiles)) or not IsListed) then exit;
    // Nothing is deleted from a listed item that would stay anyway.
    if HasFolder and IsListed then exit;
    Sidecar := ReadStoredSidecar(Kind, Id);
    if Sidecar <> nil then MoveToEnd(Sidecar.Get('file', ''));
    Sidecar.Free;
    MoveToEnd(SidecarName);
    Result := not HasFolder;
    for NamePos := 0 to Names.Count - 1 do
    begin
      FileName := KindDir(Kind) + Names[NamePos];
      // A file that vanished since the listing is no failure.
      if DeleteFile(FileName) or not FileExists(FileName) then continue;
      Result := false;
      if IsListed then exit;
    end;
  finally
    Names.Free;
  end;
end;

procedure TWebUIOutputStore.DeleteBeyondCap(const Kind, PublishedId: string);
var
  Sidecars: TFPList;
  RecordingKeys: TStringList;   // by position in Sidecars; an item of no recording has its own key
  ItemPos, StoredCount, FirstGonePos: integer;
  Id, PublishedKey: string;

  function IsAlwaysStored(ItemPos: integer): boolean;
  begin
    Result := (RecordingKeys[ItemPos] = PublishedKey) or
      IsKeptByUser(TJSONObject(Sidecars[ItemPos]));
  end;

  function SectionCount(const RecordingKey: string): integer;
  var
    KeyPos: integer;
  begin
    Result := 0;
    for KeyPos := 0 to RecordingKeys.Count - 1 do
      if RecordingKeys[KeyPos] = RecordingKey then Inc(Result);
  end;

begin
  RecordingKeys := TStringList.Create;
  Sidecars := ReadAllSidecars(Kind);
  try
    PublishedKey := '';
    for ItemPos := 0 to Sidecars.Count - 1 do
    begin
      Id := TJSONObject(Sidecars[ItemPos]).Get('id', '');
      RecordingKeys.Add(RecordingIdOf(TJSONObject(Sidecars[ItemPos])));
      if RecordingKeys[ItemPos] = '' then RecordingKeys[ItemPos] := 'item/' + Id;
      if Id = PublishedId then PublishedKey := RecordingKeys[ItemPos];
    end;
    StoredCount := 0;
    for ItemPos := 0 to Sidecars.Count - 1 do
      if IsAlwaysStored(ItemPos) then Inc(StoredCount);
    // The newest others fill the rest, a recording at the place of its newest section, up to
    // the first that does not fit.
    FirstGonePos := Sidecars.Count;
    for ItemPos := 0 to Sidecars.Count - 1 do
    begin
      if IsAlwaysStored(ItemPos) or
        (RecordingKeys.IndexOf(RecordingKeys[ItemPos]) < ItemPos) then continue;
      Inc(StoredCount, SectionCount(RecordingKeys[ItemPos]));
      if StoredCount <= FMaxItemsPerKind then continue;
      FirstGonePos := ItemPos;
      break;
    end;
    for ItemPos := FirstGonePos to Sidecars.Count - 1 do
      if not IsAlwaysStored(ItemPos) and
        (RecordingKeys.IndexOf(RecordingKeys[ItemPos]) >= FirstGonePos) then
        DeleteItemFiles(Kind, TJSONObject(Sidecars[ItemPos]).Get('id', ''));
  finally
    FreeSidecars(Sidecars);
    RecordingKeys.Free;
  end;
end;

function TWebUIOutputStore.Publish(const Kind, Id, Extension, CheckpointId,
  CheckpointName: string; Settings, Info: TJSONObject;
  const Companions: TWebUIOutputCompanions): TJSONObject;
var
  Sidecar, CompanionNames: TJSONObject;
  FileName, MediaName, SidecarName, SidecarTemp: string;
  CompanionPos: integer;
  AreFilesOnDisk, IsRenamed: boolean;
begin
  MediaName := Id + '.' + Extension;
  FileName := KindDir(Kind) + MediaName;
  SidecarName := KindDir(Kind) + Id + csSidecarExtension;
  SidecarTemp := SidecarName + csTempExtension;
  // Before the lock: a long file takes a while to reach the disk.
  AreFilesOnDisk := FlushFileToDisk(TempFileName(Kind, Id, Extension));
  for CompanionPos := 0 to High(Companions) do
    AreFilesOnDisk := AreFilesOnDisk and FlushFileToDisk(TempFileName(Kind, Id,
      Companions[CompanionPos].Extension));
  FLock.Enter;
  try
    if not FileExists(TempFileName(Kind, Id, Extension)) then
      raise EWebUIOutputError.Create(WebUIOutputWriteFailureText(KindDir(Kind)));
    Sidecar := TJSONObject.Create(['id', Id, 'kind', Kind, 'file', MediaName,
      'created_ms', WebUIUnixMs()]);
    try
      Sidecar.Add('bytes', TJSONInt64Number.Create(FileByteSize(
        TempFileName(Kind, Id, Extension))));
      // An output of no model (Synth) names none.
      if CheckpointId <> '' then
        Sidecar.Add('checkpoint', TJSONObject.Create(['id', CheckpointId,
          'name', CheckpointName]));
      if Settings <> nil then Sidecar.Add('settings', Settings.Clone)
      else Sidecar.Add('settings', TJSONObject.Create());
      if Info <> nil then Sidecar.Add('info', Info.Clone)
      else Sidecar.Add('info', TJSONObject.Create());
      if Length(Companions) > 0 then
      begin
        CompanionNames := TJSONObject.Create();
        Sidecar.Add('companions', CompanionNames);
        for CompanionPos := 0 to High(Companions) do
          CompanionNames.Add(Companions[CompanionPos].Name,
            Id + '.' + Companions[CompanionPos].Extension);
      end;
      CopyRecordingFields(Kind, Sidecar);
      SaveTextFile(SidecarTemp, Sidecar.FormatJSON());
      // The sidecar last: an item is listed only once all its files are there.
      IsRenamed := AreFilesOnDisk and FlushFileToDisk(SidecarTemp) and
        RenameFile(TempFileName(Kind, Id, Extension), FileName);
      for CompanionPos := 0 to High(Companions) do
        IsRenamed := IsRenamed and RenameFile(TempFileName(Kind, Id,
          Companions[CompanionPos].Extension), KindDir(Kind) + Id + '.' +
          Companions[CompanionPos].Extension);
      if not IsRenamed or not RenameFile(SidecarTemp, SidecarName) then
      begin
        DeleteItemFiles(Kind, Id);
        raise EWebUIOutputError.Create(WebUIOutputWriteFailureText(KindDir(Kind)));
      end;
      Sidecar.Add('url', csWebUIFilesURL + Kind + '/' + MediaName);
      AddCompanionURLs(Sidecar, Kind, Id);
    except
      Sidecar.Free;
      raise;
    end;
    FPendingIds.Delete(FPendingIds.IndexOf(Kind + '/' + Id));
    if Kind <> csWebUISynthRenderKind then DeleteBeyondCap(Kind, Id);
    Result := Sidecar;
  finally
    FLock.Leave;
  end;
  FlushFolderToDisk(KindDir(Kind));
end;

procedure TWebUIOutputStore.Discard(const Kind, Id: string);
var
  PendingPos, NamePos: integer;
  Info: TSearchRec;
  Names: TStringList;
begin
  Names := TStringList.Create;
  FLock.Enter;
  try
    PendingPos := FPendingIds.IndexOf(Kind + '/' + Id);
    if PendingPos < 0 then exit;
    FPendingIds.Delete(PendingPos);
    if FindFirst(KindDir(Kind) + Id + '.*' + csTempExtension, faAnyFile,
      Info) = 0 then
    try
      repeat
        if (Info.Attr and faDirectory) = 0 then Names.Add(Info.Name);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
    for NamePos := 0 to Names.Count - 1 do
      DeleteFile(KindDir(Kind) + Names[NamePos]);
  finally
    FLock.Leave;
    Names.Free;
  end;
end;

function TWebUIOutputStore.ListJSON(const Kind: string; Offset,
  MaxCount: integer; out Total: integer): TJSONArray;
var
  KeptByUserTotal: integer;
begin
  Result := ListJSON(Kind, Offset, MaxCount, Total, KeptByUserTotal);
end;

function TWebUIOutputStore.ListJSON(const Kind: string; Offset,
  MaxCount: integer; out Total, KeptByUserTotal: integer): TJSONArray;
var
  Sidecars: TFPList;
  ItemPos: integer;
begin
  Result := TJSONArray.Create();
  FLock.Enter;
  try
    Sidecars := ReadAllSidecars(Kind);
  finally
    FLock.Leave;
  end;
  Total := Sidecars.Count;
  KeptByUserTotal := CountKeptByUser(Sidecars);
  try
    for ItemPos := 0 to Sidecars.Count - 1 do
      if (ItemPos >= Offset) and (ItemPos < Offset + MaxCount) then
        Result.Add(TJSONObject(Sidecars[ItemPos]))
      else TJSONObject(Sidecars[ItemPos]).Free;
  finally
    Sidecars.Free;
  end;
end;

function TWebUIOutputStore.ItemJSON(const Kind, Id: string): TJSONObject;
begin
  Result := nil;
  if not IsWebUIOutputKind(Kind) or not IsWebUIOutputId(Id) then exit;
  FLock.Enter;
  try
    Result := ReadSidecar(Kind, Id);
    if Result <> nil then CopyRecordingFields(Kind, Result);
  finally
    FLock.Leave;
  end;
end;

function TWebUIOutputStore.ItemWithTexts(const Kind, Id, CompanionName: string;
  out MainText, CompanionText: string): TJSONObject;
var
  CompanionTexts: TStringArray;
begin
  Result := ItemWithTexts(Kind, Id, [CompanionName], MainText, CompanionTexts);
  CompanionText := CompanionTexts[0];
end;

function TWebUIOutputStore.ItemWithTexts(const Kind, Id: string;
  const CompanionNames: array of string; out MainText: string;
  out CompanionTexts: TStringArray): TJSONObject;
var
  CompanionPos: integer;
begin
  MainText := '';
  CompanionTexts := nil;
  SetLength(CompanionTexts, Length(CompanionNames));
  Result := nil;
  if not IsWebUIOutputKind(Kind) or not IsWebUIOutputId(Id) then exit;
  FLock.Enter;
  try
    // Not ItemJSON, which reads every sidecar for a section: AddMainTexts comes here for each item.
    Result := ReadSidecar(Kind, Id);
    if Result = nil then exit;
    try
      MainText := ReadFileBytes(KindDir(Kind) + Result.Get('file', ''));
      // The URL is there only for a present file of this item.
      for CompanionPos := 0 to High(CompanionNames) do
        if Result.Find(CompanionNames[CompanionPos] + '_url') <> nil then
          CompanionTexts[CompanionPos] := ReadFileBytes(KindDir(Kind) +
            Result.Objects['companions'].Get(CompanionNames[CompanionPos], ''));
    except
      Result.Free;
      raise;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUIOutputStore.AddMainTexts(const Kind: string; Outputs: TJSONArray;
  MaxBytes: int64): integer;
var
  ItemPos: integer;
  Listed, Item: TJSONObject;
  MainText, CompanionText: string;
  TextBytes: int64;
begin
  Result := 0;
  TextBytes := 0;
  ItemPos := 0;
  while ItemPos < Outputs.Count do
  begin
    Listed := Outputs.Objects[ItemPos];
    Inc(ItemPos);
    // Do not read a file that is too large anyway.
    if TextBytes + FileByteSize(KindDir(Kind) + Listed.Get('file', '')) > MaxBytes then
    begin
      Inc(Result);
      continue;
    end;
    try
      Item := ItemWithTexts(Kind, Listed.Get('id', ''), '', MainText, CompanionText);
    except
      on E: EStreamError do
      begin
        Inc(Result);
        continue;
      end;
    end;
    if (Item <> nil) and IsKeptByUser(Listed) and not IsKeptByUser(Item) then
      Item.Add(csKeptByUserField, true);
    if Item <> nil then CopyField(Listed, Item, csWebUINameByUserField);
    // The item of the text: a correction may have changed its url since the listing.
    Outputs.Delete(ItemPos - 1);
    if Item = nil then
    begin
      Dec(ItemPos);
      continue;
    end;
    Outputs.Insert(ItemPos - 1, Item);
    if TextBytes + Length(MainText) > MaxBytes then
    begin
      Inc(Result);
      continue;
    end;
    Inc(TextBytes, Length(MainText));
    Item.Add('text', MainText);
  end;
end;

// The "original" of Sidecar's correction; nil while its files are the original ones.
function OriginalFilesOf(Sidecar: TJSONObject): TJSONObject;
begin
  Result := Sidecar.Get(csCorrectionField, TJSONObject(nil));
  if Result <> nil then Result := Result.Get('original', TJSONObject(nil));
end;

function OutputRevision(Item: TJSONObject; out IsCorrected: boolean): integer;
var
  Correction: TJSONObject;
begin
  IsCorrected := OriginalFilesOf(Item) <> nil;
  Correction := Item.Get(csCorrectionField, TJSONObject(nil));
  Result := 0;
  if Correction <> nil then Result := Correction.Get('revision', 0);
end;

function TWebUIOutputStore.ReplaceItemFiles(const Kind, Id: string;
  Revision: integer; const Files: TWebUICorrectedFiles; InfoFields: TJSONObject;
  out Item: TJSONObject; out IsKeepLimitReached: boolean): TWebUICorrectionResult;
var
  Sidecar, Original, ItemInfo, Correction, Companions: TJSONObject;
  OldNames, NewNames: TStringList;
  SectionIds: TStringArray;
  FilePos, FieldPos: integer;
  IsCorrected, IsToMark, IsWithoutKeep: boolean;

  procedure CopyInfoFields(Source, Target: TJSONObject);
  var
    FieldPos: integer;
  begin
    for FieldPos := 0 to InfoFields.Count - 1 do
      CopyField(Source, Target, InfoFields.Names[FieldPos]);
  end;

  procedure DeleteNamed(Names: TStringList);
  var
    NamePos: integer;
  begin
    for NamePos := 0 to Names.Count - 1 do
      if IsItemFileName(Id, Names[NamePos]) then
        DeleteFile(KindDir(Kind) + Names[NamePos]);
  end;

begin
  Item := nil;
  IsKeepLimitReached := false;
  if not IsWebUIOutputKind(Kind) or not IsWebUIOutputId(Id) then
    Exit(wcrUnknownOutput);
  Original := nil;
  SectionIds := nil;
  IsToMark := false;
  IsWithoutKeep := false;
  OldNames := TStringList.Create;
  NewNames := TStringList.Create;
  FLock.Enter;
  try
    Sidecar := ReadStoredSidecar(Kind, Id);
    if Sidecar = nil then Exit(wcrUnknownOutput);
    try
      if OutputRevision(Sidecar, IsCorrected) <> Revision then Exit(wcrStale);
      if IsCorrected or (Files <> nil) then
      begin
        ItemInfo := Sidecar.Objects['info'];
        if IsCorrected then
        begin
          Original := TJSONObject(OriginalFilesOf(Sidecar).Clone);
          OldNames.Add(Sidecar.Get('file', ''));
          Companions := Sidecar.Get('companions', TJSONObject(nil));
          if Companions <> nil then
            for FilePos := 0 to Companions.Count - 1 do
              OldNames.Add(Companions.Items[FilePos].AsString);
        end
        else
        begin
          Original := TJSONObject.Create;
          CopyField(Sidecar, Original, 'file');
          CopyField(Sidecar, Original, 'companions');
          CopyField(Sidecar, Original, 'bytes');
          CopyInfoFields(ItemInfo, Original);
        end;
        Correction := TJSONObject.Create(['revision', Revision + 1]);
        Sidecar.Delete(csCorrectionField);
        Sidecar.Add(csCorrectionField, Correction);
        try
          if Files = nil then
          begin
            // Without its main file the item would vanish, and the correction with it.
            if not FileExists(KindDir(Kind) + Original.Get('file', '')) then
              raise EWebUIOutputError.Create('its original file is missing');
            CopyField(Original, Sidecar, 'file');
            CopyField(Original, Sidecar, 'companions');
            CopyField(Original, Sidecar, 'bytes');
            CopyInfoFields(Original, ItemInfo);
          end
          else
          begin
            Correction.Add('original', Original.Clone);
            Companions := TJSONObject.Create;
            Sidecar.Delete('companions');
            Sidecar.Add('companions', Companions);
            for FilePos := 0 to High(Files) do
            begin
              NewNames.Add(Format('%s.r%d.%s', [Id, Revision + 1,
                Files[FilePos].Extension]));
              SaveTextFile(KindDir(Kind) + NewNames[FilePos], Files[FilePos].Text);
              if not FlushFileToDisk(KindDir(Kind) + NewNames[FilePos]) then
                raise EWebUIOutputError.Create(WebUIOutputWriteFailureText(KindDir(Kind)));
              if Files[FilePos].Name <> '' then
                Companions.Add(Files[FilePos].Name, NewNames[FilePos])
              else
              begin
                Sidecar.Strings['file'] := NewNames[FilePos];
                Sidecar.Integers['bytes'] := Length(Files[FilePos].Text);
              end;
            end;
            for FieldPos := 0 to InfoFields.Count - 1 do
              ItemInfo.Elements[InfoFields.Names[FieldPos]] :=
                InfoFields.Items[FieldPos].Clone;
            if not IsKeptByUser(Sidecar) then
              SectionIds := SectionIdsForEdit(Kind, Id, IsToMark, IsWithoutKeep);
            if IsToMark then
            begin
              Sidecar.Delete(csKeptByUserField);
              Sidecar.Add(csKeptByUserField, true);
            end;
          end;
          // The sidecar decides which files are the item's.
          if not WriteFileReplacing(KindDir(Kind) + Id + csSidecarExtension,
            Sidecar.FormatJSON()) then
            raise EWebUIOutputError.Create(WebUIOutputWriteFailureText(KindDir(Kind)));
        except
          on E: Exception do
          begin
            WriteLn('[correction not saved] ', Kind, '/', Id, ': ', E.Message);
            DeleteNamed(NewNames);
            Exit(wcrNotSaved);
          end;
        end;
        IsKeepLimitReached := IsWithoutKeep;
        // A failure here changes nothing: the mark of one section counts for all.
        if IsToMark and (Length(SectionIds) > 1) then
          WriteKeepMark(Kind, SectionIds, true);
        DeleteNamed(OldNames);
      end;
    finally
      Sidecar.Free;
    end;
    Item := ItemJSON(Kind, Id);
    if Item = nil then Result := wcrUnknownOutput else Result := wcrDone;
  finally
    FLock.Leave;
    Original.Free;
    OldNames.Free;
    NewNames.Free;
  end;
end;

function TWebUIOutputStore.MaxKeptByUser(): integer;
begin
  Result := FMaxItemsPerKind div 2;
end;

function TWebUIOutputStore.SetKeptByUser(const Kind, Id: string;
  IsKept: boolean; out Item: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  SectionIds: TStringArray;
  WasKept: boolean;
  KeptTotal: integer;
begin
  Item := nil;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  if Kind = csWebUISynthRenderKind then
    Exit(WebUIRefuse(400, 'not_keepable', 'Keep is not possible for the' +
      ' temporary previews of Synth Music. Export the take to keep its sound.',
      Status, ErrorCode, ErrorText));
  if not IsWebUIOutputKind(Kind) or not IsWebUIOutputId(Id) then
    Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  FLock.Enter;
  try
    SectionIds := SectionIdsOf(Kind, Id, WasKept, KeptTotal);
    if SectionIds = nil then
      Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
    if IsKept and not WasKept and (KeptTotal + Length(SectionIds) > MaxKeptByUser()) then
      Exit(WebUIRefuse(409, 'keep_limit', Format('This needs %d of the %d places for' +
        ' kept results of this kind, and %d are taken. Turn off Keep on others, then' +
        ' try again.', [Length(SectionIds), MaxKeptByUser(), KeptTotal]), Status,
        ErrorCode, ErrorText));
    if (IsKept or WasKept) and not WriteKeepMark(Kind, SectionIds, IsKept) then
      Exit(WebUIRefuse(500, 'keep_not_saved', Format('The change of Keep' +
        ' could not be saved in %s. Free some disk space or check the' +
        ' folder''s rights, then try again.', [ExcludeTrailingPathDelimiter(
        KindDir(Kind))]), Status, ErrorCode, ErrorText));
    Item := ItemJSON(Kind, Id);
    Result := Item <> nil;
    if not Result then RefuseUnknownOutput(Status, ErrorCode, ErrorText);
  finally
    FLock.Leave;
  end;
end;

function TWebUIOutputStore.SetNameByUser(const Kind, Id, Name: string;
  out Item: TJSONObject; out IsKeepLimitReached: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Item := nil;
  IsKeepLimitReached := false;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  if Kind = csWebUISynthRenderKind then
    Exit(WebUIRefuse(400, 'not_nameable', 'The temporary previews of Synth Music' +
      ' cannot have a name. Export the take, then name the result.', Status,
      ErrorCode, ErrorText));
  if (Trim(Name) <> '') and not IsWebUIDisplayText(Name, csWebUIMaxOutputNameChars) then
    Exit(RefuseInvalidName(Status, ErrorCode, ErrorText));
  if not IsWebUIOutputKind(Kind) or not IsWebUIOutputId(Id) then
    Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  FLock.Enter;
  try
    Result := SaveTextByUser(Kind, Id, csWebUINameByUserField, Trim(Name), 'name_not_saved',
      'The name', Item, IsKeepLimitReached, Status, ErrorCode, ErrorText);
  finally
    FLock.Leave;
  end;
end;

function TWebUIOutputStore.SetDescriptionByUser(const Id: string; Value: TJSONData;
  out Item: TJSONObject; out IsKeepLimitReached: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Info: TJSONObject;
  Text: string;
begin
  Item := nil;
  IsKeepLimitReached := false;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Text := '';
  if Value is TJSONString then Text := Trim(Value.AsString);
  if not (Value is TJSONNull) and
    not IsWebUIDisplayText(Text, csWebUIMaxDescriptionChars) then
    Exit(WebUIRefuse(400, 'description_invalid', Format('The description must be one' +
      ' line of 1 to %d characters, with no control characters or text-direction' +
      ' marks.', [csWebUIMaxDescriptionChars]), Status, ErrorCode, ErrorText));
  if not IsWebUIOutputId(Id) then
    Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  FLock.Enter;
  try
    Item := ItemJSON(csWebUIDescribeTask, Id);
    if Item = nil then Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
    Info := Item.Get('info', TJSONObject(nil));
    if (Info <> nil) and (Info.Get('description', '') = Text) then Text := '';
    FreeAndNil(Item);
    Result := SaveTextByUser(csWebUIDescribeTask, Id, csDescriptionByUserField, Text,
      'description_not_saved', 'The description', Item, IsKeepLimitReached, Status, ErrorCode,
      ErrorText);
  finally
    FLock.Leave;
  end;
end;

function TWebUIOutputStore.Delete(const Kind, Id: string; const ExpectedFiles: TStringArray): boolean;
var
  Status: integer;
  ErrorCode, ErrorText: string;
begin
  Result := Delete(Kind, Id, ExpectedFiles, Status, ErrorCode, ErrorText);
end;

function TWebUIOutputStore.Delete(const Kind, Id: string; const ExpectedFiles: TStringArray;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  SectionIds: TStringArray;
  IsKept: boolean;
  KeptTotal: integer;

  // Gives every section the name that the item shows; false when that cannot be saved.
  function CopyNameToSections(): boolean;
  var
    Item, Fields: TJSONObject;
  begin
    Item := ItemJSON(Kind, Id);
    if Item = nil then Exit(true);
    Fields := TJSONObject.Create([csWebUINameByUserField, nil]);
    try
      if IsNamedByUser(Item) then CopyField(Item, Fields, csWebUINameByUserField);
      Result := WriteFieldsToItems(Kind, SectionIds, Fields);
    finally
      Fields.Free;
      Item.Free;
    end;
  end;

begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  if not IsWebUIOutputKind(Kind) or not IsWebUIOutputId(Id) then
    Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  FLock.Enter;
  try
    // A job still writes a pending id: only its .tmp files exist.
    if (FPendingIds.IndexOf(Kind + '/' + Id) >= 0) or
      not FileExists(KindDir(Kind) + Id + csSidecarExtension) then
      Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
    // Its sidecar may hold the only mark (or false, IsKeepTurnedOff) or name of the recording: the others
    // get a copy first.
    if Kind = 'transcript' then
    begin
      SectionIds := SectionIdsOf(Kind, Id, IsKept, KeptTotal);
      if (Length(SectionIds) > 1) and (IsKept or IsKeepTurnedOff(Kind, SectionIds)) and
        not WriteKeepMark(Kind, SectionIds, IsKept) then
        Exit(WebUIRefuse(500, 'keep_not_saved', Format('Keep of the other sections of this recording' +
          ' could not be saved in %s. Free some disk space or check the folder''s rights, then delete' +
          ' the result again.', [ExcludeTrailingPathDelimiter(KindDir(Kind))]), Status, ErrorCode,
          ErrorText));
      if (Length(SectionIds) > 1) and not CopyNameToSections() then
        Exit(WebUIRefuse(500, 'name_not_saved', Format('The name of the other sections of this' +
          ' recording could not be saved in %s. Free some disk space or check the folder''s rights,' +
          ' then delete the result again.', [ExcludeTrailingPathDelimiter(KindDir(Kind))]), Status,
          ErrorCode, ErrorText));
    end;
    Result := DeleteItemFiles(Kind, Id, ExpectedFiles);
    if not Result then
      WebUIRefuse(500, 'output_not_deleted', Format('Not all files named %s.* could be deleted' +
        ' from %s. Close other programs that use them and check the folder''s rights, then delete' +
        ' the result again.', [Id, ExcludeTrailingPathDelimiter(KindDir(Kind))]), Status, ErrorCode,
        ErrorText);
  finally
    FLock.Leave;
  end;
end;

function TWebUIOutputStore.DeleteItemFile(const Kind, Id, Extension: string): boolean;
var
  Sidecar: TJSONObject;
begin
  Result := false;
  if not IsWebUIOutputKind(Kind) or not IsWebUIOutputId(Id) or (Extension = '') or
    (Pos(DirectorySeparator, Extension) > 0) or (Pos('/', Extension) > 0) or
    (Extension = Copy(csSidecarExtension, 2, MaxInt)) then exit;
  FLock.Enter;
  try
    Sidecar := ReadSidecar(Kind, Id);
    try
      if (Sidecar = nil) or (Sidecar.Get('file', '') = Id + '.' + Extension) then exit;
    finally
      Sidecar.Free;
    end;
    Result := DeleteFile(ItemFileName(Kind, Id, Extension));
  finally
    FLock.Leave;
  end;
end;

function TWebUIOutputStore.RemoveStaleTempFiles(): integer;
var
  Info: TSearchRec;
  KindPos: integer;
  Names: TStringList;
  NamePos: integer;
begin
  Result := 0;
  Names := TStringList.Create;
  FLock.Enter;
  try
    for KindPos := 0 to High(csWebUIOutputKinds) do
    begin
      Names.Clear;
      if FindFirst(KindDir(csWebUIOutputKinds[KindPos]) + '*' + csTempExtension,
        faAnyFile, Info) = 0 then
      try
        repeat
          if (Info.Attr and faDirectory) = 0 then Names.Add(Info.Name);
        until FindNext(Info) <> 0;
      finally
        FindClose(Info);
      end;
      for NamePos := 0 to Names.Count - 1 do
        if DeleteFile(KindDir(csWebUIOutputKinds[KindPos]) + Names[NamePos]) then
          Inc(Result);
    end;
  finally
    FLock.Leave;
    Names.Free;
  end;
end;

function TWebUIOutputStore.RemoveOrphanFiles(): integer;
var
  Info: TSearchRec;
  KindPos, NamePos, DotPos: integer;
  Names: TStringList;
  Folder, Id: string;
begin
  Result := 0;
  Names := TStringList.Create;
  FLock.Enter;
  try
    for KindPos := 0 to High(csWebUIOutputKinds) do
    begin
      Folder := KindDir(csWebUIOutputKinds[KindPos]);
      Names.Clear;
      if FindFirst(Folder + '*', faAnyFile, Info) = 0 then
      try
        repeat
          if (Info.Attr and faDirectory) = 0 then Names.Add(Info.Name);
        until FindNext(Info) <> 0;
      finally
        FindClose(Info);
      end;
      for NamePos := 0 to Names.Count - 1 do
      begin
        DotPos := Pos('.', Names[NamePos]);
        if DotPos <= 1 then continue;
        Id := Copy(Names[NamePos], 1, DotPos - 1);
        if IsWebUIOutputId(Id) and (FPendingIds.IndexOf(
          csWebUIOutputKinds[KindPos] + '/' + Id) < 0) and
          not FileExists(Folder + Id + csSidecarExtension) and
          DeleteFile(Folder + Names[NamePos]) then Inc(Result);
      end;
    end;
  finally
    FLock.Leave;
    Names.Free;
  end;
end;

{ TWebUIOutputsFeature }

constructor TWebUIOutputsFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create;
  FStore := AStore;
end;

procedure TWebUIOutputsFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', '/api/outputs/', @HandleGet);
  Handler.AddRoute('DELETE', '/api/outputs/', @HandleDelete);
  Handler.AddRoute('POST', '/api/outputs/', @HandlePost);
end;

function TWebUIOutputsFeature.ParsePath(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string;
  out Kind, Id: string): boolean;
var
  SlashPos: integer;
begin
  Kind := PathRest;
  Id := '';
  SlashPos := Pos('/', PathRest);
  if SlashPos > 0 then
  begin
    Kind := Copy(PathRest, 1, SlashPos - 1);
    Id := Copy(PathRest, SlashPos + 1, MaxInt);
  end;
  Result := IsWebUIOutputKind(Kind);
  if not Result then
    SendError(AResponse, 404, Format('There are no outputs of the kind "%s".' +
      ' Use %s.', [Kind, WebUIListText(csWebUIOutputKinds, false, ' or ')]));
end;

procedure TWebUIOutputsFeature.HandleGet(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Kind, Id, LimitText, OffsetText: string;
  MaxCount, Offset, Total, KeptByUserTotal: integer;
  IsWithTexts: boolean;
  Outputs: TJSONArray;
  Item, Reply: TJSONObject;
begin
  if not ParsePath(ARequest, AResponse, PathRest, Kind, Id) then exit;
  if Id <> '' then
  begin
    Item := FStore.ItemJSON(Kind, Id);
    if Item = nil then
      SendError(AResponse, 404, 'There is no such output. Reload the page to' +
        ' see the current list.')
    else SendJSONWithTime(AResponse, 200, 'output', Item);
    exit;
  end;
  MaxCount := csWebUIOutputListDefault;
  LimitText := ARequest.QueryFields.Values['limit'];
  if LimitText <> '' then
  begin
    if not IsDecimalDigits(LimitText, 4) or (StrToInt(LimitText) < 1) or
      (StrToInt(LimitText) > csWebUIOutputListMax) then
    begin
      SendError(AResponse, 400, Format('"limit" must be a whole number from 1' +
        ' to %d.', [csWebUIOutputListMax]));
      exit;
    end;
    MaxCount := StrToInt(LimitText);
  end;
  Offset := 0;
  OffsetText := ARequest.QueryFields.Values['offset'];
  if OffsetText <> '' then
  begin
    if not IsDecimalDigits(OffsetText, 6) then
    begin
      SendError(AResponse, 400, '"offset" must be a whole number from 0.');
      exit;
    end;
    Offset := StrToInt(OffsetText);
  end;
  IsWithTexts := ARequest.QueryFields.IndexOfName('texts') >= 0;
  if IsWithTexts and ((Kind <> 'transcript') or
    (ARequest.QueryFields.Values['texts'] <> '1')) then
  begin
    SendError(AResponse, 400, '"texts" must be 1, and only the outputs of the' +
      ' kind transcript have texts.');
    exit;
  end;
  Outputs := FStore.ListJSON(Kind, Offset, MaxCount, Total, KeptByUserTotal);
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'kind', Kind,
    'total', Total, 'offset', Offset]);
  if Kind = csWebUISynthRenderKind then
  begin
    Reply.Add('max_kept', TJSONNull.Create());
    Reply.Add('kept_by_user_total', TJSONNull.Create());
    Reply.Add('kept_by_user_max', TJSONNull.Create());
  end
  else
  begin
    Reply.Add('max_kept', FStore.MaxItemsPerKind);
    Reply.Add('kept_by_user_total', KeptByUserTotal);
    Reply.Add('kept_by_user_max', FStore.MaxKeptByUser());
  end;
  if IsWithTexts then
    Reply.Add('texts_left_out', FStore.AddMainTexts(Kind, Outputs,
      csWebUIOutputTextsMaxBytes));
  Reply.Add('outputs', Outputs);
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUIOutputsFeature.HandleDelete(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Kind, Id, ErrorCode, ErrorText: string;
  Status: integer;
begin
  if not ParsePath(ARequest, AResponse, PathRest, Kind, Id) then exit;
  if not FStore.Delete(Kind, Id, nil, Status, ErrorCode, ErrorText) then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  SendJSON(AResponse, 200, TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'kind', Kind, 'id', Id, 'deleted', true]));
end;

procedure TWebUIOutputsFeature.HandleKeepOrName(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const Kind, Id, FieldName: string);
var
  RequestObject, Item: TJSONObject;
  Value: TJSONData;
  Status: integer;
  ErrorCode, ErrorText: string;
  IsSet, IsKeepLimitReached: boolean;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  IsKeepLimitReached := false;
  try
    Value := RequestObject.Find(FieldName);
    if FieldName = 'name' then
    begin
      if Value is TJSONString then
        IsSet := FStore.SetNameByUser(Kind, Id, Value.AsString, Item,
          IsKeepLimitReached, Status, ErrorCode, ErrorText)
      else IsSet := RefuseInvalidName(Status, ErrorCode, ErrorText);
    end
    else if Value is TJSONBoolean then
      IsSet := FStore.SetKeptByUser(Kind, Id, Value.AsBoolean, Item, Status,
        ErrorCode, ErrorText)
    else
      IsSet := WebUIRefuse(400, 'keep_invalid', '"keep" must be true or false.',
        Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  if IsSet then SendChangedOutput(AResponse, Item, IsKeepLimitReached)
  else SendError(AResponse, Status, ErrorText, ErrorCode);
end;

procedure TWebUIOutputsFeature.HandlePost(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Parts: TStringArray;
begin
  Parts := PathRest.Split('/');
  if (Length(Parts) = 3) and ((Parts[2] = 'keep') or (Parts[2] = 'name')) and
    IsWebUIOutputKind(Parts[0]) then
    HandleKeepOrName(ARequest, AResponse, Parts[0], Parts[1], Parts[2])
  else if Assigned(FMp3Handler) then FMp3Handler(ARequest, AResponse, PathRest)
  else SendNoSuchOutputPost(ARequest, AResponse);
end;

{ TWebUISessionCheckpoint }

destructor TWebUISessionCheckpoint.Destroy;
begin
  Unload();
  inherited Destroy;
end;

procedure TWebUISessionCheckpoint.Unload();
begin
  FreeAndNil(Session);
end;

procedure TWebUISessionCheckpoint.AdoptSession(ASession: TObject);
begin
  Session := ASession as TSession;
end;

{ TWebUIOutputJob }

constructor TWebUIOutputJob.Create(const AKind, ATitle: string;
  AStore: TWebUIOutputStore; ASettings: TJSONObject; const AExtension: string;
  AStepDelayMs: integer);
begin
  inherited Create(AKind, ATitle, wjlCompute);
  FStore := AStore;
  FSettings := ASettings;
  if FSettings = nil then FSettings := TJSONObject.Create();
  FInfo := TJSONObject.Create();
  FExtension := AExtension;
  FStepDelayMs := AStepDelayMs;
  FDoingText := 'making the output';
  FSmallerText := 'Choose smaller settings or a smaller model.';
end;

destructor TWebUIOutputJob.Destroy;
begin
  FSettings.Free;
  FInfo.Free;
  inherited Destroy;
end;

function TWebUIOutputJob.OutOfMemoryText(const Doing: string): string;
begin
  Result := 'The server ran out of memory while ' + Doing + '. ' +
    FSmallerText;
end;

function TWebUIOutputJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The output was not made (' + Reason + '). Change the settings' +
    ' and try again.';
end;

function TWebUIOutputJob.OutputFailureText(E: Exception): string;
begin
  Result := GenerateFailureText(E.Message);
end;

function TWebUIOutputJob.IsReadingInput(): boolean;
begin
  Result := false;
end;

function TWebUIOutputJob.OutputCheckpointId(): string;
begin
  Result := '';
end;

function TWebUIOutputJob.OutputCheckpointName(): string;
begin
  Result := '';
end;

procedure TWebUIOutputJob.ReportStep(Fraction: double; StepIndex,
  StepCount: integer; const Detail: string);
begin
  ReportProgress(Fraction, StepIndex, StepCount, Detail);
  if FStepDelayMs > 0 then Sleep(FStepDelayMs);
  CheckCancelled();
end;

procedure TWebUIOutputJob.AddCompanion(const Name, Extension: string);
begin
  SetLength(FCompanions, Length(FCompanions) + 1);
  FCompanions[High(FCompanions)].Name := Name;
  FCompanions[High(FCompanions)].Extension := Extension;
end;

function TWebUIOutputJob.CompanionTempName(const Extension: string): string;
begin
  Result := FStore.TempFileName(Kind, FOutputId, Extension);
end;

procedure TWebUIOutputJob.RestartGeneratingClock();
begin
  SetResultValue('generating_started_ms', TJSONInt64Number.Create(WebUIUnixMs()));
end;

procedure TWebUIOutputJob.MakeOutput();
var
  TempName: string;
  Item: TJSONObject;
begin
  FOutputId := FStore.AllocateId(Kind);
  TempName := FStore.TempFileName(Kind, OutputId, FExtension);
  try
    try
      WriteOutput(TempName, FInfo);
      CheckCancelled();
      Item := FStore.Publish(Kind, OutputId, FExtension, OutputCheckpointId(),
        OutputCheckpointName(), FSettings, FInfo, FCompanions);
    except
      on E: EWebUIJobCancelled do raise;
      on E: EWebUIOutputError do raise;
      on E: Exception do
      begin
        if CancelRequested then raise EWebUIJobCancelled.Create('cancelled');
        if E is EOutOfMemory then
          raise EWebUIOutputError.Create(OutOfMemoryText(FDoingText));
        if not IsReadingInput() and ((E is EStreamError) or (E is EInOutError)) then
          raise EWebUIOutputError.Create(WebUIOutputWriteFailureText(
            FStore.KindDir(Kind)));
        raise Exception.Create(OutputFailureText(E));
      end;
    end;
    SetResultValue('output', Item);
  finally
    FStore.Discard(Kind, OutputId);
  end;
end;

procedure TWebUIOutputJob.Execute();
begin
  SetResultValue('stage', TJSONString.Create('generating'));
  // The client's ETA counts from here, not from the start of a load.
  RestartGeneratingClock();
  ReportProgress(-1, 0, 0, '');
  MakeOutput();
end;

{ TWebUIGenerateJob }

constructor TWebUIGenerateJob.Create(const AKind, ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; const AExtension: string; AStepDelayMs: integer);
begin
  inherited Create(AKind, ATitle, AStore, ASettings, AExtension, AStepDelayMs);
  FCatalogue := ACatalogue;
  FSlot := ASlot;
  FEntry := AEntry;
  // From the submit on, so a waiting job already names its model.
  SetResultValue('checkpoint', TJSONObject.Create(['id', FEntry.Id,
    'name', FEntry.Name]));
end;

function TWebUIGenerateJob.IsReadingInput(): boolean;
begin
  Result := FIsReadingWeights;
end;

function TWebUIGenerateJob.OutputCheckpointId(): string;
begin
  Result := FEntry.Id;
end;

function TWebUIGenerateJob.OutputCheckpointName(): string;
begin
  Result := FEntry.Name;
end;

procedure TWebUIGenerateJob.WriteOutput(const FileName: string; Info: TJSONObject);
begin
  FIsReadingWeights := false;
  Generate(FLoaded, FileName, Info);
end;

function TWebUIGenerateJob.OutputFailureText(E: Exception): string;
begin
  if FIsReadingWeights then
    Result := CheckpointLoadExceptionText(FEntry.Name, E, FSmallerText)
  else
    Result := inherited OutputFailureText(E);
end;

procedure TWebUIGenerateJob.UnloadCheckpoint();
begin
  FSlot.Unload();
end;

function TWebUIGenerateJob.EngineSettingKinds(): TWebUIEngineSettingSet;
begin
  Result := [];
end;

function TWebUIGenerateJob.OpenCLChoice(): TWebUIOpenCLChoice;
begin
  if FEngineSettings <> nil then
    Exit(FEngineSettings.OpenCLChoice(FEngineValues));
  Result := Default(TWebUIOpenCLChoice);
end;

procedure TWebUIGenerateJob.NoteOpenCLOutcome(IsOnOpenCL: boolean;
  const Detail: string);
begin
  if FEngineSettings <> nil then
    FEngineSettings.NoteOpenCLOutcome(IsOnOpenCL, Detail);
end;

procedure TWebUIGenerateJob.ReportCompute(IsOnOpenCL: boolean;
  const ComputeDescription: string);
begin
  AddPhase('Running on ' + ComputeDescription);
  if OpenCLChoice().IsEnabled then
    NoteOpenCLOutcome(IsOnOpenCL, ComputeDescription);
end;

procedure TWebUIGenerateJob.ReportSessionCompute(Session: TWebUIOpenCLSession);
begin
  if Session.IsComputeReported or not Session.IsComputeKnown() then exit;
  ReportCompute(Session.IsOnOpenCL(), Session.ComputeDescription);
  Session.IsComputeReported := true;
end;

function TWebUIGenerateJob.LoadThroughSubclass(Job: TWebUIJob;
  const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
begin
  Job.AddPhase('Loading ' + Local.Entry.Name);
  Job.ReportProgress(-1, 0, 0, 'Loading ' + Local.Entry.Name);
  // The test delay keeps a tiny checkpoint's load visible (UI checks).
  if StepDelayMs > 0 then Sleep(StepDelayMs);
  Job.CheckCancelled();
  FIsReadingWeights := false;
  try
    Result := LoadCheckpoint(Local);
  except
    on E: EWebUIJobCancelled do raise;
    on E: EWebUIOutputError do raise;
    on E: Exception do
      raise Exception.Create(CheckpointLoadExceptionText(Local.Entry.Name, E,
        FSmallerText));
  end;
  try
    if StepDelayMs > 0 then Sleep(StepDelayMs);
    Job.CheckCancelled();
  except
    Result.Free;
    raise;
  end;
  Job.AddPhase('Loaded ' + Local.Entry.Name);
end;

{ TWebUIOutputFeature }

constructor TWebUIOutputFeature.Create(AStore: TWebUIOutputStore;
  const AEndpoint: string);
begin
  inherited Create;
  FStore := AStore;
  FEndpoint := AEndpoint;
end;

procedure TWebUIOutputFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', FEndpoint, @HandleGenerate);
end;

procedure TWebUIOutputFeature.Submitted();
begin
end;

procedure TWebUIOutputFeature.HandleGenerate(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject, Snapshot, Details: TJSONObject;
  Job: TWebUIOutputJob;
  Status, JobId: integer;
  ErrorCode, ErrorText: string;
  IsAccepted: boolean;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  Details := nil;
  try
    IsAccepted := AcceptRequest(RequestObject, Job, Status, ErrorCode,
      ErrorText, Details);
  finally
    RequestObject.Free;
  end;
  if not IsAccepted then
  begin
    SendRefusalWithDetails(AResponse, Status, ErrorText, ErrorCode, Details);
    exit;
  end;
  // The job owns its settings from here, also when the submit fails.
  try
    JobId := Handler.JobSystem.Submit(Job);
  finally
    Submitted();
  end;
  Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
    SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create())
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

{ TWebUIGenerateFeature }

constructor TWebUIGenerateFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; const AEndpoint: string);
begin
  inherited Create(AStore, AEndpoint);
  FCatalogue := ACatalogue;
end;

function TWebUIGenerateFeature.AcceptRequest(RequestObject: TJSONObject;
  out Job: TWebUIOutputJob; out Status: integer; out ErrorCode,
  ErrorText: string; out Details: TJSONObject): boolean;
var
  Entry: TWebUICheckpointEntry;
  Settings: TJSONObject;
  GenerateJob: TWebUIGenerateJob;
begin
  Job := nil;
  Details := nil;
  Result := CheckRequest(RequestObject, Entry, Settings, Status, ErrorCode,
    ErrorText);
  if not Result then exit;
  try
    GenerateJob := CreateJob(Entry, Settings);
  except
    Submitted();
    raise;
  end;
  GenerateJob.EngineSettings := Handler.EngineSettings;
  Job := GenerateJob;
end;

procedure TWebUIGenerateJob.BuildModelForSize(Build: TWebUISizeBuild; Width,
  Height: integer);
begin
  AddPhase('Preparing the model for this size');
  ReportStep(-1, 0, 0, 'Preparing the model for this size');
  FIsReadingWeights := true;
  Build(Width, Height);
  FIsReadingWeights := false;
end;

procedure TWebUIGenerateJob.Execute();
begin
  if FEngineSettings <> nil then FEngineValues := FEngineSettings.Values()
  else FEngineValues := WebUIDefaultEngineSettings();
  if not FSlot.IsLoadedWith(FEntry.Id, FEngineValues) then
    SetResultValue('stage', TJSONString.Create('loading'));
  FLoaded := BeginCheckpointLoad(Self, FCatalogue, FSlot, FEntry.Id,
    @LoadThroughSubclass, FEngineValues, EngineSettingKinds());
  CheckCancelled();
  inherited Execute();
end;

end.
