unit uwebuisynthstudio;

(*
uwebuisynthstudio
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

// uwebuisynthstudio -- the sessions and versions of the Synth studio, ported
// from the MIT-licensed schu-video-generator by the same authors
// (src/vidgen/studio_app/session.py and the session part of app.py):
//   TWebUISynthSessionStore  <data>/synth-sessions/<id>/session.json and
//                            draft history and versions/v0001.json ... for kept scores
//                            and notes.json, the listening notes (notes.py);
//                            request.json, proposals.json and inbox/, "Ask an
//                            agent" without a model provider (agent.py);
//                            the disk use and the clean-up (cleanup.py);
//   TWebUISynthStudioRenderJob a version rendered on the compute lane into an
//                            output of kind synth_render, with the listening
//                            WAV beside it (+12 dB, as the original plays it);
//   TWebUISynthStudioCheckJob a version's check (checks.py) on the compute lane,
//                            kept in the session's checks/ folder;
//   TWebUISynthVariationRun  a batch of variations under way (variations.py
//                            VariationBatches): its renders, then its checks,
//                            one task at a time on the compute lane;
//   TWebUISynthStudioFeature GET and POST /api/synth/studio/<tail>, the
//                            original's tails and JSON fields (webui/docs/API.md).

{$mode objfpc}{$H+}

interface

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver,
  neuralsynthdsp, neuralsynthscore, neuralsynthrender, neuralsynthstems, neuralsynthnotes, neuralsynthagent,
  neuralsynthvariations, uwebuihttp,
  uwebuijobs, uwebuioutputs, uwebuisynth, uwebuiffmpeg;

const
  csWebUISynthStudioPrefix = '/api/synth/studio/';
  csWebUISynthSessionsFolder = 'synth-sessions';
  // Bump when the studio's renders of the same score change (part of the cache key).
  csSynthStudioRenderVersion = 2;
  // How much louder the studio plays a piece than a video's mix (-28 -> -16 LUFS).
  csSynthStudioAuditionGainDb = 12.0;
  // The template the page loads when it opens without a session.
  csSynthStudioDefaultPreset = 'momentum';
  // session.json's "format" (bump when its meaning changes).
  csSynthStudioSessionFormat = 1;
  csSynthStudioUndoLimit = 50;
  // GET sessions lists the newest this many.
  csSynthStudioListedSessions = 50;
  csSynthLibraryMaxPage = 100;
  csSynthLibraryMaxCollections = 32;
  // The most characters of a version's name and of a session's title.
  csSynthStudioLabelMaxChars = 120;
  // The most bytes of request text a sentence quotes (WebUIOneLineStart).
  csSynthStudioQuotedBytes = 80;
  csSynthStudioOneLineChars = 110;
  // The score facts (outline, problems, render key) kept for texts asked for again.
  csSynthStudioFactsKept = 64;
  // How often an edit is computed again when the session's current version moved meanwhile.
  csSynthStudioEditAttempts = 3;
  // A kept check's "format" (checks.py STUDIO_CHECK_FORMAT; bump when what is kept changes).
  csSynthStudioCheckFormat = 1;
  // notes.json's "format" (notes.py NOTES_FORMAT).
  csSynthStudioNotesFormat = 1;
  // The longest listening note in characters (notes.py MAX_NOTE_CHARS).
  csSynthStudioNoteMaxChars = 500;
  // The longest "request_id" of POST notes in characters.
  csSynthStudioRequestIdMaxChars = 64;
  csSynthStudioChangeMaxChars = 4000;
  // The most notes a session holds at once (this port's; every state answer carries them all).
  csSynthStudioMaxNotes = 1000;
  // The highest note number: ids are n1 ... n99999 (notes.py NOTE_ID).
  csSynthStudioMaxNoteNumber = 99999;
  // The largest inbox file read (a proposal written by Synth propose; this port's).
  csSynthStudioMaxInboxBytes = 4 * 1024 * 1024;
  // batch.json's "format" (variations.py BATCH_FORMAT).
  csSynthStudioBatchFormat = 1;
  // The candidates' letters (variations.py LETTERS), one per csSynthVariationCount.
  csSynthStudioVariationLetters = 'abcd';
  // GET variations without a batch lists the newest this many batches.
  csSynthStudioListedBatches = 50;
  csSynthPreviewDefaultBytes = 250 * 1024 * 1024;
  csSynthPreviewMaxBytes = 9007199254740991; // largest exact integer a JS client can send
  // Renders of this many most recent versions are kept by a clean-up (cleanup.py KEEP_VERSIONS).
  csSynthStudioKeepVersions = 8;
  // At most this many bytes of renders a session after a clean-up (cleanup.py CAP_BYTES).
  csSynthStudioRenderCapBytes = 1000000000;
  // A clean-up removes saved files older than this many seconds (cleanup.py ASKED_EXPORT_AGE).
  csSynthStudioExportAgeSeconds = 3600;

type
  // A refused studio request: Status, error.code and the sentence; Problems
  // (owned, nil when none) goes to error.problems.
  // Coded by Claude (AI).
  ESynthStudioRefused = class(Exception)
  public
    Status: integer;
    Code: string;
    Problems: TJSONArray;
    constructor CreateRefusal(AStatus: integer; const ACode, AText: string;
      AProblems: TJSONArray = nil);
    destructor Destroy; override;
  end;

  // The studio's sessions below one folder. Every public method takes the
  // lock; each answers a JSON object the caller frees, or raises ESynthStudioRefused.
  // Coded by Claude (AI).
  TWebUISynthSessionStore = class(TObject)
  private
    FLock: TCriticalSection;
    FSessionsDir: string;
    FIdCount: longword;
    FReaders: TStringList; // masters and exports still open in HTTP responses
    // SHA-1 of a version's text -> its facts (TJSONObject, owned), the newest last.
    FFacts: TStringList;
    procedure ProjectFileUse(const FileName: string; IsOpen: boolean);
    // {outline, problems, render_key} of Text, from FFacts when it has them (under the lock).
    function KeptFacts(const Text: string): TJSONObject;
    procedure KeepFacts(const Text: string; Facts: TJSONObject);
    function SessionDir(const Id: string): string;
    function SessionIds(): TStringList;
    function VersionFileName(const Id: string; Number: integer): string;
    function NewSessionId(): string;
    // session.json of Id (404 session_unknown for a malformed or unknown id).
    function ReadSession(const Id: string; IncludeTrash: boolean = false): TJSONObject;
    function ReadProject(RequestObject: TJSONObject; IncludeTrash: boolean = false): TJSONObject;
    function ProjectJSON(Data: TJSONObject; TrashView: boolean = false): TJSONObject;
    procedure CheckActive(const Id: string);
    function SetTrashed(RequestObject: TJSONObject; Trashed: boolean): TJSONObject;
    function StorageJSON(): TJSONObject;
    function MasterFileName(const Id, Key: string): string;
    // Write the next revision to session.json.tmp. The caller must commit it or discard it.
    function StageSession(Data: TJSONObject): string;
    procedure SaveSession(Data: TJSONObject);
    // The entry of version Number (404 version_unknown when there is none).
    function VersionEntry(Data: TJSONObject; Number: integer): TJSONObject;
    function VersionText(Data: TJSONObject; Number: integer): string;
    // Materialise a draft in versions/ before saving a reference to it.
    procedure KeepVersion(Data: TJSONObject; Number: integer; SaveNow: boolean = false);
    procedure TrimDrafts(Data: TJSONObject);
    procedure HistoryReferences(const Id: string; Reasons: TJSONObject; InboxOnly: boolean);
    // Writes Text as the next version; current and redo change only when MakeCurrent.
    function AddVersion(Data: TJSONObject; const Text, Origin, VersionLabel: string;
      Parent: integer; MakeCurrent: boolean): integer;
    function SessionJSON(Data: TJSONObject): TJSONObject;
    function ScoreJSON(Data: TJSONObject; Number: integer): TJSONObject;
    function StateJSON(Data: TJSONObject): TJSONObject;
    // Version (0: the current one) of Data, checked to exist.
    function ChosenVersion(Data: TJSONObject; Version: integer): integer;
    function UndoParent(Data: TJSONObject): integer;
    function NotesFileName(const Id: string): string;
    // notes.json of session Id as {format, next, notes}; empty when there is none (500 notes_unreadable).
    function ReadNotes(const Id: string): TJSONObject;
    // Writes notes.json as notes.json.part, then renames it (500 notes_not_saved).
    procedure SaveNotes(const Id: string; Notes: TJSONObject);
    // NoteBook.shown: every note of session Id with "at", its place in Outline (as made when Outline is not an object).
    function ShownNotes(const Id: string; Outline: TJSONData): TJSONArray;
    // Writes Doc as FileName.part, then renames it (500 Code with the file's name).
    procedure SaveDocFile(const FileName: string; Doc: TJSONObject; const Code: string);
    // proposals.json of session Id as {format, next, proposals}; empty when there is none.
    function ReadProposals(const Id: string): TJSONObject;
    // request.json of session Id (the last hand-off), nil when there is none or it does not read.
    function ReadRequest(const Id: string): TJSONObject;
    // The kept check of render Key in session SessionId when it is whole and current, else nil.
    function KeptCheck(const SessionId, Key: string): TJSONObject;
    function HandoffResult(var Request: TJSONObject; const Prompt, PromptKey: string): TJSONObject;
    // Version becomes the current one (session.set_current; not saved).
    procedure MakeCurrent(Data: TJSONObject; Version: integer);
    { agent.make_proposal: the score Block stands for, as a version of Base that is not current
      (origin agent), with its lines attached to their notes; IsRefusing: a reply that cannot be
      a proposal raises (nothing kept), else it is kept as an invalid proposal. Its id. }
    function AddProposal(Data, Book, Proposals: TJSONObject; HasBlock: boolean; const Block: string;
      const NoteIds, Lines: TStringArray; HasSummary: boolean; const Summary, Agent, Source: string;
      Base: integer; const RequestId: string; IsRefusing: boolean): string;
    // agent.ingest_inbox: the files Synth propose wrote into inbox/ as proposals, oldest first.
    function IngestInbox(Data: TJSONObject; out Problem: string): TStringArray;
    // variations/<Batch>/ of session Id; Batch checked (400 batch_invalid, the original's sentence).
    function BatchDir(const Id, Batch: string): string;
    // batch.json of Batch (404 batch_unknown); the session is not read.
    function ReadBatchDoc(const Id, Batch: string): TJSONObject;
    // The item of candidate Letter in a batch's document (400 letter_invalid, 404 candidate_unknown).
    function BatchItem(Doc: TJSONObject; const Letter: string): TJSONObject;
    // The text of candidate Letter in the batch folder Dir (404 candidate_unknown).
    function CandidateTextOf(const Dir, Letter, Batch: string): string;
    // The render keys session Data keeps (cleanup.kept_keys): Order, most wanted first, and Sure, never capped.
    // VersionKeys: version number=render key, filled with those read here.
    procedure KeptRenderKeys(Data: TJSONObject; VersionKeys: TStringList; const Extra: TStringArray;
      Order, Sure: TStringList);
  public
    constructor Create(const ASessionsDir: string);
    destructor Destroy; override;
    // A new session with one checked score from a template, text or a blank start.
    function Load(const Preset, Text: string; HasPreset, HasText: boolean;
      const Title: string; Blank: boolean = false): TJSONObject;
    // The state of session Id; {revision, unchanged: true} when Since is its
    // revision (Since < 0: always the state).
    function State(const Id: string; Since: int64): TJSONObject;
    function Score(const Id: string; Version: integer): TJSONObject;
    // Typed Text as the next version after Version (0: current), as app.text.
    function AddText(const Id: string; Version: integer; const Text: string): TJSONObject;
    // Ops (neuralsynthedit) applied to Version (0: current) as app.edit: a new version of Origin,
    // or with DryRun or a result with problems {ok, problems, outline, notes, labels, text}.
    function Edit(const Id: string; Version: integer; Ops: TJSONArray; const EditLabel: string;
      DryRun: boolean; const Origin: string = 'edit'): TJSONObject;
    function Undo(const Id: string): TJSONObject;
    function Redo(const Id: string): TJSONObject;
    function SetCurrent(RequestObject: TJSONObject; Version: integer): TJSONObject;
    function UpdateVersion(const Id: string; Version: integer; HasLabel: boolean;
      const NewLabel: string; HasStar, Starred: boolean): TJSONObject;
    function CleanUpHistory(RequestObject: TJSONObject): TJSONObject;
    // app.add_note: a listening note pinned at moment Seconds of Version (0: current); the state and "note" (its id).
    // A RequestId ('': none) that already pinned a note only changes that note's words.
    function AddNote(const Id: string; Version: integer; Seconds: double; const Text, RequestId: string): TJSONObject;
    // app.update_note: the note's words and / or status ("open", "resolved"), or the note deleted; the state.
    function UpdateNote(const Id, NoteId: string; HasText: boolean; const Text: string;
      HasStatus: boolean; const Status: string; IsDelete: boolean): TJSONObject;
    // Preview a prompt or save its hand-off in request.json. A prompt_key must match before saving.
    function Ask(RequestObject: TJSONObject): TJSONObject;
    // app.last_handoff: the session's last hand-off as Ask gave it, or JSON null.
    function LastHandoff(const Id: string): TJSONData;
    // app.paste_reply: an assistant's Reply as a proposal for the last hand-off; the state and "proposal".
    function PasteReply(RequestObject: TJSONObject): TJSONObject;
    // agent.decide: keep a proposal (its version becomes current) or discard it; the state.
    function DecideProposal(RequestObject: TJSONObject; Keep: boolean): TJSONObject;
    // The sessions, newest first (at most csSynthStudioListedSessions).
    function ListJSON(): TJSONArray;
    function LibraryJSON(ARequest: TFPHTTPConnectionRequest): TJSONObject;
    function UpdateProject(RequestObject: TJSONObject): TJSONObject;
    function DuplicateProject(RequestObject: TJSONObject): TJSONObject;
    procedure SendMaster(ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse);
    // What app.make_variations varies: version Version (0: current), or with HasBatch candidate Letter of
    // Batch ("more like this"); (text, root, base, first, chain) as VariationBatches.start takes them.
    function VariationSource(const Id: string; Version: integer; const Batch, Letter: string;
      HasBatch, HasLetter: boolean): TJSONObject;
    { VariationBatches.start's files: the next batch with the candidates Found of Source as <letter>.json
      and batch.json "running"; the batch before it, if still running, is marked stopped. Its document. }
    function AddBatch(const Id: string; Source: TJSONObject; Shuffle: integer;
      const Found: TSynthVariations; MadeSeconds: double): TJSONObject;
    // A batch's document (VariationBatches.read): 404 session_unknown, 400 batch_invalid, 404 batch_unknown.
    function ReadBatch(const Id, Batch: string): TJSONObject;
    // The session's batches, newest first (VariationBatches.batches).
    function ListBatches(const Id: string): TJSONArray;
    // The score text of candidate Letter of Batch (VariationBatches.text).
    function CandidateText(const Id, Batch, Letter: string): string;
    // Merges Change into batch.json: "items" (letter: fields), "timing" fields and, while the batch is
    // running, "state" and "progress".
    procedure ChangeBatch(const Id, Batch: string; Change: TJSONObject);
    { app.keep_variation: candidate Letter as the next version (origin variation, parent the version
      varied) and the current one, marked kept in batch.json; kept before: that version made current. The state. }
    function KeepVariation(const Id, Batch, Letter: string): TJSONObject;
    // The text of Version (0: current) of session Id and its number.
    function RenderSource(const Id: string; Version: integer;
      out Number: integer): string; overload;
    // The same and the session's title.
    function RenderSource(const Id: string; Version: integer;
      out Number: integer; out Title: string): string; overload;
    // checks/<Key>.<Extension> of session Id (checks.py check_path); Id and Key checked by the caller.
    function CheckFileName(const Id, Key, Extension: string): string;
    // exports/<Name> of session Id (the original's exports folder); Id and Name checked by the caller.
    function ExportFileName(const Id, Name: string): string;
    // cleanup.disk_use: bytes of the files there now, of session Id by kind and of every session (Outputs: the renders).
    function DiskJSON(const Id: string; Outputs: TWebUIOutputStore): TJSONObject;
    { cleanup.clean_session as asked for, extended (API.md "Clean-up"): the list (IsDryRun), or what it names
      removed when Plan is its fingerprint. Extra: render keys kept besides; BusyIds: render outputs in use. }
    function CleanUp(const Id: string; Outputs: TWebUIOutputStore; const Extra, BusyIds: TStringArray;
      IsDryRun: boolean; const Plan: string): TJSONObject;
    property SessionsDir: string read FSessionsDir;
  end;

  // Renders one version: the WAV at the score's level (-28 LUFS, as POST
  // /api/synth) and the companion "listen", the same at the listening level.
  // Tracks whose stems are kept are mixed, not rendered (app._render_whole).
  // Coded by Claude (AI).
  TWebUISynthStudioRenderJob = class(TWebUISynthJob)
  private
    FStartTick: QWord;
    FStems: TSynthScoreStems;
  protected
    procedure PrepareScoreOptions(var Options: TSynthRenderOptions); override;
    procedure ScoreWritten(const Channels: TSynthChannels;
      const Render: TSynthRender; Info: TJSONObject); override;
    procedure Execute(); override;
  public
    // Settings carry session, version and render_key besides POST /api/synth's;
    // AKeys: SynthTrackKeys of the score; AStems is not owned.
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const AScore: TSynthScore; const AScoreText: string; AStepDelayMs: integer;
      AStems: TSynthStemCache; const AKeys: TSynthTrackKeys; const AShownTitle: string = '');
    destructor Destroy; override;
    property OutputId;
  end;

  // A listening mix of a kept render without the muted tracks (app._render_mix):
  // the other tracks' kept stems summed at the whole piece's gain and length,
  // written beside the render as <id>.<Extension>. On the lane it also renders
  // the stems that are not kept.
  // Coded by Claude (AI).
  TWebUISynthStudioMixJob = class(TWebUIJob)
  private
    FOutputs: TWebUIOutputStore;
    FStems: TSynthScoreStems;
    FOutputId, FExtension: string;
    FScore: TSynthScore;
    FIsMuted: array of boolean;
    FWhole: TSynthMixFacts;
    FMayRender: boolean;
    function MixedStem(TrackPos: integer; out Stem: TSynthTrackStem): boolean;
    function RenderProgress(const Progress: TSynthRenderProgress): boolean;
  protected
    procedure Execute(); override;
  public
    // Muted: the track names left out; Whole: the kept render's mix_gain and samples.
    constructor Create(AOutputs: TWebUIOutputStore; AStems: TSynthStemCache;
      const AOutputId, AExtension: string; const AScore: TSynthScore;
      const AKeys: TSynthTrackKeys; const Muted: TStringArray; const AWhole: TSynthMixFacts);
    destructor Destroy; override;
    // The mix from kept stems only, written and published: false when a stem is not kept.
    function MixKept(): boolean;
    property OutputId: string read FOutputId;
    property Extension: string read FExtension;
  end;

  { The check of one version (app.check, checks.py Checker._run): the report with the advice's edits
    and the spectrogram, kept as the session's checks/<render key>.json and .spectrogram. Kept
    stems are measured, not rendered again. }
  // Coded by Claude (AI).
  TWebUISynthStudioCheckJob = class(TWebUIJob)
  private
    FStems: TSynthScoreStems;
    FScore: TSynthScore;
    FKey, FDocFile, FLevelsFile: string;
    function CheckProgress(const Progress: TSynthRenderProgress): boolean;
  protected
    procedure Execute(); override;
  public
    // AKey: the version's render key; ADocFile, ALevelsFile: where the check is kept; AShownTitle: '' for the score's title.
    constructor Create(AStems: TSynthStemCache; const AScore: TSynthScore;
      const AKeys: TSynthTrackKeys; const AKey, ADocFile, ALevelsFile: string; const AShownTitle: string = '');
    destructor Destroy; override;
    property Key: string read FKey;
  end;

  { A batch of variations under way (VariationBatches' worker): Step counts the candidates' renders,
    then their checks; Job is the task in the lane (one reference held), nil between tasks. }
  // Coded by Claude (AI).
  TWebUISynthVariationRun = class(TObject)
  public
    SessionId, Batch: string;
    Root: integer;
    Letters, Texts, Keys, Statuses: TStringArray;
    Step: integer;
    Job: TWebUIJob;
    StartTick, CheckStartTick, TaskStartTick: QWord;
    MadeSeconds: double;
    destructor Destroy; override;
  end;

  TSynthPreviewAction = (spaReport, spaTrim, spaLimit, spaClear);

  // The studio routes over a session store and the output store (neither owned).
  // Coded by Claude (AI).
  TWebUISynthStudioFeature = class(TWebUIFeature)
  private
    FSessions: TWebUISynthSessionStore;
    FOutputs: TWebUIOutputStore;
    FRenderLock: TCriticalSection;
    FPreviewLimitBytes: int64;
    FPreviewReaders: TStringList;   // one output id per HTTP stream or export
    FPreviewUses: TStringList;      // output id=last use in ms since the epoch
    FPreviewTrimPending: boolean;
    FNewestPreviewId, FNewestMix: string;
    FKeyJobs: TWebUIHeldJobs;       // render key -> render job
    FSessionJobs: TWebUIHeldJobs;   // session id -> its newest render job
    FRenderIds: TStringList;        // render key=output id of a finished render
    FJobSessions: TStringList;      // job id=",<session id>,...": sessions waiting on it
    FIsRenderListRead: boolean;
    FStems: TSynthStemCache;        // every track's stem of recent renders (owned)
    FMixing: TStringList;           // mix keys of listening mixes being made on a request thread
    FCheckJobs: TWebUIHeldJobs;     // "<session id>/<render key>" -> its check job
    FSessionChecks: TStringList;    // session id=render key of its newest check wish
    FFfmpeg: TWebUIFfmpeg;          // not owned; nil: no MP3
    FExportLock: TCriticalSection;  // one export made at a time (the original's render lock)
    FVariationRuns: TStringList;    // session id -> its batch under way (TWebUISynthVariationRun, owned)
    procedure HandleGet(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandlePost(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure KeyJobReleased(const Key: string; Job: TWebUIJob);
    // Newest request wins: SessionId no longer waits on its older render (not
    // Job); a render no session waits on is dropped if it has not started.
    procedure LeaveOlderRender(const SessionId: string; Job: TWebUIJob);
    // SessionId waits on Job (its newest render).
    procedure JoinRender(const SessionId: string; Job: TWebUIJob);
    // The kept render of Key with its listening WAV, or nil. Caller holds FRenderLock.
    function FindRender(const Key: string): TJSONObject;
    function Render(RequestObject: TJSONObject): TJSONObject;
    function SaveTake(RequestObject: TJSONObject): TJSONObject;
    function ChangeTrash(const Action: string; RequestObject: TJSONObject): TJSONObject;
    procedure CheckProjectIdle(const Id: string);
    function PurgeTrash(RequestObject: TJSONObject): TJSONObject;
    { The listening mix Listening of the kept render Item without the Muted tracks. Caller holds
      FRenderLock. nil when its file is there, when another request is making it (IsBeingMixed), or with
      Pending, a mix for the caller to make outside the lock (MixKey in FMixing); else its task. }
    function MutedMixJob(Item: TJSONObject; const Score: TSynthScore; const Text: string;
      const Muted: TStringArray; const Listening: string; out Pending: TWebUISynthStudioMixJob;
      out IsBeingMixed: boolean): TWebUIJob;
    // Pending.MixKept outside FRenderLock, then MixKey out of FMixing; a mix that needs a stem no
    // longer kept goes to the compute lane. MixSeconds: how long it took (-1 when sent to the lane).
    procedure MakeMutedMix(Pending: TWebUISynthStudioMixJob; out MixSeconds: double);
    // Cut a listening WAV once, from Source to Extension. Caller holds FRenderLock.
    procedure CutListeningSection(Item: TJSONObject; FirstSample, SampleCount: Int64;
      const Source, Extension: string);
    // Newest request wins: the session's queued check of another render key is dropped. Caller holds FRenderLock.
    procedure DropOlderCheck(const SessionId, Key: string);
    // POST check: the kept check of a version, or the task making it (app.check).
    function Check(RequestObject: TJSONObject): TJSONObject;
    // POST check/apply: one advice of a kept check as the next version (app.apply_check).
    function ApplyCheck(RequestObject: TJSONObject): TJSONObject;
    // GET spectrogram: the kept check's spectrogram as levels 0-255.
    function SpectrogramJSON(const SessionId, Key: string): TJSONObject;
    // POST export: a version as its score file, its MIDI file or its audio in the session's exports (app.export).
    function ExportFile(RequestObject: TJSONObject): TJSONObject;
    // GET download: a file of the session's exports, saved by the browser.
    procedure SendExport(ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse);
    function IsStopping(): boolean;
    // POST variations (app.make_variations): a batch written, its first task in the compute lane.
    function StartVariations(RequestObject: TJSONObject): TJSONObject;
    // The batch's next task (renders first, then checks), or its end. Caller holds FRenderLock.
    procedure AdvanceRun(Run: TWebUISynthVariationRun);
    // OnEnded of every studio render, mix and batch check. Trims previews and advances a waiting batch.
    procedure VariationTaskEnded(Job: TWebUIJob);
    // Newest batch wins: the session's batch under way goes no further, its waiting task dropped.
    // Caller holds FRenderLock.
    procedure StopRun(const SessionId: string);
    // A batch's state written (State: done or stopped, with Progress) and Run freed. Caller holds FRenderLock.
    procedure EndRun(Run: TWebUISynthVariationRun; const State, Progress: string);
    // GET variations: a batch's document, or the list; "running" with no run in this server reads stopped.
    function VariationsJSON(const SessionId, Batch: string; HasBatch: boolean): TJSONData;
    // POST cleanup (app.clean_up): the list or the removal, no export written and no render found meanwhile.
    function CleanUpSession(RequestObject: TJSONObject): TJSONObject;
    // Caller holds FRenderLock. Renders in use by batches, mix jobs, HTTP streams and exports.
    procedure BusyRenders(out Keys, Ids: TStringArray);
    procedure PreviewFileUse(const FileName: string; IsOpen: boolean);
    procedure HandlePreviewFile(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const FileName: string);
    function PreviewStorage(Action: TSynthPreviewAction; RequestObject: TJSONObject = nil;
      const KeepId: string = ''; const KeepMix: string = ''): TJSONObject;
    procedure TrimPreviews(const KeepId: string; const KeepMix: string = '');
  public
    constructor Create(ASessions: TWebUISynthSessionStore;
      AOutputs: TWebUIOutputStore; AFfmpeg: TWebUIFfmpeg = nil);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
    // The kept stems of every render (the selftest drops them as a restart would).
    property Stems: TSynthStemCache read FStems;
  end;

var
  // Set by the program to its compile date and time: part of every render key,
  // so a rebuilt server (perhaps another engine) never serves an older render.
  SynthStudioBuildStamp: string = '';

// True for an id the store makes: YYYYMMDD-HHMMSS-xxxx (digits, lower-case hex).
function IsSynthSessionId(const Id: string): boolean;
// Reads ScoreText (and the renderer's limits): true with Score, else false
// with Problems [{place, sentence}] (the caller frees them).
function SynthStudioCheckScore(const ScoreText: string; out Score: TSynthScore;
  out Problems: TJSONArray): boolean;
// The render cache key of a score's text: 20 hex digits of the SHA-1 of its
// canonical JSON (layout aside, key order kept), the render version and options.
function SynthStudioRenderKey(const ScoreText: string): string;
// {outline, has_music, problems, render_key} of a score text, read once: outline and render_key null
// when it does not read or passes the renderer's limits.
function SynthStudioScoreFacts(const ScoreText: string): TJSONObject;
// variations.check_brief: what a variation's card shows of the kept check Doc (key, verdict, level,
// headline, the spectrogram's facts as "image", the counts of fix and note findings).
function SynthStudioCheckBrief(Doc: TJSONObject): TJSONObject;
// app.one_line: the first clause of Description (to ':' or a sentence end),
// cut at a comma to at most csSynthStudioOneLineChars characters.
function SynthStudioOneLine(const Description: string): string;

implementation

uses
  Math, jsonparser, sha1, base64, LazUTF8, neuralchathttp, neuralaudio, neuralsynththeory,
  neuralsynthcatalogue, neuralsynthedit, neuralsynthcheck, neuralsynthexports, neuralsynthmidi, neuralthread,
  uwebuisettings;

const
  csVersionsFolder = 'versions';
  csMastersFolder = 'masters';
  csSessionFile = 'session.json';
  csNotesFile = 'notes.json';
  csRequestFile = 'request.json';
  csProposalsFile = 'proposals.json';
  csInboxFolder = 'inbox';
  csListenExtension = 'listen.wav';
  csPreviewLimitFile = 'preview-limit-bytes';
  csExportsFolder = 'exports';
  csVariationsFolder = 'variations';
  csBatchFile = 'batch.json';
  csWavHeaderBytes = 44;

{ helpers }

function IsPlainDir(const DirName: string): boolean; forward;
function ReadRegularText(const FileName: string; MaxBytes: integer): string; forward;
function IsMasterFile(const FileName: string; Info: TJSONObject; Samples: Int64 = -1): boolean; forward;

// Remove only a stale regular temporary file. Never open a pre-existing link or pipe for writing.
function PrepareTempFile(const FileName: string): boolean;
{$IFDEF UNIX}
var
  Info: Stat;
begin
  Info := Default(Stat);
  if FpLStat(FileName, Info) <> 0 then Exit(FpGetErrno = ESysENOENT);
  Result := FpS_ISREG(Info.st_mode) and DeleteFile(FileName);
end;
{$ELSE}
begin
  Result := (FileGetAttr(FileName) = -1) or (IsRegularFile(FileName) and DeleteFile(FileName));
end;
{$ENDIF}

function IsSynthSessionId(const Id: string): boolean;
const
  csShape = '99999999-999999-xxxx';
var
  CharPos: integer;
begin
  Result := Length(Id) = Length(csShape);
  if not Result then exit;
  for CharPos := 1 to Length(csShape) do
    case csShape[CharPos] of
      '9': if not (Id[CharPos] in ['0'..'9']) then Exit(false);
      '-': if Id[CharPos] <> '-' then Exit(false);
      'x': if not (Id[CharPos] in ['0'..'9', 'a'..'f']) then Exit(false);
    end;
end;

function IsLowerHex(const Key: string; Digits: integer): boolean;
var
  CharPos: integer;
begin
  Result := Length(Key) = Digits;
  for CharPos := 1 to Length(Key) do
    if not (Key[CharPos] in ['0'..'9', 'a'..'f']) then Exit(false);
end;

function IsRenderKeyText(const Key: string): boolean;
begin
  Result := IsLowerHex(Key, 20);
end;

function Refused(Status: integer; const Code, Text: string;
  Problems: TJSONArray = nil): ESynthStudioRefused;
begin
  Result := ESynthStudioRefused.CreateRefusal(Status, Code, Text, Problems);
end;

function NormalText(const Text: string): string;
begin
  Result := StringReplace(StringReplace(Text, #13#10, #10, [rfReplaceAll]), #13,
    #10, [rfReplaceAll]);
end;

function NowText(): string;
begin
  Result := FormatDateTime('yyyy"-"mm"-"dd"T"hh":"nn":"ss', Now);
end;

// The characters (code points) of UTF-8 Text.
function CharCount(const Text: string): integer;
var
  CharPos: integer;
begin
  Result := 0;
  for CharPos := 1 to Length(Text) do
    if (Ord(Text[CharPos]) and $C0) <> $80 then Inc(Result);
end;

// Python's " ".join(Text.split()): runs of whitespace as one space, none at the ends.
function CollapsedSpaces(const Text: string): string;
var
  CharPos, SpaceBytes: integer;
  IsInSpace: boolean;
begin
  Result := '';
  IsInSpace := true;
  CharPos := 1;
  while CharPos <= Length(Text) do
  begin
    SpaceBytes := SynthSpaceAt(Text, CharPos);
    if SpaceBytes > 0 then
    begin
      IsInSpace := true;
      Inc(CharPos, SpaceBytes);
      continue;
    end;
    if IsInSpace and (Result <> '') then Result := Result + ' ';
    IsInSpace := false;
    Result := Result + Text[CharPos];
    Inc(CharPos);
  end;
end;

function StudioLabel(const Text, Name: string): string;
begin
  Result := CollapsedSpaces(Text);
  if (Result = '') or (CharCount(Result) > csSynthStudioLabelMaxChars) then
    raise Refused(400, Name + '_invalid', Format('Choose a non-empty %s of at most %d characters.',
      [Name, csSynthStudioLabelMaxChars]));
end;

function SynthStudioOneLine(const Description: string): string;
var
  CutPos, CharPos, ByteCount: integer;
begin
  Result := Description;
  CutPos := Pos(':', Result);
  for CharPos := 1 to Length(Result) - 1 do
    if (Result[CharPos] = '.') and (SynthSpaceAt(Result, CharPos + 1) > 0) then
    begin
      if (CutPos = 0) or (CharPos < CutPos) then CutPos := CharPos;
      break;
    end;
  if CutPos > 0 then Result := Copy(Result, 1, CutPos - 1);
  Result := Trim(Result);
  while (Result <> '') and (Result[Length(Result)] = '.') do
    SetLength(Result, Length(Result) - 1);
  if CharCount(Result) <= csSynthStudioOneLineChars then exit;
  ByteCount := Length(SynthFirstChars(Result, csSynthStudioOneLineChars));
  CutPos := 0;
  for CharPos := ByteCount - 1 downto 2 do
    if Copy(Result, CharPos, 2) = ', ' then
    begin
      CutPos := CharPos;
      break;
    end;
  if CutPos > 1 then Result := Copy(Result, 1, CutPos - 1)
  else
    Result := SynthFirstChars(Result, csSynthStudioOneLineChars - 1) + #$E2#$80#$A6;
end;

function SynthStudioCheckScore(const ScoreText: string; out Score: TSynthScore;
  out Problems: TJSONArray): boolean;
begin
  Problems := SynthScoreTextProblems(ScoreText, Score);
  Result := Problems = nil;
end;

function StudioFingerprint(const Text: string): string;
begin
  Result := Copy(LowerCase(SHA1Print(SHA1String(Text))), 1, 20);
end;

// The key of a score's canonical JSON text (the renderer's version, build and options added).
function RenderKeyOf(const Canonical: string): string;
var
  Keyed: string;
begin
  Keyed := '{"score": ' + Canonical + ', "renderer": ' +
    IntToStr(csSynthStudioRenderVersion) + ', "build": "' +
    StringToJSONString(SynthStudioBuildStamp) + '", "options": {"check": true}}';
  Result := StudioFingerprint(Keyed);
end;

function SynthStudioRenderKey(const ScoreText: string): string;
var
  Data: TJSONData;
  Canonical: string;
begin
  try
    Data := SynthParseScoreJSON(ScoreText);
    try
      Canonical := SynthCompactJSONText(Data);
    finally
      Data.Free;
    end;
  except
    // A text that is not JSON (never rendered): the text itself.
    on ESynthScoreProblems do Canonical := ScoreText;
  end;
  Result := RenderKeyOf(Canonical);
end;

function SynthStudioScoreFacts(const ScoreText: string): TJSONObject;
var
  Data: TJSONData;
  Score: TSynthScore;
  Outline: TSynthScoreOutline;
  Problems: TJSONArray;
  LimitText: string;
begin
  Data := nil;
  Problems := nil;
  Score := Default(TSynthScore);
  try
    try
      Data := SynthParseScoreJSON(ScoreText, 'score');
      Score := SynthReadScoreData(Data, 'score');
    except
      on E: ESynthScoreProblems do Problems := SynthProblemsJSON(E);
    end;
    if Problems = nil then
    begin
      LimitText := SynthRenderLimitProblem(Score);
      if LimitText <> '' then Problems := TJSONArray.Create([SynthProblemJSON('score', LimitText)]);
    end;
    Result := TJSONObject.Create();
    if Problems = nil then
    begin
      Outline := SynthScoreOutline(Score, TJSONObject(Data));
      Result.Add('outline', SynthScoreOutlineJSON(Outline));
      Result.Add('has_music', Outline.HasMusic);
      Result.Add('problems', TJSONArray.Create());
      Result.Add('render_key', RenderKeyOf(SynthCompactJSONText(Data)));
    end
    else
    begin
      Result.Add('outline', TJSONNull.Create());
      Result.Add('problems', Problems);
      Result.Add('render_key', TJSONNull.Create());
    end;
  finally
    Data.Free;
  end;
end;

// The whole number Node of field Name (nil: Default); 400 <Name>_invalid.
function WholeNumberOf(Node: TJSONData; const Name: string;
  Default: integer): integer;
var
  Number: double;
begin
  if (Node = nil) or (Node.JSONType = jtNull) then Exit(Default);
  if Node.JSONType <> jtNumber then
    raise Refused(400, Name + '_invalid', Format('"%s" must be a whole number,' +
      ' not %s.', [Name, WebUIJSONTypeWords(Node)]));
  Number := Node.AsFloat;
  if IsNan(Number) or IsInfinite(Number) or (Frac(Number) <> 0) or
    (Number < 1) or (Number > MaxInt) then
    raise Refused(400, Name + '_invalid', Format('"%s" must be a whole number' +
      ' from 1; got %s.', [Name, SynthNumberText(Number)]));
  Result := Trunc(Number);
end;

function BooleanOf(RequestObject: TJSONObject; const Name: string; AllowNull: boolean = true): boolean;
var
  Node: TJSONData;
begin
  if AllowNull then Node := FindRequestValue(RequestObject, Name)
  else Node := RequestObject.Find(Name);
  if (Node <> nil) and (Node.JSONType <> jtBoolean) then
    raise Refused(400, Name + '_invalid', Format('"%s" must be true or false, not %s.',
      [Name, WebUIJSONTypeWords(Node)]));
  Result := (Node <> nil) and Node.AsBoolean;
end;

// The text field Name of RequestObject. By default null counts as absent.
function TextOf(RequestObject: TJSONObject; const Name: string;
  out IsGiven: boolean; AllowNull: boolean = true): string;
var
  Node: TJSONData;
begin
  Result := '';
  if AllowNull then Node := FindRequestValue(RequestObject, Name)
  else Node := RequestObject.Find(Name);
  IsGiven := Node <> nil;
  if not IsGiven then exit;
  if Node.JSONType <> jtString then
    raise Refused(400, Name + '_invalid', Format('"%s" must be text, not %s.',
      [Name, WebUIJSONTypeWords(Node)]));
  Result := Node.AsString;
end;

function RequiredTextOf(RequestObject: TJSONObject; const Name: string): string;
var
  IsGiven: boolean;
begin
  Result := TextOf(RequestObject, Name, IsGiven);
  if not IsGiven then
    raise Refused(400, Name + '_missing', Format('The request has no "%s".' +
      ' Send it as text.', [Name]));
end;

// The version number Node holds (current, parent, a redo entry); 0 for null or absent.
function VersionNumberOf(Node: TJSONData): integer;
begin
  if (Node = nil) or (Node.JSONType <> jtNumber) then Result := 0
  else Result := Node.AsInteger;
end;

// The JSON of a version number: null for 0.
function VersionNumberJSON(Value: integer): TJSONData;
begin
  if Value = 0 then Result := TJSONNull.Create() else Result := TJSONIntegerNumber.Create(Value);
end;

{ ESynthStudioRefused }

constructor ESynthStudioRefused.CreateRefusal(AStatus: integer;
  const ACode, AText: string; AProblems: TJSONArray);
begin
  inherited Create(AText);
  Status := AStatus;
  Code := ACode;
  Problems := AProblems;
end;

destructor ESynthStudioRefused.Destroy;
begin
  Problems.Free;
  inherited Destroy;
end;

{ TWebUISynthSessionStore }

constructor TWebUISynthSessionStore.Create(const ASessionsDir: string);
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FReaders := TStringList.Create;
  FSessionsDir := IncludeTrailingPathDelimiter(ExpandFileName(ASessionsDir));
  FFacts := TStringList.Create;
  FFacts.OwnsObjects := true;
end;

destructor TWebUISynthSessionStore.Destroy;
begin
  FFacts.Free;
  FReaders.Free;
  FLock.Free;
  inherited Destroy;
end;

function TWebUISynthSessionStore.SessionDir(const Id: string): string;
begin
  Result := FSessionsDir + Id + DirectorySeparator;
end;

function TWebUISynthSessionStore.CheckFileName(const Id, Key, Extension: string): string;
begin
  Result := SessionDir(Id) + 'checks' + DirectorySeparator + Key + '.' + Extension;
end;

function TWebUISynthSessionStore.ExportFileName(const Id, Name: string): string;
begin
  Result := SessionDir(Id) + csExportsFolder + DirectorySeparator + Name;
end;

function TWebUISynthSessionStore.VersionFileName(const Id: string;
  Number: integer): string;
begin
  Result := SessionDir(Id) + csVersionsFolder + DirectorySeparator +
    Format('v%.4d.json', [Number]);
end;

function TWebUISynthSessionStore.NewSessionId(): string;
var
  Stem: string;
begin
  // Not random: the compute lane owns RandSeed. The id is no secret.
  Stem := FormatDateTime('yyyymmdd"-"hhnnss', Now) + '-';
  repeat
    Inc(FIdCount);
    Result := Stem + LowerCase(IntToHex((QWord(GetTickCount64 and $FFFF) +
      QWord(FIdCount and $FFFF) * 40503) and $FFFF, 4));
  until not DirectoryExists(SessionDir(Result));
end;

// True for a whole number 1..MaxInt as fpjson reads a written integer.
function IsVersionNumberNode(Node: TJSONData): boolean;
begin
  Result := ((Node is TJSONIntegerNumber) or (Node is TJSONInt64Number)) and
    (Node.AsInt64 >= 1) and (Node.AsInt64 <= MaxInt);
end;

function IsMasterInfo(Info: TJSONObject): boolean;
begin
  Result := IsVersionNumberNode(Info.Find('samples')) and
    (Info.Get('samples', 0) <= (High(longword) - 36) div 4) and
    IsVersionNumberNode(Info.Find('channels')) and (Info.Get('channels', 0) in [1, 2]);
end;

function IsLibraryData(Data: TJSONObject; Numbers: TStringList): boolean;
var
  Takes, Collections: TJSONData;
  ItemPos, VersionPos: integer;
  Take, Entry: TJSONObject;
  TakenIds: TStringList;
begin
  Result := false;
  if (Data.Find('favorite') <> nil) and not (Data.Find('favorite') is TJSONBoolean) then exit;
  if (Data.Find('trashed') <> nil) and not (Data.Find('trashed') is TJSONBoolean) then exit;
  Collections := Data.Find('collections');
  if Collections <> nil then
  begin
    if not (Collections is TJSONArray) then exit;
    for ItemPos := 0 to Collections.Count - 1 do
      if not (Collections.Items[ItemPos] is TJSONString) then exit;
  end;
  Takes := Data.Find('takes');
  if Takes = nil then Exit(Data.Find('last_take') = nil);
  if not (Takes is TJSONArray) or not IsVersionNumberNode(Data.Find('last_take')) then exit;
  TakenIds := TStringList.Create;
  try
    TakenIds.Sorted := true;
    for ItemPos := 0 to Takes.Count - 1 do
    begin
      if not (Takes.Items[ItemPos] is TJSONObject) then exit;
      Take := TJSONObject(Takes.Items[ItemPos]);
      if (Take.Find('trashed') <> nil) and not (Take.Find('trashed') is TJSONBoolean) then exit;
      if not IsVersionNumberNode(Take.Find('id')) or (Take.Get('id', 0) > Data.Get('last_take', 0)) or
        (TakenIds.IndexOf(Take.Find('id').AsString) >= 0) or
        not IsVersionNumberNode(Take.Find('version')) or not (Take.Find('title') is TJSONString) or
        not (Take.Find('created') is TJSONString) or not (Take.Find('key') is TJSONString) or
        not IsRenderKeyText(Take.Get('key', '')) or
        not IsMasterInfo(Take) then exit;
      TakenIds.Add(Take.Find('id').AsString);
      VersionPos := Numbers.IndexOf(Take.Find('version').AsString);
      if VersionPos < 0 then exit;
      Entry := TJSONObject(Numbers.Objects[VersionPos]);
      if Entry.Get('draft', false) or not (Entry.Find('kept') is TJSONBoolean) or not Entry.Get('kept', false) then exit;
    end;
  finally
    TakenIds.Free;
  end;
  Result := true;
end;

// True when Data has session.json's fields with their types, current and every
// parent naming a listed version (a hand-edited file may not).
function IsSessionData(Data: TJSONData; const Id: string; out LastVersion: integer): boolean;
var
  Top, Entry: TJSONObject;
  Versions, Redo: TJSONArray;
  Numbers: TStringList;
  ItemPos: integer;
  Node: TJSONData;

  function IsListed(Node: TJSONData): boolean;
  begin
    Result := IsVersionNumberNode(Node) and (Numbers.IndexOf(Node.AsString) >= 0);
  end;

begin
  Result := false;
  if not (Data is TJSONObject) then exit;
  Top := TJSONObject(Data);
  if not (Top.Find('id') is TJSONString) or (Top.Get('id', '') <> Id) or
    not (Top.Find('title') is TJSONString) or
    not (Top.Find('versions') is TJSONArray) then exit;
  Node := Top.Find('preset');
  if not ((Node = nil) or (Node.JSONType in [jtNull, jtString])) then exit;
  Node := Top.Find('revision');
  if (Node <> nil) and not (IsVersionNumberNode(Node) or
    ((Node.JSONType = jtNumber) and (Node.AsFloat = 0))) then exit;
  Node := Top.Find('redo');
  if (Node <> nil) and not (Node is TJSONArray) then exit;
  Node := Top.Find('last_version');
  if (Node <> nil) and not IsVersionNumberNode(Node) then exit;
  LastVersion := VersionNumberOf(Node);
  Versions := Top.Arrays['versions'];
  Numbers := TStringList.Create;
  try
    Numbers.Sorted := true;
    for ItemPos := 0 to Versions.Count - 1 do
    begin
      if not (Versions.Items[ItemPos] is TJSONObject) then exit;
      Entry := Versions.Objects[ItemPos];
      if not IsVersionNumberNode(Entry.Find('number')) or
        not (Entry.Find('origin') is TJSONString) or
        not (Entry.Find('label') is TJSONString) or
        not (Entry.Find('created') is TJSONString) or
        not (Entry.Find('starred') is TJSONBoolean) then exit;
      if IsListed(Entry.Find('number')) then exit;
      Node := Entry.Find('draft');
      if (Node <> nil) and not (Node is TJSONBoolean) then exit;
      if Entry.Get('draft', false) and not (Entry.Find('text') is TJSONString) then exit;
      Node := Entry.Find('parent');
      if (Node = nil) or not ((Node.JSONType = jtNull) or IsListed(Node)) then exit;
      Numbers.AddObject(Entry.Find('number').AsString, Entry);
      LastVersion := Max(LastVersion, Entry.Get('number', 0));
    end;
    if not IsLibraryData(Top, Numbers) then exit;
    Node := Top.Find('current');
    if (Node = nil) or not ((Node.JSONType = jtNull) or IsListed(Node)) then exit;
    Redo := TJSONArray(Top.Find('redo'));
    if Redo <> nil then
      for ItemPos := 0 to Redo.Count - 1 do
        if not IsVersionNumberNode(Redo.Items[ItemPos]) then exit;
  finally
    Numbers.Free;
  end;
  Result := true;
end;

function TWebUISynthSessionStore.ReadSession(const Id: string; IncludeTrash: boolean): TJSONObject;
var
  Data: TJSONData;
  Sentence: string;
  LastVersion: integer;
begin
  Sentence := Format('There is no studio session "%s". Pick one from the list' +
    ' of sessions, or start one from a template.',
    [WebUIOneLineStart(Id, csSynthStudioQuotedBytes)]);
  if not IsSynthSessionId(Id) or not IsPlainDir(FSessionsDir) or not IsPlainDir(SessionDir(Id)) or
    not IsRegularFile(SessionDir(Id) + csSessionFile) then
    raise Refused(404, 'session_unknown', Sentence);
  try
    Data := ReadJSONFile(SessionDir(Id) + csSessionFile);
  except
    raise Refused(500, 'session_unreadable', Format('The file %s could not be' +
      ' read. The session cannot be opened; start another.', [SessionDir(Id) +
      csSessionFile]));
  end;
  if not IsSessionData(Data, Id, LastVersion) then
  begin
    Data.Free;
    raise Refused(500, 'session_unreadable', Format('The file %s is not a' +
      ' session this program wrote. The session cannot be opened; start' +
      ' another.', [SessionDir(Id) + csSessionFile]));
  end;
  Result := TJSONObject(Data);
  if not IncludeTrash and Result.Get('trashed', false) then
  begin
    Result.Free;
    raise Refused(404, 'session_unknown', 'This project is in Trash. Restore it in the Library to open it.');
  end;
  if LastVersion > 0 then Result.Integers['last_version'] := LastVersion;
  if not (Result.Find('redo') is TJSONArray) then
  begin
    Result.Delete('redo');
    Result.Add('redo', TJSONArray.Create());
  end;
  while Result.Arrays['redo'].Count > csSynthStudioUndoLimit do Result.Arrays['redo'].Delete(0);
end;

// A check or export may have waited for its lock while another request moved the project to Trash.
procedure TWebUISynthSessionStore.CheckActive(const Id: string);
begin
  FLock.Enter;
  try
    ReadSession(Id).Free;
  finally
    FLock.Leave;
  end;
end;

function SessionWriteFailure(const FileName: string): ESynthStudioRefused;
begin
  Result := Refused(500, 'session_not_saved', Format('The file %s could not be' +
    ' written. Check that the data folder is writable, then try again.', [FileName]));
end;

function TWebUISynthSessionStore.StageSession(Data: TJSONObject): string;
var
  Revision: int64;
begin
  Revision := Data.Get('revision', int64(0));
  Data.Delete('revision');
  Data.Add('revision', TJSONInt64Number.Create(Revision + 1));
  Data.Strings['updated'] := NowText();
  Result := SessionDir(Data.Get('id', '')) + csSessionFile;
  if not PrepareTempFile(Result + '.tmp') then raise SessionWriteFailure(Result);
  try
    SaveTextFile(Result + '.tmp', Data.FormatJSON() + LineEnding);
  except
    DeleteFile(Result + '.tmp');
    raise SessionWriteFailure(Result);
  end;
end;

procedure CommitSession(const FileName: string);
begin
  if ReplaceFileWith(FileName + '.tmp', FileName) then exit;
  DeleteFile(FileName + '.tmp');
  raise SessionWriteFailure(FileName);
end;

procedure TWebUISynthSessionStore.SaveSession(Data: TJSONObject);
begin
  CommitSession(StageSession(Data));
end;

function TWebUISynthSessionStore.VersionEntry(Data: TJSONObject;
  Number: integer): TJSONObject;
var
  Versions: TJSONArray;
  VersionPos: integer;
begin
  Versions := Data.Arrays['versions'];
  for VersionPos := 0 to Versions.Count - 1 do
    if (Versions.Items[VersionPos] is TJSONObject) and
      (Versions.Objects[VersionPos].Get('number', 0) = Number) then
      Exit(Versions.Objects[VersionPos]);
  raise Refused(404, 'version_unknown', Format('Session %s has no version %d.' +
    ' Pick one from the list of versions.', [Data.Get('id', ''), Number]));
end;

function TWebUISynthSessionStore.VersionText(Data: TJSONObject;
  Number: integer): string;
var
  Entry: TJSONObject;
  FileName: string;
begin
  Entry := VersionEntry(Data, Number);
  if Entry.Get('draft', false) then Exit(Entry.Get('text', ''));
  FileName := VersionFileName(Data.Get('id', ''), Number);
  try
    if not IsPlainDir(ExtractFileDir(FileName)) or not IsRegularFile(FileName) then
      raise EReadError.Create('Missing score file.');
    Result := ReadRegularText(FileName, csSynthMaxScoreBytes);
  except
    raise Refused(500, 'version_unreadable', Format('The file %s could not be' +
      ' read. Pick another version.', [FileName]));
  end;
end;

procedure TWebUISynthSessionStore.KeepVersion(Data: TJSONObject; Number: integer; SaveNow: boolean);
var
  FileName: string;
  Entry: TJSONObject;
  IsWritten: boolean;
begin
  Entry := VersionEntry(Data, Number);
  if not Entry.Get('draft', false) then exit;
  FileName := VersionFileName(Data.Get('id', ''), Number);
  if not ForceDirectories(ExtractFileDir(FileName)) or not IsPlainDir(ExtractFileDir(FileName)) or
    not PrepareTempFile(FileName + '.tmp') then
    raise Refused(500, 'version_not_saved', 'Check the versions folder before saving the score.');
  try
    SaveTextFile(FileName + '.tmp', Entry.Get('text', ''));
    IsWritten := true;
  except
    IsWritten := false;
  end;
  if not IsWritten or not ReplaceFileWith(FileName + '.tmp', FileName) then
  begin
    DeleteFile(FileName + '.tmp');
    raise Refused(500, 'version_not_saved', Format('The file %s could not be' +
      ' written. Check that the data folder is writable, then try again.',
      [FileName]));
  end;
  Entry.Delete('text');
  Entry.Delete('draft');
  if SaveNow then SaveSession(Data);
end;

// Each removed version maps to its nearest surviving ancestor, or zero at the undo limit.
procedure RemoveHistory(Data, Removed: TJSONObject; CutUndo: boolean);
var
  Versions, Redo: TJSONArray;
  Entry: TJSONObject;
  VersionPos, Parent: integer;
  Key: string;
begin
  Versions := Data.Arrays['versions'];
  Redo := Data.Arrays['redo'];
  for VersionPos := 0 to Versions.Count - 1 do
  begin
    Entry := Versions.Objects[VersionPos];
    Key := Entry.Find('number').AsString;
    Parent := VersionNumberOf(Entry.Find('parent'));
    if Removed.Find(IntToStr(Parent)) <> nil then
    begin
      Parent := Removed.Get(IntToStr(Parent), 0);
      Entry.Elements['parent'] := VersionNumberJSON(Parent);
    end;
    if (Removed.Find(Key) <> nil) and not CutUndo then Removed.Integers[Key] := Parent;
  end;
  for VersionPos := Versions.Count - 1 downto 0 do
    if Removed.Find(Versions.Objects[VersionPos].Find('number').AsString) <> nil then
      Versions.Delete(VersionPos);
  for VersionPos := Redo.Count - 1 downto 0 do
    if Removed.Find(Redo.Items[VersionPos].AsString) <> nil then Redo.Delete(VersionPos);
end;

procedure TWebUISynthSessionStore.TrimDrafts(Data: TJSONObject);
var
  Versions: TJSONArray;
  Entry, Removed, Inbox, Branch: TJSONObject;
  VersionPos, Steps, Parent: integer;
  Key: string;
begin
  Versions := Data.Arrays['versions'];
  if Versions.Count <= csSynthStudioUndoLimit + 1 then exit;
  Removed := TJSONObject.Create;
  Branch := TJSONObject.Create;
  Inbox := nil;
  try
    // An edit may start at an older draft while many newer drafts belong to another branch.
    Steps := 0;
    Parent := VersionNumberOf(Data.Find('current'));
    for VersionPos := Versions.Count - 1 downto 0 do
    begin
      Entry := Versions.Objects[VersionPos];
      if Entry.Get('number', 0) <> Parent then continue;
      if Entry.Get('draft', false) then Branch.Add(Entry.Find('number').AsString, true);
      Parent := VersionNumberOf(Entry.Find('parent'));
      Inc(Steps);
      if (Steps > csSynthStudioUndoLimit) or (Parent = 0) then break;
    end;
    for VersionPos := Versions.Count - 1 downto 0 do
    begin
      Entry := Versions.Objects[VersionPos];
      if not Entry.Get('draft', false) then continue;
      Key := Entry.Find('number').AsString;
      if Branch.Find(Key) <> nil then continue;
      if Branch.Count <= csSynthStudioUndoLimit then
      begin
        Branch.Add(Key, true);
        continue;
      end;
      if Inbox = nil then
      begin
        Inbox := TJSONObject.Create;
        HistoryReferences(Data.Get('id', ''), Inbox, true);
      end;
      if (Inbox.Find(Key) <> nil) or Entry.Get('starred', false) or
        Entry.Get('renamed', false) or Entry.Get('kept', false) then
        KeepVersion(Data, Entry.Get('number', 0))
      else Removed.Add(Key, 0);
    end;
    if Removed.Count > 0 then RemoveHistory(Data, Removed, true);
  finally
    Inbox.Free;
    Branch.Free;
    Removed.Free;
  end;
end;

function TWebUISynthSessionStore.AddVersion(Data: TJSONObject; const Text,
  Origin, VersionLabel: string; Parent: integer; MakeCurrent: boolean): integer;
var
  Entry: TJSONObject;
begin
  if Parent <> 0 then VersionEntry(Data, Parent);
  Result := Data.Get('last_version', 0);
  if Result = MaxInt then raise Refused(409, 'versions_full', 'This session has used its last version number.');
  Inc(Result);
  Data.Integers['last_version'] := Result;
  Entry := TJSONObject.Create(['number', Result, 'parent', VersionNumberJSON(Parent),
    'origin', Origin, 'label', VersionLabel, 'created', NowText(),
    'starred', false, 'draft', true, 'text', NormalText(Text)]);
  Data.Arrays['versions'].Add(Entry);
  if MakeCurrent then
  begin
    Data.Delete('current');
    Data.Add('current', Result);
    Data.Delete('redo');
    Data.Add('redo', TJSONArray.Create());
  end;
  if (Origin = 'edit') or (Origin = 'check') then TrimDrafts(Data)
  else KeepVersion(Data, Result);
  SaveSession(Data);
end;

// session.can_redo: the version redo would go to is a child of the current one.
function CanRedo(Data: TJSONObject): boolean;
var
  Redo: TJSONArray;
  Versions: TJSONArray;
  VersionPos, Wanted: integer;
begin
  Result := false;
  Redo := Data.Arrays['redo'];
  if Redo.Count = 0 then exit;
  Wanted := VersionNumberOf(Redo.Items[Redo.Count - 1]);
  Versions := Data.Arrays['versions'];
  for VersionPos := 0 to Versions.Count - 1 do
    if (Versions.Items[VersionPos] is TJSONObject) and
      (Versions.Objects[VersionPos].Get('number', 0) = Wanted) and
      (VersionNumberOf(Versions.Objects[VersionPos].Find('parent')) =
      VersionNumberOf(Data.Find('current'))) then Exit(true);
end;

function TWebUISynthSessionStore.UndoParent(Data: TJSONObject): integer;
var
  Current: integer;
begin
  Current := VersionNumberOf(Data.Find('current'));
  if (Current = 0) or (Data.Arrays['redo'].Count >= csSynthStudioUndoLimit) then Exit(0);
  Result := VersionNumberOf(VersionEntry(Data, Current).Find('parent'));
end;

function TWebUISynthSessionStore.SessionJSON(Data: TJSONObject): TJSONObject;
var
  Versions, Takes: TJSONArray;
  VersionPos, TakePos: integer;
begin
  Result := TJSONObject(Data.Clone);
  Result.Delete('last_version');
  Result.Delete('last_take');
  Takes := TJSONArray(Result.Find('takes'));
  if Takes <> nil then
    for TakePos := Takes.Count - 1 downto 0 do
      if Takes.Objects[TakePos].Get('trashed', false) then Takes.Delete(TakePos);
  Versions := Result.Arrays['versions'];
  for VersionPos := 0 to Versions.Count - 1 do Versions.Objects[VersionPos].Delete('text');
  Result.Add('can_undo', UndoParent(Data) <> 0);
  Result.Add('can_redo', CanRedo(Data));
end;

function TWebUISynthSessionStore.KeptFacts(const Text: string): TJSONObject;
var
  Hash: string;
  FactsPos: integer;
begin
  Hash := SHA1Print(SHA1String(Text));
  FactsPos := FFacts.IndexOf(Hash);
  if FactsPos >= 0 then Exit(TJSONObject(TJSONObject(FFacts.Objects[FactsPos]).Clone));
  Result := SynthStudioScoreFacts(Text);
  KeepFacts(Text, Result);
end;

procedure TWebUISynthSessionStore.KeepFacts(const Text: string; Facts: TJSONObject);
var
  Hash: string;
begin
  Hash := SHA1Print(SHA1String(Text));
  if FFacts.IndexOf(Hash) >= 0 then exit;
  FFacts.AddObject(Hash, Facts.Clone);
  while FFacts.Count > csSynthStudioFactsKept do FFacts.Delete(0);
end;

// Version 1 survives history cleanup. Imported text may share the same cached facts.
function IsBlankScore(Data, Facts: TJSONObject): boolean;
begin
  Result := (Data.Arrays['versions'].Objects[0].Get('origin', '') = 'blank') and
    not Facts.Get('has_music', true);
end;

function TWebUISynthSessionStore.ScoreJSON(Data: TJSONObject;
  Number: integer): TJSONObject;
var
  Text: string;
  Facts: TJSONObject;
begin
  Text := VersionText(Data, Number);
  Facts := KeptFacts(Text);
  try
    Result := TJSONObject.Create(['version', Number, 'text', Text, 'blank', IsBlankScore(Data, Facts), 'outline',
      Facts.Extract('outline'), 'problems', Facts.Extract('problems'),
      'render_key', Facts.Extract('render_key')]);
  finally
    Facts.Free;
  end;
end;

function TWebUISynthSessionStore.StateJSON(Data: TJSONObject): TJSONObject;
var
  Current: integer;
  Notes: TJSONArray;
  Proposals: TJSONObject;
begin
  Result := TJSONObject.Create();
  try
    Result.Add('session', SessionJSON(Data));
    Current := VersionNumberOf(Data.Find('current'));
    if Current <> 0 then Result.Add('score', ScoreJSON(Data, Current))
    else Result.Add('score', TJSONNull.Create());
    // A notes.json that cannot be read leaves the session usable: no notes, and the sentence why.
    try
      if Result.Find('score') is TJSONObject then
        Notes := ShownNotes(Data.Get('id', ''), Result.Objects['score'].Find('outline'))
      else Notes := ShownNotes(Data.Get('id', ''), nil);
      Result.Add('notes', Notes);
    except
      on E: Exception do
      begin
        Result.Add('notes', TJSONArray.Create());
        Result.Add('notes_problem', E.Message);
      end;
    end;
    // A proposals.json that cannot be read leaves the session usable too (no proposals shown).
    try
      Proposals := ReadProposals(Data.Get('id', ''));
      try
        Result.Add('proposals', Proposals.Extract('proposals'));
      finally
        Proposals.Free;
      end;
    except
      on E: Exception do Result.Add('proposals', TJSONArray.Create());
    end;
    Result.Add('revision', TJSONInt64Number.Create(Data.Get('revision', int64(0))));
  except
    Result.Free;
    raise;
  end;
end;

function TWebUISynthSessionStore.ChosenVersion(Data: TJSONObject;
  Version: integer): integer;
begin
  if Version = 0 then Result := VersionNumberOf(Data.Find('current'))
  else Result := Version;
  VersionEntry(Data, Result);
end;

function TWebUISynthSessionStore.NotesFileName(const Id: string): string;
begin
  Result := SessionDir(Id) + csNotesFile;
end;

// True when Data reads as notes.json: {next: a whole number, notes: [{id: text, ...}]}.
function IsNotesData(Data: TJSONData): boolean;
var
  Notes: TJSONArray;
  NotePos: integer;
begin
  Result := (Data is TJSONObject) and (TJSONObject(Data).Find('notes') is TJSONArray) and
    (TJSONObject(Data).Find('next') is TJSONIntegerNumber);
  if not Result then exit;
  Notes := TJSONObject(Data).Arrays['notes'];
  for NotePos := 0 to Notes.Count - 1 do
    if not (Notes.Items[NotePos] is TJSONObject) or
      not (Notes.Objects[NotePos].Find('id') is TJSONString) or
      not (Notes.Objects[NotePos].Find('section') is TJSONString) or
      not (Notes.Objects[NotePos].Find('answers') is TJSONArray) then Exit(false);
end;

function TWebUISynthSessionStore.ReadNotes(const Id: string): TJSONObject;
var
  Data: TJSONData;
begin
  if not FileExists(NotesFileName(Id)) then
    Exit(TJSONObject.Create(['format', csSynthStudioNotesFormat, 'next', 1, 'notes', TJSONArray.Create()]));
  try
    Data := ReadJSONFile(NotesFileName(Id));
  except
    Data := nil;
  end;
  if not IsNotesData(Data) then
  begin
    Data.Free;
    raise Refused(500, 'notes_unreadable', Format('The file %s is not listening notes this' +
      ' program wrote. Move it away to start the notes again.', [NotesFileName(Id)]));
  end;
  Result := TJSONObject(Data);
end;

procedure TWebUISynthSessionStore.SaveDocFile(const FileName: string; Doc: TJSONObject;
  const Code: string);
var
  IsWritten: boolean;
begin
  IsWritten := true;
  try
    SaveTextFile(FileName + '.part', Doc.FormatJSON() + #10);
  except
    IsWritten := false;
  end;
  if not IsWritten or not ReplaceFileWith(FileName + '.part', FileName) then
  begin
    DeleteFile(FileName + '.part');
    raise Refused(500, Code, Format('The file %s could not be written.' +
      ' Check that the data folder is writable, then try again.', [FileName]));
  end;
end;

procedure TWebUISynthSessionStore.SaveNotes(const Id: string; Notes: TJSONObject);
begin
  SaveDocFile(NotesFileName(Id), Notes, 'notes_not_saved');
end;

function TWebUISynthSessionStore.ShownNotes(const Id: string; Outline: TJSONData): TJSONArray;
var
  Book, Note, Shown, Placed: TJSONObject;
  NotePos: integer;
begin
  Book := ReadNotes(Id);
  try
    Result := TJSONArray.Create();
    try
      for NotePos := 0 to Book.Arrays['notes'].Count - 1 do
      begin
        Note := Book.Arrays['notes'].Objects[NotePos];
        Shown := TJSONObject(Note.Clone);
        Result.Add(Shown);
        Shown.Delete('request_id');
        Placed := nil;
        if Outline is TJSONObject then
          try
            Placed := SynthNotePlace(TJSONObject(Outline), Note);
          except
            on ESynthNoteRefused do Placed := nil;
          end;
        if Placed = nil then
        begin
          Placed := TJSONObject.Create();
          Placed.Add('seconds', Note.Get('seconds', 0.0));
          Placed.Add('bar', Note.Get('bar', 1));
          Placed.Add('beat', Note.Get('beat', 1));
          Placed.Add('section', Note.Get('section', ''));
          Placed.Add('moved', TJSONNull.Create());
        end;
        Shown.Add('at', Placed);
      end;
    except
      Result.Free;
      raise;
    end;
  finally
    Book.Free;
  end;
end;

// clean_text: the note's words with runs of white space as one space; 400 note_invalid when empty or too long.
function CleanNoteText(const Text: string): string;
begin
  Result := CollapsedSpaces(Text);
  if Result = '' then
    raise Refused(400, 'note_invalid', 'A note needs a few words.');
  if CharCount(Result) > csSynthStudioNoteMaxChars then
    raise Refused(400, 'note_invalid', Format('A note is at most %d characters.',
      [csSynthStudioNoteMaxChars]));
end;

function TWebUISynthSessionStore.AddNote(const Id: string; Version: integer;
  Seconds: double; const Text, RequestId: string): TJSONObject;
var
  Data, Book, Note, Outline, Located: TJSONObject;
  Number, NextNumber, FieldPos, NotePos: integer;
  Words: string;
  Facts: TJSONObject;
begin
  Words := CleanNoteText(Text);
  FLock.Enter;
  try
    Data := ReadSession(Id);
    Book := nil;
    try
      Book := ReadNotes(Id);
      if RequestId <> '' then
        for NotePos := 0 to Book.Arrays['notes'].Count - 1 do
        begin
          Note := Book.Arrays['notes'].Objects[NotePos];
          if Note.Get('request_id', '') <> RequestId then continue;
          if Note.Get('text', '') <> Words then
          begin
            Note.Strings['text'] := Words;
            SaveNotes(Id, Book);
            SaveSession(Data);
          end;
          Result := StateJSON(Data);
          Result.Add('note', Note.Get('id', ''));
          exit;
        end;
      Number := ChosenVersion(Data, Version);
      NextNumber := Book.Get('next', 1);
      if Book.Arrays['notes'].Count >= csSynthStudioMaxNotes then
        raise Refused(409, 'notes_full', Format('This session has %d notes, the most it' +
          ' keeps. Delete some, then pin this one again.', [csSynthStudioMaxNotes]));
      if NextNumber > csSynthStudioMaxNoteNumber then
        raise Refused(409, 'notes_full', Format('This session has used every note number' +
          ' up to n%d. Start another session for more notes.', [csSynthStudioMaxNoteNumber]));
      Facts := KeptFacts(VersionText(Data, Number));
      try
        if not (Facts.Find('outline') is TJSONObject) then
          raise Refused(400, 'score_problems', Format('Version %d has problems; fix them' +
            ' first.', [Number]));
        Outline := Facts.Objects['outline'];
        try
          Located := SynthNoteLocate(Outline, Seconds);
        except
          on E: ESynthNoteRefused do
            raise Refused(400, 'note_refused', UpCase(E.Message[1]) + Copy(E.Message, 2, MaxInt) + '.');
        end;
      finally
        Facts.Free;
      end;
      Note := TJSONObject.Create(['id', 'n' + IntToStr(NextNumber), 'text', Words]);
      Book.Arrays['notes'].Add(Note);
      for FieldPos := 0 to Located.Count - 1 do
        Note.Add(Located.Names[FieldPos], Located.Items[FieldPos].Clone);
      Located.Free;
      Note.Add('version', Number);
      Note.Add('created', NowText());
      Note.Add('status', 'open');
      Note.Add('answers', TJSONArray.Create());
      if RequestId <> '' then Note.Add('request_id', RequestId);
      Book.Delete('next');
      Book.Add('next', NextNumber + 1);
      KeepVersion(Data, Number, true);
      SaveNotes(Id, Book);
      SaveSession(Data);
      Result := StateJSON(Data);
      Result.Add('note', 'n' + IntToStr(NextNumber));
    finally
      Book.Free;
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.UpdateNote(const Id, NoteId: string; HasText: boolean;
  const Text: string; HasStatus: boolean; const Status: string; IsDelete: boolean): TJSONObject;
var
  Data, Book, Note: TJSONObject;
  Notes: TJSONArray;
  NotePos, FoundPos: integer;
  Words: string;
begin
  Words := '';
  if HasText and not IsDelete then Words := CleanNoteText(Text);
  if HasStatus and not IsDelete and (Status <> 'open') and (Status <> 'resolved') then
    raise Refused(400, 'status_invalid', Format('A note''s status is open or resolved,' +
      ' not "%s".', [WebUIOneLineStart(Status, csSynthStudioQuotedBytes)]));
  FLock.Enter;
  try
    Data := ReadSession(Id);
    Book := nil;
    try
      Book := ReadNotes(Id);
      Notes := Book.Arrays['notes'];
      FoundPos := -1;
      for NotePos := 0 to Notes.Count - 1 do
        if Notes.Objects[NotePos].Get('id', '') = NoteId then FoundPos := NotePos;
      if FoundPos < 0 then
        raise Refused(404, 'note_unknown', Format('There is no note "%s" in this session.' +
          ' Reload the page to see its notes.', [WebUIOneLineStart(NoteId, csSynthStudioQuotedBytes)]));
      if IsDelete then Notes.Delete(FoundPos)
      else
      begin
        Note := Notes.Objects[FoundPos];
        if HasText then
        begin
          Note.Delete('text');
          Note.Add('text', Words);
        end;
        if HasStatus then
        begin
          Note.Delete('status');
          Note.Add('status', Status);
        end;
      end;
      SaveNotes(Id, Book);
      SaveSession(Data);
      Result := StateJSON(Data);
    finally
      Book.Free;
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.Load(const Preset, Text: string; HasPreset,
  HasText: boolean; const Title: string; Blank: boolean): TJSONObject;
const
  csRestBar = '.... .... .... ....';
  csBlankScore = '{'#10 +
    '  "key": "C major",'#10 +
    '  "tempo": 120,'#10 +
    '  "sections": [{"name": "main", "bars": 4}],'#10 +
    '  "progression": "I",'#10 +
    '  "tracks": {'#10 +
    '    "piano": {"instrument": "piano", "steps": "' +
      csRestBar + ' | ' + csRestBar + ' | ' + csRestBar + ' | ' + csRestBar + '"}'#10 +
    '  }'#10 +
    '}';
var
  ScoreText, TemplateDir, Name, Id: string;
  ReadScore: TSynthScore;
  Problems: TJSONArray;
  Data: TJSONObject;
begin
  if Ord(HasPreset) + Ord(HasText) + Ord(Blank) <> 1 then
    raise Refused(400, 'load_needs_one', 'Give a template name ("preset"), score text ("text")' +
      ' or a blank start ("blank": true). Choose only one.');
  if CharCount(Title) > csSynthStudioLabelMaxChars then
    raise Refused(400, 'title_invalid', Format('A session''s title is at most' +
      ' %d characters. Write a shorter one.', [csSynthStudioLabelMaxChars]));
  ScoreText := Text;
  if Blank then ScoreText := csBlankScore
  else if HasPreset then
  begin
    if Length(Preset) > csSynthStudioQuotedBytes then
      raise Refused(404, 'preset_unknown', 'There is no template of that name.' +
        ' Pick one from the list of templates.');
    TemplateDir := SynthFindTemplateDir;
    if TemplateDir = '' then
      raise Refused(404, 'preset_unknown', UpCase(SynthTemplateDirMissingText[1]) +
        Copy(SynthTemplateDirMissingText, 2, MaxInt) + '.');
    try
      ScoreText := SynthTemplateText(TemplateDir, Preset);
    except
      on E: ESynthTemplateRefused do
        raise Refused(404, 'preset_unknown', WebUIOneLineStart(UpCase(
          E.Message[1]) + Copy(E.Message, 2, MaxInt) + '.', 1000));
    end;
  end;
  if not SynthStudioCheckScore(ScoreText, ReadScore, Problems) then
    raise Refused(400, 'score_problems', Format('The score has %d problem(s);' +
      ' fix them, then load it again.', [Problems.Count]), Problems);
  Name := Title;
  if Blank then Name := CollapsedSpaces(Name);
  if Name = '' then Name := ReadScore.Title;
  if Name = '' then Name := Preset;
  FLock.Enter;
  try
    Id := NewSessionId();
    if (Name = '') and Blank then Name := 'Untitled ' + Id;
    if Name = '' then Name := 'untitled';
    if not ForceDirectories(FSessionsDir) or not IsPlainDir(FSessionsDir) or
      not ForceDirectories(SessionDir(Id) + csVersionsFolder) then
      raise Refused(500, 'session_not_saved', Format('The folder %s could not be' +
        ' created. Check that the data folder is writable, then try again.',
        [SessionDir(Id)]));
    Data := TJSONObject.Create(['format', csSynthStudioSessionFormat, 'id', Id,
      'created', NowText()]);
    try
      if HasPreset then Data.Add('preset', Preset)
      else Data.Add('preset', TJSONNull.Create());
      Data.Add('title', Name);
      Data.Add('current', TJSONNull.Create());
      Data.Add('versions', TJSONArray.Create());
      Data.Add('redo', TJSONArray.Create());
      if Blank then
        AddVersion(Data, ScoreText, 'blank', 'Blank score', 0, true)
      else if HasPreset then
        AddVersion(Data, ScoreText, 'preset', 'the ' + Preset + ' template', 0, true)
      else AddVersion(Data, ScoreText, 'text', 'the score given', 0, true);
      Result := StateJSON(Data);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.State(const Id: string; Since: int64): TJSONObject;
var
  Data: TJSONObject;
  Made: TStringArray;
  InboxProblem: string;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      // app.poll: what Synth propose left in the session's inbox becomes proposals first.
      Made := IngestInbox(Data, InboxProblem);
      if (Since >= 0) and (Data.Get('revision', int64(0)) = Since) and (Length(Made) = 0) then
        Result := TJSONObject.Create(['revision', TJSONInt64Number.Create(Since),
          'unchanged', true])
      else
      begin
        Result := StateJSON(Data);
        Result.Add('made', SynthStringsJSON(Made));
        if InboxProblem <> '' then Result.Add('inbox_problem', InboxProblem);
      end;
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.Score(const Id: string;
  Version: integer): TJSONObject;
var
  Data: TJSONObject;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      Result := ScoreJSON(Data, ChosenVersion(Data, Version));
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.AddText(const Id: string; Version: integer;
  const Text: string): TJSONObject;
var
  Data: TJSONObject;
  Base: integer;
  Typed: string;
  ReadScore: TSynthScore;
  Problems: TJSONArray;
begin
  Typed := NormalText(Text);
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      // As app.text: the text is checked before the base version is looked up.
      if not SynthStudioCheckScore(Typed, ReadScore, Problems) then
        Exit(TJSONObject.Create(['ok', false, 'problems', Problems, 'outline',
          TJSONNull.Create()]));
      Base := ChosenVersion(Data, Version);
      if Typed = VersionText(Data, Base) then
      begin
        Result := StateJSON(Data);
        Result.Add('ok', true);
        Result.Add('unchanged', true);
        exit;
      end;
      AddVersion(Data, Typed, 'edit', 'typed in the score file', Base, true);
      Result := StateJSON(Data);
      Result.Add('ok', true);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.Edit(const Id: string; Version: integer;
  Ops: TJSONArray; const EditLabel: string; DryRun: boolean; const Origin: string): TJSONObject;
var
  Data: TJSONObject;
  Base, Attempt: integer;
  Text: string;
  Edited: TSynthEditResult;
  Facts: TJSONObject;
  IsUnchanged: boolean;
begin
  if Ops.Count = 0 then
    raise Refused(400, 'ops_invalid', 'Give a list of edits ("ops"), at least one.');
  if Ops.Count > csSynthMaxEditOps then
    raise Refused(400, 'ops_invalid', Format('Give at most %d edits in one request' +
      ' (got %d).', [csSynthMaxEditOps, Ops.Count]));
  for Attempt := 1 to csSynthStudioEditAttempts do
  begin
    FLock.Enter;
    try
      Data := ReadSession(Id);
      try
        Base := ChosenVersion(Data, Version);
        Text := VersionText(Data, Base);
      finally
        Data.Free;
      end;
    finally
      FLock.Leave;
    end;
    // The ops and the reading of the result run outside the lock (a version never changes).
    try
      Edited := SynthApplyEdits(Text, Ops);
    except
      on E: ESynthEditRefused do
        raise Refused(400, 'edit_refused', WebUIOneLineStart(UpCase(E.Message[1]) +
          Copy(E.Message, 2, MaxInt) + '.', 1000));
    end;
    Facts := SynthStudioScoreFacts(Edited.Text);
    try
      if DryRun or (Facts.Arrays['problems'].Count > 0) then
      begin
        Result := TJSONObject.Create(['ok', Facts.Arrays['problems'].Count = 0,
          'problems', Facts.Extract('problems'), 'outline', Facts.Extract('outline'),
          'notes', SynthStringsJSON(Edited.Notes), 'labels', SynthStringsJSON(Edited.Labels),
          'text', Edited.Text]);
        exit;
      end;
      IsUnchanged := SynthSameScoreJSON(Text, Edited.Text);
      FLock.Enter;
      try
        Data := ReadSession(Id);
        try
          // Edited from the current version, which another request has moved: compute again.
          if (Version = 0) and (VersionNumberOf(Data.Find('current')) <> Base) then continue;
          KeepFacts(Edited.Text, Facts);
          // The same JSON in another layout is no new version.
          if not IsUnchanged then
            AddVersion(Data, Edited.Text, Origin, SynthEditLabel(EditLabel, Edited.Labels), Base, true);
          Result := StateJSON(Data);
          Result.Add('ok', true);
          if IsUnchanged then Result.Add('unchanged', true);
          Result.Add('edit_notes', SynthStringsJSON(Edited.Notes));
          Result.Add('labels', SynthStringsJSON(Edited.Labels));
          exit;
        finally
          Data.Free;
        end;
      finally
        FLock.Leave;
      end;
    finally
      Facts.Free;
    end;
  end;
  raise Refused(409, 'session_busy', 'The session changed while the edit was made,' +
    ' three times. Send the edit again.');
end;

function TWebUISynthSessionStore.Undo(const Id: string): TJSONObject;
var
  Data: TJSONObject;
  Current, Parent: integer;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      Current := VersionNumberOf(Data.Find('current'));
      Parent := UndoParent(Data);
      if Parent <> 0 then
      begin
        Data.Arrays['redo'].Add(Current);
        Data.Delete('current');
        Data.Add('current', Parent);
        SaveSession(Data);
      end;
      Result := StateJSON(Data);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.Redo(const Id: string): TJSONObject;
var
  Data: TJSONObject;
  Stack: TJSONArray;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      if CanRedo(Data) then
      begin
        Stack := Data.Arrays['redo'];
        Data.Delete('current');
        Data.Add('current', VersionNumberOf(Stack.Items[Stack.Count - 1]));
        Stack.Delete(Stack.Count - 1);
        SaveSession(Data);
      end;
      Result := StateJSON(Data);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUISynthSessionStore.MakeCurrent(Data: TJSONObject; Version: integer);
var
  Stack: TJSONArray;
begin
  VersionEntry(Data, Version);
  if Version = VersionNumberOf(Data.Find('current')) then exit;
  // The redo trail is kept only when Version is where redo would go.
  Stack := Data.Arrays['redo'];
  if (Stack.Count > 0) and (VersionNumberOf(Stack.Items[Stack.Count - 1]) = Version) and
    (VersionNumberOf(VersionEntry(Data, Version).Find('parent')) = VersionNumberOf(Data.Find('current'))) then
    Stack.Delete(Stack.Count - 1)
  else Stack.Clear;
  Data.Delete('current');
  Data.Add('current', Version);
end;

function TWebUISynthSessionStore.SetCurrent(RequestObject: TJSONObject;
  Version: integer): TJSONObject;
var
  Data: TJSONObject;
begin
  FLock.Enter;
  try
    Data := ReadProject(RequestObject);
    try
      if Version <> VersionNumberOf(Data.Find('current')) then
      begin
        MakeCurrent(Data, Version);
        SaveSession(Data);
      end
      else VersionEntry(Data, Version);
      Result := StateJSON(Data);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.UpdateVersion(const Id: string;
  Version: integer; HasLabel: boolean; const NewLabel: string; HasStar,
  Starred: boolean): TJSONObject;
var
  Data, Entry: TJSONObject;
  Collapsed: string;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      Entry := VersionEntry(Data, Version);
      if HasLabel then
      begin
        Collapsed := StudioLabel(NewLabel, 'label');
        Entry.Delete('label');
        Entry.Add('label', Collapsed);
        Entry.Booleans['renamed'] := true;
      end;
      if HasStar then
      begin
        Entry.Delete('starred');
        Entry.Add('starred', Starred);
      end;
      if HasLabel or (HasStar and Starred) then KeepVersion(Data, Version);
      SaveSession(Data);
      Result := TJSONObject.Create(['session', SessionJSON(Data)]);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

{ Ask an agent (agent.py, the part without a model provider) }

function TWebUISynthSessionStore.ReadProposals(const Id: string): TJSONObject;
var
  Data: TJSONData;
  FileName: string;
begin
  FileName := SessionDir(Id) + csProposalsFile;
  if not FileExists(FileName) then
    Exit(TJSONObject.Create(['format', csSynthAgentFormat, 'next', 1, 'proposals', TJSONArray.Create()]));
  try
    Data := ReadJSONFile(FileName);
  except
    Data := nil;
  end;
  if not ((Data is TJSONObject) and (TJSONObject(Data).Find('proposals') is TJSONArray) and
    (TJSONObject(Data).Find('next') is TJSONIntegerNumber)) then
  begin
    Data.Free;
    raise Refused(500, 'proposals_unreadable', Format('The file %s is not proposals this program' +
      ' wrote. Move it away to start the proposals again.', [FileName]));
  end;
  Result := TJSONObject(Data);
end;

function TWebUISynthSessionStore.ReadRequest(const Id: string): TJSONObject;
var
  Data: TJSONData;
begin
  Result := nil;
  if not FileExists(SessionDir(Id) + csRequestFile) then exit;
  try
    Data := ReadJSONFile(SessionDir(Id) + csRequestFile);
  except
    exit;
  end;
  if (Data is TJSONObject) and (TJSONObject(Data).Find('id') is TJSONString) and
    IsVersionNumberNode(TJSONObject(Data).Find('base')) and (TJSONObject(Data).Get('session', '') = Id) then
    Result := TJSONObject(Data)
  else Data.Free;
end;

// The proposal ids of Explanations (an object) not among the notes of Book, sorted as Python's sorted().
function UnknownNotesJSON(Explanations, Book: TJSONObject): TJSONArray;
var
  Unknown: TStringArray;
  ItemPos, NotePos, SortPos: integer;
  IsKnown: boolean;
  Swap: string;
begin
  Unknown := nil;
  for ItemPos := 0 to Explanations.Count - 1 do
  begin
    IsKnown := false;
    for NotePos := 0 to Book.Arrays['notes'].Count - 1 do
      if Book.Arrays['notes'].Objects[NotePos].Get('id', '') = Explanations.Names[ItemPos] then IsKnown := true;
    if not IsKnown then Unknown := Concat(Unknown, [Explanations.Names[ItemPos]]);
  end;
  for ItemPos := 1 to High(Unknown) do
    for SortPos := ItemPos downto 1 do
      if Unknown[SortPos] < Unknown[SortPos - 1] then
      begin
        Swap := Unknown[SortPos];
        Unknown[SortPos] := Unknown[SortPos - 1];
        Unknown[SortPos - 1] := Swap;
      end;
  Result := SynthStringsJSON(Unknown);
end;

function TWebUISynthSessionStore.AddProposal(Data, Book, Proposals: TJSONObject; HasBlock: boolean;
  const Block: string; const NoteIds, Lines: TStringArray; HasSummary: boolean; const Summary, Agent,
  Source: string; Base: integer; const RequestId: string; IsRefusing: boolean): string;
var
  Explanations, Proposal, Note: TJSONObject;
  Problems: TJSONArray;
  CleanSummary, CleanAgent, Text, Who, AnsweredBy, BaseText: string;
  Number, ItemPos, NotePos: integer;
begin
  BaseText := VersionText(Data, Base);
  try
    Explanations := SynthAgentExplanationsJSON(NoteIds, Lines);
  except
    on E: ESynthAgentRefused do raise Refused(400, E.Code, E.Message);
  end;
  SynthCleanAgentSummary(Summary, HasSummary, CleanSummary);
  CleanAgent := SynthCleanAgentName(Agent);
  AnsweredBy := CleanAgent;
  if AnsweredBy = '' then AnsweredBy := Source;
  Result := 'p' + IntToStr(Proposals.Get('next', 1));
  Proposal := TJSONObject.Create(['id', Result, 'status', 'pending', 'source', Source]);
  try
    if CleanAgent <> '' then Proposal.Add('agent', CleanAgent) else Proposal.Add('agent', TJSONNull.Create());
    if CleanSummary <> '' then Proposal.Add('summary', CleanSummary) else Proposal.Add('summary', TJSONNull.Create());
    Proposal.Add('base', Base);
    Proposal.Add('version', TJSONNull.Create());
    Proposal.Add('explanations', Explanations);
    Proposal.Add('unknown_notes', UnknownNotesJSON(Explanations, Book));
    Problems := nil;
    Number := 0;
    try
      Text := SynthAgentProposalText(BaseText, Base, HasBlock, Block);
    except
      on E: ESynthAgentRefused do
      begin
        if IsRefusing then
        begin
          Problems := E.Problems;
          E.Problems := nil;
          raise Refused(400, E.Code, E.Message, Problems);
        end;
        Problems := E.Problems;
        E.Problems := nil;
        if Problems = nil then Problems := TJSONArray.Create([SynthProblemJSON('', E.Message)]);
      end;
    end;
    Proposal.Add('problems', TJSONArray.Create());
    Proposal.Add('created', NowText());
    if RequestId <> '' then Proposal.Add('request', RequestId) else Proposal.Add('request', TJSONNull.Create());
    KeepVersion(Data, Base, true);
    if Problems <> nil then
    begin
      Proposal.Strings['status'] := 'invalid';
      Proposal.Elements['problems'] := Problems;
    end
    else
    begin
      Who := CleanSummary;
      if (Who = '') and (CleanAgent <> '') then Who := CleanAgent + '''s changes';
      if Who = '' then Who := 'changes for the notes';
      Number := AddVersion(Data, Text, 'agent', SynthFirstChars('agent: ' + Who, csSynthStudioLabelMaxChars),
        Base, false);
      Proposal.Integers['version'] := Number;
      for ItemPos := 0 to Explanations.Count - 1 do
        for NotePos := 0 to Book.Arrays['notes'].Count - 1 do
        begin
          Note := Book.Arrays['notes'].Objects[NotePos];
          if Note.Get('id', '') <> Explanations.Names[ItemPos] then continue;
          if not (Note.Find('answers') is TJSONArray) then
          begin
            Note.Delete('answers');
            Note.Add('answers', TJSONArray.Create());
          end;
          Note.Arrays['answers'].Add(TJSONObject.Create(['proposal', Result, 'version', Number, 'by',
            AnsweredBy, 'text', Explanations.Items[ItemPos].AsString,
            'status', 'pending']));
        end;
    end;
  except
    Proposal.Free;
    raise;
  end;
  // Listed only now, with its version made: a failure before leaves no proposal behind.
  Proposals.Arrays['proposals'].Add(Proposal);
  Proposals.Delete('next');
  Proposals.Add('next', StrToInt(Copy(Result, 2, MaxInt)) + 1);
  // A refused reply raised before this: nothing of it is saved.
  SaveDocFile(SessionDir(Data.Get('id', '')) + csProposalsFile, Proposals, 'proposals_not_saved');
  SaveNotes(Data.Get('id', ''), Book);
  SaveSession(Data);
end;

// Read a regular file up to MaxBytes, rejecting links and devices on Unix at open time too.
function ReadRegularText(const FileName: string; MaxBytes: integer): string;
var
  Size: int64;
  Got: integer;
{$IFDEF UNIX}
  Handle: cint;
  Info: Stat;
{$ELSE}
  Stream: TFileStream;
{$ENDIF}
begin
  Result := '';
{$IFDEF UNIX}
  Handle := FpOpen(FileName, O_RDONLY or O_NOFOLLOW or O_NONBLOCK);
  if Handle < 0 then raise Exception.Create('it cannot be opened');
  try
    if (FpFStat(Handle, Info) <> 0) or not FpS_ISREG(Info.st_mode) then
      raise Exception.Create('it is not a regular file');
    Size := Info.st_size;
    if Size > MaxBytes then
      raise Exception.CreateFmt('it is larger than %d bytes', [MaxBytes]);
    SetLength(Result, Size);
    if Size > 0 then
    begin
      Got := FpRead(Handle, Result[1], Size);
      if Got <> Size then raise Exception.Create('it cannot be read');
    end;
  finally
    FpClose(Handle);
  end;
{$ELSE}
  Stream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
  try
    Size := Stream.Size;
    if Size > MaxBytes then
      raise Exception.CreateFmt('it is larger than %d bytes', [MaxBytes]);
    SetLength(Result, Size);
    if Size > 0 then
    begin
      Got := Stream.Read(Result[1], Size);
      if Got <> Size then raise Exception.Create('it cannot be read');
    end;
  finally
    Stream.Free;
  end;
{$ENDIF}
end;

function InboxNames(const Folder: string): TStringList;
var
  Info: TSearchRec;
begin
  Result := TStringList.Create;
  if FindFirst(Folder + '*.json', faAnyFile, Info) = 0 then
  try
    repeat
      if SynthIsAgentInboxName(Info.Name) and IsRegularFile(Folder + Info.Name) then Result.Add(Info.Name);
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
  end;
  Result.Sort;
end;

function TWebUISynthSessionStore.IngestInbox(Data: TJSONObject; out Problem: string): TStringArray;
var
  Id, Folder, FileName, RequestId, Agent, Summary, Text, Claimed: string;
  Names: TStringList;
  NamePos, ItemPos, Base: integer;
  Book, Proposals, Bad: TJSONObject;
  Doc: TJSONData;
  Node, Explanations: TJSONData;
  NoteIds, Lines: TStringArray;
  HasSummary: boolean;
begin
  Result := nil;
  Problem := '';
  Id := Data.Get('id', '');
  Folder := SessionDir(Id) + csInboxFolder + DirectorySeparator;
  if not DirectoryExists(Folder) then exit;
  Names := InboxNames(Folder);
  try
    if Names.Count = 0 then exit;
    // Notes or proposals that cannot be read: the files wait (the state says why).
    try
      Book := ReadNotes(Id);
    except
      exit;
    end;
    Proposals := nil;
    try
      try
        Proposals := ReadProposals(Id);
      except
        exit;
      end;
      for NamePos := 0 to Names.Count - 1 do
      begin
        FileName := Folder + Names[NamePos];
        // Not a regular file: left alone, never opened.
        if not IsRegularFile(FileName) then continue;
        // Claimed first, by its new name: a file the server cannot move is not read (it would
        // come back on every poll).
        Claimed := FileName + '.read';
        if not RenameFile(FileName, Claimed) then
        begin
          Problem := Format('The proposal file %s in %s cannot be moved, so it is not read; check the' +
            ' folder''s permissions.', [Names[NamePos], Folder]);
          continue;
        end;
        Doc := nil;
        try
          try
            Text := ReadRegularText(Claimed, csSynthStudioMaxInboxBytes);
            if not IsJSONNestingWithin(Text, csWebUIMaxJSONDepth) then
              raise Exception.CreateFmt('it nests deeper than %d levels', [csWebUIMaxJSONDepth]);
            Doc := GetJSON(Text);
            if not (Doc is TJSONObject) then raise Exception.Create('not a JSON object');
            with TJSONObject(Doc) do
            begin
              Node := Find('base');
              Base := VersionNumberOf(Data.Find('current'));
              if IsVersionNumberNode(Node) then
                try
                  VersionEntry(Data, Node.AsInteger);
                  Base := Node.AsInteger;
                except
                  on ESynthStudioRefused do ;
                end;
              Explanations := Find('explanations');
              NoteIds := nil;
              Lines := nil;
              if (Explanations is TJSONObject) and (Explanations.Count > csSynthStudioMaxNotes) then
                raise Exception.CreateFmt('explanations: at most %d notes', [csSynthStudioMaxNotes]);
              if Explanations is TJSONObject then
                for ItemPos := 0 to Explanations.Count - 1 do
                begin
                  NoteIds := Concat(NoteIds, [TJSONObject(Explanations).Names[ItemPos]]);
                  if Explanations.Items[ItemPos] is TJSONString then
                    Lines := Concat(Lines, [Explanations.Items[ItemPos].AsString])
                  else Lines := Concat(Lines, ['']);
                end
              else if (Explanations <> nil) and (Explanations.JSONType <> jtNull) then
                raise Exception.Create('explanations: a mapping of note id (n1, n2...) to one line');
              HasSummary := Find('summary') is TJSONString;
              Summary := Get('summary', '');
              Agent := '';
              if Find('agent') is TJSONString then Agent := Get('agent', '');
              RequestId := '';
              if Find('request') is TJSONString then RequestId := Get('request', '');
              Result := Concat(Result, [AddProposal(Data, Book, Proposals, Find('score') is TJSONString,
                Get('score', ''), NoteIds, Lines, HasSummary, Summary, Agent, 'propose', Base, RequestId,
                false)]);
            end;
          except
            on E: Exception do
            begin
              // agent.ingest_inbox: a file that cannot be read becomes an invalid proposal saying so.
              Bad := TJSONObject.Create(['id', 'p' + IntToStr(Proposals.Get('next', 1)), 'status', 'invalid',
                'source', 'propose', 'agent', TJSONNull.Create(), 'summary', TJSONNull.Create(),
                'base', VersionNumberJSON(VersionNumberOf(Data.Find('current'))), 'version', TJSONNull.Create(),
                'explanations', TJSONObject.Create(), 'unknown_notes', TJSONArray.Create(),
                'created', NowText(), 'request', TJSONNull.Create(), 'problems', TJSONArray.Create([
                SynthProblemJSON('', Format('The proposal file %s could not be read: %s.', [Names[NamePos],
                E.Message]))])]);
              Proposals.Arrays['proposals'].Add(Bad);
              Result := Concat(Result, [Bad.Get('id', '')]);
              Proposals.Delete('next');
              Proposals.Add('next', StrToInt(Copy(Bad.Get('id', ''), 2, MaxInt)) + 1);
              KeepVersion(Data, VersionNumberOf(Data.Find('current')), true);
              SaveDocFile(SessionDir(Id) + csProposalsFile, Proposals, 'proposals_not_saved');
              SaveSession(Data);
            end;
          end;
        finally
          Doc.Free;
        end;
        // Recorded: the file goes (one that cannot be deleted stays as *.read, never read again).
        DeleteFile(Claimed);
      end;
    finally
      Proposals.Free;
      Book.Free;
    end;
  finally
    Names.Free;
  end;
end;

function TWebUISynthSessionStore.HandoffResult(var Request: TJSONObject; const Prompt, PromptKey: string): TJSONObject;
var
  Folder: string;
begin
  Result := TJSONObject.Create(['prompt', Prompt, 'prompt_key', PromptKey]);
  if Request.Find('id') = nil then Result.Add('dry_run', true)
  else
  begin
    Folder := SessionDir(Request.Get('session', ''));
    Result.Add('file', Folder + csRequestFile);
    Result.Add('folder', ExcludeTrailingPathDelimiter(Folder));
  end;
  Request.Delete('score');
  Result.Add('request', Request);
  Request := nil;
end;

function TWebUISynthSessionStore.Ask(RequestObject: TJSONObject): TJSONObject;
var
  Data, Facts, Request, Entry, Diff, CheckDoc: TJSONObject;
  Version, Number, Parent: integer;
  Revision: int64;
  Id, Text, ParentText, VersionLabel, Title, RenderKey, Change, ExpectedKey, Prompt, PromptKey: string;
  DryRun, HasChange, HasPromptKey, IsBlank, ForNarration: boolean;
  Shown: TJSONArray;

  function ReuseHandoff: boolean;
  var
    Saved: TJSONObject;
    RequestId, Created: string;
  begin
    Saved := ReadRequest(Id);
    if Saved = nil then Exit(false);
    try
      RequestId := Saved.Get('id', '');
      Created := Saved.Get('created', '');
      Saved.Delete('id');
      Saved.Delete('created');
      // The JSON reader and Synth format fractional note times differently.
      Result := (RequestId <> '') and (Created <> '') and
        (SynthCompactJSONText(Saved) = SynthCompactJSONText(Request));
      if not Result then exit;
      Request.Add('id', RequestId);
      Request.Add('created', Created);
    finally
      Saved.Free;
    end;
  end;

  procedure SaveHandoff;
  var
    RequestId: string;
  begin
    // Review and the CLI can share a hand-off. Legacy callers always ask for a new one.
    if HasPromptKey and ReuseHandoff then exit;
    // The compute lane owns RandSeed. Use the time and a counter for this public id.
    Inc(FIdCount);
    RequestId := 'r' + FormatDateTime('yyyymmddhhnnss', Now) + '-' + LowerCase(IntToHex((QWord(
      GetTickCount64 and $FFFF) + QWord(FIdCount and $FFFF) * 40503) and $FFFF, 4));
    Request.Add('id', RequestId);
    Request.Add('created', NowText());
    if Parent <> 0 then KeepVersion(Data, Parent, true);
    KeepVersion(Data, Number, true);
    SaveDocFile(SessionDir(Id) + csRequestFile, Request, 'request_not_saved');
    SaveSession(Data);
  end;

begin
  DryRun := BooleanOf(RequestObject, 'dry_run', false);
  ForNarration := BooleanOf(RequestObject, 'for_narration', false);
  Change := TextOf(RequestObject, 'change', HasChange, false);
  if HasChange then
  begin
    Change := SynthStrip(NormalText(Change));
    if CharCount(Change) > csSynthStudioChangeMaxChars then
      raise Refused(400, 'change_invalid', Format('Describe the change in at most %d characters.',
        [csSynthStudioChangeMaxChars]));
  end;
  ExpectedKey := TextOf(RequestObject, 'prompt_key', HasPromptKey, false);
  Version := WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0);
  Shown := nil;
  Request := nil;
  Diff := nil;
  CheckDoc := nil;
  try
    // The texts and notes under the lock; the diff (slow on large scores) after it, on copies.
    FLock.Enter;
    try
      Data := ReadProject(RequestObject);
      try
        Id := Data.Get('id', '');
        Revision := Data.Get('revision', int64(0));
        Number := ChosenVersion(Data, Version);
        Text := VersionText(Data, Number);
        Title := Data.Get('title', '');
        Facts := KeptFacts(Text);
        try
          if not (Facts.Find('outline') is TJSONObject) then
            raise Refused(400, 'score_problems', Format('Version %d has problems; fix them first.', [Number]));
          IsBlank := IsBlankScore(Data, Facts);
          RenderKey := Facts.Get('render_key', '');
          Shown := ShownNotes(Id, Facts.Objects['outline']);
        finally
          Facts.Free;
        end;
        Entry := VersionEntry(Data, Number);
        Parent := VersionNumberOf(Entry.Find('parent'));
        VersionLabel := Entry.Get('label', '');
        ParentText := '';
        if Parent <> 0 then ParentText := VersionText(Data, Parent);
      finally
        Data.Free;
      end;
    finally
      FLock.Leave;
    end;
    if Parent <> 0 then Diff := SynthAgentDiffJSON(ParentText, Text, Parent, Number, VersionLabel);
    FLock.Enter;
    try
      Data := ReadProject(RequestObject);
      try
        if (DryRun or HasPromptKey) and (Data.Get('revision', int64(0)) <> Revision) then
          raise Refused(409, 'project_changed', 'The project changed. Review the updated prompt.');
        // A check can finish without advancing the project revision.
        if not IsBlank then CheckDoc := KeptCheck(Id, RenderKey);
        Request := SynthAgentHandoffJSON('', '', Id, Title, Number, Text, Shown, CheckDoc, Diff, Change,
          IsBlank, ForNarration);
        Diff := nil;
        Prompt := SynthAgentPromptText(Request);
        PromptKey := StudioFingerprint(Prompt);
        if HasPromptKey and (ExpectedKey <> PromptKey) then
          raise Refused(409, 'prompt_changed', 'The prompt changed. Review the updated prompt before continuing.');
        if not DryRun then SaveHandoff;
        Result := HandoffResult(Request, Prompt, PromptKey);
        Result.Add('revision', TJSONInt64Number.Create(Data.Get('revision', int64(0))));
      finally
        Data.Free;
      end;
    finally
      FLock.Leave;
    end;
  finally
    CheckDoc.Free;
    Diff.Free;
    Request.Free;
    Shown.Free;
  end;
end;

function TWebUISynthSessionStore.LastHandoff(const Id: string): TJSONData;
var
  Data, Request, Facts: TJSONObject;
  Prompt: string;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    Request := nil;
    try
      Request := ReadRequest(Id);
      if Request = nil then Exit(TJSONNull.Create());
      if Request.Find('blank') = nil then
      begin
        Facts := KeptFacts(Request.Get('score', ''));
        try
          Request.Add('blank', IsBlankScore(Data, Facts));
        finally
          Facts.Free;
        end;
      end;
      Prompt := SynthAgentPromptText(Request);
      Result := HandoffResult(Request, Prompt, StudioFingerprint(Prompt));
    finally
      Request.Free;
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.PasteReply(RequestObject: TJSONObject): TJSONObject;
var
  Data, Request, Book, Proposals: TJSONObject;
  Parsed: TSynthAgentReply;
  Id, ProposalId, RequestId: string;
  HasRequestId: boolean;
begin
  RequestId := TextOf(RequestObject, 'request', HasRequestId);
  Parsed := SynthParseAgentReply(RequiredTextOf(RequestObject, 'reply'));
  FLock.Enter;
  try
    Data := ReadProject(RequestObject);
    Request := nil;
    Book := nil;
    Proposals := nil;
    try
      Id := Data.Get('id', '');
      Request := ReadRequest(Id);
      if Request = nil then
        raise Refused(400, 'ask_first', 'Ask an agent first (the hand-off is made then).');
      if HasRequestId and (RequestId <> Request.Get('id', '')) then
        raise Refused(409, 'request_changed', 'Another prompt replaced this one. Review the latest prompt before using a reply.');
      VersionEntry(Data, Request.Get('base', 0));
      Book := ReadNotes(Id);
      Proposals := ReadProposals(Id);
      ProposalId := AddProposal(Data, Book, Proposals, Parsed.HasBlock, Parsed.Block, Parsed.NoteIds,
        Parsed.Lines, Parsed.HasSummary, Parsed.Summary, '', 'paste', Request.Get('base', 0),
        Request.Get('id', ''), true);
      Result := StateJSON(Data);
      Result.Add('proposal', ProposalId);
    finally
      Proposals.Free;
      Book.Free;
      Request.Free;
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.DecideProposal(RequestObject: TJSONObject; Keep: boolean): TJSONObject;
var
  Data, Book, Proposals, Proposal, Entry, Note, Answer: TJSONObject;
  Items, Answers: TJSONArray;
  ItemPos, NotePos, AnswerPos, Number: integer;
  Id, ProposalId, Status, NewStatus: string;
begin
  ProposalId := RequiredTextOf(RequestObject, 'id');
  FLock.Enter;
  try
    Data := ReadProject(RequestObject);
    Book := nil;
    Proposals := nil;
    try
      Id := Data.Get('id', '');
      Book := ReadNotes(Id);
      Proposals := ReadProposals(Id);
      Items := Proposals.Arrays['proposals'];
      Proposal := nil;
      for ItemPos := 0 to Items.Count - 1 do
        if (Items[ItemPos] is TJSONObject) and (Items.Objects[ItemPos].Get('id', '') = ProposalId) then
          Proposal := Items.Objects[ItemPos];
      if Proposal = nil then
        raise Refused(404, 'proposal_unknown', Format('There is no proposal "%s" in this session.' +
          ' Reload the page to see its proposals.', [WebUIOneLineStart(ProposalId, csSynthStudioQuotedBytes)]));
      Status := Proposal.Get('status', '');
      if (Status <> 'pending') and (Status <> 'invalid') then
        raise Refused(400, 'proposal_decided', Format('Proposal %s was already %s.', [ProposalId, Status]));
      if Keep and (Status = 'invalid') then
        raise Refused(400, 'proposal_invalid', Format('Proposal %s has problems: it cannot be kept.', [ProposalId]));
      if Keep then NewStatus := 'kept' else NewStatus := 'discarded';
      Proposal.Strings['status'] := NewStatus;
      Number := VersionNumberOf(Proposal.Find('version'));
      if Number <> 0 then
      begin
        if Keep then
        begin
          MakeCurrent(Data, Number);
          // The notes it explained are resolved.
          if Proposal.Find('explanations') is TJSONObject then
            for ItemPos := 0 to Proposal.Objects['explanations'].Count - 1 do
              for NotePos := 0 to Book.Arrays['notes'].Count - 1 do
              begin
                Note := Book.Arrays['notes'].Objects[NotePos];
                if Note.Get('id', '') <> Proposal.Objects['explanations'].Names[ItemPos] then continue;
                Note.Strings['status'] := 'resolved';
              end;
        end
        else
        begin
          // Its version stays in the history, named as discarded (once: a decide repeated after a crash).
          // Kept, then cut short by a crash: the version is current, and is not discarded under the user.
          if Number = VersionNumberOf(Data.Find('current')) then
            raise Refused(409, 'proposal_current', Format('Proposal %s''s version is the current one: keep ' +
              'it, or switch to another version first.', [ProposalId]));
          Entry := VersionEntry(Data, Number);
          if Copy(Entry.Get('label', ''), 1, 13) <> 'discarded '#$C2#$B7' ' then
            Entry.Strings['label'] := SynthFirstChars('discarded '#$C2#$B7' ' + Entry.Get('label', ''),
              csSynthStudioLabelMaxChars);
        end;
        for NotePos := 0 to Book.Arrays['notes'].Count - 1 do
        begin
          Answers := Book.Arrays['notes'].Objects[NotePos].Find('answers') as TJSONArray;
          if Answers = nil then continue;
          for AnswerPos := 0 to Answers.Count - 1 do
            if Answers[AnswerPos] is TJSONObject then
            begin
              Answer := Answers.Objects[AnswerPos];
              if Answer.Get('proposal', '') <> ProposalId then continue;
              Answer.Strings['status'] := NewStatus;
            end;
        end;
      end;
      // proposals.json last: until it is saved the proposal reads pending, and deciding again
      // (every change above repeats to the same result) finishes what a crash left half done.
      SaveSession(Data);
      SaveNotes(Id, Book);
      SaveDocFile(SessionDir(Id) + csProposalsFile, Proposals, 'proposals_not_saved');
      Result := StateJSON(Data);
    finally
      Proposals.Free;
      Book.Free;
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.SessionIds(): TStringList;
var
  Info: TSearchRec;
begin
  Result := TStringList.Create;
  if IsPlainDir(FSessionsDir) and (FindFirst(FSessionsDir + '*', faDirectory, Info) = 0) then
  try
    repeat
      if IsSynthSessionId(Info.Name) and IsPlainDir(SessionDir(Info.Name)) and
        IsRegularFile(SessionDir(Info.Name) + csSessionFile) then Result.Add(Info.Name);
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
  end;
end;

function TWebUISynthSessionStore.ListJSON(): TJSONArray;
var
  Ids: TStringList;
  IdPos: integer;
  Data: TJSONData;
  Versions: TJSONData;
  Item: TJSONObject;
begin
  Result := TJSONArray.Create();
  Ids := nil;
  FLock.Enter;
  try
    Ids := SessionIds();
    Ids.Sort;
    for IdPos := Ids.Count - 1 downto 0 do
    begin
      if Result.Count >= csSynthStudioListedSessions then break;
      // A session.json that cannot be read is left out.
      Data := nil;
      try
        Data := ReadJSONFile(SessionDir(Ids[IdPos]) + csSessionFile);
      except
        FreeAndNil(Data);
      end;
      try
        if not (Data is TJSONObject) or TJSONObject(Data).Get('trashed', false) then continue;
        Item := TJSONObject.Create(['id', Ids[IdPos]]);
        with TJSONObject(Data) do
        begin
          if Find('title') <> nil then Item.Add('title', Find('title').Clone)
          else Item.Add('title', TJSONNull.Create());
          if Find('preset') <> nil then Item.Add('preset', Find('preset').Clone)
          else Item.Add('preset', TJSONNull.Create());
          if Find('created') <> nil then Item.Add('created', Find('created').Clone)
          else Item.Add('created', TJSONNull.Create());
          Versions := Find('versions');
        end;
        if Versions is TJSONArray then Item.Add('versions', Versions.Count)
        else Item.Add('versions', 0);
        Result.Add(Item);
      finally
        Data.Free;
      end;
    end;
  finally
    FLock.Leave;
    Ids.Free;
  end;
end;

function TWebUISynthSessionStore.RenderSource(const Id: string;
  Version: integer; out Number: integer): string;
var
  Title: string;
begin
  Result := RenderSource(Id, Version, Number, Title);
end;

function TWebUISynthSessionStore.RenderSource(const Id: string;
  Version: integer; out Number: integer; out Title: string): string;
var
  Data: TJSONObject;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      Number := ChosenVersion(Data, Version);
      Result := VersionText(Data, Number);
      Title := Data.Get('title', '');
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

{ variation batches (variations.py VariationBatches, app.make_variations, app.keep_variation) }

// variations.BATCH_ID: b and four digits.
function IsBatchId(const Batch: string): boolean;
var
  CharPos: integer;
begin
  Result := (Length(Batch) = 5) and (Batch[1] = 'b');
  for CharPos := 2 to Length(Batch) do
    Result := Result and (Batch[CharPos] in ['0'..'9']);
end;

// The batch numbers below Dir (variations/), lowest first.
function BatchNumbers(const Dir: string): TStringList;
var
  Info: TSearchRec;
begin
  Result := TStringList.Create;
  if FindFirst(Dir + 'b*', faDirectory, Info) = 0 then
  try
    repeat
      if ((Info.Attr and faDirectory) <> 0) and IsBatchId(Info.Name) then Result.Add(Info.Name);
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
  end;
  Result.Sort;
end;

function TWebUISynthSessionStore.BatchDir(const Id, Batch: string): string;
begin
  if not IsBatchId(Batch) then
    raise Refused(400, 'batch_invalid', 'variations: not a batch id: ' + SynthTextRepr(
      WebUIOneLineStart(Batch, csSynthStudioQuotedBytes)));
  Result := SessionDir(Id) + csVariationsFolder + DirectorySeparator + Batch + DirectorySeparator;
end;

function TWebUISynthSessionStore.ReadBatchDoc(const Id, Batch: string): TJSONObject;
var
  Data: TJSONData;
begin
  Data := nil;
  try
    Data := ReadJSONFile(BatchDir(Id, Batch) + csBatchFile);
  except
    on ESynthStudioRefused do raise;
    on Exception do FreeAndNil(Data);
  end;
  if not (Data is TJSONObject) or not (TJSONObject(Data).Find('items') is TJSONArray) then
  begin
    Data.Free;
    raise Refused(404, 'batch_unknown', Format('variations: no batch %s in this session', [Batch]));
  end;
  Result := TJSONObject(Data);
end;

function TWebUISynthSessionStore.BatchItem(Doc: TJSONObject; const Letter: string): TJSONObject;
var
  Items: TJSONArray;
  ItemPos: integer;
begin
  if (Length(Letter) <> 1) or (Pos(Letter, csSynthStudioVariationLetters) = 0) then
    raise Refused(400, 'letter_invalid', Format('variations: no candidate %s (a to d)',
      [SynthTextRepr(WebUIOneLineStart(Letter, csSynthStudioQuotedBytes))]));
  Items := Doc.Arrays['items'];
  for ItemPos := 0 to Items.Count - 1 do
    if (Items[ItemPos] is TJSONObject) and (Items.Objects[ItemPos].Get('letter', '') = Letter) then
      Exit(Items.Objects[ItemPos]);
  raise Refused(404, 'candidate_unknown', Format('variations: no candidate %s in batch %s',
    [Letter, Doc.Get('id', '')]));
end;

function TWebUISynthSessionStore.VariationSource(const Id: string; Version: integer;
  const Batch, Letter: string; HasBatch, HasLetter: boolean): TJSONObject;
var
  Data, Doc, Item: TJSONObject;
  Chain: TJSONArray;
  Number: integer;
  Text: string;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      if HasBatch then
      begin
        // "More like this": the candidate's text, led by its kind, its label added to the chain.
        if not HasLetter then
          raise Refused(400, 'letter_missing', 'variations: more like this needs the batch and the' +
            ' candidate''s letter');
        Doc := ReadBatchDoc(Id, Batch);
        try
          Item := BatchItem(Doc, Letter);
          Text := CandidateTextOf(BatchDir(Id, Batch), Letter, Batch);
          if Doc.Find('chain') is TJSONArray then Chain := TJSONArray(Doc.Arrays['chain'].Clone)
          else Chain := TJSONArray.Create;
          Chain.Add(Item.Get('label', ''));
          Result := TJSONObject.Create(['root', Doc.Get('root', 0), 'base', TJSONObject.Create([
            'batch', Batch, 'letter', Letter]), 'first', Item.Get('kind', ''), 'chain', Chain, 'text', Text]);
        finally
          Doc.Free;
        end;
      end
      else
      begin
        Number := ChosenVersion(Data, Version);
        Result := TJSONObject.Create(['root', Number, 'base', TJSONObject.Create(['version', Number]),
          'first', TJSONNull.Create(), 'chain', TJSONArray.Create(), 'text', VersionText(Data, Number)]);
      end;
      Result.Add('title', Data.Get('title', ''));
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.AddBatch(const Id: string; Source: TJSONObject; Shuffle: integer;
  const Found: TSynthVariations; MadeSeconds: double): TJSONObject;
var
  Older, Data: TJSONObject;
  Numbers: TStringList;
  Number, ItemPos: integer;
  Batch, Dir: string;
  Items: TJSONArray;
  First: TJSONData;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      KeepVersion(Data, Source.Get('root', 0), true);
    finally
      Data.Free;
    end;
    Numbers := BatchNumbers(SessionDir(Id) + csVariationsFolder + DirectorySeparator);
    try
      Number := 1;
      if Numbers.Count > 0 then Number := StrToInt(Copy(Numbers[Numbers.Count - 1], 2, 4)) + 1;
      if Number > 9999 then
        raise Refused(409, 'batches_full', 'variations: this session has 9999 batches; start' +
          ' another session to make more.');
      // Newest batch wins: the one before it no longer runs.
      if Numbers.Count > 0 then
      begin
        Older := nil;
        try
          Older := ReadBatchDoc(Id, Numbers[Numbers.Count - 1]);
          if Older.Get('state', '') = 'running' then
          begin
            Older.Strings['state'] := 'stopped';
            Older.Strings['progress'] := 'stopped (a newer batch was asked for)';
            SaveDocFile(BatchDir(Id, Numbers[Numbers.Count - 1]) + csBatchFile, Older, 'batch_not_saved');
          end;
        except
          // An unreadable older batch is left as it is.
          on ESynthStudioRefused do ;
        end;
        Older.Free;
      end;
    finally
      Numbers.Free;
    end;
    Batch := Format('b%.4d', [Number]);
    Dir := BatchDir(Id, Batch);
    if not ForceDirectories(Dir) then
      raise Refused(500, 'batch_not_saved', Format('The folder %s could not be made. Check that the' +
        ' data folder is writable, then try again.', [Dir]));
    Items := TJSONArray.Create;
    for ItemPos := 0 to Min(High(Found), Length(csSynthStudioVariationLetters) - 1) do
    begin
      if not WriteFileReplacing(Dir + csSynthStudioVariationLetters[ItemPos + 1] + '.json', Found[ItemPos].Text) then
      begin
        Items.Free;
        raise Refused(500, 'batch_not_saved', Format('The file %s could not be written. Check that the' +
          ' data folder is writable, then try again.', [Dir + csSynthStudioVariationLetters[ItemPos + 1] + '.json']));
      end;
      Items.Add(TJSONObject.Create(['letter', Copy(csSynthStudioVariationLetters, ItemPos + 1, 1), 'kind',
        Found[ItemPos].Kind, 'name', Found[ItemPos].Name, 'label', Found[ItemPos].LabelText, 'status',
        'waiting', 'key', TJSONNull.Create(), 'render', TJSONNull.Create(), 'check', TJSONNull.Create(),
        'kept', TJSONNull.Create(), 'error', TJSONNull.Create()]));
    end;
    if Source.Get('first', '') = '' then First := TJSONNull.Create()
    else First := TJSONString.Create(Source.Get('first', ''));
    Result := TJSONObject.Create(['format', csSynthStudioBatchFormat, 'id', Batch, 'created', NowText(),
      'root', Source.Get('root', 0), 'base', Source.Objects['base'].Clone, 'shuffle', Shuffle, 'first',
      First, 'chain', Source.Arrays['chain'].Clone, 'state', 'running', 'progress', 'waiting to render',
      'items', Items, 'timing', TJSONObject.Create(['made', SynthRoundedJSON(MadeSeconds, 3)])]);
    try
      SaveDocFile(Dir + csBatchFile, Result, 'batch_not_saved');
    except
      Result.Free;
      raise;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.ReadBatch(const Id, Batch: string): TJSONObject;
begin
  FLock.Enter;
  try
    ReadSession(Id).Free;
    Result := ReadBatchDoc(Id, Batch);
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.ListBatches(const Id: string): TJSONArray;
const
  csListed: array[0..5] of string = ('id', 'created', 'root', 'base', 'shuffle', 'chain');
  csItemListed: array[0..4] of string = ('letter', 'kind', 'label', 'kept', 'status');
var
  Numbers: TStringList;
  NumberPos, ItemPos: integer;
  Doc, Line, Item: TJSONObject;
  Items: TJSONArray;
  Name: string;
begin
  Result := TJSONArray.Create;
  FLock.Enter;
  try
    ReadSession(Id).Free;
    Numbers := BatchNumbers(SessionDir(Id) + csVariationsFolder + DirectorySeparator);
    try
      // The newest csSynthStudioListedBatches only: a session's batches grow without bound.
      for NumberPos := Numbers.Count - 1 downto Max(0, Numbers.Count - csSynthStudioListedBatches) do
      begin
        Doc := nil;
        try
          Doc := ReadBatchDoc(Id, Numbers[NumberPos]);
        except
          on ESynthStudioRefused do Doc := nil;
        end;
        if Doc = nil then continue;
        try
          Line := TJSONObject.Create;
          Result.Add(Line);
          for Name in csListed do
            if Doc.Find(Name) <> nil then Line.Add(Name, Doc.Find(Name).Clone)
            else Line.Add(Name, TJSONNull.Create());
          Line.Add('state', Doc.Get('state', ''));
          Items := TJSONArray.Create;
          Line.Add('items', Items);
          for ItemPos := 0 to Doc.Arrays['items'].Count - 1 do
            if Doc.Arrays['items'][ItemPos] is TJSONObject then
            begin
              Item := TJSONObject.Create;
              Items.Add(Item);
              for Name in csItemListed do
                if Doc.Arrays['items'].Objects[ItemPos].Find(Name) <> nil then
                  Item.Add(Name, Doc.Arrays['items'].Objects[ItemPos].Find(Name).Clone)
                else Item.Add(Name, TJSONNull.Create());
            end;
        finally
          Doc.Free;
        end;
      end;
    finally
      Numbers.Free;
    end;
  except
    Result.Free;
    FLock.Leave;
    raise;
  end;
  FLock.Leave;
end;

function TWebUISynthSessionStore.CandidateTextOf(const Dir, Letter, Batch: string): string;
begin
  try
    Result := ReadFileBytes(Dir + Letter + '.json');
  except
    raise Refused(404, 'candidate_unknown', Format('variations: no candidate %s in batch %s',
      [Letter, Batch]));
  end;
end;

function TWebUISynthSessionStore.CandidateText(const Id, Batch, Letter: string): string;
var
  Doc: TJSONObject;
begin
  FLock.Enter;
  try
    ReadSession(Id).Free;
    Doc := ReadBatchDoc(Id, Batch);
    try
      BatchItem(Doc, Letter);
    finally
      Doc.Free;
    end;
    Result := CandidateTextOf(BatchDir(Id, Batch), Letter, Batch);
  finally
    FLock.Leave;
  end;
end;

procedure TWebUISynthSessionStore.ChangeBatch(const Id, Batch: string; Change: TJSONObject);
var
  Doc, Item, Fields: TJSONObject;
  ItemPos, FieldPos: integer;
  Node: TJSONData;
begin
  FLock.Enter;
  try
    Doc := ReadBatchDoc(Id, Batch);
    try
      Node := Change.Find('items');
      if Node is TJSONObject then
        for ItemPos := 0 to Node.Count - 1 do
        begin
          Item := BatchItem(Doc, TJSONObject(Node).Names[ItemPos]);
          Fields := TJSONObject(Node).Objects[TJSONObject(Node).Names[ItemPos]];
          for FieldPos := 0 to Fields.Count - 1 do
          begin
            Item.Delete(Fields.Names[FieldPos]);
            Item.Add(Fields.Names[FieldPos], Fields.Items[FieldPos].Clone);
          end;
        end;
      Node := Change.Find('timing');
      if (Node is TJSONObject) and (Doc.Find('timing') is TJSONObject) then
        for FieldPos := 0 to Node.Count - 1 do
        begin
          Doc.Objects['timing'].Delete(TJSONObject(Node).Names[FieldPos]);
          Doc.Objects['timing'].Add(TJSONObject(Node).Names[FieldPos], Node.Items[FieldPos].Clone);
        end;
      // A batch replaced by a newer one (or ended) keeps its state; its items still take results.
      if Doc.Get('state', '') = 'running' then
      begin
        if Change.Find('state') <> nil then Doc.Strings['state'] := Change.Get('state', '');
        if Change.Find('progress') <> nil then Doc.Strings['progress'] := Change.Get('progress', '');
      end;
      SaveDocFile(BatchDir(Id, Batch) + csBatchFile, Doc, 'batch_not_saved');
    finally
      Doc.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUISynthSessionStore.KeepVariation(const Id, Batch, Letter: string): TJSONObject;
var
  Data, Doc, Item: TJSONObject;
  Text, KeptLabel: string;
  CandidateScore: TSynthScore;
  Problems, Chain, Versions: TJSONArray;
  ChainPos, Number, Parent, VersionPos: integer;
begin
  FLock.Enter;
  try
    Data := ReadSession(Id);
    Doc := nil;
    try
      Doc := ReadBatchDoc(Id, Batch);
      Item := BatchItem(Doc, Letter);
      Number := VersionNumberOf(Item.Find('kept'));
      if Number <> 0 then
      begin
        // Kept before: no second version, that one becomes current.
        if Number <> VersionNumberOf(Data.Find('current')) then
        begin
          MakeCurrent(Data, Number);
          SaveSession(Data);
        end;
        Exit(StateJSON(Data));
      end;
      Text := CandidateTextOf(BatchDir(Id, Batch), Letter, Batch);
      if not SynthStudioCheckScore(Text, CandidateScore, Problems) then
      begin
        KeptLabel := '';
        if Problems.Count > 0 then KeptLabel := Problems.Objects[0].Get('sentence', '');
        Problems.Free;
        raise Refused(400, 'candidate_problems', Format('variations: candidate %s has problems (%s)',
          [Letter, KeptLabel]));
      end;
      // "variation: " and the labels of the chain that led to it, cut to the label's limit.
      KeptLabel := '';
      Chain := Doc.Get('chain', TJSONArray(nil));
      if Chain <> nil then
        for ChainPos := 0 to Chain.Count - 1 do
          if Chain.Items[ChainPos].JSONType = jtString then
            KeptLabel := KeptLabel + Chain.Strings[ChainPos] + '; ';
      KeptLabel := 'variation: ' + KeptLabel + Item.Get('label', '');
      if CharCount(KeptLabel) > csSynthStudioLabelMaxChars then
        KeptLabel := SynthFirstChars(KeptLabel, csSynthStudioLabelMaxChars - 1) + #$E2#$80#$A6;
      Parent := ChosenVersion(Data, Doc.Get('root', 0));
      // A keep whose batch.json was not saved left its version: found again (same origin, parent,
      // label and text), it becomes current instead of a second one.
      Number := 0;
      Versions := Data.Arrays['versions'];
      for VersionPos := Versions.Count - 1 downto 0 do
        if (Versions.Items[VersionPos] is TJSONObject) and
          (Versions.Objects[VersionPos].Get('origin', '') = 'variation') and
          (VersionNumberOf(Versions.Objects[VersionPos].Find('parent')) = Parent) and
          (Versions.Objects[VersionPos].Get('label', '') = KeptLabel) and
          (VersionText(Data, Versions.Objects[VersionPos].Get('number', 0)) = NormalText(Text)) then
        begin
          Number := Versions.Objects[VersionPos].Get('number', 0);
          break;
        end;
      if Number = 0 then Number := AddVersion(Data, Text, 'variation', KeptLabel, Parent, true)
      else
      begin
        MakeCurrent(Data, Number);
        SaveSession(Data);
      end;
      Item.Delete('kept');
      Item.Add('kept', Number);
      SaveDocFile(BatchDir(Id, Batch) + csBatchFile, Doc, 'batch_not_saved');
      Result := StateJSON(Data);
    finally
      Doc.Free;
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

{ TWebUISynthStudioRenderJob }

// As app._render_whole writes the audition WAV: louder, then clipped.
procedure WriteListeningWav(const FileName: string; const Channels: TSynthChannels);
var
  Listen: TSynthChannels;
  ChannelPos, SamplePos: integer;
  Level: double;
begin
  Level := Power(10, csSynthStudioAuditionGainDb / 20);
  SetLength(Listen, Length(Channels));
  for ChannelPos := 0 to High(Channels) do
  begin
    SetLength(Listen[ChannelPos], Length(Channels[ChannelPos]));
    for SamplePos := 0 to High(Channels[ChannelPos]) do
      Listen[ChannelPos][SamplePos] := EnsureRange(Channels[ChannelPos][SamplePos] *
        Level, -1.0, 1.0);
  end;
  SynthWriteWav(FileName, Listen);
end;

// The track keys of a score's text (read before by SynthStudioCheckScore as Score).
function TrackKeysOf(const Text: string; const Score: TSynthScore): TSynthTrackKeys;
var
  Data: TJSONData;
begin
  Data := SynthParseScoreJSON(Text);
  try
    Result := SynthTrackKeys(Data, Score, SynthStudioBuildStamp);
  finally
    Data.Free;
  end;
end;

constructor TWebUISynthStudioRenderJob.Create(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const AScore: TSynthScore; const AScoreText: string;
  AStepDelayMs: integer; AStems: TSynthStemCache; const AKeys: TSynthTrackKeys;
  const AShownTitle: string);
begin
  inherited CreateForScore(AStore, ASettings, AScore, AScoreText, AStepDelayMs,
    csWebUISynthRenderKind, AShownTitle);
  Settings.Add('temporary_preview', true);
  AddCompanion('listen', csListenExtension);
  FStems := TSynthScoreStems.Create(AStems, AScore, AKeys);
end;

destructor TWebUISynthStudioRenderJob.Destroy;
begin
  FStems.Free;
  inherited Destroy;
end;

procedure TWebUISynthStudioRenderJob.PrepareScoreOptions(var Options: TSynthRenderOptions);
begin
  Options.OnKeptStem := @FStems.KeptStem;
  Options.OnStemRendered := @FStems.StemRendered;
  FStems.MakeRoomForMissing;
end;

procedure TWebUISynthStudioRenderJob.Execute();
begin
  FStartTick := GetTickCount64;
  inherited Execute();
end;

procedure TWebUISynthStudioRenderJob.ScoreWritten(const Channels: TSynthChannels;
  const Render: TSynthRender; Info: TJSONObject);
var
  Meters: TJSONObject;
  Levels: TSynthSignal;
  Frames, Stems: TJSONArray;
  TrackPos, FramePos, FrameCount: integer;
begin
  WriteListeningWav(CompanionTempName(csListenExtension), Channels);
  // app._render_whole's facts: the mix's gain and each stem's level per 50 ms as heard.
  Info.Add('mix_gain', SynthNumberJSON(Render.Gain));
  Info.Add('meter_seconds', SynthNumberJSON(csSynthMeterSeconds));
  FrameCount := Ceil(Length(Channels[0]) / (csSynthMeterSeconds * csSynthRate));
  Meters := TJSONObject.Create;
  Info.Add('meters', Meters);
  for TrackPos := 0 to High(Score.Tracks) do
  begin
    Levels := SynthMeterLevels(FStems.Powers[TrackPos], FrameCount, Render.Gain *
      Power(10, csSynthStudioAuditionGainDb / 20));
    Frames := TJSONArray.Create;
    Meters.Add(Score.Tracks[TrackPos].Name, Frames);
    for FramePos := 0 to High(Levels) do Frames.Add(SynthRoundedJSON(Levels[FramePos], 1));
  end;
  Stems := TJSONArray.Create;
  Info.Add('stems_rendered', Stems);
  for TrackPos := 0 to High(FStems.RenderedNames) do Stems.Add(FStems.RenderedNames[TrackPos]);
  Stems := TJSONArray.Create;
  Info.Add('stems_scaled', Stems);
  for TrackPos := 0 to High(FStems.ScaledNames) do Stems.Add(FStems.ScaledNames[TrackPos]);
  Info.Add('render_key', Settings.Get('render_key', ''));
  Info.Add('seconds', SynthNumberJSON(RoundTo(Length(Channels[0]) / csSynthRate, -3)));
  Info.Add('samples', Length(Channels[0]));
  Info.Add('first_sample', TJSONInt64Number.Create(Render.FirstSample));
  Info.Add('loop', Score.Loop);
  Info.Add('audition_gain_db', SynthNumberJSON(csSynthStudioAuditionGainDb));
  Info.Add('pass_samples', TJSONInt64Number.Create(SynthScoreSamples(Score)));
  Info.Add('bar_samples', TJSONInt64Number.Create(Score.Bar));
  Info.Add('render_seconds', SynthNumberJSON(RoundTo((GetTickCount64 -
    FStartTick) / 1000, -2)));
end;

{ TWebUISynthStudioMixJob }

constructor TWebUISynthStudioMixJob.Create(AOutputs: TWebUIOutputStore;
  AStems: TSynthStemCache; const AOutputId, AExtension: string;
  const AScore: TSynthScore; const AKeys: TSynthTrackKeys; const Muted: TStringArray;
  const AWhole: TSynthMixFacts);
var
  ShownTitle, Name: string;
  TrackPos: integer;
begin
  ShownTitle := AScore.Title;
  if ShownTitle = '' then ShownTitle := 'score';
  inherited Create(csWebUISynthRenderKind, WebUIJobTitle('Synth', ShownTitle +
    ' without ' + WebUIListText(Muted, false, ' and ')), wjlCompute);
  FOutputs := AOutputs;
  FStems := TSynthScoreStems.Create(AStems, AScore, AKeys);
  FOutputId := AOutputId;
  FExtension := AExtension;
  FScore := AScore;
  FWhole := AWhole;
  SetLength(FIsMuted, Length(AScore.Tracks));
  for TrackPos := 0 to High(AScore.Tracks) do
    for Name in Muted do
      if AScore.Tracks[TrackPos].Name = Name then FIsMuted[TrackPos] := true;
end;

function TWebUISynthStudioMixJob.RenderProgress(
  const Progress: TSynthRenderProgress): boolean;
begin
  ReportProgress(-1, 0, 0, 'Rendering ' + Progress.TrackName);
  Result := not CancelRequested;
end;

destructor TWebUISynthStudioMixJob.Destroy;
begin
  FStems.Free;
  inherited Destroy;
end;

function TWebUISynthStudioMixJob.MixedStem(TrackPos: integer;
  out Stem: TSynthTrackStem): boolean;
var
  Options: TSynthRenderOptions;
begin
  Result := false;
  if FIsMuted[TrackPos] then exit;
  Result := FStems.KeptStem(TrackPos, Stem);
  if Result then exit;
  // Not kept and not to be rendered here: the mix stops (MixKept answers false).
  if not FMayRender then Abort;
  // Rendered one at a time and kept (stems.py streamed fetch).
  FStems.MakeRoomForMissing;
  Options := SynthDefaultRenderOptions;
  Options.OnProgress := @RenderProgress;
  Stem := SynthRenderTrackStem(FScore, TrackPos, Options);
  FStems.StemRendered(TrackPos, Stem);
  Result := true;
end;

function TWebUISynthStudioMixJob.MixKept(): boolean;
var
  Render: TSynthRender;
begin
  try
    Render := SynthMixTrackStems(FScore, SynthDefaultRenderOptions, @MixedStem, FWhole);
  except
    on EAbort do exit(false);
  end;
  try
    WriteListeningWav(FOutputs.TempFileName(csWebUISynthRenderKind, FOutputId,
      FExtension), Render.Channels);
  except
    DeleteFile(FOutputs.TempFileName(csWebUISynthRenderKind, FOutputId, FExtension));
    raise;
  end;
  if not FOutputs.PublishItemFile(csWebUISynthRenderKind, FOutputId, FExtension) then
    raise Refused(500, 'mix_not_saved', 'The listening mix could not be written' +
      ' beside the render (it may have been deleted). Press play again.');
  Result := true;
end;

procedure TWebUISynthStudioMixJob.Execute();
begin
  FMayRender := true;
  ReportProgress(-1, 0, 0, 'Mixing the tracks that play');
  MixKept();
end;

{ TWebUISynthStudioCheckJob }

constructor TWebUISynthStudioCheckJob.Create(AStems: TSynthStemCache;
  const AScore: TSynthScore; const AKeys: TSynthTrackKeys; const AKey, ADocFile,
  ALevelsFile, AShownTitle: string);
var
  ShownTitle: string;
begin
  ShownTitle := AShownTitle;
  if ShownTitle = '' then ShownTitle := AScore.Title;
  if ShownTitle = '' then ShownTitle := 'score';
  inherited Create(csWebUISynthRenderKind, WebUIJobTitle('Synth', 'checking ' +
    ShownTitle), wjlCompute);
  FStems := TSynthScoreStems.Create(AStems, AScore, AKeys);
  FScore := AScore;
  FKey := AKey;
  FDocFile := ADocFile;
  FLevelsFile := ALevelsFile;
end;

destructor TWebUISynthStudioCheckJob.Destroy;
begin
  FStems.Free;
  inherited Destroy;
end;

function TWebUISynthStudioCheckJob.CheckProgress(
  const Progress: TSynthRenderProgress): boolean;
begin
  if Progress.IsChecking then
    ReportProgress(Progress.Fraction, 0, 0, 'Checking the piece')
  else if Progress.TrackPos < Progress.TrackCount then
    ReportProgress(-1, Progress.TrackPos, Progress.TrackCount, Format(
      'Track %d of %d: %s', [Progress.TrackPos + 1, Progress.TrackCount,
      Progress.TrackName]))
  else ReportProgress(-1, 0, 0, 'Mixing the tracks');
  Result := not CancelRequested;
end;

// Writes Bytes to FileName through a temporary file, so a reader never sees half of it.
procedure SaveWholeFile(const FileName, Bytes: string);
begin
  ForceDirectories(ExtractFilePath(FileName));
  SaveTextFile(FileName + '.tmp', Bytes);
  DeleteFile(FileName);
  if not RenameFile(FileName + '.tmp', FileName) then
    raise Exception.Create('The check could not be kept in ' + ExtractFilePath(FileName) +
      '. Check that the data folder is writable, then play again.');
end;

procedure TWebUISynthStudioCheckJob.Execute();
var
  Options: TSynthRenderOptions;
  Render: TSynthRender;
  Report: TSynthCheckReport;
  Doc, Spectrogram: TJSONObject;
  Levels, Level: string;
  ValuePos, FindingPos: integer;
  StartTick: QWord;
begin
  StartTick := GetTickCount64;
  ReportProgress(-1, 0, 0, 'Checking the piece');
  Options := SynthDefaultRenderOptions;
  Options.ThreadCount := NeuralDefaultThreadCount;
  Options.OnProgress := @CheckProgress;
  Options.OnKeptStem := @FStems.KeptStem;
  Options.OnStemRendered := @FStems.StemRendered;
  FStems.MakeRoomForMissing;
  Report := SynthCheckScore(FScore, Options, Render);
  Render.Channels := nil;
  CheckCancelled();
  // checks.report_doc: the report with the edits, its level, the spectrogram's numbers.
  Doc := SynthCheckJSON(Report, true);
  try
    Doc.Add('text', SynthCheckText(Report));
    Doc.Add('format', csSynthStudioCheckFormat);
    Doc.Add('key', FKey);
    Level := 'ok';
    for FindingPos := 0 to High(Report.Findings) do
      if Report.Findings[FindingPos].Level = sclFix then Level := 'fix'
      else if (Report.Findings[FindingPos].Level = sclNote) and (Level = 'ok') then Level := 'note';
    Doc.Add('level', Level);
    Doc.Objects['timings'].Add('check', SynthRoundedJSON((GetTickCount64 - StartTick) /
      1000, 2));
    Levels := '';
    with Report.Spectrogram do
      if Columns > 0 then
      begin
        Spectrogram := TJSONObject.Create(['rows', Rows, 'columns', Columns, 'hop', Hop]);
        Doc.Add('spectrogram', Spectrogram);
        Spectrogram.Add('px_per_second', SynthNumberJSON(csSynthRate / Hop));
        Spectrogram.Add('top_hz', SynthNumberJSON(csSynthSpectrogramTopHz));
        Spectrogram.Add('bottom_hz', SynthNumberJSON(csSynthSpectrogramBottomHz));
        Spectrogram.Add('low_db', SynthNumberJSON(csSynthSpectrogramLowDb));
        Spectrogram.Add('high_db', SynthNumberJSON(csSynthSpectrogramHighDb));
        Spectrogram.Add('voice_limit_db', SynthNumberJSON(csSynthCheckVoiceBarLimitDb));
        // One byte per value: 0 at low_db or under, 255 at high_db or over.
        SetLength(Levels, Length(Db));
        for ValuePos := 0 to High(Db) do
          Levels[ValuePos + 1] := Chr(Round(EnsureRange((Db[ValuePos] - csSynthSpectrogramLowDb) /
            (csSynthSpectrogramHighDb - csSynthSpectrogramLowDb), 0, 1) * 255));
      end
      else Doc.Add('spectrogram', TJSONNull.Create());
    // Complete: a Stop now no longer drops it.
    EndCancel();
    if Levels <> '' then SaveWholeFile(FLevelsFile, Levels);
    SaveWholeFile(FDocFile, Doc.AsJSON);
  finally
    Doc.Free;
  end;
end;

{ TWebUISynthStudioFeature }

function ValidPreviewLimit(const Text: string; out Bytes: int64): boolean;
begin
  Result := IsDecimalDigits(Text, 16) and TryStrToInt64(Text, Bytes) and
    (Bytes >= 1) and (Bytes <= csSynthPreviewMaxBytes);
end;

constructor TWebUISynthStudioFeature.Create(ASessions: TWebUISynthSessionStore;
  AOutputs: TWebUIOutputStore; AFfmpeg: TWebUIFfmpeg);
var
  LimitFile: string;
  LimitBytes: int64;
begin
  inherited Create;
  FSessions := ASessions;
  FOutputs := AOutputs;
  FFfmpeg := AFfmpeg;
  FExportLock := TCriticalSection.Create;
  FRenderLock := TCriticalSection.Create;
  FPreviewReaders := TStringList.Create;
  FPreviewUses := TStringList.Create;
  FKeyJobs := TWebUIHeldJobs.Create;
  FSessionJobs := TWebUIHeldJobs.Create;
  FRenderIds := TStringList.Create;
  FJobSessions := TStringList.Create;
  FStems := TSynthStemCache.Create(csSynthStemCacheBytes);
  FMixing := TStringList.Create;
  FCheckJobs := TWebUIHeldJobs.Create;
  FSessionChecks := TStringList.Create;
  FVariationRuns := TStringList.Create;
  FVariationRuns.OwnsObjects := true;
  FPreviewLimitBytes := csSynthPreviewDefaultBytes;
  LimitFile := FSessions.FSessionsDir + csPreviewLimitFile;
  if IsPlainDir(FSessions.FSessionsDir) and IsRegularFile(LimitFile) and (FileByteSize(LimitFile) <= 32) then
    try
      if ValidPreviewLimit(Trim(ReadFileBytes(LimitFile)), LimitBytes) then FPreviewLimitBytes := LimitBytes;
    except
      on E: EStreamError do WriteLn('Cannot read preview limit: ', E.Message);
    end;
  TrimPreviews('');
end;

destructor TWebUISynthStudioFeature.Destroy;
var
  RunPos: integer;
begin
  // A task still in the lane must not call back into a freed feature.
  FRenderLock.Enter;
  try
    FKeyJobs.ClearOnEnded();
    for RunPos := 0 to FVariationRuns.Count - 1 do
      with TWebUISynthVariationRun(FVariationRuns.Objects[RunPos]) do
        if Job <> nil then Job.OnEnded := nil;
    FVariationRuns.Free;
  finally
    FRenderLock.Leave;
  end;
  FKeyJobs.Free;
  FSessionJobs.Free;
  FRenderIds.Free;
  FJobSessions.Free;
  FStems.Free;
  FMixing.Free;
  FCheckJobs.Free;
  FSessionChecks.Free;
  FPreviewReaders.Free;
  FPreviewUses.Free;
  FRenderLock.Free;
  FExportLock.Free;
  inherited Destroy;
end;

procedure TWebUISynthStudioFeature.RegisterRoutes();
begin
  Handler.AddRoute('GET', csWebUISynthStudioPrefix, @HandleGet);
  Handler.AddRoute('POST', csWebUISynthStudioPrefix, @HandlePost);
  Handler.HandledOutputDir := FOutputs.KindDir(csWebUISynthRenderKind);
  Handler.OutputFileHandler := @HandlePreviewFile;
end;

procedure TWebUISynthStudioFeature.PreviewFileUse(const FileName: string; IsOpen: boolean);
var
  Name, Id: string;
  ReaderPos: integer;
begin
  Name := ExtractFileName(FileName);
  Id := Copy(Name, 1, Pos('.', Name) - 1);
  if not IsWebUITimeId(Id) then exit;
  FRenderLock.Enter;
  try
    if IsOpen then
    begin
      FPreviewReaders.Add(Id);
      FPreviewUses.Values[Id] := IntToStr(WebUIUnixMs());
    end
    else
    begin
      ReaderPos := FPreviewReaders.IndexOf(Id);
      if ReaderPos >= 0 then FPreviewReaders.Delete(ReaderPos);
      if FPreviewTrimPending and (FPreviewReaders.IndexOf(Id) < 0) then
        TrimPreviews(FNewestPreviewId, FNewestMix);
    end;
  finally
    FRenderLock.Leave;
  end;
end;

procedure TWebUISynthStudioFeature.HandlePreviewFile(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const FileName: string);
begin
  FRenderLock.Enter;
  try
    if FileExists(FileName) and not IsRegularFile(FileName) then SendError(AResponse, 404, 'Preview file not found.')
    else ServeResolvedFile(FileName, ARequest, AResponse, @PreviewFileUse);
  finally
    FRenderLock.Leave;
  end;
end;

procedure TWebUISynthStudioFeature.KeyJobReleased(const Key: string; Job: TWebUIJob);
begin
  if (Job.State = wjsDone) and (Job is TWebUISynthStudioRenderJob) and
    (TWebUISynthStudioRenderJob(Job).OutputId <> '') then
    FRenderIds.Values[Key] := TWebUISynthStudioRenderJob(Job).OutputId;
  if FJobSessions.IndexOfName(IntToStr(Job.Id)) >= 0 then
    FJobSessions.Delete(FJobSessions.IndexOfName(IntToStr(Job.Id)));
end;

procedure TWebUISynthStudioFeature.LeaveOlderRender(const SessionId: string;
  Job: TWebUIJob);
var
  Older: TWebUIJob;
  Waiting: string;
begin
  Older := FSessionJobs.Active(SessionId, true);
  if (Older = nil) or (Older = Job) then exit;
  Waiting := StringReplace(FJobSessions.Values[IntToStr(Older.Id)],
    ',' + SessionId + ',', ',', []);
  FJobSessions.Values[IntToStr(Older.Id)] := Waiting;
  if (Waiting <> '') and (Waiting <> ',') then exit;
  // No session waits on it any more: dropped if it has not started, marked so
  // that the page does not report it as stopped by the user.
  Older.SetResultValue('superseded', TJSONBoolean.Create(true));
  if not Older.CancelIfQueued() then
    Older.SetResultValue('superseded', TJSONBoolean.Create(false));
end;

procedure TWebUISynthStudioFeature.JoinRender(const SessionId: string; Job: TWebUIJob);
var
  Waiting: string;
begin
  Waiting := FJobSessions.Values[IntToStr(Job.Id)];
  if Waiting = '' then Waiting := ',';
  if Pos(',' + SessionId + ',', Waiting) = 0 then
    FJobSessions.Values[IntToStr(Job.Id)] := Waiting + SessionId + ',';
  if FSessionJobs.Active(SessionId, false) <> Job then
  begin
    Job.AddRef();
    FSessionJobs.Add(SessionId, Job);
  end;
end;

// True when Info has every field a cached render's answer copies.
function IsRenderInfo(Info: TJSONData): boolean;
const
  csNumberFields: array[0..8] of string = ('seconds', 'samples', 'render_seconds',
    'pass_samples', 'bar_samples', 'first_sample', 'channels', 'mix_gain', 'meter_seconds');
var
  Name: string;
  Loudness: TJSONData;
begin
  Result := false;
  if not (Info is TJSONObject) or
    not (TJSONObject(Info).Find('warnings') is TJSONArray) or
    not (TJSONObject(Info).Find('meters') is TJSONObject) then exit;
  // Null for a silent render.
  Loudness := TJSONObject(Info).Find('loudness_lufs');
  if not ((Loudness is TJSONNumber) or (Loudness is TJSONNull)) then exit;
  for Name in csNumberFields do
    if not (TJSONObject(Info).Find(Name) is TJSONNumber) then exit;
  Result := true;
end;

function TWebUISynthStudioFeature.FindRender(const Key: string): TJSONObject;
var
  Items: TJSONArray;
  ItemPos, Total: integer;
  Item: TJSONObject;
  Settings: TJSONData;
  Id, Folder: string;
begin
  Folder := FOutputs.KindDir(csWebUISynthRenderKind);
  if not IsPlainDir(FOutputs.OutputsDir) or not IsPlainDir(Folder) then Exit(nil);
  if not FIsRenderListRead then
  begin
    // Once per run: the renders an earlier run kept, oldest first so the newest wins.
    FIsRenderListRead := true;
    Items := FOutputs.ListJSON(csWebUISynthRenderKind, 0, MaxInt, Total);
    try
      for ItemPos := Items.Count - 1 downto 0 do
      begin
        Item := Items.Objects[ItemPos];
        Settings := Item.Find('settings');
        if (Settings is TJSONObject) and
          (TJSONObject(Settings).Get('render_key', '') <> '') then
          FRenderIds.Values[TJSONObject(Settings).Get('render_key', '')] :=
            Item.Get('id', '');
      end;
    finally
      Items.Free;
    end;
  end;
  Result := nil;
  Id := FRenderIds.Values[Key];
  if Id = '' then exit;
  if IsWebUITimeId(Id) then Result := FOutputs.ItemJSON(csWebUISynthRenderKind, Id);
  if (Result <> nil) and (Result.Get('kind', '') = csWebUISynthRenderKind) and
    (Result.Get('file', '') = Id + '.wav') and (Result.Get('listen_url', '') <> '') and
    (Result.Find('settings') is TJSONObject) and (Result.Objects['settings'].Get('render_key', '') = Key) and
    IsRenderInfo(Result.Find('info')) and (Result.Objects['info'].Get('render_key', '') = Key) and
    IsMasterFile(Folder + Id + '.' + csListenExtension, Result.Objects['info']) then exit;
  // A retry after a failed save must render again if the preview or its sidecar is damaged.
  FreeAndNil(Result);
  FRenderIds.Delete(FRenderIds.IndexOfName(Key));
end;

// app._slice_wav: frames Skip .. + SampleCount of the WAV Source, bit-exact, to Target.
procedure CutSection(const Source, Target: string; ChannelCount, FrameBytes: integer;
  Skip, SampleCount: Int64);
var
  Input, Output: TFileStream;
  FrameCount: Int64;
begin
  Input := TFileStream.Create(Source, fmOpenRead or fmShareDenyWrite);
  try
    FrameCount := Max(Int64(0), (Input.Size - csWavHeaderBytes) div FrameBytes);
    Skip := EnsureRange(Skip, 0, FrameCount);
    SampleCount := EnsureRange(SampleCount, 0, FrameCount - Skip);
    Output := TFileStream.Create(Target, fmCreate);
    try
      WriteWav16Header(Output, ChannelCount, csSynthRate, SampleCount);
      Input.Position := csWavHeaderBytes + Skip * FrameBytes;
      if SampleCount > 0 then Output.CopyFrom(Input, SampleCount * FrameBytes);
    finally
      Output.Free;
    end;
  finally
    Input.Free;
  end;
end;

procedure TWebUISynthStudioFeature.CutListeningSection(Item: TJSONObject;
  FirstSample, SampleCount: Int64; const Source, Extension: string);
var
  Id, SourceName: string;
  Info: TJSONObject;
  ChannelCount, FrameBytes: integer;
begin
  Id := Item.Get('id', '');
  Info := Item.Objects['info'];
  if IsMasterFile(FOutputs.ItemFileName(csWebUISynthRenderKind, Id, Extension), Info, SampleCount) then
    exit;
  // app._slice_wav: frames FirstSample .. + SampleCount of the listening WAV, bit-exact.
  ChannelCount := EnsureRange(Info.Get('channels', 2), 1, 2);
  FrameBytes := 2 * ChannelCount;
  SourceName := FOutputs.ItemFileName(csWebUISynthRenderKind, Id, Source);
  try
    CutSection(SourceName, FOutputs.TempFileName(csWebUISynthRenderKind, Id, Extension),
      ChannelCount, FrameBytes, FirstSample - Info.Get('first_sample', int64(0)),
      SampleCount);
  except
    on E: Exception do
    begin
      DeleteFile(FOutputs.TempFileName(csWebUISynthRenderKind, Id, Extension));
      raise Refused(500, 'section_not_saved', 'The section could not be cut' +
        ' from the render (it may have been deleted). Press play again.');
    end;
  end;
  if not FOutputs.PublishItemFile(csWebUISynthRenderKind, Id, Extension) then
    raise Refused(500, 'section_not_saved', 'The section could not be cut from' +
      ' the render (it may have been deleted). Press play again.');
  TrimPreviews(Id, Extension);
end;


function TWebUISynthStudioFeature.MutedMixJob(Item: TJSONObject;
  const Score: TSynthScore; const Text: string; const Muted: TStringArray;
  const Listening: string; out Pending: TWebUISynthStudioMixJob;
  out IsBeingMixed: boolean): TWebUIJob;
var
  Id, MixKey: string;
  Info: TJSONObject;
  Whole: TSynthMixFacts;
begin
  Result := nil;
  Pending := nil;
  IsBeingMixed := false;
  Id := Item.Get('id', '');
  Info := Item.Objects['info'];
  if IsMasterFile(FOutputs.ItemFileName(csWebUISynthRenderKind, Id, Listening), Info) then exit;
  MixKey := Id + '.' + Listening;
  IsBeingMixed := FMixing.IndexOf(MixKey) >= 0;
  if IsBeingMixed then exit;
  Result := FKeyJobs.Active(MixKey, true);
  if Result <> nil then exit;
  Whole.Gain := Info.Get('mix_gain', 1.0);
  Whole.SampleCount := Info.Get('samples', int64(0));
  Pending := TWebUISynthStudioMixJob.Create(FOutputs, FStems, Id, Listening, Score,
    TrackKeysOf(Text, Score), Muted, Whole);
  FMixing.Add(MixKey);
end;

procedure TWebUISynthStudioFeature.MakeMutedMix(Pending: TWebUISynthStudioMixJob;
  out MixSeconds: double);
var
  StartTick: QWord;
  IsMixed: boolean;
  MixKey: string;
begin
  MixKey := Pending.OutputId + '.' + Pending.Extension;
  StartTick := GetTickCount64;
  try
    IsMixed := Pending.MixKept();
  except
    FRenderLock.Enter;
    try
      FMixing.Delete(FMixing.IndexOf(MixKey));
      if FPreviewTrimPending then TrimPreviews(FNewestPreviewId, FNewestMix);
    finally
      FRenderLock.Leave;
    end;
    Pending.Release();
    raise;
  end;
  MixSeconds := -1;
  if IsMixed then MixSeconds := (GetTickCount64 - StartTick) / 1000;
  FRenderLock.Enter;
  try
    FMixing.Delete(FMixing.IndexOf(MixKey));
    // A stem is no longer kept: the mix renders it on the compute lane.
    if IsMixed then TrimPreviews(Pending.OutputId, Pending.Extension)
    else
    begin
      Pending.OnEnded := @VariationTaskEnded;
      FKeyJobs.Add(MixKey, Handler.JobSystem.SubmitHeld(Pending));
    end;
  finally
    FRenderLock.Leave;
  end;
  if IsMixed then Pending.Release();
end;

type
  TSynthListeningMix = record
    Muted: TStringArray;
    SectionPos: integer;
    Source, Extension: string;
  end;

function MixTag(const Text: string): string;
begin
  Result := Copy(LowerCase(SHA1Print(SHA1String(Text))), 1, 10);
end;

// Render tolerates tracks left over from an edit. Export requires every requested track.
function ListeningMixOf(RequestObject: TJSONObject; const Score: TSynthScore;
  const Played: string; ForExport: boolean): TSynthListeningMix;
const
  csMuteList = 'Send "mute" as a list of track names, such as ["kick"].';
var
  Tracks, Muted: TStringList;
  Node: TJSONData;
  NamePos, TrackPos, SectionPos: integer;
  SectionName, Names: string;
  IsSectionGiven: boolean;
begin
  Result.Muted := nil;
  Result.Source := csListenExtension;
  Node := FindRequestValue(RequestObject, 'mute');
  if Node <> nil then
  begin
    if not (Node is TJSONArray) then raise Refused(400, 'mute_invalid', csMuteList);
    Tracks := TStringList.Create;
    Muted := TStringList.Create;
    try
      Tracks.UseLocale := false;
      Tracks.CaseSensitive := ForExport;
      Tracks.Sorted := true;
      for TrackPos := 0 to High(Score.Tracks) do Tracks.Add(Score.Tracks[TrackPos].Name);
      Muted.UseLocale := false;
      Muted.CaseSensitive := true;
      Muted.Sorted := true;
      Muted.Duplicates := dupIgnore;
      for NamePos := 0 to Node.Count - 1 do
      begin
        if Node.Items[NamePos].JSONType <> jtString then raise Refused(400, 'mute_invalid', csMuteList);
        TrackPos := Tracks.IndexOf(Node.Items[NamePos].AsString);
        if TrackPos >= 0 then Muted.Add(Tracks[TrackPos])
        else if ForExport then
          raise Refused(400, 'mute_invalid', 'Choose tracks from the current version for the listening mix.');
      end;
      Result.Muted := Muted.ToStringArray;
    finally
      Muted.Free;
      Tracks.Free;
    end;
    if Length(Result.Muted) > 0 then
      Result.Source := 'm' + MixTag(string.Join(',', Result.Muted)) + '.' + csListenExtension;
  end;
  Result.SectionPos := -1;
  Result.Extension := Result.Source;
  SectionName := TextOf(RequestObject, 'section', IsSectionGiven);
  if IsSectionGiven then
  begin
    Names := '';
    for SectionPos := 0 to High(Score.Sections) do
    begin
      if Score.Sections[SectionPos].Name = SectionName then Result.SectionPos := SectionPos;
      if Names <> '' then Names := Names + ', ';
      Names := Names + Score.Sections[SectionPos].Name;
    end;
    if Result.SectionPos < 0 then
      raise Refused(400, 'section_unknown', Format('%s has no section' +
        ' "%s" (sections: %s). Pick one of them.', [Played, WebUIOneLineStart(
        SectionName, csSynthStudioQuotedBytes), WebUIOneLineStart(Names, 400)]));
    Result.Extension := StringReplace(Result.Source, csListenExtension, Format('s%d.%s',
      [Result.SectionPos + 1, csListenExtension]), []);
  end;
  if ForExport and (Result.Extension = csListenExtension) then
    raise Refused(400, 'mix_invalid', 'Mute or solo tracks or loop a section to download a listening mix.');
end;

// The final section runs to the end of the render, including any tails.
function ListeningSectionJSON(const Score: TSynthScore; SectionPos: integer; Info: TJSONObject;
  out FirstSample, SampleCount: Int64): TJSONObject;
begin
  FirstSample := Int64(Score.Sections[SectionPos].FirstBar) * Score.Bar;
  if SectionPos = High(Score.Sections) then
    SampleCount := Info.Get('samples', int64(0)) + Info.Get('first_sample', int64(0)) - FirstSample
  else SampleCount := Int64(Score.Sections[SectionPos].Bars) * Score.Bar;
  Result := TJSONObject.Create(['name', Score.Sections[SectionPos].Name]);
  Result.Add('start', SynthNumberJSON(FirstSample / csSynthRate));
  Result.Add('seconds', SynthNumberJSON(SampleCount / csSynthRate));
end;

function TWebUISynthStudioFeature.Render(RequestObject: TJSONObject): TJSONObject;
var
  SessionId, Text, Key, VariationId, Played: string;
  Version, Number: integer;
  Score: TSynthScore;
  Problems: TJSONArray;
  Node, VariationJSON: TJSONData;
  IsVariation: boolean;
  Item, Info, Settings, Timing: TJSONObject;
  Job: TWebUIJob;
  FirstSample, SampleCount: Int64;
  Mix: TSynthListeningMix;
  MixSeconds: double;
  Pending: TWebUISynthStudioMixJob;
  IsBeingMixed: boolean;
begin
  SessionId := RequiredTextOf(RequestObject, 'session');
  Version := WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0);
  Node := FindRequestValue(RequestObject, 'narration');
  if (Node <> nil) and not ((Node.JSONType = jtBoolean) and not Node.AsBoolean) then
    raise Refused(400, 'narration_not_available', 'Playing under narration is' +
      ' not available. Send "narration": false or leave it out.');
  // app.render's variation: "<batch>/<letter>", a batch's candidate in place of a version.
  VariationId := TextOf(RequestObject, 'variation', IsVariation);
  if IsVariation then
  begin
    if Pos('/', VariationId) = 0 then
      raise Refused(400, 'variation_invalid', 'variation: expected <batch>/<letter> like b0001/a, got ' +
        SynthTextRepr(WebUIOneLineStart(VariationId, csSynthStudioQuotedBytes)));
    Text := FSessions.CandidateText(SessionId, Copy(VariationId, 1, Pos('/', VariationId) - 1),
      Copy(VariationId, Pos('/', VariationId) + 1, MaxInt));
    Number := 0;
    Played := 'Variation ' + VariationId;
  end
  else
  begin
    Text := FSessions.RenderSource(SessionId, Version, Number);
    Played := Format('Version %d', [Number]);
  end;
  if not SynthStudioCheckScore(Text, Score, Problems) then
    raise Refused(400, 'score_problems', Played + ' has problems; fix them before' +
      ' playing it.', Problems);
  Mix := ListeningMixOf(RequestObject, Score, Played, false);
  Key := SynthStudioRenderKey(Text);
  if IsVariation then VariationJSON := TJSONString.Create(VariationId)
  else VariationJSON := TJSONNull.Create();
  Result := TJSONObject.Create(['version', VersionNumberJSON(Number), 'variation', VariationJSON,
    'key', Key, 'muted', SynthStringsJSON(Mix.Muted), 'narration', false]);
  MixSeconds := -1;
  try
   repeat
    Pending := nil;
    IsBeingMixed := false;
    FRenderLock.Enter;
    try
      FSessions.CheckActive(SessionId);
      FKeyJobs.ReleaseFinished(@KeyJobReleased);
      FSessionJobs.ReleaseFinished(nil);
      Item := FindRender(Key);
      Job := nil;
      if (Item <> nil) and (Length(Mix.Muted) > 0) then
      begin
        try
          Job := MutedMixJob(Item, Score, Text, Mix.Muted, Mix.Source, Pending, IsBeingMixed);
        except
          Item.Free;
          raise;
        end;
        if (Job <> nil) or (Pending <> nil) or IsBeingMixed then FreeAndNil(Item);
      end;
      if Item <> nil then
      begin
        // Result owns it from here, so an exception below leaks nothing.
        Result.Add('output', Item);
        FPreviewUses.Values[Item.Get('id', '')] := IntToStr(WebUIUnixMs());
        LeaveOlderRender(SessionId, nil);
        Info := Item.Objects['info'];
        Result.Add('cached', true);
        Result.Add('url', csWebUIFilesURL + csWebUISynthRenderKind + '/' +
          Item.Get('id', '') + '.' + Mix.Extension);
        Result.Add('seconds', Info.Find('seconds').Clone);
        Result.Add('samples', Info.Find('samples').Clone);
        Result.Add('loop', Info.Get('loop', true));
        Result.Add('audition_gain_db', SynthNumberJSON(csSynthStudioAuditionGainDb));
        Result.Add('warnings', Info.Find('warnings').Clone);
        Result.Add('render_seconds', Info.Find('render_seconds').Clone);
        Result.Add('pass_samples', Info.Find('pass_samples').Clone);
        Result.Add('bar_samples', Info.Find('bar_samples').Clone);
        Result.Add('loudness', Info.Find('loudness_lufs').Clone);
        Result.Add('mix_gain', Info.Find('mix_gain').Clone);
        Result.Add('meter_seconds', Info.Find('meter_seconds').Clone);
        Result.Add('meters', Info.Find('meters').Clone);
        Result.Add('facts_pending', false);
        if MixSeconds >= 0 then
        begin
          // Made now from kept stems: app.render's timing of a listening mix.
          Timing := TJSONObject.Create(['listening_mix', SynthNumberJSON(RoundTo(
            MixSeconds, -3)), 'total', SynthNumberJSON(RoundTo(MixSeconds, -3))]);
          Result.Add('timing', Timing);
        end;
        if Mix.SectionPos >= 0 then
        begin
          Result.Add('section', ListeningSectionJSON(Score, Mix.SectionPos, Info, FirstSample, SampleCount));
          CutListeningSection(Item, FirstSample, SampleCount, Mix.Source, Mix.Extension);
        end
        else Result.Add('section', TJSONNull.Create());
        Result.Add('job', TJSONNull.Create());
        exit;
      end;
      // A listening mix to make (or made by another request) outside the lock: then asked again.
      if (Pending <> nil) or IsBeingMixed then continue;
      Result.Add('cached', false);
      if Mix.SectionPos >= 0 then
        Result.Add('section', TJSONObject.Create(['name', Score.Sections[Mix.SectionPos].Name]))
      else Result.Add('section', TJSONNull.Create());
      if Job = nil then
      begin
        Job := FKeyJobs.Active(Key, true);
        LeaveOlderRender(SessionId, Job);
        if Job = nil then
        begin
          // The check is asked for apart (POST check), after the render plays; a candidate's
          // render leaves the version's check alone (its own check is the batch's).
          if not IsVariation then DropOlderCheck(SessionId, Key);
          Settings := TJSONObject.Create(['mode', 'score', 'title', Score.Title,
            'seed', Score.Seed, 'check', false, 'session', SessionId,
            'version', VersionNumberJSON(Number), 'render_key', Key]);
          if IsVariation then Settings.Add('variation', VariationId);
          Job := TWebUISynthStudioRenderJob.Create(FOutputs, Settings, Score, Text,
            Handler.Options.TestStepDelayMs, FStems, TrackKeysOf(Text, Score));
          // A batch waiting on this render goes on when it ends.
          Job.OnEnded := @VariationTaskEnded;
          Job := Handler.JobSystem.SubmitHeld(Job);
          FKeyJobs.Add(Key, Job);
        end;
      end
      else LeaveOlderRender(SessionId, Job);
      JoinRender(SessionId, Job);
      Result.Add('job', Handler.JobSystem.Jobs.SnapshotJSON(Job.Id));
      exit;
    finally
      FRenderLock.Leave;
      // After the lock: the mix (Pending), or a short wait for another request's.
      if Pending <> nil then MakeMutedMix(Pending, MixSeconds)
      else if IsBeingMixed then Sleep(20);
    end;
   until false;
  except
    Result.Free;
    raise;
  end;
end;

procedure TWebUISynthStudioFeature.DropOlderCheck(const SessionId, Key: string);
var
  OlderKey: string;
  Older: TWebUIJob;
  Stopped: boolean;
begin
  FCheckJobs.ReleaseFinished(nil);
  OlderKey := FSessionChecks.Values[SessionId];
  FSessionChecks.Values[SessionId] := Key;
  if (OlderKey = '') or (OlderKey = Key) then exit;
  Older := FCheckJobs.Active(SessionId + '/' + OlderKey, true);
  if Older = nil then exit;
  // Marked so that the page does not report it as stopped by the user. A running check stops
  // too, at its next progress step (the original stops a check once a newer one is wanted);
  // one past its last step (EndCancel) is kept.
  Older.SetResultValue('superseded', TJSONBoolean.Create(true));
  if not Handler.JobSystem.Jobs.RequestCancel(Older.Id, Stopped) or not Stopped then
    Older.SetResultValue('superseded', TJSONBoolean.Create(false));
end;

function TWebUISynthSessionStore.KeptCheck(const SessionId, Key: string): TJSONObject;
var
  Data: TJSONData;
begin
  Result := nil;
  if not FileExists(CheckFileName(SessionId, Key, 'json')) then exit;
  try
    Data := ReadJSONFile(CheckFileName(SessionId, Key, 'json'));
  except
    exit;
  end;
  // checks.kept_check: of this format, with its spectrogram file when it has one.
  if not (Data is TJSONObject) or (TJSONObject(Data).Get('format', 0) <>
    csSynthStudioCheckFormat) or ((TJSONObject(Data).Find('spectrogram') is TJSONObject)
    and not FileExists(CheckFileName(SessionId, Key, 'spectrogram'))) then
  begin
    Data.Free;
    exit;
  end;
  Result := TJSONObject(Data);
end;

function TWebUISynthStudioFeature.Check(RequestObject: TJSONObject): TJSONObject;
var
  SessionId, Text, Key: string;
  Number: integer;
  Score: TSynthScore;
  Problems: TJSONArray;
  Job: TWebUIJob;
begin
  SessionId := RequiredTextOf(RequestObject, 'session');
  Text := FSessions.RenderSource(SessionId, WholeNumberOf(FindRequestValue(
    RequestObject, 'version'), 'version', 0), Number);
  if not SynthStudioCheckScore(Text, Score, Problems) then
    raise Refused(400, 'score_problems', Format('Version %d has problems; fix' +
      ' them before checking it.', [Number]), Problems);
  Key := SynthStudioRenderKey(Text);
  FRenderLock.Enter;
  try
    FSessions.CheckActive(SessionId);
    Result := FSessions.KeptCheck(SessionId, Key);
    if Result <> nil then
    begin
      Result.Add('status', 'done');
      Result.Add('version', Number);
      exit;
    end;
    DropOlderCheck(SessionId, Key);
    Job := FCheckJobs.Active(SessionId + '/' + Key, true);
    if Job = nil then
    begin
      Job := Handler.JobSystem.SubmitHeld(TWebUISynthStudioCheckJob.Create(FStems,
        Score, TrackKeysOf(Text, Score), Key, FSessions.CheckFileName(SessionId, Key,
        'json'), FSessions.CheckFileName(SessionId, Key, 'spectrogram')));
      FCheckJobs.Add(SessionId + '/' + Key, Job);
    end;
    Result := TJSONObject.Create(['status', 'pending', 'key', Key, 'version', Number,
      'job', Handler.JobSystem.Jobs.SnapshotJSON(Job.Id)]);
  finally
    FRenderLock.Leave;
  end;
end;

function TWebUISynthStudioFeature.ApplyCheck(RequestObject: TJSONObject): TJSONObject;
var
  SessionId, Key, EditId, EditLabel: string;
  Number, FindingPos, EditPos: integer;
  Doc, Edit: TJSONObject;
  Findings, Edits, Ops: TJSONArray;
begin
  SessionId := RequiredTextOf(RequestObject, 'session');
  if FindRequestValue(RequestObject, 'version') = nil then
    raise Refused(400, 'version_missing', 'The request has no "version". Send the' +
      ' number of the version that was checked.');
  Key := RequiredTextOf(RequestObject, 'key');
  EditId := RequiredTextOf(RequestObject, 'edit');
  // Only the version's own key reaches a file name.
  if SynthStudioRenderKey(FSessions.RenderSource(SessionId, WholeNumberOf(
    FindRequestValue(RequestObject, 'version'), 'version', 0), Number)) <> Key then
    raise Refused(409, 'check_stale', Format('That advice was for other notes than' +
      ' version %d''s; check it again.', [Number]));
  FRenderLock.Enter;
  try
    Doc := FSessions.KeptCheck(SessionId, Key);
  finally
    FRenderLock.Leave;
  end;
  if Doc = nil then
    raise Refused(404, 'check_not_kept', 'That check is no longer kept; check again.');
  try
    // checks.find_edit: the advice "<finding>.<edit>".
    Ops := nil;
    EditLabel := '';
    Findings := Doc.Get('findings', TJSONArray(nil));
    if Findings <> nil then
      for FindingPos := 0 to Findings.Count - 1 do
      begin
        if not (Findings[FindingPos] is TJSONObject) then continue;
        Edits := TJSONObject(Findings[FindingPos]).Get('edits', TJSONArray(nil));
        if Edits = nil then continue;
        for EditPos := 0 to Edits.Count - 1 do
        begin
          if not (Edits[EditPos] is TJSONObject) then continue;
          Edit := TJSONObject(Edits[EditPos]);
          if (Edit.Get('id', '') = EditId) and (Edit.Find('ops') is TJSONArray) then
          begin
            EditLabel := Edit.Get('label', '');
            Ops := TJSONArray(Edit.Find('ops'));
          end;
        end;
      end;
    if Ops = nil then
      raise Refused(404, 'advice_unknown', Format('This check has no advice "%s" to' +
        ' apply. Check the version again.', [WebUIOneLineStart(EditId, csSynthStudioQuotedBytes)]));
    Result := FSessions.Edit(SessionId, Number, Ops, 'check: ' + EditLabel, false, 'check');
  finally
    Doc.Free;
  end;
end;

function TWebUISynthStudioFeature.SpectrogramJSON(const SessionId, Key: string): TJSONObject;
var
  Doc, Spectrogram: TJSONObject;
  Levels: string;
begin
  // The session read first: an id that is not the store's never reaches a file name.
  FSessions.Score(SessionId, 0).Free;
  Doc := nil;
  if IsRenderKeyText(Key) then
  begin
    FRenderLock.Enter;
    try
      Doc := FSessions.KeptCheck(SessionId, Key);
    finally
      FRenderLock.Leave;
    end;
  end;
  try
    if (Doc = nil) or not (Doc.Find('spectrogram') is TJSONObject) then
      raise Refused(404, 'check_not_kept', 'That check is no longer kept; check again.');
    Spectrogram := Doc.Objects['spectrogram'];
    Levels := ReadFileBytes(FSessions.CheckFileName(SessionId, Key, 'spectrogram'));
    if Length(Levels) <> Spectrogram.Get('rows', 0) * Spectrogram.Get('columns', 0) then
      raise Refused(404, 'check_not_kept', 'That check is no longer kept; check again.');
    Result := TJSONObject(Spectrogram.Clone);
    Result.Add('key', Key);
    Result.Add('levels', EncodeStringBase64(Levels));
  finally
    Doc.Free;
  end;
end;

// The query field Name, its value in Value; false when absent.
function QueryText(ARequest: TFPHTTPConnectionRequest; const Name: string;
  out Value: string): boolean;
begin
  Result := ARequest.QueryFields.IndexOfName(Name) >= 0;
  Value := ARequest.QueryFields.Values[Name];
end;

// The whole number of query field Name (absent or empty: Default).
function QueryNumber(ARequest: TFPHTTPConnectionRequest; const Name: string;
  Default: int64; Low: int64): int64;
var
  Text: string;
begin
  if not QueryText(ARequest, Name, Text) or (Text = '') then Exit(Default);
  if not IsDecimalDigits(Text, 9) or (StrToInt64(Text) < Low) then
    raise Refused(400, Name + '_invalid', Format('"%s" must be a whole number' +
      ' from %d.', [Name, Low]));
  Result := StrToInt64(Text);
end;

{ Library. Each session is a project. Each take keeps a score version and one whole listening WAV. }

function TWebUISynthSessionStore.ReadProject(RequestObject: TJSONObject; IncludeTrash: boolean): TJSONObject;
var
  Revision: TJSONData;
begin
  Revision := RequestObject.Find('revision');
  if (Revision <> nil) and not IsVersionNumberNode(Revision) and
    not ((Revision is TJSONNumber) and (Revision.AsFloat = 0)) then
    raise Refused(400, 'revision_invalid', 'Send the project revision as a whole number from zero.');
  Result := ReadSession(RequiredTextOf(RequestObject, 'session'), IncludeTrash);
  if (Revision <> nil) and (Result.Get('revision', 0) <> Revision.AsInteger) then
  begin
    Result.Free;
    raise Refused(409, 'project_changed', 'The project changed. Refresh the Library and try again.');
  end;
end;

function TakeEntry(Data: TJSONObject; TakeId: integer; IncludeTrash: boolean = false): TJSONObject;
var
  Takes: TJSONArray;
  TakePos: integer;
begin
  Takes := TJSONArray(Data.Find('takes'));
  if Takes <> nil then
    for TakePos := 0 to Takes.Count - 1 do
      if (Takes.Objects[TakePos].Get('id', 0) = TakeId) and
        (IncludeTrash or not Takes.Objects[TakePos].Get('trashed', false)) then Exit(Takes.Objects[TakePos]);
  raise Refused(404, 'take_unknown', 'Choose a saved take in this project.');
end;

function TWebUISynthSessionStore.MasterFileName(const Id, Key: string): string;
begin
  if not IsSynthSessionId(Id) or not IsRenderKeyText(Key) then
    raise Refused(404, 'master_unknown', 'This take has no playable master.');
  Result := SessionDir(Id) + csMastersFolder + DirectorySeparator + Key + '.wav';
end;

// Test the exact header and length SynthWriteWav produces without loading the audio into memory.
function IsMasterFile(const FileName: string; Info: TJSONObject; Samples: Int64): boolean;
var
  Expected: TMemoryStream;
  Source: TFileStream;
  Header: array[0..csWavHeaderBytes - 1] of byte;
  Channels: integer;
begin
  Result := false;
  if not IsPlainDir(ExtractFileDir(FileName)) or not IsRegularFile(FileName) or not IsMasterInfo(Info) then exit;
  if Samples = -1 then Samples := Info.Get('samples', 0);
  if (Samples <= 0) or (Samples > Info.Get('samples', 0)) then exit;
  Channels := Info.Get('channels', 0);
  Expected := TMemoryStream.Create;
  try
    WriteWav16Header(Expected, Channels, csSynthRate, Samples);
    try
      Source := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
      try
        Result := (Source.Size = SizeOf(Header) + int64(Samples) * Channels * 2) and
          (Source.Read(Header, SizeOf(Header)) = SizeOf(Header)) and
          CompareMem(@Header[0], Expected.Memory, SizeOf(Header));
      finally
        Source.Free;
      end;
    except
      on EStreamError do Result := false;
    end;
  finally
    Expected.Free;
  end;
end;

procedure TWebUISynthSessionStore.ProjectFileUse(const FileName: string; IsOpen: boolean);
var
  ReaderPos: integer;
begin
  FLock.Enter;
  try
    if IsOpen then FReaders.Add(FileName)
    else
    begin
      ReaderPos := FReaders.IndexOf(FileName);
      if ReaderPos >= 0 then FReaders.Delete(ReaderPos);
    end;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUISynthSessionStore.SendMaster(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse);
var
  Id, FileName: string;
  Data, Take: TJSONObject;
begin
  Id := ARequest.QueryFields.Values['session'];
  FLock.Enter;
  try
    Data := ReadSession(Id, true);
    try
      Take := TakeEntry(Data, QueryNumber(ARequest, 'take', 0, 1), true);
      FileName := MasterFileName(Id, Take.Get('key', ''));
      if not IsMasterFile(FileName, Take) then
        raise Refused(404, 'master_unknown', 'This take has no playable master.');
      ServeResolvedFile(FileName, ARequest, AResponse, @ProjectFileUse);
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
end;

function CurrentTake(Data: TJSONObject): TJSONObject;
var
  Takes: TJSONArray;
  TakePos, Current: integer;
begin
  Result := nil;
  Takes := TJSONArray(Data.Find('takes'));
  if Takes = nil then exit;
  Current := VersionNumberOf(Data.Find('current'));
  for TakePos := Takes.Count - 1 downto 0 do
    if (Takes.Objects[TakePos].Get('version', 0) = Current) and
      not Takes.Objects[TakePos].Get('trashed', false) then Exit(Takes.Objects[TakePos]);
end;

function ProjectUpdated(Data: TJSONObject): string;
var
  Versions: TJSONArray;
begin
  Result := Data.Get('updated', '');
  if Result <> '' then exit;
  Versions := Data.Arrays['versions'];
  if Versions.Count > 0 then Result := Versions.Objects[Versions.Count - 1].Get('created', '')
  else Result := Data.Get('created', '');
end;

function TWebUISynthSessionStore.ProjectJSON(Data: TJSONObject; TrashView: boolean): TJSONObject;
var
  Id: string;
  Current, TakePos: integer;
  Takes, Shown: TJSONArray;
  Take, Item: TJSONObject;
  Problems: TJSONArray;
  ReadScore: TSynthScore;
  Seconds: double;
begin
  Id := Data.Get('id', '');
  Current := VersionNumberOf(Data.Find('current'));
  Take := CurrentTake(Data);
  Shown := TJSONArray.Create;
  Result := TJSONObject.Create(['id', Id, 'title', Data.Get('title', ''), 'created', Data.Get('created', ''),
    'updated', ProjectUpdated(Data), 'revision', Data.Get('revision', 0), 'current', VersionNumberJSON(Current),
    'versions', Data.Arrays['versions'].Count, 'draft', Take = nil, 'favorite', Data.Get('favorite', false),
    'trashed', Data.Get('trashed', false), 'takes', Shown]);
  try
    if Data.Find('preset') <> nil then Result.Add('preset', Data.Find('preset').Clone)
    else Result.Add('preset', TJSONNull.Create);
    if Data.Find('collections') <> nil then Result.Add('collections', Data.Find('collections').Clone)
    else Result.Add('collections', TJSONArray.Create);
    Seconds := 0;
    if Take <> nil then Seconds := Take.Get('samples', 0) / csSynthRate
    else if Current <> 0 then
      try
        if SynthStudioCheckScore(VersionText(Data, Current), ReadScore, Problems) then
          Seconds := SynthScoreSamples(ReadScore) / csSynthRate;
        Problems.Free;
      except
        on ESynthStudioRefused do Seconds := 0;
      end;
    if Seconds > 0 then Result.Add('seconds', SynthRoundedJSON(Seconds, 3))
    else Result.Add('seconds', TJSONNull.Create);
    Takes := TJSONArray(Data.Find('takes'));
    if Takes <> nil then
      for TakePos := Takes.Count - 1 downto 0 do
      begin
        Take := Takes.Objects[TakePos];
        if not Data.Get('trashed', false) and (Take.Get('trashed', false) <> TrashView) then continue;
        Item := TJSONObject.Create(['id', Take.Get('id', 0), 'title', Take.Get('title', ''),
          'trashed', Take.Get('trashed', false),
          'version', Take.Get('version', 0), 'key', Take.Get('key', ''), 'created', Take.Get('created', ''),
          'channels', Take.Get('channels', 0), 'samples', Take.Get('samples', 0)]);
        Shown.Add(Item);
        Item.Add('seconds', SynthRoundedJSON(Take.Get('samples', 0) / csSynthRate, 3));
        Item.Add('available', IsMasterFile(MasterFileName(Id, Take.Get('key', '')), Take));
        Item.Add('url', csWebUISynthStudioPrefix + 'library/master?session=' + Id + '&take=' +
          Take.Find('id').AsString);
      end;
  except
    Result.Free;
    raise;
  end;
end;

function TWebUISynthSessionStore.LibraryJSON(ARequest: TFPHTTPConnectionRequest): TJSONObject;
var
  Query, View, Sort, Collection, Favorite, SessionId, SortKey, Id: string;
  Offset, Limit, IdPos, PagePos: integer;
  Ids, Matches, Collections: TStringList;
  Projects: TJSONArray;
  Data: TJSONObject;

  function MatchesFilter(Project: TJSONObject): boolean;
  var
    Takes, Names: TJSONArray;
    ItemPos: integer;
    HasCollection, HasText, HasTake, Trashed: boolean;
  begin
    Result := false;
    Trashed := Project.Get('trashed', false);
    if Trashed and (View <> 'trash') then exit;
    HasCollection := Collection = '';
    HasText := (Query = '') or (Pos(Query, UTF8LowerCase(Project.Get('title', ''))) > 0) or
      (Pos(Query, UTF8LowerCase(Project.Get('preset', ''))) > 0);
    Takes := TJSONArray(Project.Find('takes'));
    HasTake := false;
    if Takes <> nil then
      for ItemPos := 0 to Takes.Count - 1 do
      begin
        if not Trashed and (Takes.Objects[ItemPos].Get('trashed', false) <> (View = 'trash')) then continue;
        HasTake := true;
        HasText := HasText or (Pos(Query, UTF8LowerCase(Takes.Objects[ItemPos].Get('title', ''))) > 0);
      end;
    if (View = 'trash') and not Trashed and not HasTake then exit;
    Names := TJSONArray(Project.Find('collections'));
    if Names <> nil then
      for ItemPos := 0 to Names.Count - 1 do
      begin
        Collections.Add(Names.Strings[ItemPos]);
        HasCollection := HasCollection or (Collection = Names.Strings[ItemPos]);
        HasText := HasText or (Pos(Query, UTF8LowerCase(Names.Strings[ItemPos])) > 0);
      end;
    if not HasCollection or ((Favorite = 'true') and not Project.Get('favorite', false)) then exit;
    if (View = 'saved') and not HasTake then exit;
    if (View = 'drafts') and (CurrentTake(Project) <> nil) then exit;
    Result := HasText;
  end;

begin
  Offset := QueryNumber(ARequest, 'offset', 0, 0);
  Limit := QueryNumber(ARequest, 'limit', 20, 1);
  if Limit > csSynthLibraryMaxPage then
    raise Refused(400, 'limit_invalid', Format('Choose at most %d projects per page.', [csSynthLibraryMaxPage]));
  Query := UTF8LowerCase(Trim(ARequest.QueryFields.Values['q']));
  SessionId := ARequest.QueryFields.Values['session'];
  Collection := ARequest.QueryFields.Values['collection'];
  Favorite := ARequest.QueryFields.Values['favorite'];
  Sort := ARequest.QueryFields.Values['sort'];
  View := ARequest.QueryFields.Values['view'];
  if not IsStringInList(Sort, ['', 'newest', 'title']) then
    raise Refused(400, 'sort_invalid', 'Sort by newest or title.');
  if not IsStringInList(View, ['', 'all', 'saved', 'drafts', 'trash']) then
    raise Refused(400, 'view_invalid', 'Choose all, saved, drafts or trash.');
  if not IsStringInList(Favorite, ['', 'true', 'false']) then
    raise Refused(400, 'favorite_invalid', 'Use true or false for favorite.');
  Ids := nil;
  Matches := TStringList.Create;
  Collections := TStringList.Create;
  Projects := TJSONArray.Create;
  FLock.Enter;
  try
    Matches.UseLocale := false;
    Matches.CaseSensitive := true;
    Matches.OwnsObjects := true;
    Collections.CaseSensitive := true;
    Collections.Duplicates := dupIgnore;
    Collections.Sorted := true;
    Ids := SessionIds();
    for IdPos := 0 to Ids.Count - 1 do
    begin
      Id := Ids[IdPos];
      if (SessionId <> '') and (SessionId <> Id) then continue;
      try
        Data := ReadSession(Id, true);
      except
        on ESynthStudioRefused do continue;
      end;
      try
        if not MatchesFilter(Data) then continue;
        if Sort = 'title' then SortKey := UTF8LowerCase(Data.Get('title', ''))
        else SortKey := ProjectUpdated(Data);
        Matches.AddObject(SortKey + #1 + Id, TJSONString.Create(Id));
      finally
        Data.Free;
      end;
    end;
    // Keep only sort keys and ids for the full list. Read scores and check masters on this page only.
    Matches.Sort;
    for PagePos := Offset to Min(Offset + Limit, Matches.Count) - 1 do
    begin
      if Sort = 'title' then IdPos := PagePos else IdPos := Matches.Count - 1 - PagePos;
      Data := ReadSession(TJSONString(Matches.Objects[IdPos]).AsString, true);
      try
        Projects.Add(ProjectJSON(Data, View = 'trash'));
      finally
        Data.Free;
      end;
    end;
    Result := TJSONObject.Create(['total', Matches.Count, 'offset', Offset, 'limit', Limit,
      'collections', SynthStringsJSON(Collections.ToStringArray), 'projects', Projects]);
    Projects := nil;
  finally
    FLock.Leave;
    Projects.Free;
    Collections.Free;
    Matches.Free;
    Ids.Free;
  end;
end;

function TrashTakeId(RequestObject: TJSONObject): integer;
begin
  if RequestObject.Find('take') = nil then Exit(0);
  if not IsVersionNumberNode(RequestObject.Find('take')) then
    raise Refused(400, 'take_invalid', 'Choose a whole take number from 1 or omit take for a project.');
  Result := RequestObject.Get('take', 0);
end;

function TWebUISynthSessionStore.SetTrashed(RequestObject: TJSONObject; Trashed: boolean): TJSONObject;
var
  Data, Item: TJSONObject;
  TakeId: integer;
begin
  TakeId := TrashTakeId(RequestObject);
  Data := ReadProject(RequestObject, true);
  try
    Item := Data;
    if TakeId <> 0 then
    begin
      if Data.Get('trashed', false) then
        raise Refused(409, 'project_trashed', 'Restore the project before changing an individual take.');
      Item := TakeEntry(Data, TakeId, true);
    end;
    if Item.Get('trashed', false) = Trashed then
      raise Refused(409, 'trash_changed', 'The item has already moved. Refresh the Library.');
    if Trashed then Item.Booleans['trashed'] := true else Item.Delete('trashed');
    SaveSession(Data);
    Result := TJSONObject.Create(['project', ProjectJSON(Data)]);
  finally
    Data.Free;
  end;
end;

procedure TWebUISynthStudioFeature.CheckProjectIdle(const Id: string);
var
  Keys: TStringArray;
  KeyPos: integer;
begin
  if (FVariationRuns.IndexOf(Id) >= 0) or (FSessionJobs.Active(Id, false) <> nil) then
    raise Refused(409, 'project_busy', 'Wait for the render or variation batch to finish and try again.');
  Keys := FCheckJobs.ActiveKeys();
  for KeyPos := 0 to High(Keys) do
    if Pos(Id + '/', Keys[KeyPos]) = 1 then
      raise Refused(409, 'project_busy', 'Wait for the check to finish and try again.');
end;

function TWebUISynthStudioFeature.ChangeTrash(const Action: string; RequestObject: TJSONObject): TJSONObject;
begin
  // Match cleanup's lock order. No new export, check, batch or session write can race a purge.
  FExportLock.Enter;
  FRenderLock.Enter;
  FSessions.FLock.Enter;
  try
    if Action = 'library/purge' then Exit(PurgeTrash(RequestObject));
    if Action = 'library/trash' then CheckProjectIdle(RequiredTextOf(RequestObject, 'session'));
    Result := FSessions.SetTrashed(RequestObject, Action = 'library/trash');
  finally
    FSessions.FLock.Leave;
    FRenderLock.Leave;
    FExportLock.Leave;
  end;
end;

function TWebUISynthSessionStore.UpdateProject(RequestObject: TJSONObject): TJSONObject;
var
  Data: TJSONObject;
  Favorite, Collections: TJSONData;
  Names: TStringList;
  ItemPos, TakeId: integer;
  Title, Name: string;
  HasTitle: boolean;
begin
  Title := TextOf(RequestObject, 'title', HasTitle);
  if HasTitle then Title := StudioLabel(Title, 'title');
  TakeId := WholeNumberOf(RequestObject.Find('take'), 'take', 0);
  Favorite := RequestObject.Find('favorite');
  Collections := RequestObject.Find('collections');
  if (RequestObject.Find('take') <> nil) and
    ((TakeId = 0) or not HasTitle or (Favorite <> nil) or (Collections <> nil)) then
    raise Refused(400, 'take_invalid', 'To rename a take, send only its title along with the project and take.');
  if not HasTitle and (Favorite = nil) and (Collections = nil) then
    raise Refused(400, 'change_missing', 'Send a title, favorite or collections.');
  if (Favorite <> nil) and not (Favorite is TJSONBoolean) then
    raise Refused(400, 'favorite_invalid', 'Use true or false for favorite.');
  Names := TStringList.Create;
  Data := nil;
  try
    if Collections <> nil then
    begin
      if not (Collections is TJSONArray) or (Collections.Count > csSynthLibraryMaxCollections) then
        raise Refused(400, 'collections_invalid', Format('Send a list of at most %d collection names.',
          [csSynthLibraryMaxCollections]));
      Names.CaseSensitive := true;
      for ItemPos := 0 to Collections.Count - 1 do
      begin
        if not (Collections.Items[ItemPos] is TJSONString) then
          raise Refused(400, 'collections_invalid', 'Send each collection name as text.');
        Name := StudioLabel(Collections.Items[ItemPos].AsString, 'collection');
        if Names.IndexOf(Name) < 0 then Names.Add(Name);
      end;
    end;
    FLock.Enter;
    try
      Data := ReadProject(RequestObject);
      if TakeId > 0 then TakeEntry(Data, TakeId).Strings['title'] := Title
      else if HasTitle then Data.Strings['title'] := Title;
      if Favorite <> nil then Data.Booleans['favorite'] := Favorite.AsBoolean;
      if Collections <> nil then Data.Elements['collections'] := SynthStringsJSON(Names.ToStringArray);
      SaveSession(Data);
      Result := TJSONObject.Create(['project', ProjectJSON(Data)]);
    finally
      FLock.Leave;
    end;
  finally
    Data.Free;
    Names.Free;
  end;
end;

function TWebUISynthSessionStore.DuplicateProject(RequestObject: TJSONObject): TJSONObject;
var
  Data: TJSONObject;
  Text, Title: string;
  Version: integer;
  HasTitle: boolean;
begin
  Title := TextOf(RequestObject, 'title', HasTitle);
  if HasTitle then Title := StudioLabel(Title, 'title');
  Version := WholeNumberOf(RequestObject.Find('version'), 'version', 0);
  FLock.Enter;
  try
    Data := ReadProject(RequestObject);
    try
      Text := VersionText(Data, ChosenVersion(Data, Version));
      if not HasTitle then Title := UTF8Copy(Data.Get('title', ''), 1, csSynthStudioLabelMaxChars - 7) + ' (copy)';
    finally
      Data.Free;
    end;
  finally
    FLock.Leave;
  end;
  Result := Load('', Text, false, true, Title);
end;

function TWebUISynthStudioFeature.SaveTake(RequestObject: TJSONObject): TJSONObject;
var
  Id, Title, Key, Text, Target, VersionFile: string;
  Version, TakeId: integer;
  Take, Data, Project, Entry: TJSONObject;
  Score: TSynthScore;
  Problems: TJSONArray;
  IsNewMaster, IsNewScore: boolean;

  function CopyMasterIfMissing(const Source: string; Info: TJSONObject): boolean;
  var
    Input, Output: TFileStream;

    // A previous save may have stopped between the WAV rename and the session.json rename.
    function MatchesPreview(): boolean;
    var
      Master, Preview: TFileStream;
      FromMaster, FromPreview: array[0..8191] of byte;
      Bytes: integer;
      Remaining: int64;
    begin
      if not IsMasterFile(Target, Info) then Exit(false);
      Master := nil;
      Preview := nil;
      try
        Master := TFileStream.Create(Target, fmOpenRead or fmShareDenyWrite);
        Preview := TFileStream.Create(Source, fmOpenRead or fmShareDenyWrite);
        Remaining := Preview.Size;
        if Master.Size <> Remaining then Exit(false);
        while Remaining > 0 do
        begin
          Bytes := Min(Remaining, SizeOf(FromPreview));
          Preview.ReadBuffer(FromPreview, Bytes);
          Master.ReadBuffer(FromMaster, Bytes);
          if not CompareMem(@FromMaster[0], @FromPreview[0], Bytes) then Exit(false);
          Dec(Remaining, Bytes);
        end;
        Result := true;
      finally
        Preview.Free;
        Master.Free;
      end;
    end;

  begin
    if not ForceDirectories(ExtractFileDir(Target)) or not IsPlainDir(ExtractFileDir(Target)) then
      raise Refused(500, 'master_not_saved', 'Check the masters folder before saving the take.');
    if FileGetAttr(Target) <> -1 then
    begin
      try
        if MatchesPreview() then Exit(false);
      except
        on EStreamError do ; // An unreadable master cannot be reused or replaced.
      end;
      raise Refused(500, 'master_not_saved', 'The server cannot verify the existing master against this preview.' +
        ' Check the masters folder before saving the take.');
    end;
    if not PrepareTempFile(Target + '.part') then
      raise Refused(500, 'master_not_saved', 'Check the temporary file in the masters folder before saving the take.');
    Output := nil;
    try
      Input := TFileStream.Create(Source, fmOpenRead or fmShareDenyWrite);
      try
        Output := SynthCreatePartFile(Target);
        Output.CopyFrom(Input, Input.Size);
      finally
        Input.Free;
      end;
      FreeAndNil(Output);
      if not IsMasterFile(Target + '.part', Info) or not RenameFile(Target + '.part', Target) then
        raise EWriteError.Create('Incomplete master.');
      Result := true;
    except
      SynthDropPartFile(Output, Target);
      raise Refused(500, 'master_not_saved', 'Cannot save the master. Check the data folder and free space.');
    end;
  end;

  function KeepMaster(): boolean;
  var
    Source: string;
    Item, Info: TJSONObject;
    Takes: TJSONArray;
    TakePos: integer;
  begin
    Takes := Data.Arrays['takes'];
    for TakePos := 0 to Takes.Count - 1 do
    begin
      Info := Takes.Objects[TakePos];
      if (Info.Get('key', '') <> Key) or not IsMasterFile(Target, Info) then continue;
      Take.Add('samples', Info.Get('samples', 0));
      Take.Add('channels', Info.Get('channels', 0));
      Exit(false);
    end;
    FKeyJobs.ReleaseFinished(@KeyJobReleased);
    Item := FindRender(Key);
    if Item = nil then
      raise Refused(409, 'render_missing', 'Render this version before saving it to the Library.');
    try
      Info := Item.Objects['info'];
      Source := FOutputs.KindDir(csWebUISynthRenderKind) + Item.Get('id', '') + '.' + csListenExtension;
      Take.Add('samples', Info.Get('samples', 0));
      Take.Add('channels', Info.Get('channels', 0));
      Result := CopyMasterIfMissing(Source, Info);
    finally
      Item.Free;
    end;
  end;

begin
  Title := StudioLabel(RequiredTextOf(RequestObject, 'title'), 'title');
  Version := WholeNumberOf(RequestObject.Find('version'), 'version', 0);
  if Version = 0 then raise Refused(400, 'version_missing', 'Choose the version to save.');
  Data := nil;
  Take := nil;
  // Match cleanup's lock order. Neither the preview nor the score can disappear during the copy.
  FRenderLock.Enter;
  FSessions.FLock.Enter;
  try
    Data := FSessions.ReadProject(RequestObject);
    Id := Data.Get('id', '');
    Entry := FSessions.VersionEntry(Data, Version);
    Text := FSessions.VersionText(Data, Version);
    if not SynthStudioCheckScore(Text, Score, Problems) then
      raise Refused(400, 'score_problems', 'Fix this score before saving a take.', Problems);
    Key := SynthStudioRenderKey(Text);
    if (RequestObject.Find('key') <> nil) and (RequiredTextOf(RequestObject, 'key') <> Key) then
      raise Refused(409, 'project_changed', 'The score or renderer changed. Render this version again.');
    Target := FSessions.MasterFileName(Id, Key);
    TakeId := Data.Get('last_take', 0);
    if TakeId = MaxInt then raise Refused(409, 'takes_full', 'This project has used its last take number.');
    Inc(TakeId);
    if Data.Find('takes') = nil then Data.Add('takes', TJSONArray.Create);
    Take := TJSONObject.Create(['id', TakeId, 'title', Title, 'version', Version, 'key', Key, 'created', NowText()]);
    VersionFile := FSessions.VersionFileName(Id, Version);
    IsNewScore := Entry.Get('draft', false) and not FileExists(VersionFile);
    IsNewMaster := KeepMaster();
    try
      FSessions.KeepVersion(Data, Version);
      Entry.Booleans['kept'] := true;
      Data.Integers['last_take'] := TakeId;
      Data.Arrays['takes'].Add(Take);
      Take := nil;
      FSessions.SaveSession(Data);
    except
      if IsNewMaster then DeleteFile(Target);
      if IsNewScore and not Entry.Get('draft', false) then DeleteFile(VersionFile);
      raise;
    end;
    Project := FSessions.ProjectJSON(Data);
    Result := TJSONObject.Create(['project', Project, 'take', Project.Arrays['takes'].Objects[0].Clone]);
  finally
    FSessions.FLock.Leave;
    FRenderLock.Leave;
    Take.Free;
    Data.Free;
  end;
end;

{ exports }

// True for the formats made from the score alone: no render, length or level.
function IsScoreFormat(const FormatName: string): boolean;
begin
  Result := (FormatName = 'json') or (FormatName = 'mid');
end;

// exports.EXPORT_NAME: a name the studio writes (json in place of yaml, and mid).
function IsExportName(const Name: string): boolean;
var
  CharPos: integer;
  Extension: string;
begin
  Extension := LowerCase(ExtractFileExt(Name));
  Result := (Length(Name) >= 2) and (Length(Name) - Length(Extension) <= 96) and
    IsStringInList(Extension, ['.json', '.mid', '.wav', '.mp3']) and (Name[1] in ['a'..'z', '0'..'9']);
  for CharPos := 2 to Length(Name) - Length(Extension) do
    Result := Result and (Name[CharPos] in ['a'..'z', '0'..'9', '_', '.', '-']);
  Result := Result and (Extension = Copy(Name, Length(Name) - Length(Extension) + 1, MaxInt));
end;

// 500 export_not_saved: Target could not be written (Cause: the write's exception, or nil).
function ExportNotSaved(const Target: string; Cause: Exception): ESynthStudioRefused;
var
  CauseText: string;
begin
  CauseText := '';
  if Cause <> nil then CauseText := ' (' + WebUIOneLineStart(Cause.Message, 200) + ')';
  Result := Refused(500, 'export_not_saved', 'The file could not be kept in ' +
    ExtractFilePath(Target) + CauseText + '. Check that the data folder is writable and' +
    ' has room, then save again.');
end;

function TWebUISynthStudioFeature.IsStopping(): boolean;
begin
  Result := (Handler <> nil) and Handler.StopRequested();
end;

function TWebUISynthStudioFeature.ExportFile(RequestObject: TJSONObject): TJSONObject;
var
  SessionId, Text, SessionTitle, Title, FormatName, Name, Target, WavName, TempWav, FailureText,
    ErrorCode, ErrorText: string;
  Version, Number, SampleRate, Status: integer;
  Score: TSynthScore;
  Problems: TJSONArray;
  IsGiven, IsLoop, IsListening: boolean;
  Mix: TSynthListeningMix;
  FirstSample, SampleCount: Int64;
  LengthKind, LengthPos: TSynthExportLength;
  Level, LevelPos: TSynthExportLevel;
  Count, Int16Scale: double;
  Node: TJSONData;
  Item, Info: TJSONObject;
  Warnings: TJSONData;
  Piece, Audio: TSynthChannels;
  Facts: TSynthExportFacts;
  StartTick: QWord;

  procedure CheckLength(PassSamples: Int64);
  var
    Problem: string;
  begin
    Problem := SynthExportLengthProblem(LengthKind, Count, IsLoop, PassSamples);
    if Problem <> '' then raise Refused(400, 'export_refused', Problem);
  end;

begin
  StartTick := GetTickCount64;
  SessionId := RequiredTextOf(RequestObject, 'session');
  FormatName := RequiredTextOf(RequestObject, 'format');
  if not IsStringInList(FormatName, ['json', 'mid', 'wav', 'mp3']) then
    raise Refused(400, 'format_invalid', Format('"format" is one of json, mid, wav, mp3; got' +
      ' "%s".', [WebUIOneLineStart(FormatName, csSynthStudioQuotedBytes)]));
  Version := WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0);
  Name := TextOf(RequestObject, 'mix', IsGiven);
  if (RequestObject.Find('mix') <> nil) and not IsStringInList(Name, ['full', 'listening']) then
    raise Refused(400, 'mix_invalid', 'Choose "full" or "listening" for "mix".');
  IsListening := Name = 'listening';
  if IsListening then
  begin
    if IsScoreFormat(FormatName) then
      raise Refused(400, 'mix_invalid', 'Choose WAV or MP3 to download a listening mix.');
    if FindRequestValue(RequestObject, 'variation') <> nil then
      raise Refused(400, 'variation_invalid', 'Keep the variation before downloading its listening mix.');
    if Version = 0 then
      raise Refused(400, 'version_missing', 'Choose the current version to download its listening mix.');
  end;
  Text := FSessions.RenderSource(SessionId, IfThen(IsListening, 0, Version), Number, SessionTitle);
  if IsListening and (Version <> Number) then
    raise Refused(409, 'project_changed', 'Play the current version before downloading its listening mix.');
  if not SynthStudioCheckScore(Text, Score, Problems) then
  begin
    if FormatName <> 'json' then
      raise Refused(400, 'score_problems', Format('Version %d has problems; fix' +
        ' them before saving its %s.', [Number, BoolToStr(FormatName = 'mid', 'MIDI file', 'sound')]), Problems);
    Problems.Free;
    Score := Default(TSynthScore);
  end
  else Problems.Free;
  // app.export: the score's title, else the session's, else "piece".
  Title := Score.Title;
  if Title = '' then Title := SessionTitle;
  if IsScoreFormat(FormatName) then
  begin
    // Before the lock: a dense score takes seconds.
    if FormatName = 'mid' then Text := SynthScoreMidi(Score);
    Name := SynthExportFileName(Title, Number, FormatName, true, sxlOnce, 0, sxvVideo);
    Target := FSessions.ExportFileName(SessionId, Name);
    FExportLock.Enter;
    try
      FSessions.CheckActive(SessionId);
      if IsStopping() then raise Refused(503, 'stopping', csWebUIStoppingText);
      try
        ForceDirectories(ExtractFilePath(Target));
        SynthWriteTextFile(Target, Text);
      except
        on ESynthStudioRefused do raise;
        on E: Exception do raise ExportNotSaved(Target, E);
      end;
    finally
      FExportLock.Leave;
    end;
    Exit(TJSONObject.Create(['url', csWebUISynthStudioPrefix + 'download?session=' +
      SessionId + '&name=' + Name, 'name', Name, 'format', FormatName, 'version', Number]));
  end;
  LengthKind := sxlOnce;
  Name := TextOf(RequestObject, 'length', IsGiven);
  if IsGiven then
  begin
    IsGiven := false;
    for LengthPos := Low(TSynthExportLength) to High(TSynthExportLength) do
      if csSynthExportLengthNames[LengthPos] = Name then
      begin
        LengthKind := LengthPos;
        IsGiven := true;
      end;
    if not IsGiven then
      raise Refused(400, 'length_invalid', Format('"length" is one of once, loops, seconds;' +
        ' got "%s".', [WebUIOneLineStart(Name, csSynthStudioQuotedBytes)]));
  end;
  Level := sxvVideo;
  Name := TextOf(RequestObject, 'level', IsGiven);
  if IsGiven then
  begin
    IsGiven := false;
    for LevelPos := Low(TSynthExportLevel) to High(TSynthExportLevel) do
      if csSynthExportLevelNames[LevelPos] = Name then
      begin
        Level := LevelPos;
        IsGiven := true;
      end;
    if not IsGiven then
      raise Refused(400, 'level_invalid', Format('"level" is one of video, listening;' +
        ' got "%s".', [WebUIOneLineStart(Name, csSynthStudioQuotedBytes)]));
  end;
  Count := NaN;
  Node := FindRequestValue(RequestObject, 'count');
  if Node <> nil then
  begin
    if Node.JSONType <> jtNumber then
      raise Refused(400, 'count_invalid', Format('"count" must be a number, not %s.',
        [WebUIJSONTypeWords(Node)]));
    Count := Node.AsFloat;
  end;
  Mix.SectionPos := -1;
  if IsListening then Mix := ListeningMixOf(RequestObject, Score, Format('Version %d', [Number]), true);
  IsLoop := Score.Loop or (Mix.SectionPos >= 0);
  // For a section, check the exact length with tails below.
  if Mix.SectionPos < 0 then CheckLength(SynthScoreSamples(Score));
  if (FormatName = 'mp3') and not WebUIMp3Possible(FFfmpeg, Status, ErrorCode, ErrorText) then
    raise Refused(Status, ErrorCode, ErrorText);
  Result := TJSONObject.Create;
  try
    // Keep the preview from lookup until the export has finished reading its WAV.
    FRenderLock.Enter;
    try
      Item := FindRender(SynthStudioRenderKey(Text));
      if Item = nil then
        raise Refused(409, 'render_missing', Format('Version %d has no render yet: play it,' +
          ' then save it.', [Number]));
      try
        Info := Item.Objects['info'];
        Int16Scale := 32767;
        if IsListening then
        begin
          WavName := FOutputs.ItemFileName(csWebUISynthRenderKind, Item.Get('id', ''), Mix.Extension);
          Result.Add('mix', 'listening');
          Result.Add('muted', SynthStringsJSON(Mix.Muted));
          SampleCount := Info.Get('samples', int64(0));
          if Mix.SectionPos >= 0 then
          begin
            Result.Add('section', ListeningSectionJSON(Score, Mix.SectionPos, Info, FirstSample, SampleCount));
            CheckLength(SampleCount);
          end
          else Result.Add('section', TJSONNull.Create());
          if not IsMasterFile(WavName, Info, SampleCount) then
            raise Refused(409, 'render_missing', 'Play this listening mix again before downloading it.');
          // Undo WriteListeningWav's gain before SynthExportAudio applies the requested level.
          Int16Scale := Int16Scale * Power(10, csSynthStudioAuditionGainDb / 20);
        end
        else WavName := FOutputs.KindDir(csWebUISynthRenderKind) + Item.Get('file', '');
        Name := SynthExportFileName(Title, Number, FormatName, false, LengthKind, Count, Level);
        if IsListening then Name := ChangeFileExt(Name, '-mix' + MixTag(Mix.Extension) + '.' + FormatName);
        Target := FSessions.ExportFileName(SessionId, Name);
        Result.Add('name', Name);
        Warnings := Info.Find('warnings');
        if Warnings = nil then Warnings := TJSONArray.Create else Warnings := Warnings.Clone;
        Result.Add('warnings', Warnings);
        PreviewFileUse(WavName, true);
      finally
        Item.Free;
      end;
    finally
      FRenderLock.Leave;
    end;
    FExportLock.Enter;
    try
      FSessions.CheckActive(SessionId);
      if IsStopping() then raise Refused(503, 'stopping', csWebUIStoppingText);
      try
        Piece := SynthReadWav(WavName, SampleRate, Int16Scale);
      except
        // Gone, or cut short (a 0-byte or truncated file): made again by playing it.
        on E: Exception do
          if (E is EStreamError) or (E is ESynthWavUnreadable) then
            raise Refused(409, 'render_missing', Format('The render of version %d was' +
              ' deleted; play it again, then save it.', [Number]))
          else raise;
      end;
      Audio := SynthExportAudio(Piece, IsLoop, LengthKind, Count, Level, Facts);
      Piece := nil;
      try
        ForceDirectories(ExtractFilePath(Target));
        if FormatName = 'wav' then SynthWriteWavFile(Target, Audio)
        else
        begin
          // exports.write_export: the MP3 written aside, then renamed.
          TempWav := Target + '.wav.part';
          try
            SynthWriteWav(TempWav, Audio);
            Audio := nil;
            if not WebUIEncodeMp3(FFfmpeg, TempWav, Target + '.part', @IsStopping, FailureText) then
              raise Refused(500, 'mp3_failed', FailureText);
          finally
            DeleteFile(TempWav);
          end;
          DeleteFile(Target);
          if not RenameFile(Target + '.part', Target) then
          begin
            DeleteFile(Target + '.part');
            raise ExportNotSaved(Target, nil);
          end;
        end;
      except
        on ESynthStudioRefused do raise;
        on E: Exception do raise ExportNotSaved(Target, E);
      end;
    finally
      FExportLock.Leave;
      PreviewFileUse(WavName, false);
    end;
    Result.Add('url', csWebUISynthStudioPrefix + 'download?session=' + SessionId +
      '&name=' + Name);
    Result.Add('format', FormatName);
    Result.Add('version', Number);
    Result.Add('seconds', SynthRoundedJSON(Facts.SampleCount / csSynthRate, 3));
    Result.Add('samples', TJSONInt64Number.Create(Facts.SampleCount));
    Result.Add('length', csSynthExportLengthNames[LengthKind]);
    if LengthKind = sxlOnce then Result.Add('count', TJSONNull.Create())
    else Result.Add('count', SynthNumberJSON(Count));
    Result.Add('level', csSynthExportLevelNames[Level]);
    Result.Add('level_words', csSynthExportLevelWords[Level]);
    Result.Add('gain', SynthNumberJSON(Facts.Gain));
    Result.Add('loudness', SynthRoundedJSON(Facts.Loudness, 2));
    Result.Add('true_peak', SynthRoundedJSON(Facts.TruePeakDb, 2));
    Result.Add('export_seconds', SynthRoundedJSON((GetTickCount64 - StartTick) / 1000, 2));
  except
    Result.Free;
    raise;
  end;
end;

procedure TWebUISynthStudioFeature.SendExport(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse);
var
  SessionId, Name, FileName: string;
begin
  if not QueryText(ARequest, 'session', SessionId) or (SessionId = '') then
    raise Refused(400, 'session_missing', 'The request has no "session". Send the' +
      ' session''s id.');
  Name := ARequest.QueryFields.Values['name'];
  FSessions.FLock.Enter;
  try
    FSessions.ReadSession(SessionId).Free;
    if not IsExportName(Name) then
      raise Refused(404, 'export_unknown', 'There is no such saved file; save it again.');
    FileName := FSessions.ExportFileName(SessionId, Name);
    if not IsPlainDir(ExtractFileDir(FileName)) or not IsRegularFile(FileName) then
      raise Refused(404, 'export_unknown', 'There is no such saved file; save it again.');
    ServeResolvedFile(FileName, ARequest, AResponse, @FSessions.ProjectFileUse);
  finally
    FSessions.FLock.Leave;
  end;
  if AResponse.Code in [200, 206] then
    AResponse.SetCustomHeader('Content-Disposition', 'attachment; filename="' + Name + '"');
end;

{ disk clean-up (cleanup.py) }

type
  TSynthMixFile = record
    Extension: string;
    Bytes, Modified: int64;
  end;

  // A render output of a session (cleanup._files_by_key's group): its files' bytes, its mixes apart.
  TSynthRenderOutput = record
    Id, Session, Key: string;
    RenderBytes, MixBytes: int64;
    Mixes: array of TSynthMixFile;
    Files: integer;
    IsBusy: boolean;  // a file being written beside it (.tmp) or unsafe to delete
    IsTemporary: boolean;
    LastUseMs: int64;
    FileNames: TStringArray;
  end;
  PSynthRenderOutput = ^TSynthRenderOutput;
  TSynthRenderOutputs = array of TSynthRenderOutput;

  // One line of a clean-up's list: a whole render output (OutputId, no Extension), a file beside one
  // (OutputId and Extension), or a file of the session folder (FileName).
  TSynthCleanupEntry = record
    Kind, Name, OutputId, Extension, FileName: string;
    Bytes: int64;
    Files: integer;
  end;

// Return the size of a plain file. Trash also requests a file stamp and excludes Unix hard links.
function PlainFileBytes(const FileName: string; out Bytes: int64; Stamp: PString = nil): boolean;
{$IFDEF UNIX}
var
  Info: Stat;
begin
  Result := (FpLStat(FileName, Info) = 0) and FpS_ISREG(Info.st_mode);
  if Result then Bytes := Info.st_size else Bytes := 0;
  if Result and (Stamp <> nil) then
  begin
    Result := Info.st_nlink = 1;
    Stamp^ := IntToStr(Bytes) + '/' + UIntToStr(Info.st_ino) + '/' + IntToStr(Info.st_ctime)
      {$IFDEF LINUX} + '/' + UIntToStr(Info.st_ctime_nsec){$ENDIF};
  end;
end;
{$ELSE}
begin
  Result := IsRegularFile(FileName);
  if Result then Bytes := FileByteSize(FileName) else Bytes := 0;
  if Result and (Stamp <> nil) then Stamp^ := IntToStr(Bytes) + '/' + IntToStr(FileAge(FileName));
end;
{$ENDIF}

// lstat: DirName is a folder itself, not a link to one.
function IsPlainDir(const DirName: string): boolean;
{$IFDEF UNIX}
var
  Info: Stat;
begin
  Result := (FpLStat(ExcludeTrailingPathDelimiter(DirName), Info) = 0) and FpS_ISDIR(Info.st_mode);
end;
{$ELSE}
begin
  Result := DirectoryExists(DirName) and
    ((FileGetAttr(ExcludeTrailingPathDelimiter(DirName)) and faSymLink) = 0);
end;
{$ENDIF}

procedure TWebUISynthSessionStore.HistoryReferences(const Id: string; Reasons: TJSONObject; InboxOnly: boolean);
var
  Names: TStringList;
  NamePos, ItemPos, AnswerPos, NoteVersion: integer;
  Doc, Item: TJSONObject;
  Pending: TJSONData;
  Folder, Text: string;

  procedure Protect(Node: TJSONData; const Reason: string);
  begin
    if (Node = nil) or (Node.JSONType = jtNull) then exit;
    if not IsVersionNumberNode(Node) then
      raise Refused(409, 'history_unreadable', 'A version reference is invalid. The history cannot be cleared.');
    Reasons.Strings[Node.AsString] := Reason;
  end;

begin
  // Synth propose can write an inbox reply before the server sees it on the next poll.
  Folder := SessionDir(Id) + csInboxFolder + DirectorySeparator;
  if IsPlainDir(Folder) then
  begin
    Names := InboxNames(Folder);
    try
      for NamePos := 0 to Names.Count - 1 do
      begin
        try
          Text := ReadRegularText(Folder + Names[NamePos], csSynthStudioMaxInboxBytes);
          if not IsJSONNestingWithin(Text, csWebUIMaxJSONDepth) then continue;
          Pending := GetJSON(Text);
        except
          // IngestInbox records an invalid reply against the current version.
          continue;
        end;
        try
          if (Pending is TJSONObject) and IsVersionNumberNode(TJSONObject(Pending).Find('base')) then
            Protect(TJSONObject(Pending).Find('base'), 'inbox');
        finally
          Pending.Free;
        end;
      end;
    finally
      Names.Free;
    end;
  end;
  if InboxOnly then exit;
  Doc := ReadNotes(Id);
  try
    for ItemPos := 0 to Doc.Arrays['notes'].Count - 1 do
    begin
      Item := Doc.Arrays['notes'].Objects[ItemPos];
      Protect(Item.Find('version'), 'note');
      for AnswerPos := 0 to Item.Arrays['answers'].Count - 1 do
        Protect(Item.Arrays['answers'].Objects[AnswerPos].Find('version'), 'note');
    end;
  finally
    Doc.Free;
  end;
  Doc := ReadProposals(Id);
  try
    for ItemPos := 0 to Doc.Arrays['proposals'].Count - 1 do
    begin
      Item := Doc.Arrays['proposals'].Objects[ItemPos];
      Protect(Item.Find('base'), 'proposal');
      Protect(Item.Find('version'), 'proposal');
    end;
  finally
    Doc.Free;
  end;
  Doc := ReadRequest(Id);
  if Doc <> nil then
  try
    Protect(Doc.Find('base'), 'request');
    if Doc.Find('diff') is TJSONObject then Protect(Doc.Objects['diff'].Find('parent'), 'request');
    // The hand-off keeps each note's "made_on" even after the user deletes the note.
    if Doc.Find('notes') is TJSONArray then
      for ItemPos := 0 to Doc.Arrays['notes'].Count - 1 do
      begin
        Text := '';
        if Doc.Arrays['notes'].Items[ItemPos] is TJSONObject then
          Text := Doc.Arrays['notes'].Objects[ItemPos].Get('made_on', '');
        if not TryStrToInt(Copy(Text, 2, MaxInt), NoteVersion) or (NoteVersion < 1) or
          (Text <> 'v' + IntToStr(NoteVersion)) then
          raise Refused(409, 'history_unreadable', 'A note in the last hand-off has no version.');
        Reasons.Strings[IntToStr(NoteVersion)] := 'request';
      end;
  finally
    Doc.Free;
  end
  else if FileExists(SessionDir(Id) + csRequestFile) then
    raise Refused(409, 'history_unreadable', 'The last hand-off cannot be read. The history cannot be cleared.');
  Names := BatchNumbers(SessionDir(Id) + csVariationsFolder + DirectorySeparator);
  try
    for NamePos := 0 to Names.Count - 1 do
    begin
      Doc := ReadBatchDoc(Id, Names[NamePos]);
      try
        Protect(Doc.Find('root'), 'batch');
        if Doc.Find('base') is TJSONObject then Protect(Doc.Objects['base'].Find('version'), 'batch');
        for ItemPos := 0 to Doc.Arrays['items'].Count - 1 do
          Protect(Doc.Arrays['items'].Objects[ItemPos].Find('kept'), 'batch');
      finally
        Doc.Free;
      end;
    end;
  finally
    Names.Free;
  end;
end;

procedure CleanupOptions(RequestObject: TJSONObject; out IsDryRun: boolean; out Plan: string);
var
  HasPlan: boolean;
begin
  IsDryRun := BooleanOf(RequestObject, 'dry_run');
  Plan := TextOf(RequestObject, 'plan', HasPlan);
  if not IsDryRun and not HasPlan then
    raise Refused(400, 'plan_missing', 'Ask for the list first ("dry_run": true), then send its "plan"' +
      ' to remove what it names.');
end;

{ Project storage and Trash }

type
  TSynthFileKind = (sfSaved, sfSession, sfCheck, sfExport, sfTrash);
  TSynthStudioStorage = class
    Sizes: array[TSynthFileKind] of int64;
    Files, Folders: TStringList;
    Rows: TJSONArray;
    Projects, Takes: integer;
    constructor Create(ForPurge: boolean);
    destructor Destroy; override;
    procedure AddProject(Store: TWebUISynthSessionStore; Data: TJSONObject; TakeId: integer);
    function RemoveFiles(Store: TWebUISynthSessionStore; TakeId: integer): integer;
  end;

constructor TSynthStudioStorage.Create(ForPurge: boolean);
begin
  inherited Create;
  if not ForPurge then exit;
  Files := TStringList.Create;
  Folders := TStringList.Create;
  Rows := TJSONArray.Create;
end;

destructor TSynthStudioStorage.Destroy;
begin
  Files.Free;
  Folders.Free;
  Rows.Free;
  inherited Destroy;
end;

function IsCheckName(const Name: string): boolean;
begin
  Result := IsStringInList(Copy(Name, 21, MaxInt), ['.json', '.spectrogram']) and
    IsRenderKeyText(Copy(Name, 1, 20));
end;

// Download accepts more names than the export writer generates. Only remove the latter.
function IsStudioExport(const Name: string): boolean;
var
  Stem, Extension, Part, BaseName: string;
  Version: integer;
  Level: TSynthExportLevel;
  LengthKind: TSynthExportLength;
  Count: double;

  function PopPart(): string;
  var
    Separator: integer;
  begin
    Separator := LastDelimiter('-', Stem);
    Result := Copy(Stem, Separator + 1, MaxInt);
    SetLength(Stem, Max(0, Separator - 1));
  end;

begin
  Result := false;
  if not IsExportName(Name) then exit;
  BaseName := Name;
  Extension := Copy(ExtractFileExt(Name), 2, MaxInt);
  Stem := ChangeFileExt(Name, '');
  Level := sxvVideo;
  LengthKind := sxlOnce;
  Count := 0;
  if not IsScoreFormat(Extension) then
  begin
    Part := PopPart();
    if (Copy(Part, 1, 3) = 'mix') and IsLowerHex(Copy(Part, 4, MaxInt), 10) then
    begin
      BaseName := Stem + '.' + Extension;
      Part := PopPart();
    end;
    if Part = 'listening' then Level := sxvListening;
    Part := PopPart();
    if Copy(Part, Length(Part) - 4, 5) = 'loops' then
    begin
      LengthKind := sxlLoops;
      Count := StrToIntDef(Copy(Part, 1, Length(Part) - 5), 0);
    end
    else if Part <> 'once' then
    begin
      LengthKind := sxlSeconds;
      Count := StrToFloatDef(StringReplace(Copy(Part, 1, Length(Part) - 1), '_',
        DefaultFormatSettings.DecimalSeparator, []), 0);
    end;
    if SynthExportLengthProblem(LengthKind, Count, true, 1) <> '' then exit;
  end;
  Version := StrToIntDef(Copy(PopPart(), 2, MaxInt), 0);
  Result := (Version > 0) and
    (BaseName = SynthExportFileName(Stem, Version, Extension, IsScoreFormat(Extension), LengthKind, Count, Level));
end;

// The same inventory supplies storage totals, the removal preview and the confirmed file names.
procedure TSynthStudioStorage.AddProject(Store: TWebUISynthSessionStore; Data: TJSONObject; TakeId: integer);
var
  Id, Dir, Key, Folder, Batch: string;
  Entries, Versions: TJSONArray;
  Take: TJSONObject;
  ItemPos, BatchPos, LetterPos, FirstFile: integer;
  IsProject: boolean;
  Masters, Batches: TStringList;
  FirstBytes: int64;

  function Selected(Item: TJSONObject): boolean;
  begin
    Result := IsProject or (Item.Get('trashed', false) and
      ((TakeId = 0) or (TakeId = Item.Get('id', 0))));
  end;

  procedure AddFile(const Name: string; Kind: TSynthFileKind);
  var
    Bytes: int64;
    Stamp: string;
  begin
    if IsProject then Kind := sfTrash;
    if (Rows <> nil) and (Kind <> sfTrash) then exit;
    if not PlainFileBytes(Dir + Name, Bytes, @Stamp) then exit;
    Inc(Sizes[Kind], Bytes);
    if Rows = nil then exit;
    if Store.FReaders.IndexOf(Dir + Name) >= 0 then
      raise Refused(409, 'project_busy', 'A master or export is still open. Finish playback or download first.');
    Files.Add(Id + DirectorySeparator + Name + '=' + Stamp);
  end;

  function HasFolder(const Name: string): boolean;
  begin
    Result := IsPlainDir(Dir + Name);
    if Result and IsProject and (Rows <> nil) then Folders.Add(Id + DirectorySeparator + Name);
  end;

  procedure AddFolder(const Name: string; Kind: TSynthFileKind);
  var
    Info: TSearchRec;
    Path: string;
  begin
    if not HasFolder(Name) then exit;
    Path := Name + DirectorySeparator;
    if FindFirst(Dir + Path + '*', faAnyFile, Info) = 0 then
    try
      repeat
        if ((Kind = sfCheck) and IsCheckName(Info.Name)) or
          ((Kind = sfExport) and IsStudioExport(Info.Name)) or
          ((Kind = sfSession) and SynthIsAgentInboxName(Info.Name)) then AddFile(Path + Info.Name, Kind);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
  end;

  procedure AddRow(Item: TJSONObject);
  var
    Row: TJSONObject;
  begin
    Row := TJSONObject.Create(['session', Id, 'title', Item.Get('title', ''),
      'revision', Data.Get('revision', 0), 'files', Files.Count - FirstFile,
      'bytes', TJSONInt64Number.Create(Sizes[sfTrash] - FirstBytes)]);
    if Item <> Data then Row.Add('take', Item.Get('id', 0));
    Rows.Add(Row);
    FirstFile := Files.Count;
    FirstBytes := Sizes[sfTrash];
  end;

begin
  Id := Data.Get('id', '');
  Dir := Store.SessionDir(Id);
  IsProject := Data.Get('trashed', false);
  Entries := TJSONArray(Data.Find('takes'));
  if Rows <> nil then
  begin
    FirstFile := Files.Count;
    FirstBytes := Sizes[sfTrash];
    if IsProject then Folders.Add(Id);
  end;
  Masters := TStringList.Create;
  try
    Masters.Sorted := true;
    Masters.Duplicates := dupIgnore;
    // Count each shared master once. A take outside this selection keeps its master.
    if Entries <> nil then
    begin
      if HasFolder(csMastersFolder) then Folder := csMastersFolder + DirectorySeparator else Folder := '';
      for ItemPos := 0 to Entries.Count - 1 do
      begin
        Take := Entries.Objects[ItemPos];
        if Selected(Take) then continue;
        Key := Take.Get('key', '');
        if Masters.IndexOf(Key) >= 0 then continue;
        Masters.Add(Key);
        if (Rows = nil) and (Folder <> '') then AddFile(Folder + Key + '.wav', sfSaved);
      end;
      for ItemPos := 0 to Entries.Count - 1 do
      begin
        Take := Entries.Objects[ItemPos];
        if not Selected(Take) then continue;
        Inc(Takes);
        Key := Take.Get('key', '');
        if (Folder <> '') and (Masters.IndexOf(Key) < 0) then
        begin
          Masters.Add(Key);
          AddFile(Folder + Key + '.wav', sfTrash);
        end;
        if not IsProject and (Rows <> nil) then AddRow(Take);
      end;
    end;
  finally
    Masters.Free;
  end;
  if (Rows <> nil) and not IsProject then exit;
  Versions := Data.Arrays['versions'];
  if HasFolder(csVersionsFolder) then
    for ItemPos := 0 to Versions.Count - 1 do
      if not Versions.Objects[ItemPos].Get('draft', false) then
        AddFile(csVersionsFolder + DirectorySeparator + ExtractFileName(Store.VersionFileName(Id,
          Versions.Objects[ItemPos].Get('number', 0))), sfSession);
  AddFolder('checks', sfCheck);
  AddFolder(csExportsFolder, sfExport);
  AddFolder(csInboxFolder, sfSession);
  if HasFolder(csVariationsFolder) then
  begin
    Batches := BatchNumbers(Dir + csVariationsFolder + DirectorySeparator);
    try
      for BatchPos := 0 to Batches.Count - 1 do
      begin
        Batch := csVariationsFolder + DirectorySeparator + Batches[BatchPos];
        if not HasFolder(Batch) then continue;
        AddFile(Batch + DirectorySeparator + csBatchFile, sfSession);
        for LetterPos := 1 to Length(csSynthStudioVariationLetters) do
          AddFile(Batch + DirectorySeparator + csSynthStudioVariationLetters[LetterPos] + '.json', sfSession);
      end;
    finally
      Batches.Free;
    end;
  end;
  AddFile(csNotesFile, sfSession);
  AddFile(csRequestFile, sfSession);
  AddFile(csProposalsFile, sfSession);
  // Keep the project discoverable in Trash if any preceding unlink fails.
  AddFile(csSessionFile, sfSession);
  if IsProject and (Rows <> nil) then
  begin
    if (Files.Count = FirstFile) or (ExtractFileName(Files.Names[Files.Count - 1]) <> csSessionFile) then
      raise Refused(409, 'trash_changed', 'Check the session file before deleting this project.');
    Inc(Projects);
    AddRow(Data);
  end;
end;

function TWebUISynthSessionStore.StorageJSON(): TJSONObject;
const
  Fields: array[TSynthFileKind] of string =
    ('saved_bytes', 'session_bytes', 'check_bytes', 'export_bytes', 'trash_bytes');
var
  Inventory: TSynthStudioStorage;
  Ids: TStringList;
  IdPos: integer;
  Data: TJSONObject;
  Kind: TSynthFileKind;
  Total: int64;
begin
  Inventory := TSynthStudioStorage.Create(false);
  Ids := nil;
  FLock.Enter;
  try
    Ids := SessionIds();
    for IdPos := 0 to Ids.Count - 1 do
    begin
      try
        Data := ReadSession(Ids[IdPos], true);
      except
        on ESynthStudioRefused do continue;
      end;
      try
        Inventory.AddProject(Self, Data, 0);
      finally
        Data.Free;
      end;
    end;
    Result := TJSONObject.Create;
    Total := 0;
    for Kind := Low(Kind) to High(Kind) do
    begin
      Result.Add(Fields[Kind], TJSONInt64Number.Create(Inventory.Sizes[Kind]));
      Inc(Total, Inventory.Sizes[Kind]);
    end;
    Result.Add('total_bytes', TJSONInt64Number.Create(Total));
  finally
    FLock.Leave;
    Ids.Free;
    Inventory.Free;
  end;
end;

// Confirmed names come only from AddProject. Recheck each parent and file before removal.
function TSynthStudioStorage.RemoveFiles(Store: TWebUISynthSessionStore; TakeId: integer): integer;
var
  RowPos, FilePos, SessionPos: integer;
  Name, Id, LastId, Stamp: string;
  Bytes: int64;
  Staged, Failed: TStringList;

  function PlainParents(const Path: string): boolean;
  var
    CharPos: integer;
  begin
    Result := false;
    if not IsPlainDir(Store.FSessionsDir) then exit;
    for CharPos := 1 to Length(Path) do
      if (Path[CharPos] = DirectorySeparator) and
        not IsPlainDir(Store.FSessionsDir + Copy(Path, 1, CharPos - 1)) then exit;
    Result := true;
  end;

  procedure StageTakeRemoval(const SessionId: string);
  var
    Data, Take: TJSONObject;
    Entries: TJSONArray;
    TakePos: integer;
  begin
    Data := Store.ReadSession(SessionId);
    try
      Entries := Data.Arrays['takes'];
      for TakePos := Entries.Count - 1 downto 0 do
      begin
        Take := Entries.Objects[TakePos];
        if Take.Get('trashed', false) and ((TakeId = 0) or (TakeId = Take.Get('id', 0))) then
          Entries.Delete(TakePos);
      end;
      Store.StageSession(Data);
      Staged.Add(SessionId);
    finally
      Data.Free;
    end;
  end;

begin
  Result := 0;
  Staged := TStringList.Create;
  Failed := TStringList.Create;
  try
    Failed.Sorted := true;
    // Prepare all take edits first. A failed write must leave every master and take together.
    LastId := '';
    for RowPos := 0 to Rows.Count - 1 do
    begin
      Id := Rows.Objects[RowPos].Get('session', '');
      if (Rows.Objects[RowPos].Find('take') = nil) or (Id = LastId) then continue;
      LastId := Id;
      StageTakeRemoval(Id);
    end;
    for FilePos := 0 to Files.Count - 1 do
    begin
      Name := Files.Names[FilePos];
      Id := Copy(Name, 1, Pos(DirectorySeparator, Name) - 1);
      if Failed.IndexOf(Id) >= 0 then Inc(Result)
      else if not PlainParents(Name) or not PlainFileBytes(Store.FSessionsDir + Name, Bytes, @Stamp) or
        (Stamp <> Files.ValueFromIndex[FilePos]) or not DeleteFile(Store.FSessionsDir + Name) then
      begin
        Inc(Result);
        Failed.Add(Id);
      end;
    end;
    // Keep failed groups in Trash, including their references to WAVs the user can retry removing.
    for SessionPos := 0 to Staged.Count - 1 do
    begin
      Id := Staged[SessionPos];
      if Failed.IndexOf(Id) >= 0 then continue;
      Name := Id + DirectorySeparator + csSessionFile;
      if not PlainParents(Name) then raise SessionWriteFailure(Store.FSessionsDir + Name);
      CommitSession(Store.FSessionsDir + Name);
      Staged[SessionPos] := '';
    end;
  finally
    for SessionPos := 0 to Staged.Count - 1 do
      if Staged[SessionPos] <> '' then
      begin
        Name := Staged[SessionPos] + DirectorySeparator + csSessionFile + '.tmp';
        if PlainParents(Name) then DeleteFile(Store.FSessionsDir + Name);
      end;
    Failed.Free;
    Staged.Free;
  end;
  for FilePos := Folders.Count - 1 downto 0 do
  begin
    Name := Folders[FilePos];
    if PlainParents(Name) and IsPlainDir(Store.FSessionsDir + Name) then RemoveDir(Store.FSessionsDir + Name);
  end;
end;

function TWebUISynthStudioFeature.PurgeTrash(RequestObject: TJSONObject): TJSONObject;
var
  Inventory: TSynthStudioStorage;
  Ids, Snapshot: TStringList;
  IdPos, TakeId, RowCount: integer;
  Plan, Fingerprint, Target: string;
  DryRun, EmptyAll: boolean;
  Data: TJSONObject;
  Node: TJSONData;
begin
  CleanupOptions(RequestObject, DryRun, Plan);
  if not DryRun and (not (RequestObject.Find('confirm') is TJSONBoolean) or
    not RequestObject.Get('confirm', false)) then
    raise Refused(400, 'confirm_missing', 'To permanently delete these items, send confirm: true with the plan.');
  TakeId := TrashTakeId(RequestObject);
  Node := RequestObject.Find('all');
  EmptyAll := Node <> nil;
  if EmptyAll and (not (Node is TJSONBoolean) or not Node.AsBoolean or
    (RequestObject.Find('session') <> nil) or (TakeId <> 0) or (RequestObject.Find('revision') <> nil)) then
    raise Refused(400, 'selection_invalid', 'Choose one project or take, or send all: true alone for all Trash.');
  Inventory := TSynthStudioStorage.Create(true);
  Ids := nil;
  Snapshot := TStringList.Create;
  try
    if EmptyAll then
    begin
      Target := 'all';
      Ids := FSessions.SessionIds();
      Ids.Sort;
    end
    else
    begin
      Ids := TStringList.Create;
      Ids.Add(RequiredTextOf(RequestObject, 'session'));
      Target := Ids[0] + '/' + IntToStr(TakeId);
    end;
    for IdPos := 0 to Ids.Count - 1 do
    begin
      if EmptyAll then
      begin
        try
          Data := FSessions.ReadSession(Ids[IdPos], true);
        except
          on ESynthStudioRefused do continue;
        end;
      end
      else Data := FSessions.ReadProject(RequestObject, true);
      try
        if not EmptyAll then
        begin
          if (TakeId = 0) <> Data.Get('trashed', false) then
            raise Refused(409, 'trash_changed', 'Select a project in Trash or a trashed take of an active project.');
          if (TakeId <> 0) and not TakeEntry(Data, TakeId, true).Get('trashed', false) then
            raise Refused(409, 'trash_changed', 'Only a take in Trash can be deleted permanently.');
        end;
        RowCount := Inventory.Rows.Count;
        Inventory.AddProject(FSessions, Data, TakeId);
        if RowCount = Inventory.Rows.Count then continue;
        CheckProjectIdle(Ids[IdPos]);
        Snapshot.Add(SHA1Print(SHA1String(Data.AsJSON)));
      finally
        Data.Free;
      end;
    end;
    Snapshot.AddStrings(Inventory.Files);
    Snapshot.AddStrings(Inventory.Folders);
    Snapshot.Sort;
    Fingerprint := LowerCase(SHA1Print(SHA1String(Target + '/' + Inventory.Rows.AsJSON + '/' + Snapshot.Text)));
    if not DryRun and (Plan <> Fingerprint) then
      raise Refused(409, 'trash_changed', 'Trash changed. Review the removal list again before confirming.');
    Result := TJSONObject.Create(['dry_run', DryRun, 'plan', Fingerprint, 'projects', Inventory.Projects,
      'takes', Inventory.Takes, 'bytes', TJSONInt64Number.Create(Inventory.Sizes[sfTrash]),
      'files', Inventory.Files.Count]);
    try
      if not DryRun then Result.Add('files_left', Inventory.RemoveFiles(FSessions, TakeId));
      Result.Add('remove', Inventory.Rows);
      Inventory.Rows := nil;
    except
      Result.Free;
      raise;
    end;
  finally
    Inventory.Free;
    Ids.Free;
    Snapshot.Free;
  end;
end;

function TWebUISynthSessionStore.CleanUpHistory(RequestObject: TJSONObject): TJSONObject;
var
  Id, Plan, Fingerprint, Key, Reason, FileName, Folder, ScoreText: string;
  IsDryRun, IsDraft, IsSelected: boolean;
  Data, Reasons, Selected, Removed, Entry, Row, Facts: TJSONObject;
  Versions, Rows, ProtectedRows, ScoreHashes: TJSONArray;
  Selection: TJSONData;
  Number, VersionPos, Current, FilesLeft: integer;
  Bytes, TotalBytes: int64;

  procedure SelectVersion(Node: TJSONData);
  begin
    if not IsVersionNumberNode(Node) then
      raise Refused(400, 'version_invalid', 'Select a whole version number from 1.');
    Selected.Booleans[Node.AsString] := true;
  end;

  function ReadHistoryScore(Version: TJSONObject; out Text: string): boolean;
  var
    ScoreFile: string;
  begin
    if Version.Get('draft', false) then Text := Version.Get('text', '')
    else
    begin
      ScoreFile := VersionFileName(Id, Version.Get('number', 0));
      if not IsRegularFile(ScoreFile) then Exit(false);
      try
        Text := ReadRegularText(ScoreFile, csSynthMaxScoreBytes);
      except
        Exit(false);
      end;
    end;
    Result := true;
  end;

begin
  Id := RequiredTextOf(RequestObject, 'session');
  CleanupOptions(RequestObject, IsDryRun, Plan);
  Data := nil;
  Reasons := TJSONObject.Create;
  Selected := TJSONObject.Create;
  Removed := TJSONObject.Create;
  ScoreHashes := TJSONArray.Create;
  Rows := TJSONArray.Create;
  ProtectedRows := TJSONArray.Create;
  Result := TJSONObject.Create(['dry_run', IsDryRun, 'remove', Rows, 'protected', ProtectedRows]);
  FLock.Enter;
  try
    try
      Selection := RequestObject.Find('versions');
      if Selection <> nil then
      begin
        if (RequestObject.Find('version') <> nil) or not (Selection is TJSONArray) or (Selection.Count = 0) then
          raise Refused(400, 'versions_invalid', 'Send one "version" or a non-empty list of "versions".');
        for VersionPos := 0 to Selection.Count - 1 do SelectVersion(Selection.Items[VersionPos]);
      end
      else if RequestObject.Find('version') <> nil then SelectVersion(RequestObject.Find('version'));
      IsSelected := Selected.Count > 0;
      Data := ReadSession(Id);
      Folder := SessionDir(Id) + csVersionsFolder;
      if not IsPlainDir(SessionDir(Id)) or not IsRegularFile(SessionDir(Id) + csSessionFile) or
        not IsPlainDir(Folder) then
        raise Refused(409, 'history_unreadable', 'The history needs a regular session file and versions folder.');
      HistoryReferences(Id, Reasons, false);
      Versions := Data.Arrays['versions'];
      Current := VersionNumberOf(Data.Find('current'));
      if (Current = 0) or not ReadHistoryScore(VersionEntry(Data, Current), ScoreText) then
        raise Refused(409, 'history_unreadable', 'Choose a readable current score before clearing history.');
      Facts := KeptFacts(ScoreText);
      try
        if not (Facts.Find('outline') is TJSONObject) then
          raise Refused(409, 'history_unreadable', 'Fix the current score before clearing history.');
      finally
        Facts.Free;
      end;
      ScoreHashes.Add(SHA1Print(SHA1String(ScoreText)));
      TotalBytes := 0;
      for VersionPos := 0 to Versions.Count - 1 do
      begin
        Entry := Versions.Objects[VersionPos];
        Key := Entry.Find('number').AsString;
        if IsSelected and (Selected.Find(Key) = nil) then continue;
        Selected.Delete(Key);
        Number := Entry.Get('number', 0);
        IsDraft := Entry.Get('draft', false);
        Reason := Reasons.Get(Key, '');
        if Number = Current then Reason := 'current'
        else if Number = 1 then Reason := 'original'
        else if Entry.Get('kept', false) then Reason := 'kept'
        else if Entry.Get('starred', false) then Reason := 'starred'
        // The older writer moved label after created when the user renamed a version.
        else if Entry.Get('renamed', Entry.IndexOfName('label') > Entry.IndexOfName('created')) then
          Reason := 'renamed'
        else if (Reason = '') and not IsStringInList(Entry.Get('origin', ''), ['edit', 'check']) then
          Reason := 'kept';
        if (Reason = '') and not ReadHistoryScore(Entry, ScoreText) then Reason := 'unreadable';
        if Reason <> '' then
        begin
          ProtectedRows.Add(TJSONObject.Create(['number', Number, 'reason', Reason]));
          continue;
        end;
        Bytes := Length(ScoreText);
        ScoreHashes.Add(SHA1Print(SHA1String(ScoreText)));
        Removed.Add(Key, 0);
        Rows.Add(TJSONObject.Create(['number', Number, 'label', Entry.Get('label', ''),
          'draft', IsDraft, 'bytes', TJSONInt64Number.Create(Bytes)]));
        Inc(TotalBytes, Bytes);
      end;
      if Selected.Count > 0 then raise Refused(404, 'version_unknown', 'A selected version no longer exists.');
      Fingerprint := LowerCase(SHA1Print(SHA1String(Id + '/' + IntToStr(Data.Get('revision', int64(0))) +
        '/' + Rows.AsJSON + '/' + ProtectedRows.AsJSON + '/' + ScoreHashes.AsJSON)));
      Result.Add('plan', Fingerprint);
      Result.Add('bytes', TJSONInt64Number.Create(TotalBytes));
      if IsDryRun then exit;
      if Plan <> Fingerprint then
        raise Refused(409, 'history_changed', 'The history changed. Review the list again before removing it.');
      if Removed.Count > 0 then
      begin
        RemoveHistory(Data, Removed, false);
        SaveSession(Data);
      end;
      // Commit the new history before unlinking files. A write failure leaves every listed score intact.
      FilesLeft := 0;
      for VersionPos := 0 to Rows.Count - 1 do
      begin
        Row := Rows.Objects[VersionPos];
        if Row.Get('draft', false) then continue;
        FileName := VersionFileName(Id, Row.Get('number', 0));
        if not (IsPlainDir(SessionDir(Id)) and IsPlainDir(Folder) and IsRegularFile(FileName) and
          DeleteFile(FileName)) then Inc(FilesLeft);
      end;
      Result.Add('files_left', FilesLeft);
      Result.Add('state', StateJSON(Data));
    except
      Result.Free;
      raise;
    end;
  finally
    FLock.Leave;
    Data.Free;
    ScoreHashes.Free;
    Removed.Free;
    Selected.Free;
    Reasons.Free;
  end;
end;

// Bytes of the regular files below the folder Dir (ending in a separator); links are neither counted nor followed.
function PlainFolderBytes(const Dir: string): int64;
var
  Info: TSearchRec;
  Bytes: int64;
begin
  Result := 0;
  if not IsPlainDir(Dir) then exit;
  if FindFirst(Dir + '*', faAnyFile or faDirectory, Info) = 0 then
  try
    repeat
      if (Info.Name = '.') or (Info.Name = '..') then continue;
      if IsPlainDir(Dir + Info.Name) then Inc(Result, PlainFolderBytes(Dir + Info.Name + DirectorySeparator))
      else if PlainFileBytes(Dir + Info.Name, Bytes) then Inc(Result, Bytes);
    until FindNext(Info) <> 0;
  finally
    FindClose(Info);
  end;
end;

// A muted listening mix or a section cut beside a render (app.mute_tag, app._slice_wav):
// m<10 hex>.listen.wav, s<N>.listen.wav or m<10 hex>.s<N>.listen.wav.
function IsMixExtension(const Extension: string): boolean;
var
  Rest: string;
  CharPos: integer;
begin
  Result := false;
  if (Length(Extension) <= Length(csListenExtension)) or (Copy(Extension, Length(Extension) -
    Length(csListenExtension) + 1, MaxInt) <> csListenExtension) then exit;
  Rest := Copy(Extension, 1, Length(Extension) - Length(csListenExtension));
  if (Length(Rest) >= 12) and (Rest[1] = 'm') and (Rest[12] = '.') then
  begin
    if not IsLowerHex(Copy(Rest, 2, 10), 10) then exit;
    Rest := Copy(Rest, 13, MaxInt);
    if Rest = '' then Exit(true);
  end;
  if (Length(Rest) < 3) or (Rest[1] <> 's') or (Rest[Length(Rest)] <> '.') then exit;
  for CharPos := 2 to Length(Rest) - 1 do
    if not (Rest[CharPos] in ['0'..'9']) then exit;
  Result := true;
end;

// The render outputs that name a studio session (OnlySession: that one only), each with its files' bytes.
function SessionRenderOutputs(Outputs: TWebUIOutputStore; const OnlySession: string;
  PreviewFiles: TStrings = nil): TSynthRenderOutputs;
var
  Items: TJSONArray;
  Total, ItemPos: integer;
  Settings, Marker: TJSONData;
  Item: TJSONObject;
  Info: TSearchRec;
  Dir, Extension: string;
  Bytes: int64;
  Output: TSynthRenderOutput;
  Mix: TSynthMixFile;
  MixPos: integer;
begin
  Result := nil;
  Dir := Outputs.KindDir(csWebUISynthRenderKind);
  if not IsPlainDir(Outputs.OutputsDir) or not IsPlainDir(Dir) then exit;
  Items := Outputs.ListJSON(csWebUISynthRenderKind, 0, MaxInt, Total);
  try
    for ItemPos := 0 to Items.Count - 1 do
    begin
      Item := Items.Objects[ItemPos];
      Settings := Item.Find('settings');
      if not (Settings is TJSONObject) then continue;
      Output := Default(TSynthRenderOutput);
      Output.Id := Item.Get('id', '');
      Output.Session := TJSONObject(Settings).Get('session', '');
      Output.Key := TJSONObject(Settings).Get('render_key', '');
      if not IsWebUIOutputId(Output.Id) or not IsSynthSessionId(Output.Session) or
        ((OnlySession <> '') and (Output.Session <> OnlySession)) then continue;
      Marker := TJSONObject(Settings).Find('temporary_preview');
      Output.IsTemporary := (PreviewFiles <> nil) and (Marker is TJSONBoolean) and Marker.AsBoolean and
        IsWebUITimeId(Output.Id) and IsRenderKeyText(Output.Key) and
        (Item.Get('kind', '') = csWebUISynthRenderKind) and (Item.Get('file', '') = Output.Id + '.wav');
      Output.LastUseMs := Item.Get('created_ms', int64(0));
      if FindFirst(Dir + Output.Id + '.*', faAnyFile, Info) = 0 then
      try
        repeat
          if not PlainFileBytes(Dir + Info.Name, Bytes) then
          begin
            Output.IsBusy := true;
            continue;
          end;
          Extension := Copy(Info.Name, Length(Output.Id) + 2, MaxInt);
          if Output.IsTemporary then
          begin
            // A file outside the studio's own set makes the entire output ineligible.
            if not IsStringInList(Extension, ['wav', 'json', 'score.json', csListenExtension]) and
              not IsMixExtension(Extension) then Output.IsBusy := true;
            Output.FileNames := Concat(Output.FileNames, [Info.Name]);
            PreviewFiles.Add(Info.Name + ' ' + IntToStr(Bytes) + ' ' + IntToStr(Info.Time));
          end;
          Inc(Output.Files);
          if Copy(Extension, Length(Extension) - 3, 4) = '.tmp' then Output.IsBusy := true;
          if IsMixExtension(Extension) then
          begin
            Mix.Extension := Extension;
            Mix.Bytes := Bytes;
            Mix.Modified := Info.Time;
            MixPos := Length(Output.Mixes);
            while (MixPos > 0) and (Output.Mixes[MixPos - 1].Modified > Mix.Modified) do Dec(MixPos);
            Insert(Mix, Output.Mixes, MixPos);
            Inc(Output.MixBytes, Bytes);
          end
          else Inc(Output.RenderBytes, Bytes);
        until FindNext(Info) <> 0;
      finally
        FindClose(Info);
      end;
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)] := Output;
    end;
  finally
    Items.Free;
  end;
end;

procedure TWebUISynthSessionStore.KeptRenderKeys(Data: TJSONObject; VersionKeys: TStringList;
  const Extra: TStringArray; Order, Sure: TStringList);
var
  Versions, Items: TJSONArray;
  Numbers: TStringList;
  Wanted: array of integer;
  VersionPos, ItemPos, Current: integer;
  Doc: TJSONObject;
  Key: string;

  procedure Want(Number: integer; IsSure: boolean);
  begin
    Key := VersionKeys.Values[IntToStr(Number)];
    // Not given: read now (cleanup._render_key); a version that does not read has none.
    if Key = '' then
      try
        Key := SynthStudioRenderKey(VersionText(Data, Number));
        VersionKeys.Add(IntToStr(Number) + '=' + Key);
      except
        on ESynthStudioRefused do Key := '';
      end;
    if Key = '' then exit;
    if Order.IndexOf(Key) < 0 then Order.Add(Key);
    if IsSure and (Sure.IndexOf(Key) < 0) then Sure.Add(Key);
  end;

begin
  Versions := Data.Arrays['versions'];
  SetLength(Wanted, Versions.Count);
  for VersionPos := 0 to Versions.Count - 1 do
    Wanted[VersionPos] := Versions.Objects[VersionPos].Get('number', 0);
  for ItemPos := 0 to High(Extra) do
  begin
    if Order.IndexOf(Extra[ItemPos]) < 0 then Order.Add(Extra[ItemPos]);
    if Sure.IndexOf(Extra[ItemPos]) < 0 then Sure.Add(Extra[ItemPos]);
  end;
  // sure: the current version, the first, the starred ones newest first.
  Current := VersionNumberOf(Data.Find('current'));
  if Current <> 0 then Want(Current, true);
  if Length(Wanted) > 0 then Want(Wanted[0], true);
  for VersionPos := Versions.Count - 1 downto 0 do
    if Versions.Objects[VersionPos].Get('starred', false) then Want(Wanted[VersionPos], true);
  // The candidates of the newest batch (cleanup._newest_batch_keys), then the recent versions.
  Numbers := BatchNumbers(SessionDir(Data.Get('id', '')) + csVariationsFolder + DirectorySeparator);
  try
    if Numbers.Count > 0 then
    begin
      Doc := nil;
      try
        Doc := ReadBatchDoc(Data.Get('id', ''), Numbers[Numbers.Count - 1]);
      except
        on ESynthStudioRefused do Doc := nil;
      end;
      if Doc <> nil then
        try
          Items := Doc.Arrays['items'];
          for ItemPos := 0 to Items.Count - 1 do
            if (Items[ItemPos] is TJSONObject) and (Items.Objects[ItemPos].Get('key', '') <> '') and
              (Order.IndexOf(Items.Objects[ItemPos].Get('key', '')) < 0) then
              Order.Add(Items.Objects[ItemPos].Get('key', ''));
        finally
          Doc.Free;
        end;
    end;
  finally
    Numbers.Free;
  end;
  for VersionPos := High(Wanted) downto Max(0, Length(Wanted) - csSynthStudioKeepVersions) do
    Want(Wanted[VersionPos], false);
end;

function TWebUISynthSessionStore.CleanUp(const Id: string; Outputs: TWebUIOutputStore;
  const Extra, BusyIds: TStringArray; IsDryRun: boolean; const Plan: string): TJSONObject;
var
  Data, Doc: TJSONObject;
  VersionKeys, Order, Sure, KeptChecks, Numbers, Lines, OtherKept: TStringList;
  Renders: TSynthRenderOutputs;
  IsRemoved: array of boolean;
  Entries: array of TSynthCleanupEntry;
  Versions, Items, Rows: TJSONArray;
  VersionPos, RenderPos, KeyPos, MixPos, ItemPos, EntryPos, Busy, FileCount: integer;
  Number: integer;
  Key, CurrentKey, Fingerprint, Name, Folder: string;
  Size, Used, Bytes, TotalBytes, RemovedBytes: int64;
  Info: TSearchRec;
  IsDone: boolean;

  procedure AddEntry(const Kind, EntryName, OutputId, Extension, FileName: string; EntryBytes: int64;
    Files: integer);
  begin
    SetLength(Entries, Length(Entries) + 1);
    Entries[High(Entries)].Kind := Kind;
    Entries[High(Entries)].Name := EntryName;
    Entries[High(Entries)].OutputId := OutputId;
    Entries[High(Entries)].Extension := Extension;
    Entries[High(Entries)].FileName := FileName;
    Entries[High(Entries)].Bytes := EntryBytes;
    Entries[High(Entries)].Files := Files;
  end;

  // The files of the session's Folder whose names IsListed takes (regular files only, the folder not a link).
  procedure AddFolderFiles(const Kind, FolderName: string);
  var
    Base: string;
    IsListed: boolean;
  begin
    Folder := SessionDir(Id) + FolderName + DirectorySeparator;
    if not IsPlainDir(SessionDir(Id)) or not IsPlainDir(Folder) then exit;
    if FindFirst(Folder + '*', faAnyFile, Info) = 0 then
    try
      repeat
        Name := Info.Name;
        if Kind = 'check' then
          IsListed := IsCheckName(Name) and (KeptChecks.IndexOf(Copy(Name, 1, 20)) < 0)
        else if Kind = 'export' then
        begin
          // A saved file or one left half written (.part), older than an hour (cleanup.ASKED_EXPORT_AGE).
          Base := Name;
          if Copy(Base, Length(Base) - 4, 5) = '.part' then SetLength(Base, Length(Base) - 5);
          IsListed := IsExportName(Base) and ((Now - FileDateToDateTime(Info.Time)) * SecsPerDay >
            csSynthStudioExportAgeSeconds);
        end
        else
          // An inbox file already read (agent.ingest_inbox renames it so, then deletes it).
          IsListed := (Copy(Name, Length(Name) - 4, 5) = '.read') and
            SynthIsAgentInboxName(Copy(Name, 1, Length(Name) - 5));
        if IsListed and PlainFileBytes(Folder + Name, Bytes) then
          AddEntry(Kind, FolderName + '/' + Name, '', '', Folder + Name, Bytes, 1);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
  end;

  // The render keys every other session keeps by the same rule: renders are shared by key across
  // sessions (the cache), while an output names the session that asked first.
  procedure ReadOtherKept();
  var
    Other: TJSONObject;
    OtherKeys, OtherOrder, OtherSure: TStringList;
    Ids: TStringList;
    IdPos, OtherPos: integer;
  begin
    Ids := TStringList.Create;
    OtherKeys := TStringList.Create;
    OtherOrder := TStringList.Create;
    OtherSure := TStringList.Create;
    try
      if FindFirst(FSessionsDir + '*', faDirectory, Info) = 0 then
      try
        repeat
          if IsSynthSessionId(Info.Name) and (Info.Name <> Id) then Ids.Add(Info.Name);
        until FindNext(Info) <> 0;
      finally
        FindClose(Info);
      end;
      for IdPos := 0 to Ids.Count - 1 do
      begin
        try
          Other := ReadSession(Ids[IdPos]);
        except
          // A session that cannot be read keeps nothing here.
          on ESynthStudioRefused do Other := nil;
        end;
        if Other <> nil then
        try
          OtherKeys.Clear;
          OtherOrder.Clear;
          OtherSure.Clear;
          KeptRenderKeys(Other, OtherKeys, nil, OtherOrder, OtherSure);
          for OtherPos := 0 to OtherOrder.Count - 1 do
            if OtherKept.IndexOf(OtherOrder[OtherPos]) < 0 then OtherKept.Add(OtherOrder[OtherPos]);
        finally
          Other.Free;
        end;
      end;
    finally
      OtherSure.Free;
      OtherOrder.Free;
      OtherKeys.Free;
      Ids.Free;
    end;
  end;

  // FileName is the session's own file: no link on the way, inside its folder; deleted.
  function RemoveSessionFile(const FileName: string): boolean;
  begin
    Result := IsPlainDir(SessionDir(Id)) and IsPlainDir(ExtractFilePath(FileName)) and
      PlainFileBytes(FileName, Bytes) and
      (Copy(ExpandFileName(FileName), 1, Length(SessionDir(Id))) = SessionDir(Id)) and
      (Pos('..', Copy(FileName, Length(SessionDir(Id)) + 1, MaxInt)) = 0) and DeleteFile(FileName);
  end;

begin
  Entries := nil;
  VersionKeys := TStringList.Create;
  Order := TStringList.Create;
  Sure := TStringList.Create;
  KeptChecks := TStringList.Create;
  Lines := TStringList.Create;
  OtherKept := TStringList.Create;
  FLock.Enter;
  try
    Data := ReadSession(Id);
    try
      // The render key of every version that reads (cleanup._render_key).
      Versions := Data.Arrays['versions'];
      for VersionPos := 0 to Versions.Count - 1 do
      begin
        Number := Versions.Objects[VersionPos].Get('number', 0);
        try
          Key := SynthStudioRenderKey(VersionText(Data, Number));
        except
          on ESynthStudioRefused do Key := '';
        end;
        if Key = '' then continue;
        VersionKeys.Add(IntToStr(Number) + '=' + Key);
        KeptChecks.Add(Key);
      end;
      KeptRenderKeys(Data, VersionKeys, Extra, Order, Sure);
      CurrentKey := VersionKeys.Values[IntToStr(VersionNumberOf(Data.Find('current')))];
    finally
      Data.Free;
    end;
    ReadOtherKept();
    // Renders: those of keys not kept go, then the kept ones past the cap (never a sure one); a render
    // another session keeps stays, with its mixes.
    Renders := SessionRenderOutputs(Outputs, Id);
    SetLength(IsRemoved, Length(Renders));
    for RenderPos := 0 to High(Renders) do
    begin
      if IsStringInList(Renders[RenderPos].Id, BusyIds) then Renders[RenderPos].IsBusy := true;
      IsRemoved[RenderPos] := IsRenderKeyText(Renders[RenderPos].Key) and
        (Order.IndexOf(Renders[RenderPos].Key) < 0);
    end;
    Used := 0;
    for KeyPos := 0 to Order.Count - 1 do
    begin
      Size := 0;
      for RenderPos := 0 to High(Renders) do
        if Renders[RenderPos].Key = Order[KeyPos] then
        begin
          // Mixes only where they stay: those of other renders go below.
          Inc(Size, Renders[RenderPos].RenderBytes);
          if (Order[KeyPos] = CurrentKey) or (OtherKept.IndexOf(Order[KeyPos]) >= 0) then
            Inc(Size, Renders[RenderPos].MixBytes);
        end;
      if (Sure.IndexOf(Order[KeyPos]) < 0) and (Used + Size > csSynthStudioRenderCapBytes) then
      begin
        for RenderPos := 0 to High(Renders) do
          if Renders[RenderPos].Key = Order[KeyPos] then IsRemoved[RenderPos] := true;
      end
      else Inc(Used, Size);
    end;
    for RenderPos := 0 to High(Renders) do
      if OtherKept.IndexOf(Renders[RenderPos].Key) >= 0 then IsRemoved[RenderPos] := false;
    Busy := 0;
    for RenderPos := 0 to High(Renders) do
      with Renders[RenderPos] do
        if IsRemoved[RenderPos] then
        begin
          if IsBusy then Inc(Busy)
          else AddEntry('render', Id, Id, '', '', RenderBytes + MixBytes, Files);
        end
        // This port's: the muted mixes and section cuts of a kept render, but the current version's.
        else if (Key <> CurrentKey) and (OtherKept.IndexOf(Key) < 0) and (Length(Mixes) > 0) then
        begin
          if IsBusy then Inc(Busy)
          else
            for MixPos := 0 to High(Mixes) do
              AddEntry('mix', Id + '.' + Mixes[MixPos].Extension, Id, Mixes[MixPos].Extension, '',
                Mixes[MixPos].Bytes, 1);
        end;
    // Checks no version and no batch names (cleanup.py keeps every check; this port's).
    Numbers := BatchNumbers(SessionDir(Id) + csVariationsFolder + DirectorySeparator);
    try
      for KeyPos := 0 to Numbers.Count - 1 do
      begin
        try
          Doc := ReadBatchDoc(Id, Numbers[KeyPos]);
        except
          on ESynthStudioRefused do Doc := nil;
        end;
        if Doc = nil then
        begin
          // An unreadable batch may name any check: none goes.
          KeptChecks.Clear;
          KeptChecks.Add('*');
          break;
        end;
        try
          Items := Doc.Arrays['items'];
          for ItemPos := 0 to Items.Count - 1 do
            if Items[ItemPos] is TJSONObject then KeptChecks.Add(Items.Objects[ItemPos].Get('key', ''));
        finally
          Doc.Free;
        end;
      end;
    finally
      Numbers.Free;
    end;
    if KeptChecks.IndexOf('*') < 0 then AddFolderFiles('check', 'checks');
    AddFolderFiles('export', csExportsFolder);
    AddFolderFiles('inbox', csInboxFolder);
    // The list's fingerprint: what it names, in any order.
    Lines.Sorted := true;
    Lines.Duplicates := dupAccept;
    for EntryPos := 0 to High(Entries) do Lines.Add(Entries[EntryPos].Kind + ' ' + Entries[EntryPos].Name);
    Lines.Sorted := false;
    Fingerprint := Copy(LowerCase(SHA1Print(SHA1String(Lines.Text))), 1, 20);
    if not IsDryRun and (Plan <> Fingerprint) then
      raise Refused(409, 'cleanup_changed', 'The session''s files changed since the list was made.' +
        ' Look at the new list, then clean up again.');
    Rows := TJSONArray.Create;
    Result := TJSONObject.Create(['dry_run', IsDryRun, 'plan', Fingerprint, 'remove', Rows]);
    FileCount := 0;
    TotalBytes := 0;
    RemovedBytes := 0;
    for EntryPos := 0 to High(Entries) do
      with Entries[EntryPos] do
      begin
        IsDone := false;
        if not IsDryRun then
        begin
          if Kind = 'render' then IsDone := Outputs.Delete(csWebUISynthRenderKind, OutputId)
          else if Kind = 'mix' then IsDone := Outputs.DeleteItemFile(csWebUISynthRenderKind, OutputId, Extension)
          else IsDone := RemoveSessionFile(FileName);
          // In use or gone meanwhile: left for the next clean-up (cleanup._remove).
          if IsDone then
          begin
            Inc(FileCount, Files);
            Inc(RemovedBytes, Bytes);
          end
          else Inc(Busy);
        end;
        Inc(TotalBytes, Bytes);
        Rows.Add(TJSONObject.Create(['kind', Kind, 'name', Name, 'bytes', TJSONInt64Number.Create(Bytes),
          'files', Files]));
        if not IsDryRun then Rows.Objects[Rows.Count - 1].Add('removed', IsDone);
        if IsDryRun then Inc(FileCount, Files);
      end;
    if IsDryRun then Result.Add('bytes', TJSONInt64Number.Create(TotalBytes))
    else Result.Add('bytes', TJSONInt64Number.Create(RemovedBytes));
    Result.Add('files', FileCount);
    Result.Add('busy', Busy);
    Result.Add('kept_bytes', TJSONInt64Number.Create(Used));
    if not IsDryRun then
      Result.Add('removed', TJSONObject.Create(['files', FileCount, 'bytes',
        TJSONInt64Number.Create(RemovedBytes), 'busy', Busy]));
  finally
    FLock.Leave;
    OtherKept.Free;
    Lines.Free;
    KeptChecks.Free;
    Sure.Free;
    Order.Free;
    VersionKeys.Free;
  end;
end;

function TWebUISynthSessionStore.DiskJSON(const Id: string; Outputs: TWebUIOutputStore): TJSONObject;
const
  csKinds: array[0..7] of string = ('versions', 'renders', 'mixes', 'checks', 'exports', 'variations',
    'notes', 'other');
var
  Sizes: array[0..7] of int64;
  Renders: TSynthRenderOutputs;
  Info: TSearchRec;
  Dir: string;
  Bytes, StudioRenders, StudioExports, Total: int64;
  KindPos, RenderPos: integer;
  Kinds: TJSONObject;
begin
  for KindPos := 0 to High(Sizes) do Sizes[KindPos] := 0;
  StudioRenders := 0;
  StudioExports := 0;
  FLock.Enter;
  try
    ReadSession(Id).Free;
    Dir := SessionDir(Id);
    if IsPlainDir(Dir) and (FindFirst(Dir + '*', faAnyFile or faDirectory, Info) = 0) then
    try
      repeat
        if (Info.Name = '.') or (Info.Name = '..') then continue;
        if IsPlainDir(Dir + Info.Name) then Bytes := PlainFolderBytes(Dir + Info.Name + DirectorySeparator)
        else if not PlainFileBytes(Dir + Info.Name, Bytes) then Bytes := 0;
        if IsStringInList(Info.Name, [csSessionFile, csVersionsFolder]) then KindPos := 0
        else if Info.Name = 'checks' then KindPos := 3
        else if Info.Name = csExportsFolder then KindPos := 4
        else if Info.Name = csVariationsFolder then KindPos := 5
        else if IsStringInList(Info.Name, [csNotesFile, csRequestFile, csProposalsFile, csInboxFolder]) then
          KindPos := 6
        else KindPos := 7;
        Inc(Sizes[KindPos], Bytes);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
    // cleanup.disk_use: the renders of every session, the saved files of every session.
    Renders := SessionRenderOutputs(Outputs, '');
    for RenderPos := 0 to High(Renders) do
    begin
      Inc(StudioRenders, Renders[RenderPos].RenderBytes + Renders[RenderPos].MixBytes);
      if Renders[RenderPos].Session <> Id then continue;
      Inc(Sizes[1], Renders[RenderPos].RenderBytes);
      Inc(Sizes[2], Renders[RenderPos].MixBytes);
    end;
    if FindFirst(FSessionsDir + '*', faDirectory, Info) = 0 then
    try
      repeat
        if IsSynthSessionId(Info.Name) and IsPlainDir(FSessionsDir + Info.Name) then
          Inc(StudioExports, PlainFolderBytes(FSessionsDir + Info.Name + DirectorySeparator + csExportsFolder +
            DirectorySeparator));
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
  finally
    FLock.Leave;
  end;
  Kinds := TJSONObject.Create;
  Total := 0;
  for KindPos := 0 to High(csKinds) do
  begin
    Kinds.Add(csKinds[KindPos], TJSONInt64Number.Create(Sizes[KindPos]));
    Inc(Total, Sizes[KindPos]);
  end;
  Result := TJSONObject.Create(['session_renders', TJSONInt64Number.Create(Sizes[1] + Sizes[2]),
    'session_exports', TJSONInt64Number.Create(Sizes[4]), 'studio_renders',
    TJSONInt64Number.Create(StudioRenders), 'studio_exports', TJSONInt64Number.Create(StudioExports),
    'kinds', Kinds, 'total', TJSONInt64Number.Create(Total)]);
end;

procedure TWebUISynthStudioFeature.BusyRenders(out Keys, Ids: TStringArray);
var
  RunPos, MixPos, ReaderPos: integer;
  JobKeys: TStringArray;
begin
  Keys := nil;
  Ids := nil;
  for RunPos := 0 to FVariationRuns.Count - 1 do
    Keys := Concat(Keys, Copy(TWebUISynthVariationRun(FVariationRuns.Objects[RunPos]).Keys, 0, MaxInt));
  for ReaderPos := 0 to FPreviewReaders.Count - 1 do
    Ids := Concat(Ids, [FPreviewReaders[ReaderPos]]);
  for MixPos := 0 to FMixing.Count - 1 do
    Ids := Concat(Ids, [Copy(FMixing[MixPos], 1, Pos('.', FMixing[MixPos]) - 1)]);
  JobKeys := FKeyJobs.ActiveKeys();
  for MixPos := 0 to High(JobKeys) do
    if Pos('.', JobKeys[MixPos]) > 0 then
      Ids := Concat(Ids, [Copy(JobKeys[MixPos], 1, Pos('.', JobKeys[MixPos]) - 1)])
    else Keys := Concat(Keys, [JobKeys[MixPos]]);
end;

function ComparePreviewUse(Left, Right: Pointer): integer;
begin
  if PSynthRenderOutput(Left)^.LastUseMs < PSynthRenderOutput(Right)^.LastUseMs then Result := -1
  else if PSynthRenderOutput(Left)^.LastUseMs > PSynthRenderOutput(Right)^.LastUseMs then Result := 1
  else Result := CompareStr(PSynthRenderOutput(Left)^.Id, PSynthRenderOutput(Right)^.Id);
end;

function TWebUISynthStudioFeature.PreviewStorage(Action: TSynthPreviewAction; RequestObject: TJSONObject;
  const KeepId: string; const KeepMix: string): TJSONObject;
var
  Renders: TSynthRenderOutputs;
  BusyKeys, BusyIds: TStringArray;
  Candidates: TFPList;
  Lines: TStringList;
  RenderPos, CandidatePos, MixPos, FileCount, PreviewCount, Busy, LegacyCount, ChangeCount, ChangeFiles: integer;
  Bytes, BusyBytes, LegacyBytes, LimitBytes, TotalBytes, ChangeBytes: int64;
  Plan, Fingerprint, LimitFile, TempName: string;
  IsDryRun: boolean;
  Node: TJSONData;
  Disk: TJSONObject;
begin
  IsDryRun := false;
  if Action = spaClear then CleanupOptions(RequestObject, IsDryRun, Plan);
  if Action = spaLimit then
  begin
    Node := FindRequestValue(RequestObject, 'limit_bytes');
    if not (Node is TJSONNumber) or not ValidPreviewLimit(Node.AsString, LimitBytes) then
      raise Refused(400, 'limit_bytes_invalid', 'Choose a whole number of bytes from 1 to 9007199254740991.');
  end;
  Candidates := TFPList.Create;
  Lines := TStringList.Create;
  FRenderLock.Enter;
  try
    if Action = spaLimit then
    begin
      LimitFile := FSessions.FSessionsDir + csPreviewLimitFile;
      TempName := LimitFile + '.tmp';
      // Do not open a stale temporary path for writing. It may name a pipe or link.
      if not ForceDirectories(FSessions.FSessionsDir) or not IsPlainDir(FSessions.FSessionsDir) or
        ((FileGetAttr(LimitFile) <> -1) and not IsRegularFile(LimitFile)) or
        not PrepareTempFile(TempName) or
        not WriteFileReplacing(LimitFile, IntToStr(LimitBytes)) then
        raise Refused(500, 'preview_limit_not_saved', 'Cannot save the preview limit. Check the data folder.');
      FPreviewLimitBytes := LimitBytes;
    end;
    BusyRenders(BusyKeys, BusyIds);
    if Action in [spaTrim, spaLimit] then
    begin
      FNewestPreviewId := KeepId;
      FNewestMix := KeepMix;
      if KeepId <> '' then FPreviewUses.Values[KeepId] := IntToStr(WebUIUnixMs());
    end;
    Renders := SessionRenderOutputs(FOutputs, '', Lines);
    TotalBytes := 0;
    FileCount := 0;
    PreviewCount := 0;
    Busy := 0;
    BusyBytes := 0;
    LegacyBytes := 0;
    LegacyCount := 0;
    for RenderPos := 0 to High(Renders) do
      with Renders[RenderPos] do
      begin
        Bytes := RenderBytes + MixBytes;
        if not IsTemporary then
        begin
          Inc(LegacyBytes, Bytes);
          Inc(LegacyCount);
          continue;
        end;
        Inc(TotalBytes, Bytes);
        Inc(FileCount, Files);
        Inc(PreviewCount);
        if IsBusy or IsStringInList(Id, BusyIds) or IsStringInList(Key, BusyKeys) then
        begin
          Inc(Busy);
          Inc(BusyBytes, Bytes);
          continue;
        end;
        LastUseMs := StrToInt64Def(FPreviewUses.Values[Id], LastUseMs);
        Candidates.Add(@Renders[RenderPos]);
        if Action = spaClear then Lines.Add('remove ' + Id + ' ' + Key);
      end;
    if Action = spaClear then
    begin
      Lines.Sort;
      Fingerprint := Copy(LowerCase(SHA1Print(SHA1String(Lines.Text))), 1, 20);
      if not IsDryRun and (Plan <> Fingerprint) then
        raise Refused(409, 'previews_changed', 'The previews changed. Review the list again before clearing.');
    end;
    ChangeCount := 0;
    ChangeBytes := 0;
    ChangeFiles := 0;
    if Action <> spaReport then
    begin
      Candidates.Sort(@ComparePreviewUse);
      for CandidatePos := 0 to Candidates.Count - 1 do
      begin
        if (Action <> spaClear) and (TotalBytes - ChangeBytes <= FPreviewLimitBytes) then break;
        with PSynthRenderOutput(Candidates[CandidatePos])^ do
        begin
          if Id = KeepId then
          begin
            // Many different mutes of one score can fill the budget on their own.
            for MixPos := 0 to High(Mixes) do
            begin
              if TotalBytes - ChangeBytes <= FPreviewLimitBytes then break;
              if (Mixes[MixPos].Extension <> KeepMix) and
                FOutputs.DeleteItemFile(csWebUISynthRenderKind, Id, Mixes[MixPos].Extension) then
              begin
                Inc(ChangeBytes, Mixes[MixPos].Bytes);
                Inc(ChangeFiles);
              end;
            end;
            continue;
          end;
          if not IsDryRun then
          begin
            if (FileNames = nil) or not FOutputs.Delete(csWebUISynthRenderKind, Id, FileNames) then
            begin
              Inc(Busy);
              Inc(BusyBytes, RenderBytes + MixBytes);
              continue;
            end;
            FPreviewUses.Values[Id] := '';
            if FRenderIds.Values[Key] = Id then FRenderIds.Values[Key] := '';
          end;
          Inc(ChangeCount);
          Inc(ChangeBytes, RenderBytes + MixBytes);
          Inc(ChangeFiles, Files);
        end;
      end;
    end;
    if not IsDryRun then
    begin
      Dec(TotalBytes, ChangeBytes);
      Dec(FileCount, ChangeFiles);
      Dec(PreviewCount, ChangeCount);
    end;
    if Action in [spaTrim, spaLimit] then
      FPreviewTrimPending := (Busy > 0) and (TotalBytes > FPreviewLimitBytes);
    Disk := TJSONObject.Create(['limit_bytes', TJSONInt64Number.Create(FPreviewLimitBytes),
      'bytes', TJSONInt64Number.Create(TotalBytes), 'files', FileCount, 'previews', PreviewCount,
      'busy', Busy, 'busy_bytes', TJSONInt64Number.Create(BusyBytes), 'legacy_previews', LegacyCount,
      'legacy_bytes', TJSONInt64Number.Create(LegacyBytes)]);
    if Action = spaClear then
      Result := TJSONObject.Create(['dry_run', IsDryRun, 'plan', Fingerprint, 'bytes',
        TJSONInt64Number.Create(ChangeBytes), 'previews', ChangeCount, 'files', ChangeFiles, 'busy', Busy,
        'disk', Disk])
    else Result := Disk;
  finally
    FRenderLock.Leave;
    Lines.Free;
    Candidates.Free;
  end;
end;

procedure TWebUISynthStudioFeature.TrimPreviews(const KeepId: string; const KeepMix: string);
begin
  try
    PreviewStorage(spaTrim, nil, KeepId, KeepMix).Free;
  except
    // A maintenance failure must not invalidate a finished render or interrupt a variation run.
    on E: Exception do WriteLn('Cannot trim studio previews: ', E.Message);
  end;
end;

function TWebUISynthStudioFeature.CleanUpSession(RequestObject: TJSONObject): TJSONObject;
var
  SessionId, Plan: string;
  IsDryRun: boolean;
  Extra, BusyIds: TStringArray;
begin
  SessionId := RequiredTextOf(RequestObject, 'session');
  CleanupOptions(RequestObject, IsDryRun, Plan);
  // No export reads a render and no render is found or cut meanwhile (app.clean_up's locks); a dry run
  // does not wait for a save: the real run's plan check sees any change.
  if not IsDryRun then FExportLock.Enter;
  try
    FRenderLock.Enter;
    try
      FKeyJobs.ReleaseFinished(@KeyJobReleased);
      BusyRenders(Extra, BusyIds);
      Result := FSessions.CleanUp(SessionId, FOutputs, Extra, BusyIds, IsDryRun, Plan);
    finally
      FRenderLock.Leave;
    end;
  finally
    if not IsDryRun then FExportLock.Leave;
  end;
  try
    Result.Add('disk', FSessions.DiskJSON(SessionId, FOutputs));
  except
    Result.Free;
    raise;
  end;
end;

{ variation batches on the compute lane }

destructor TWebUISynthVariationRun.Destroy;
begin
  if Job <> nil then Job.Release();
  inherited Destroy;
end;

function SynthStudioCheckBrief(Doc: TJSONObject): TJSONObject;
var
  Findings: TJSONArray;
  FindingPos, FixCount, NoteCount: integer;

  function CopiedField(const Name: string): TJSONData;
  begin
    if Doc.Find(Name) <> nil then Result := Doc.Find(Name).Clone else Result := TJSONNull.Create();
  end;

begin
  FixCount := 0;
  NoteCount := 0;
  Findings := Doc.Get('findings', TJSONArray(nil));
  if Findings <> nil then
    for FindingPos := 0 to Findings.Count - 1 do
      if Findings[FindingPos] is TJSONObject then
        if Findings.Objects[FindingPos].Get('level', '') = 'fix' then Inc(FixCount)
        else if Findings.Objects[FindingPos].Get('level', '') = 'note' then Inc(NoteCount);
  // "image": the kept spectrogram's facts (its levels: GET spectrogram), the original's PNG address.
  Result := TJSONObject.Create(['key', CopiedField('key'), 'verdict', CopiedField('verdict'), 'level',
    CopiedField('level'), 'headline', SynthCheckHeadlineJSON(Doc), 'image', CopiedField('spectrogram'),
    'fix', FixCount, 'note', NoteCount]);
end;

// Seconds since Tick, to 2 decimals, as JSON.
function SecondsSinceJSON(Tick: QWord): TJSONData;
begin
  Result := SynthRoundedJSON((GetTickCount64 - Tick) / 1000, 2);
end;

// Fields (owned) into the item Letter of Run's batch.json, and Progress unless empty.
procedure ChangeBatchItem(Sessions: TWebUISynthSessionStore; Run: TWebUISynthVariationRun;
  const Letter: string; Fields: TJSONObject; const Progress: string);
var
  Change: TJSONObject;
begin
  Change := TJSONObject.Create(['items', TJSONObject.Create([Letter, Fields])]);
  try
    if Progress <> '' then Change.Add('progress', Progress);
    Sessions.ChangeBatch(Run.SessionId, Run.Batch, Change);
  finally
    Change.Free;
  end;
end;

// The candidate's render, the output Item (IsCached: found made already), as its card shows it.
procedure RecordRendered(Sessions: TWebUISynthSessionStore; Run: TWebUISynthVariationRun;
  ItemPos: integer; Item: TJSONObject; IsCached: boolean);
const
  // The render's fields and the info lists they come from.
  csNameFields: array[0..1] of string = ('tracks', 'scaled');
  csInfoFields: array[0..1] of string = ('stems_rendered', 'stems_scaled');
var
  Info, Render: TJSONObject;
  Names: TStringList;
  NamePos, FieldPos: integer;
begin
  Info := Item.Objects['info'];
  Render := TJSONObject.Create(['key', Run.Keys[ItemPos], 'url', csWebUIFilesURL + csWebUISynthRenderKind +
    '/' + Item.Get('id', '') + '.' + csListenExtension, 'seconds', Info.Find('seconds').Clone, 'loop',
    Info.Get('loop', true), 'cached', IsCached]);
  if IsCached then Render.Add('render_seconds', SynthNumberJSON(0))
  else Render.Add('render_seconds', Info.Find('render_seconds').Clone);
  // The tracks rendered and the stems scaled by this render, sorted (none from the cache).
  for FieldPos := 0 to High(csNameFields) do
  begin
    Names := TStringList.Create;
    try
      Names.UseLocale := false;
      Names.CaseSensitive := true;
      if not IsCached and (Info.Find(csInfoFields[FieldPos]) is TJSONArray) then
        with Info.Arrays[csInfoFields[FieldPos]] do
          for NamePos := 0 to Count - 1 do Names.Add(Strings[NamePos]);
      Names.Sort;
      Render.Add(csNameFields[FieldPos], TJSONArray.Create);
      for NamePos := 0 to Names.Count - 1 do Render.Arrays[csNameFields[FieldPos]].Add(Names[NamePos]);
    finally
      Names.Free;
    end;
  end;
  Run.Statuses[ItemPos] := 'rendered';
  ChangeBatchItem(Sessions, Run, Run.Letters[ItemPos], TJSONObject.Create(['status', 'rendered', 'key',
    Run.Keys[ItemPos], 'render', Render, 'error', TJSONNull.Create()]), '');
end;

// The candidate's kept check Doc as its card's brief, Seconds the check took.
procedure RecordChecked(Sessions: TWebUISynthSessionStore; Run: TWebUISynthVariationRun;
  ItemPos: integer; Doc: TJSONObject; Seconds: TJSONData);
var
  Brief: TJSONObject;
begin
  Brief := SynthStudioCheckBrief(Doc);
  Brief.Add('seconds', Seconds);
  Run.Statuses[ItemPos] := 'done';
  ChangeBatchItem(Sessions, Run, Run.Letters[ItemPos], TJSONObject.Create(['status', 'done', 'check',
    Brief]), '');
end;

procedure RecordFailed(Sessions: TWebUISynthSessionStore; Run: TWebUISynthVariationRun;
  ItemPos: integer; const ErrorText: string);
begin
  Run.Statuses[ItemPos] := 'failed';
  ChangeBatchItem(Sessions, Run, Run.Letters[ItemPos], TJSONObject.Create(['status', 'failed', 'error',
    ErrorText]), '');
end;

// "<title>, variation <letter>": the words of a batch's task in Activity.
function VariationTaskTitle(const Score: TSynthScore; const Letter: string): string;
begin
  Result := Score.Title;
  if Result = '' then Result := 'score';
  Result := Result + ', variation ' + Letter;
end;

function TWebUISynthStudioFeature.StartVariations(RequestObject: TJSONObject): TJSONObject;
var
  SessionId, Batch, Letter: string;
  HasBatch, HasLetter: boolean;
  Version, Shuffle, ItemPos: integer;
  Node: TJSONData;
  Source, Doc: TJSONObject;
  Found: TSynthVariations;
  StartTick: QWord;
  MadeSeconds: double;
  Run: TWebUISynthVariationRun;
begin
  SessionId := RequiredTextOf(RequestObject, 'session');
  Version := WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0);
  Batch := TextOf(RequestObject, 'batch', HasBatch);
  Letter := TextOf(RequestObject, 'letter', HasLetter);
  Shuffle := 0;
  Node := FindRequestValue(RequestObject, 'shuffle');
  if Node <> nil then
  begin
    if (Node.JSONType <> jtNumber) or (Frac(Node.AsFloat) <> 0) or (Node.AsFloat < 0) or
      (Node.AsFloat > csSynthMaxShuffle) then
      raise Refused(400, 'shuffle_invalid', 'variations: shuffle is a counter from 0 to ' +
        IntToStr(csSynthMaxShuffle));
    Shuffle := Trunc(Node.AsFloat);
  end;
  Source := FSessions.VariationSource(SessionId, Version, Batch, Letter, HasBatch, HasLetter);
  try
    // make_variations on the request, before any task (the original's timing "made").
    StartTick := GetTickCount64;
    try
      Found := SynthMakeVariations(Source.Get('text', ''), Shuffle, Source.Get('first', ''));
    except
      on E: ESynthVariationRefused do raise Refused(400, 'variations_refused', E.Message);
    end;
    if Length(Found) = 0 then raise Refused(400, 'nothing_to_vary', csSynthNothingToVary);
    MadeSeconds := (GetTickCount64 - StartTick) / 1000;
    // The batch written and its run started under one FRenderLock (then the store's lock), so that
    // of two requests at once the newer batch is the one that runs.
    FRenderLock.Enter;
    try
      Doc := FSessions.AddBatch(SessionId, Source, Shuffle, Found, MadeSeconds);
    except
      FRenderLock.Leave;
      raise;
    end;
  finally
    Source.Free;
  end;
  try
    try
      StopRun(SessionId);
      Run := TWebUISynthVariationRun.Create;
      Run.SessionId := SessionId;
      Run.Batch := Doc.Get('id', '');
      Run.Root := Doc.Get('root', 0);
      Run.StartTick := StartTick;
      Run.MadeSeconds := MadeSeconds;
      SetLength(Run.Letters, Doc.Arrays['items'].Count);
      SetLength(Run.Texts, Length(Run.Letters));
      SetLength(Run.Keys, Length(Run.Letters));
      SetLength(Run.Statuses, Length(Run.Letters));
      for ItemPos := 0 to High(Run.Letters) do
      begin
        Run.Letters[ItemPos] := Doc.Arrays['items'].Objects[ItemPos].Get('letter', '');
        Run.Texts[ItemPos] := Found[ItemPos].Text;
        Run.Keys[ItemPos] := SynthStudioRenderKey(Found[ItemPos].Text);
        Run.Statuses[ItemPos] := 'waiting';
      end;
      FVariationRuns.AddObject(SessionId, Run);
      try
        AdvanceRun(Run);
      except
        on E: Exception do EndRun(Run, 'stopped', 'stopped (' + E.Message + ')');
      end;
    finally
      FRenderLock.Leave;
    end;
    Result := TJSONObject(VariationsJSON(SessionId, Doc.Get('id', ''), true));
  finally
    Doc.Free;
  end;
end;

procedure TWebUISynthStudioFeature.AdvanceRun(Run: TWebUISynthVariationRun);
var
  Count, ItemPos: integer;
  Letter, Key, Text, Waiter, Sentence: string;
  Score: TSynthScore;
  Problems: TJSONArray;
  Item, Doc, Settings, Change: TJSONObject;
  Job: TWebUIJob;
begin
  Count := Length(Run.Letters);
  Waiter := Run.SessionId + '/variations';
  while Run.Step < 2 * Count do
  begin
    ItemPos := Run.Step mod Count;
    Letter := Run.Letters[ItemPos];
    Key := Run.Keys[ItemPos];
    Text := Run.Texts[ItemPos];
    if Run.Step = Count then
    begin
      // Every candidate rendered first, so that all of them play as soon as possible; then the checks.
      Run.CheckStartTick := GetTickCount64;
      Change := TJSONObject.Create(['timing', TJSONObject.Create(['render', SecondsSinceJSON(Run.StartTick)])]);
      try
        FSessions.ChangeBatch(Run.SessionId, Run.Batch, Change);
      finally
        Change.Free;
      end;
    end;
    if not SynthStudioCheckScore(Text, Score, Problems) then
    begin
      Sentence := '';
      if Problems.Count > 0 then Sentence := Problems.Objects[0].Get('sentence', '');
      Problems.Free;
      RecordFailed(FSessions, Run, ItemPos, 'variations: a candidate has problems (' + Sentence + ')');
      Inc(Run.Step);
      continue;
    end;
    if Run.Step < Count then
    begin
      FKeyJobs.ReleaseFinished(@KeyJobReleased);
      Item := FindRender(Key);
      if Item <> nil then
      begin
        try
          RecordRendered(FSessions, Run, ItemPos, Item, true);
        finally
          Item.Free;
        end;
        Inc(Run.Step);
        continue;
      end;
      // A render of this text already in the lane (asked by a page) is waited on, not made twice.
      Job := FKeyJobs.Active(Key, true);
      if Job = nil then
      begin
        Settings := TJSONObject.Create(['mode', 'score', 'title', Score.Title, 'seed', Score.Seed, 'check',
          false, 'session', Run.SessionId, 'version', Run.Root, 'variation', Run.Batch + '/' + Letter,
          'render_key', Key]);
        Job := TWebUISynthStudioRenderJob.Create(FOutputs, Settings, Score, Text,
          Handler.Options.TestStepDelayMs, FStems, TrackKeysOf(Text, Score), VariationTaskTitle(Score, Letter));
        Job.OnEnded := @VariationTaskEnded;
        Job := Handler.JobSystem.SubmitHeld(Job);
        FKeyJobs.Add(Key, Job);
      end;
      // The batch waits on it as a page would: a page's newer render does not drop it.
      LeaveOlderRender(Waiter, Job);
      JoinRender(Waiter, Job);
      Job.AddRef();
      Run.Job := Job;
      Run.Statuses[ItemPos] := 'rendering';
      ChangeBatchItem(FSessions, Run, Letter, TJSONObject.Create(['status', 'rendering']), Format(
        'rendering %s (%d/%d)', [Letter, ItemPos + 1, Count]));
      exit;
    end;
    if Run.Statuses[ItemPos] <> 'rendered' then
    begin
      Inc(Run.Step);
      continue;
    end;
    Doc := FSessions.KeptCheck(Run.SessionId, Key);
    if Doc <> nil then
    begin
      try
        RecordChecked(FSessions, Run, ItemPos, Doc, SynthNumberJSON(0));
      finally
        Doc.Free;
      end;
      Inc(Run.Step);
      continue;
    end;
    // The batch's own check (the original's variation checker): the page's newer check does not drop it.
    Job := TWebUISynthStudioCheckJob.Create(FStems, Score, TrackKeysOf(Text, Score), Key,
      FSessions.CheckFileName(Run.SessionId, Key, 'json'), FSessions.CheckFileName(Run.SessionId, Key,
      'spectrogram'), VariationTaskTitle(Score, Letter));
    Job.OnEnded := @VariationTaskEnded;
    Run.Job := Handler.JobSystem.SubmitHeld(Job);
    Run.TaskStartTick := GetTickCount64;
    Run.Statuses[ItemPos] := 'checking';
    ChangeBatchItem(FSessions, Run, Letter, TJSONObject.Create(['status', 'checking']), Format(
      'checking %s (%d/%d)', [Letter, ItemPos + 1, Count]));
    exit;
  end;
  EndRun(Run, 'done', 'done');
end;

procedure TWebUISynthStudioFeature.EndRun(Run: TWebUISynthVariationRun; const State, Progress: string);
var
  Change, Timing: TJSONObject;
  RunPos: integer;
begin
  Timing := TJSONObject.Create;
  if Run.CheckStartTick > 0 then Timing.Add('check', SecondsSinceJSON(Run.CheckStartTick));
  Timing.Add('total', SynthRoundedJSON((GetTickCount64 - Run.StartTick) / 1000, 2));
  Change := TJSONObject.Create(['state', State, 'progress', Progress, 'timing', Timing]);
  try
    try
      FSessions.ChangeBatch(Run.SessionId, Run.Batch, Change);
    except
      // A batch.json that cannot be written reads "stopped" once its run is gone (VariationsJSON).
      on Exception do ;
    end;
  finally
    Change.Free;
    RunPos := FVariationRuns.IndexOfObject(Run);
    if RunPos >= 0 then FVariationRuns.Delete(RunPos);
    if FPreviewTrimPending then TrimPreviews(FNewestPreviewId, FNewestMix);
  end;
end;

procedure TWebUISynthStudioFeature.StopRun(const SessionId: string);
var
  RunPos: integer;
  Run: TWebUISynthVariationRun;
  Job: TWebUIJob;
  IsStopped: boolean;
begin
  RunPos := FVariationRuns.IndexOf(SessionId);
  if RunPos < 0 then exit;
  Run := TWebUISynthVariationRun(FVariationRuns.Objects[RunPos]);
  // Out of the list first: the cancel below calls VariationTaskEnded, which then finds no run.
  Job := Run.Job;
  Run.Job := nil;
  FVariationRuns.Delete(RunPos);
  if Job = nil then exit;
  try
    if Job is TWebUISynthStudioRenderJob then LeaveOlderRender(SessionId + '/variations', nil)
    else
    begin
      // A check stops at its next step (the original's checker drops one no longer wanted). Its hook
      // goes: nothing holds this private task after the release below (a render keeps its hook: a
      // later batch may wait on it through FKeyJobs, which clears it before the feature goes).
      Job.OnEnded := nil;
      Job.SetResultValue('superseded', TJSONBoolean.Create(true));
      if not Handler.JobSystem.Jobs.RequestCancel(Job.Id, IsStopped) or not IsStopped then
        Job.SetResultValue('superseded', TJSONBoolean.Create(false));
    end;
  finally
    Job.Release();
  end;
end;

procedure TWebUISynthStudioFeature.VariationTaskEnded(Job: TWebUIJob);
var
  RunPos, ItemPos, Count: integer;
  Run: TWebUISynthVariationRun;
  Item, Doc: TJSONObject;
  JobState: TWebUIJobState;
begin
  FRenderLock.Enter;
  try
    if Job.State = wjsDone then
    begin
      if Job is TWebUISynthStudioRenderJob then TrimPreviews(TWebUISynthStudioRenderJob(Job).OutputId)
      else if Job is TWebUISynthStudioMixJob then
        TrimPreviews(TWebUISynthStudioMixJob(Job).OutputId, TWebUISynthStudioMixJob(Job).Extension);
    end
    else if FPreviewTrimPending then TrimPreviews(FNewestPreviewId, FNewestMix);
    Run := nil;
    for RunPos := 0 to FVariationRuns.Count - 1 do
      if TWebUISynthVariationRun(FVariationRuns.Objects[RunPos]).Job = Job then
        Run := TWebUISynthVariationRun(FVariationRuns.Objects[RunPos]);
    if Run = nil then exit;
    Run.Job := nil;
    Job.Release();
    try
      Count := Length(Run.Letters);
      ItemPos := Run.Step mod Count;
      JobState := Job.State;
      if JobState = wjsCancelled then
      begin
        // Stop in Activity (or the server stopping) stops the batch there, as a newer batch would.
        if Run.Step < Count then RecordFailed(FSessions, Run, ItemPos, 'stopped before it was rendered')
        else
        begin
          Run.Statuses[ItemPos] := 'rendered';
          ChangeBatchItem(FSessions, Run, Run.Letters[ItemPos], TJSONObject.Create(['status', 'rendered']), '');
        end;
        if IsStopping() then EndRun(Run, 'stopped', 'stopped (the server stopped)')
        else EndRun(Run, 'stopped', 'stopped (a task of this batch was stopped in Activity)');
        exit;
      end;
      if Run.Step < Count then
      begin
        Item := nil;
        if JobState = wjsDone then
        begin
          FKeyJobs.ReleaseFinished(@KeyJobReleased);
          Item := FindRender(Run.Keys[ItemPos]);
        end;
        if Item <> nil then
          try
            RecordRendered(FSessions, Run, ItemPos, Item, false);
          finally
            Item.Free;
          end
        else if JobState = wjsFailed then RecordFailed(FSessions, Run, ItemPos, Job.ErrorText())
        else RecordFailed(FSessions, Run, ItemPos, 'the render''s file was not found');
      end
      else
      begin
        Doc := nil;
        if JobState = wjsDone then Doc := FSessions.KeptCheck(Run.SessionId, Run.Keys[ItemPos]);
        if Doc <> nil then
          try
            RecordChecked(FSessions, Run, ItemPos, Doc, SecondsSinceJSON(Run.TaskStartTick));
          finally
            Doc.Free;
          end
        else if JobState = wjsFailed then RecordFailed(FSessions, Run, ItemPos, Job.ErrorText())
        else RecordFailed(FSessions, Run, ItemPos, 'the check was not kept');
      end;
      Inc(Run.Step);
      AdvanceRun(Run);
    except
      // A batch.json that cannot be written, or a lane that takes no more tasks: the batch ends here.
      on E: Exception do EndRun(Run, 'stopped', 'stopped (' + E.Message + ')');
    end;
  finally
    FRenderLock.Leave;
  end;
end;

function TWebUISynthStudioFeature.VariationsJSON(const SessionId, Batch: string;
  HasBatch: boolean): TJSONData;
var
  DocPos, RunPos: integer;
  LiveBatch: string;

  // A batch left "running" by a server that stopped before it finished reads stopped (VariationBatches.read).
  // Read again first: one that ended after the documents were read and before LiveBatch reads done.
  procedure MarkIfNotLive(Doc: TJSONObject);
  var
    Again: TJSONObject;
  begin
    if (Doc.Get('state', '') <> 'running') or (Doc.Get('id', '') = LiveBatch) then exit;
    try
      Again := FSessions.ReadBatch(SessionId, Doc.Get('id', ''));
    except
      on ESynthStudioRefused do Again := nil;
    end;
    try
      if (Again <> nil) and (Again.Get('state', '') <> 'running') then
      begin
        Doc.Strings['state'] := Again.Get('state', '');
        if (Doc.Find('progress') <> nil) and (Again.Find('progress') is TJSONString) then
          Doc.Strings['progress'] := Again.Get('progress', '');
        exit;
      end;
    finally
      Again.Free;
    end;
    Doc.Strings['state'] := 'stopped';
    if Doc.Find('progress') <> nil then
      Doc.Strings['progress'] := 'stopped (the server stopped before it finished); a candidate plays' +
        ' once rendered';
  end;

begin
  // The documents read under the store's lock only (renders do not wait), then the batch under way:
  // a batch starts under FRenderLock with its run, so one read running and not live has ended or is stale.
  if HasBatch then Result := FSessions.ReadBatch(SessionId, Batch)
  else Result := FSessions.ListBatches(SessionId);
  try
    FRenderLock.Enter;
    try
      LiveBatch := '';
      RunPos := FVariationRuns.IndexOf(SessionId);
      if RunPos >= 0 then LiveBatch := TWebUISynthVariationRun(FVariationRuns.Objects[RunPos]).Batch;
    finally
      FRenderLock.Leave;
    end;
    if HasBatch then
    begin
      // One batch: the document read again whole, its items as the ended batch left them.
      if (TJSONObject(Result).Get('state', '') = 'running') and (Batch <> LiveBatch) then
      begin
        FreeAndNil(Result);
        Result := FSessions.ReadBatch(SessionId, Batch);
      end;
      if TJSONObject(Result).Get('state', '') = 'running' then MarkIfNotLive(TJSONObject(Result));
    end
    else
      for DocPos := 0 to Result.Count - 1 do
        if Result.Items[DocPos] is TJSONObject then MarkIfNotLive(TJSONObject(Result.Items[DocPos]));
  except
    Result.Free;
    raise;
  end;
end;

function PresetsJSON(): TJSONArray;
var
  ItemPos: integer;
  Item: TJSONObject;
begin
  Result := SynthTemplatesJSON(SynthFindTemplateDir);
  // A template that does not read (it has problems, no seconds) cannot be loaded.
  for ItemPos := Result.Count - 1 downto 0 do
    if not (Result.Items[ItemPos] is TJSONObject) or
      (Result.Objects[ItemPos].Find('seconds') = nil) then
      Result.Delete(ItemPos)
    else
    begin
      Item := Result.Objects[ItemPos];
      Item.Add('one_line', SynthStudioOneLine(Item.Get('description', '')));
    end;
end;

procedure SendStudioRefusal(AResponse: TFPHTTPConnectionResponse;
  E: ESynthStudioRefused);
var
  Details: TJSONObject;
begin
  Details := nil;
  if E.Problems <> nil then
    Details := TJSONObject.Create(['problems', E.Problems.Clone]);
  SendRefusalWithDetails(AResponse, E.Status, E.Message, E.Code, Details);
end;

procedure TWebUISynthStudioFeature.HandleGet(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Answer: TJSONData;
  SessionId: string;
begin
  try
    if PathRest = 'info' then
      Answer := TJSONObject.Create(['default_preset', csSynthStudioDefaultPreset,
        'audition_gain_db', SynthNumberJSON(csSynthStudioAuditionGainDb),
        'render_version', csSynthStudioRenderVersion])
    else if PathRest = 'presets' then Answer := PresetsJSON()
    else if PathRest = 'patches' then Answer := SynthStudioCatalogJSON()
    else if PathRest = 'sessions' then Answer := FSessions.ListJSON()
    else if PathRest = 'storage' then Answer := FSessions.StorageJSON()
    else if PathRest = 'library' then Answer := FSessions.LibraryJSON(ARequest)
    else if PathRest = 'library/master' then
    begin
      FSessions.SendMaster(ARequest, AResponse);
      exit;
    end
    else if PathRest = 'session' then
    begin
      if not QueryText(ARequest, 'session', SessionId) or (SessionId = '') then
        Answer := TJSONObject.Create(['session', TJSONNull.Create(), 'score',
          TJSONNull.Create(), 'notes', TJSONArray.Create(), 'proposals',
          TJSONArray.Create(), 'revision', 0])
      else Answer := FSessions.State(SessionId, QueryNumber(ARequest, 'since',
        -1, 0));
    end
    else if PathRest = 'score' then
    begin
      if not QueryText(ARequest, 'session', SessionId) or (SessionId = '') then
        raise Refused(400, 'session_missing', 'The request has no "session".' +
          ' Send the session''s id.');
      Answer := FSessions.Score(SessionId, QueryNumber(ARequest, 'version', 0, 1));
    end
    else if PathRest = 'download' then
    begin
      SendExport(ARequest, AResponse);
      exit;
    end
    else if PathRest = 'ask' then
    begin
      if not QueryText(ARequest, 'session', SessionId) or (SessionId = '') then
        raise Refused(400, 'session_missing', 'The request has no "session".' +
          ' Send the session''s id.');
      Answer := FSessions.LastHandoff(SessionId);
    end
    else if PathRest = 'spectrogram' then
    begin
      if not QueryText(ARequest, 'session', SessionId) or (SessionId = '') then
        raise Refused(400, 'session_missing', 'The request has no "session".' +
          ' Send the session''s id.');
      Answer := SpectrogramJSON(SessionId, ARequest.QueryFields.Values['key']);
    end
    else if PathRest = 'variations' then
    begin
      if not QueryText(ARequest, 'session', SessionId) or (SessionId = '') then
        raise Refused(400, 'session_missing', 'The request has no "session".' +
          ' Send the session''s id.');
      Answer := VariationsJSON(SessionId, ARequest.QueryFields.Values['batch'],
        ARequest.QueryFields.Values['batch'] <> '');
    end
    else if PathRest = 'previews' then Answer := PreviewStorage(spaReport)
    else if PathRest = 'disk' then
    begin
      if not QueryText(ARequest, 'session', SessionId) or (SessionId = '') then
        raise Refused(400, 'session_missing', 'The request has no "session".' +
          ' Send the session''s id.');
      Answer := FSessions.DiskJSON(SessionId, FOutputs);
    end
    else if IsStringInList(PathRest, ['load', 'open', 'validate', 'text', 'edit',
      'undo', 'redo', 'current', 'version', 'render', 'check', 'check/apply', 'export', 'notes', 'notes/update',
      'proposal/paste', 'proposal/decide', 'variations/keep', 'cleanup', 'history/cleanup', 'previews/clear', 'previews/limit',
      'library/save', 'library/update', 'library/duplicate', 'library/trash', 'library/restore', 'library/purge']) then
    begin
      SendMethodNotAllowed(ARequest, AResponse, 'POST');
      exit;
    end
    else
    begin
      SendError(AResponse, 404, 'There is no such studio address. Reload the' +
        ' page.');
      exit;
    end;
  except
    on E: ESynthStudioRefused do
    begin
      SendStudioRefusal(AResponse, E);
      exit;
    end;
  end;
  SendJSONWithTime(AResponse, 200, 'result', Answer);
end;

procedure TWebUISynthStudioFeature.HandlePost(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  Answer: TJSONData;
  Preset, Text, Title, NewLabel, NoteStatus, RequestId: string;
  HasPreset, HasText, HasTitle, HasLabel, HasNoteStatus, HasRequestId: boolean;
  Node, OpsRequest: TJSONData;
  Facts: TJSONObject;
begin
  if IsStringInList(PathRest, ['info', 'presets', 'patches', 'sessions',
    'session', 'score', 'spectrogram', 'download', 'disk', 'previews', 'storage', 'library', 'library/master']) then
  begin
    SendMethodNotAllowed(ARequest, AResponse, 'GET');
    exit;
  end;
  if not IsStringInList(PathRest, ['load', 'open', 'validate', 'text', 'edit',
    'undo', 'redo', 'current', 'version', 'render', 'check', 'check/apply', 'export',
    'notes', 'notes/update', 'ask', 'proposal/paste', 'proposal/decide', 'variations', 'variations/keep',
    'cleanup', 'history/cleanup', 'previews/clear', 'previews/limit', 'library/save', 'library/update',
    'library/duplicate', 'library/trash', 'library/restore', 'library/purge']) then
  begin
    SendError(AResponse, 404, 'There is no such studio address. Reload the page.');
    exit;
  end;
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    try
      if PathRest = 'load' then
      begin
        Preset := TextOf(RequestObject, 'preset', HasPreset);
        Text := TextOf(RequestObject, 'text', HasText);
        Title := TextOf(RequestObject, 'title', HasTitle);
        Answer := FSessions.Load(Preset, Text, HasPreset, HasText, Title,
          BooleanOf(RequestObject, 'blank', false));
      end
      else if PathRest = 'open' then
        Answer := FSessions.State(RequiredTextOf(RequestObject, 'session'), -1)
      else if PathRest = 'library/save' then Answer := SaveTake(RequestObject)
      else if PathRest = 'library/update' then Answer := FSessions.UpdateProject(RequestObject)
      else if PathRest = 'library/duplicate' then Answer := FSessions.DuplicateProject(RequestObject)
      else if IsStringInList(PathRest, ['library/trash', 'library/restore', 'library/purge']) then
        Answer := ChangeTrash(PathRest, RequestObject)
      else if PathRest = 'validate' then
      begin
        Facts := SynthStudioScoreFacts(RequiredTextOf(RequestObject, 'text'));
        try
          Answer := TJSONObject.Create(['ok', Facts.Arrays['problems'].Count = 0,
            'problems', Facts.Extract('problems'), 'outline', Facts.Extract('outline')]);
        finally
          Facts.Free;
        end;
      end
      else if PathRest = 'edit' then
      begin
        // The ops read again by the score reader: an integer beyond 64 bits keeps its digits.
        OpsRequest := nil;
        try
          OpsRequest := SynthParseScoreJSON(ARequest.Content, 'request');
        except
          on ESynthScoreProblems do OpsRequest := nil;
        end;
        try
          if OpsRequest is TJSONObject then Node := TJSONObject(OpsRequest).Find('ops')
          else Node := FindRequestValue(RequestObject, 'ops');
          if (Node = nil) or (Node.JSONType <> jtArray) then
            raise Refused(400, 'ops_invalid', 'Send "ops" as a list of edits, e.g.' +
              ' [{"op": "set", "path": "tempo", "value": 100}].');
          NewLabel := TextOf(RequestObject, 'label', HasLabel);
          Answer := FSessions.Edit(RequiredTextOf(RequestObject, 'session'),
            WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0),
            TJSONArray(Node), NewLabel, BooleanOf(RequestObject, 'dry_run'));
        finally
          OpsRequest.Free;
        end;
      end
      else if PathRest = 'text' then
        Answer := FSessions.AddText(RequiredTextOf(RequestObject, 'session'),
          WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0),
          RequiredTextOf(RequestObject, 'text'))
      else if PathRest = 'undo' then
        Answer := FSessions.Undo(RequiredTextOf(RequestObject, 'session'))
      else if PathRest = 'redo' then
        Answer := FSessions.Redo(RequiredTextOf(RequestObject, 'session'))
      else if PathRest = 'current' then
      begin
        if FindRequestValue(RequestObject, 'version') = nil then
          raise Refused(400, 'version_missing', 'The request has no "version".' +
            ' Send the number of the version to make current.');
        Answer := FSessions.SetCurrent(RequestObject,
          WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0));
      end
      else if PathRest = 'version' then
      begin
        if FindRequestValue(RequestObject, 'version') = nil then
          raise Refused(400, 'version_missing', 'The request has no "version".' +
            ' Send the number of the version to rename or star.');
        NewLabel := TextOf(RequestObject, 'label', HasLabel);
        Node := FindRequestValue(RequestObject, 'starred');
        if (Node <> nil) and (Node.JSONType <> jtBoolean) then
          raise Refused(400, 'starred_invalid', Format('"starred" must be true' +
            ' or false, not %s.', [WebUIJSONTypeWords(Node)]));
        Answer := FSessions.UpdateVersion(RequiredTextOf(RequestObject, 'session'),
          WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0),
          HasLabel, NewLabel, Node <> nil, (Node <> nil) and Node.AsBoolean);
      end
      else if PathRest = 'check' then Answer := Check(RequestObject)
      else if PathRest = 'check/apply' then Answer := ApplyCheck(RequestObject)
      else if PathRest = 'export' then Answer := ExportFile(RequestObject)
      else if PathRest = 'notes' then
      begin
        Node := FindRequestValue(RequestObject, 'seconds');
        if Node = nil then
          raise Refused(400, 'seconds_missing', 'The request has no "seconds". Send the' +
            ' moment of the piece to pin the note at.');
        if (Node.JSONType <> jtNumber) or IsNan(Node.AsFloat) or IsInfinite(Node.AsFloat) then
          raise Refused(400, 'seconds_invalid', Format('"seconds" must be a number, not %s.',
            [WebUIJSONTypeWords(Node)]));
        RequestId := TextOf(RequestObject, 'request_id', HasRequestId);
        if HasRequestId and ((RequestId = '') or (CharCount(RequestId) > csSynthStudioRequestIdMaxChars)) then
          raise Refused(400, 'request_id_invalid', Format('"request_id" must have 1 to %d characters.',
            [csSynthStudioRequestIdMaxChars]));
        Answer := FSessions.AddNote(RequiredTextOf(RequestObject, 'session'),
          WholeNumberOf(FindRequestValue(RequestObject, 'version'), 'version', 0),
          Node.AsFloat, RequiredTextOf(RequestObject, 'text'), RequestId);
      end
      else if PathRest = 'notes/update' then
      begin
        Text := TextOf(RequestObject, 'text', HasText);
        NoteStatus := TextOf(RequestObject, 'status', HasNoteStatus);
        Node := FindRequestValue(RequestObject, 'delete');
        if (Node <> nil) and (Node.JSONType <> jtBoolean) then
          raise Refused(400, 'delete_invalid', Format('"delete" must be true or false,' +
            ' not %s.', [WebUIJSONTypeWords(Node)]));
        if not HasText and not HasNoteStatus and ((Node = nil) or not Node.AsBoolean) then
          raise Refused(400, 'note_change_missing', 'Send the note''s new "text", its' +
            ' "status", or "delete": true.');
        Answer := FSessions.UpdateNote(RequiredTextOf(RequestObject, 'session'),
          RequiredTextOf(RequestObject, 'id'), HasText, Text, HasNoteStatus, NoteStatus,
          (Node <> nil) and (Node.JSONType = jtBoolean) and Node.AsBoolean);
      end
      else if PathRest = 'ask' then Answer := FSessions.Ask(RequestObject)
      else if PathRest = 'variations' then Answer := StartVariations(RequestObject)
      else if PathRest = 'previews/clear' then Answer := PreviewStorage(spaClear, RequestObject)
      else if PathRest = 'previews/limit' then Answer := PreviewStorage(spaLimit, RequestObject)
      else if PathRest = 'cleanup' then Answer := CleanUpSession(RequestObject)
      else if PathRest = 'history/cleanup' then Answer := FSessions.CleanUpHistory(RequestObject)
      else if PathRest = 'variations/keep' then
        Answer := FSessions.KeepVariation(RequiredTextOf(RequestObject, 'session'),
          RequiredTextOf(RequestObject, 'batch'), RequiredTextOf(RequestObject, 'letter'))
      else if PathRest = 'proposal/paste' then Answer := FSessions.PasteReply(RequestObject)
      else if PathRest = 'proposal/decide' then
      begin
        Node := FindRequestValue(RequestObject, 'keep');
        if (Node = nil) or (Node.JSONType <> jtBoolean) then
          raise Refused(400, 'keep_invalid', '"keep" must be true (keep the proposal) or false' +
            ' (discard it).');
        Answer := FSessions.DecideProposal(RequestObject, Node.AsBoolean);
      end
      else Answer := Render(RequestObject);
    except
      on E: ESynthStudioRefused do
      begin
        SendStudioRefusal(AResponse, E);
        exit;
      end;
    end;
  finally
    RequestObject.Free;
  end;
  SendJSONWithTime(AResponse, 200, 'result', Answer);
end;

end.
