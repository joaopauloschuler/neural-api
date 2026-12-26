unit uwebuijobs;

(*
uwebuijobs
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

// uwebuijobs -- the WebUIServer job system.
//
// A job (TWebUIJob descendant) runs on one of two lanes. The compute lane is
// one worker thread that runs compute jobs (load, chat, speech, music, image)
// strictly one at a time and is the only thread that touches the loaded
// checkpoint (TWebUICheckpointSlot). The download lane is a second worker
// thread, so a download runs beside a compute job. HTTP threads only submit
// jobs, request cancels and read JSON snapshots.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, DateUtils, fpjson, uwebuioptions;

const
  // Longest single wait of TWebUIJob.WaitUntilFinished.
  csWebUIJobMaxWaitMs = 3600 * 1000;
  // Lines kept in a job's phase log; later lines are dropped.
  csWebUIJobMaxPhases = 200;
  // Transfer rate samples: one per csWebUIRateSampleMs, the rate over the
  // last csWebUIRateWindowMs.
  csWebUIRateSampleMs = 250;
  csWebUIRateWindowMs = 8000;
  csWebUIRateSampleCount = csWebUIRateWindowMs div csWebUIRateSampleMs + 1;
  // Text bytes of a job title after its prefix (WebUIJobTitle).
  csWebUIJobTitleBytes = 48;
  // Why a job submitted after CancelAll is refused.
  csWebUIStoppingText = 'The program is stopping and takes no new work.' +
    ' Start it again to continue.';

type
  TWebUIJobState = (wjsQueued, wjsRunning, wjsDone, wjsFailed, wjsCancelled);
  TWebUIJobLane = (wjlCompute, wjlDownload);
  // True when a long wait (an ffmpeg run, ffprobe) should stop now.
  TWebUIStopCheck = function(): boolean of object;

  // Raised by TWebUIJob.CheckCancelled; the job ends as cancelled.
  EWebUIJobCancelled = class(Exception);
  // Raised when a compute-lane-only method runs on another thread.
  EWebUIWrongThread = class(Exception);
  // Raised by TWebUIJobList.Add after CancelAll (csWebUIStoppingText).
  EWebUIJobsStopping = class(Exception);

  // Stops whatever a running job waits on (THubFetcher.Cancel, an abort flag).
  TWebUICancelTarget = procedure of object;

  TWebUIJobList = class;
  TWebUIJob = class;
  TWebUIJobEvent = procedure(Job: TWebUIJob) of object;

  TWebUIRateSample = record
    Tick: QWord;
    TransferredBytes: int64;
  end;

  // One unit of work. Later steps subclass it and override Execute. The job
  // list owns one reference; FindById hands out another (Release it).
  TWebUIJob = class(TObject)
  private
    FLock: TCriticalSection;
    FRefCount: longint;
    FId: integer;
    FKind: string;
    FTitle: string;
    FLane: TWebUIJobLane;
    FState: TWebUIJobState;
    FFraction: double;          // < 0 = unknown
    FStepIndex: integer;
    FStepCount: integer;        // 0 = the job reports no steps
    FDetail: string;
    FBytesDone: int64;          // < 0 = the job reports no bytes
    FBytesTotal: int64;         // < 0 = unknown
    FRateSamples: array[0..csWebUIRateSampleCount - 1] of TWebUIRateSample;
    FRateSampleCount: integer;
    FRateSampleNext: integer;   // ring position of the next sample
    FTransferredBytes: int64;   // the latest report, between samples too
    FPhases: TStringList;
    FCreatedMs: int64;
    FStartedMs: int64;          // 0 = not started
    FFinishedMs: int64;         // 0 = not finished
    FErrorText: string;
    FResultData: TJSONObject;
    FCancelRequested: longint;  // 0 or 1, InterLockedExchange
    FCancelTarget: TWebUICancelTarget;
    FIsCancelEnded: boolean;    // EndCancel ran: cancel requests are refused
    FFinishedEvent: TEvent;     // manual reset: stays signalled once finished
    FOnEnded: TWebUIJobEvent;   // under FLock
    function GetCancelRequested: boolean;
    procedure SetOnEnded(Value: TWebUIJobEvent);
    // OnEnded, read under FLock and called outside it; an exception it raises is logged.
    procedure CallOnEnded();
    function GetState: TWebUIJobState;
    // Lane worker side: queued -> running; false when no longer queued or
    // a cancel came.
    function MarkRunning(): boolean;
    // Lane worker side: runs Execute and records done / failed / cancelled.
    procedure RunOnLane();
    // Final state under the lock: any cancel request before it wins.
    procedure MarkFinished(ProposedState: TWebUIJobState; const ErrorText: string);
    // Cancel request; true when the job was queued or running (only queued,
    // checked under the job's lock against MarkRunning, when OnlyQueued).
    function RequestCancel(OnlyQueued: boolean = false): boolean;
    function SnapshotJSON(QueuePosition: integer): TJSONObject;
    // Bytes per second over the window up to now, so a stall lowers it;
    // < 0 while too early to tell.
    function BytesPerSecond(): double;
  protected
    // The work, on the lane's thread. ReportProgress as it goes; stop early
    // when CancelRequested. An exception ends the job as failed (its Message).
    procedure Execute(); virtual; abstract;
    // Called once just before the job's final state is set (also for a queued
    // job cancelled before it ran); must not raise.
    procedure Finished(); virtual;
    // Target is called (under the job's lock, so it must be quick) on the first
    // cancel request, or at once when one came already; clear it before freeing.
    procedure SetCancelTarget(Target: TWebUICancelTarget);
    procedure ClearCancelTarget();
    // Refuse subsequent cancellation. With CheckPending, honour an accepted
    // request before publishing the result, otherwise drop it.
    procedure EndCancel(CheckPending: boolean = false);
  public
    constructor Create(const AKind, ATitle: string; ALane: TWebUIJobLane);
    destructor Destroy; override;
    procedure AddRef();
    // Drops one reference; the last one frees the job.
    procedure Release();
    // Fraction 0..1 or negative when unknown; StepCount 0 = no step count.
    procedure ReportProgress(Fraction: double; StepIndex, StepCount: integer;
      const Detail: string);
    procedure ReportDetail(const Detail: string);
    // BytesDone of BytesTotal (< 0 = unknown) for the snapshot; the rate and
    // ETA use TransferredBytes, the bytes moved by this job (not found ready).
    procedure ReportTransfer(BytesDone, BytesTotal, TransferredBytes: int64);
    // Appends one line to the phase log ("Unloaded X", "Reading weights").
    procedure AddPhase(const Line: string);
    // Raises EWebUIJobCancelled when a cancel was requested.
    procedure CheckCancelled();
    // Cancels the job only while it waits in its lane; true when it did.
    function CancelIfQueued(): boolean;
    // Sets Name in the result payload; takes ownership of Value.
    procedure SetResultValue(const Name: string; Value: TJSONData);
    // Waits up to TimeoutMs (0..csWebUIJobMaxWaitMs) for done, failed or
    // cancelled; false on timeout. Any number of threads may wait.
    function WaitUntilFinished(TimeoutMs: longint): boolean;
    // Returns only after the job finished; for an HTTP thread serving its job.
    procedure WaitUntilFinishedForever();
    function ErrorText(): string;
    function PhaseLines(): string;
    property Id: integer read FId;
    property Kind: string read FKind;
    property Title: string read FTitle;
    property Lane: TWebUIJobLane read FLane;
    property State: TWebUIJobState read GetState;
    property CancelRequested: boolean read GetCancelRequested;
    // Called once the final state is set, on the thread that ended the job (its lane, or the
    // one that cancelled it while queued); set it before the job is submitted; nil it before its holder goes.
    property OnEnded: TWebUIJobEvent write SetOnEnded;
  end;

  // Thread-safe list of jobs in id order: the queue of both lanes plus a
  // bounded history of finished jobs.
  TWebUIJobList = class(TObject)
  private
    FLock: TCriticalSection;
    FJobs: TFPList;
    FNextId: integer;
    FMaxFinishedJobs: integer;
    FStopping: boolean;         // set by CancelAll, under FLock
    FLaneWake: array[TWebUIJobLane] of PRTLEvent;
    function IndexOfId(JobId: integer): integer;
    function QueuePosition(Job: TWebUIJob): integer;
  public
    constructor Create(AMaxFinishedJobs: integer);
    destructor Destroy; override;
    // Takes ownership of Job, assigns its id and queues it on its lane;
    // after CancelAll raises EWebUIJobsStopping and leaves Job to the caller.
    function Add(Job: TWebUIJob): integer;
    // The job with JobId with one more reference (Release it), or nil.
    function FindById(JobId: integer): TWebUIJob;
    // Snapshot of one job, or nil when JobId is unknown.
    function SnapshotJSON(JobId: integer): TJSONObject;
    // Snapshots of all jobs, newest first.
    function SnapshotAllJSON(): TJSONArray;
    // False when JobId is unknown; WasActive = it was queued or running.
    function RequestCancel(JobId: integer; out WasActive: boolean): boolean;
    // Cancels every job; later Add calls are refused.
    procedure CancelAll();
    // Frees the oldest finished jobs beyond AMaxFinishedJobs.
    procedure PruneFinished();
    // The oldest queued job of Lane, now running, with one more reference.
    function TakeNextQueued(Lane: TWebUIJobLane): TWebUIJob;
    procedure WaitForWork(Lane: TWebUIJobLane; TimeoutMs: cardinal);
    procedure WakeLane(Lane: TWebUIJobLane);
    // Jobs queued or running; of that Kind only when Kind is not ''.
    function ActiveCount(const Kind: string = ''): integer;
    function Count(): integer;
  end;

  // Runs the jobs of one lane, one after another.
  TWebUIJobLaneWorker = class(TThread)
  private
    FList: TWebUIJobList;
    FLane: TWebUIJobLane;
  protected
    procedure Execute(); override;
  public
    constructor Create(AList: TWebUIJobList; ALane: TWebUIJobLane);
  end;

  // Something loaded into memory from a checkpoint (a chat engine, a speech
  // session, a pipeline). Unload frees it; it must be safe to call twice.
  TWebUILoadedCheckpoint = class(TObject)
  private
    FId: string;
    FDisplayName: string;
  public
    constructor Create(const AId, ADisplayName: string);
    procedure Unload(); virtual;
    property Id: string read FId;
    property DisplayName: string read FDisplayName;
  end;

  // Builds the loaded checkpoint for CheckpointId inside Job (CheckCancelled,
  // AddPhase); raises on failure.
  TWebUICheckpointFactory = function(Job: TWebUIJob; const CheckpointId: string):
    TWebUILoadedCheckpoint of object;

  TWebUICheckpointSlotState = (wcsEmpty, wcsLoading, wcsLoaded);

  // Holds at most one loaded checkpoint. Every method but SnapshotJSON raises
  // EWebUIWrongThread off the compute lane's thread.
  TWebUICheckpointSlot = class(TObject)
  private
    FLock: TCriticalSection;        // guards the snapshot fields
    FOwnerThreadId: TThreadID;
    FCurrent: TWebUILoadedCheckpoint;
    FState: TWebUICheckpointSlotState;
    FSnapshotId: string;
    FSnapshotName: string;
    FLastUnloadedName: string;
    // The engine settings the checkpoint in the slot is built with.
    FEngineSettings: TWebUIEngineSettingValues;
    FEngineSettingKinds: TWebUIEngineSettingSet;
    // The checkpoint got files after its load began (NoteNewFiles).
    FHasNewFiles: boolean;
    procedure SetSnapshot(AState: TWebUICheckpointSlotState;
      const AId, AName: string);
    procedure CheckOwnerThread();
    procedure UnloadCurrent();
    function GetCurrent: TWebUILoadedCheckpoint;
  public
    constructor Create(AOwnerThreadId: TThreadID);
    // Unloads without the thread check: call it after the compute lane stopped.
    destructor Destroy; override;
    // Returns CheckpointId built with the Kinds of Settings. Another one, or
    // this one built with other values or before NoteNewFiles, is unloaded
    // first ("Unloaded <name>").
    function EnsureLoaded(Job: TWebUIJob; const CheckpointId: string;
      Factory: TWebUICheckpointFactory;
      const Settings: TWebUIEngineSettingValues;
      Kinds: TWebUIEngineSettingSet): TWebUILoadedCheckpoint;
    procedure Unload();
    // {"state":"empty|loading|loaded","id":..,"name":..}; any thread.
    function SnapshotJSON(): TJSONObject;
    // The state name and checkpoint id of SnapshotJSON ('' when empty).
    procedure ReadState(out StateName, CheckpointId: string);
    // A download gave CheckpointId files it did not have: when the slot holds
    // or is loading it, the next EnsureLoaded builds it again. Any thread.
    procedure NoteNewFiles(const CheckpointId: string);
    // True when CheckpointId is loaded with Settings (its kinds) and with
    // every file it has now; any thread.
    function IsLoadedWith(const CheckpointId: string;
      const Settings: TWebUIEngineSettingValues): boolean;
    // True when the checkpoint the slot holds or is loading was built with
    // other values than Settings (of its kinds); CheckpointId: its id or ''.
    function IsBuiltWithOther(const Settings: TWebUIEngineSettingValues;
      out CheckpointId: string): boolean;
    property Current: TWebUILoadedCheckpoint read GetCurrent;
    // Display name of the checkpoint the last EnsureLoaded unloaded, or ''.
    property LastUnloadedName: string read FLastUnloadedName;
  end;

  // The job list, its two lane workers and the checkpoint slot.
  TWebUIJobSystem = class(TObject)
  private
    FWorkers: array[TWebUIJobLane] of TWebUIJobLaneWorker;
  public
    Jobs: TWebUIJobList;
    CheckpointSlot: TWebUICheckpointSlot;  // compute lane only
    constructor Create(MaxFinishedJobs: integer = 50);
    // Cancels every job, waits for the lane workers, then unloads.
    destructor Destroy; override;
    // Stops the lane workers once the running jobs end (after Jobs.CancelAll), so that no job
    // or OnEnded hook runs any more; before the objects the jobs use are freed. Once only.
    procedure StopWorkers();
    // Both free Job and raise EWebUIJobsStopping after Jobs.CancelAll.
    function Submit(Job: TWebUIJob): integer;
    // Submits Job and returns it with one more reference for the caller
    // (Release it); for a caller that waits on the job.
    function SubmitHeld(Job: TWebUIJob): TWebUIJob;
  end;

  // Called by TWebUIHeldJobs.ReleaseFinished for each job before its release.
  TWebUIHeldJobEvent = procedure(const Key: string; Job: TWebUIJob) of object;

  // Held jobs (SubmitHeld references) per key, such as a catalogue id, so a
  // request reuses the active job of its key. The caller locks around it.
  TWebUIHeldJobs = class(TObject)
  private
    FJobs: TStringList;          // key -> job (Objects), oldest first
  public
    constructor Create;
    // Releases every job still held.
    destructor Destroy; override;
    // Releases the finished jobs; OnReleased (may be nil) sees each first.
    procedure ReleaseFinished(OnReleased: TWebUIHeldJobEvent);
    // The newest unfinished job of Key, or nil; with SkipCancelRequested a
    // job whose cancel was requested does not count.
    function Active(const Key: string; SkipCancelRequested: boolean): TWebUIJob;
    // The keys of every unfinished job held (each once).
    function ActiveKeys(): TStringArray;
    // Keeps Job (the caller's SubmitHeld reference) under Key.
    procedure Add(const Key: string; Job: TWebUIJob);
    // Sets OnEnded of every job held to nil (its holder is about to be freed).
    procedure ClearOnEnded();
  end;

const
  csWebUIJobStateNames: array[TWebUIJobState] of string =
    ('queued', 'running', 'done', 'failed', 'cancelled');
  csWebUIJobLaneNames: array[TWebUIJobLane] of string = ('compute', 'download');
  csWebUICheckpointSlotStateNames: array[TWebUICheckpointSlotState] of string =
    ('empty', 'loading', 'loaded');

// Milliseconds since 1970-01-01 UTC (the JavaScript Date.now() scale).
function WebUIUnixMs(): int64;
// The first job id of a program started at NowMs: 1000 further on for each second,
// so an id of an earlier start is unknown. At most 9 digits; repeats after 10.4 days.
function FirstJobId(NowMs: int64): integer;
function IsFinishedJobState(State: TWebUIJobState): boolean;
// A job title "<Prefix> · <start of Text>": Text on one line (control
// characters become spaces), cut at a whole character, "..." when cut.
function WebUIJobTitle(const Prefix, Text: string): string;
// Text on one line as WebUIJobTitle puts it, cut after at most MaxBytes bytes.
function WebUIOneLineStart(const Text: string; MaxBytes: integer): string;
// Items for a sentence: a, b and c (LastJoin ' and '); IsQuoted puts each
// in double quotes.
function WebUIListText(const Items: array of string; IsQuoted: boolean;
  const LastJoin: string): string;

implementation

function WebUIListText(const Items: array of string; IsQuoted: boolean;
  const LastJoin: string): string;
var
  ItemPos: integer;
  Name: string;
begin
  Result := '';
  for ItemPos := 0 to High(Items) do
  begin
    Name := Items[ItemPos];
    if IsQuoted then Name := '"' + Name + '"';
    if ItemPos = 0 then Result := Name
    else if ItemPos = High(Items) then Result := Result + LastJoin + Name
    else Result := Result + ', ' + Name;
  end;
end;

function WebUIUnixMs(): int64;
begin
  Result := Round((LocalTimeToUniversal(Now) - UnixDateDelta) * MSecsPerDay);
end;

function FirstJobId(NowMs: int64): integer;
begin
  Result := 1 + ((NowMs div 100) mod 8999999) * 100;
end;

function IsFinishedJobState(State: TWebUIJobState): boolean;
begin
  Result := State in [wjsDone, wjsFailed, wjsCancelled];
end;

function WebUIOneLineStart(const Text: string; MaxBytes: integer): string;
var
  CharPos, CutLength: integer;
begin
  Result := Text;
  for CharPos := 1 to Length(Result) do
    if (Result[CharPos] < ' ') or (Result[CharPos] = #127) then
      Result[CharPos] := ' ';
  Result := Trim(Result);
  if Length(Result) > MaxBytes then
  begin
    // Back off over UTF-8 continuation bytes so the cut is between characters.
    CutLength := MaxBytes;
    while (CutLength > 0) and ((Ord(Result[CutLength + 1]) and $C0) = $80) do
      Dec(CutLength);
    Result := TrimRight(Copy(Result, 1, CutLength)) + '...';
  end;
end;

function WebUIJobTitle(const Prefix, Text: string): string;
begin
  Result := Prefix + ' · ' + WebUIOneLineStart(Text, csWebUIJobTitleBytes);
end;

// JSON number for a time stamp, null for 0 (not yet).
function TimeStampJSON(UnixMs: int64): TJSONData;
begin
  if UnixMs = 0 then Result := TJSONNull.Create()
  else Result := TJSONInt64Number.Create(UnixMs);
end;

{ TWebUIJob }

constructor TWebUIJob.Create(const AKind, ATitle: string; ALane: TWebUIJobLane);
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FRefCount := 1;
  FKind := AKind;
  FTitle := ATitle;
  FLane := ALane;
  FState := wjsQueued;
  FFraction := -1;
  FBytesDone := -1;
  FBytesTotal := -1;
  FPhases := TStringList.Create;
  FResultData := TJSONObject.Create();
  FFinishedEvent := TEvent.Create(nil, true, false, '');
  FCreatedMs := WebUIUnixMs();
end;

destructor TWebUIJob.Destroy;
begin
  FFinishedEvent.Free;
  FResultData.Free;
  FPhases.Free;
  FLock.Free;
  inherited Destroy;
end;

procedure TWebUIJob.AddRef();
begin
  InterLockedIncrement(FRefCount);
end;

procedure TWebUIJob.Release();
begin
  if InterLockedDecrement(FRefCount) = 0 then Free;
end;

function TWebUIJob.GetCancelRequested: boolean;
begin
  Result := InterLockedExchangeAdd(FCancelRequested, 0) <> 0;
end;

function TWebUIJob.GetState: TWebUIJobState;
begin
  FLock.Enter;
  try
    Result := FState;
  finally
    FLock.Leave;
  end;
end;

function TWebUIJob.ErrorText(): string;
begin
  FLock.Enter;
  try
    Result := FErrorText;
  finally
    FLock.Leave;
  end;
end;

function TWebUIJob.PhaseLines(): string;
begin
  FLock.Enter;
  try
    Result := FPhases.CommaText;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIJob.SetCancelTarget(Target: TWebUICancelTarget);
begin
  FLock.Enter;
  try
    FCancelTarget := Target;
    if (FCancelRequested <> 0) and Assigned(Target) then Target();
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIJob.ClearCancelTarget();
begin
  FLock.Enter;
  try
    FCancelTarget := nil;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIJob.EndCancel(CheckPending: boolean);
begin
  FLock.Enter;
  try
    if CheckPending then CheckCancelled();
    FIsCancelEnded := true;
    FCancelTarget := nil;
    InterLockedExchange(FCancelRequested, 0);
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIJob.ReportProgress(Fraction: double; StepIndex,
  StepCount: integer; const Detail: string);
begin
  FLock.Enter;
  try
    if Fraction > 1 then Fraction := 1;
    FFraction := Fraction;
    FStepIndex := StepIndex;
    FStepCount := StepCount;
    FDetail := Detail;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIJob.ReportDetail(const Detail: string);
begin
  FLock.Enter;
  try
    FDetail := Detail;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIJob.ReportTransfer(BytesDone, BytesTotal,
  TransferredBytes: int64);
var
  NowTick: QWord;
  LastPos: integer;
begin
  NowTick := GetTickCount64();
  FLock.Enter;
  try
    FBytesDone := BytesDone;
    FBytesTotal := BytesTotal;
    FTransferredBytes := TransferredBytes;
    LastPos := (FRateSampleNext + csWebUIRateSampleCount - 1) mod
      csWebUIRateSampleCount;
    if (FRateSampleCount > 0) and
      (NowTick - FRateSamples[LastPos].Tick < csWebUIRateSampleMs) then exit;
    FRateSamples[FRateSampleNext].Tick := NowTick;
    FRateSamples[FRateSampleNext].TransferredBytes := TransferredBytes;
    FRateSampleNext := (FRateSampleNext + 1) mod csWebUIRateSampleCount;
    if FRateSampleCount < csWebUIRateSampleCount then Inc(FRateSampleCount);
  finally
    FLock.Leave;
  end;
end;

// Caller holds FLock. From the oldest sample within the window to now; with
// no sample in the window (a long stall) from the newest one.
function TWebUIJob.BytesPerSecond(): double;
var
  NewestPos, OldestPos, SamplePos, CandidatePos: integer;
  NowTick, ElapsedMs: QWord;
begin
  Result := -1;
  if FRateSampleCount < 2 then exit;
  NowTick := GetTickCount64();
  NewestPos := (FRateSampleNext + csWebUIRateSampleCount - 1) mod
    csWebUIRateSampleCount;
  OldestPos := NewestPos;
  for SamplePos := 1 to FRateSampleCount - 1 do
  begin
    CandidatePos := (NewestPos + csWebUIRateSampleCount - SamplePos) mod
      csWebUIRateSampleCount;
    if NowTick - FRateSamples[CandidatePos].Tick > csWebUIRateWindowMs then break;
    OldestPos := CandidatePos;
  end;
  ElapsedMs := NowTick - FRateSamples[OldestPos].Tick;
  // A rate over less than a second jumps too much to show.
  if ElapsedMs < 1000 then exit;
  Result := (FTransferredBytes - FRateSamples[OldestPos].TransferredBytes) *
    1000.0 / ElapsedMs;
end;

procedure TWebUIJob.AddPhase(const Line: string);
begin
  FLock.Enter;
  try
    if FPhases.Count < csWebUIJobMaxPhases then FPhases.Add(Line);
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIJob.CheckCancelled();
begin
  if CancelRequested then
    raise EWebUIJobCancelled.Create('cancelled');
end;

procedure TWebUIJob.SetResultValue(const Name: string; Value: TJSONData);
var
  ExistingPos: integer;
begin
  FLock.Enter;
  try
    ExistingPos := FResultData.IndexOfName(Name);
    if ExistingPos >= 0 then FResultData.Delete(ExistingPos);
    FResultData.Add(Name, Value);
  finally
    FLock.Leave;
  end;
end;

function TWebUIJob.WaitUntilFinished(TimeoutMs: longint): boolean;
begin
  if TimeoutMs < 0 then
    raise EArgumentException.CreateFmt('WaitUntilFinished: negative timeout %d',
      [TimeoutMs]);
  if TimeoutMs > csWebUIJobMaxWaitMs then TimeoutMs := csWebUIJobMaxWaitMs;
  Result := FFinishedEvent.WaitFor(cardinal(TimeoutMs)) = wrSignaled;
end;

procedure TWebUIJob.WaitUntilFinishedForever();
begin
  while not WaitUntilFinished(csWebUIJobMaxWaitMs) do ;
end;

function TWebUIJob.MarkRunning(): boolean;
begin
  FLock.Enter;
  try
    Result := (FState = wjsQueued) and (FCancelRequested = 0);
    if Result then
    begin
      FState := wjsRunning;
      FStartedMs := WebUIUnixMs();
    end;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIJob.MarkFinished(ProposedState: TWebUIJobState;
  const ErrorText: string);
begin
  Finished();
  FLock.Enter;
  try
    FCancelTarget := nil;
    if FCancelRequested <> 0 then
    begin
      FState := wjsCancelled;
      FErrorText := '';
    end
    else
    begin
      FState := ProposedState;
      FErrorText := ErrorText;
    end;
    FFinishedMs := WebUIUnixMs();
    if (FState = wjsDone) and (FFraction >= 0) then FFraction := 1;
  finally
    FLock.Leave;
  end;
  FFinishedEvent.SetEvent;
  CallOnEnded();
end;

procedure TWebUIJob.SetOnEnded(Value: TWebUIJobEvent);
begin
  FLock.Enter;
  try
    FOnEnded := Value;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIJob.CallOnEnded();
var
  Hook: TWebUIJobEvent;
begin
  FLock.Enter;
  try
    Hook := FOnEnded;
  finally
    FLock.Leave;
  end;
  if not Assigned(Hook) then exit;
  try
    Hook(Self);
  except
    // A hook that fails must not end the lane thread every screen uses.
    on E: Exception do WriteLn('[job ended hook failed] job ', Id, ': ', E.Message);
  end;
end;

procedure TWebUIJob.Finished();
begin
end;

procedure TWebUIJob.RunOnLane();
var
  FailureText: string;
begin
  // A cancel between MarkRunning and here: never start the work.
  if CancelRequested then
  begin
    MarkFinished(wjsCancelled, '');
    exit;
  end;
  try
    Execute();
  except
    on E: EWebUIJobCancelled do
    begin
      MarkFinished(wjsCancelled, '');
      exit;
    end;
    on E: Exception do
    begin
      FailureText := E.Message;
      if FailureText = '' then FailureText := E.ClassName;
      MarkFinished(wjsFailed, FailureText);
      exit;
    end;
  end;
  MarkFinished(wjsDone, '');
end;

function TWebUIJob.CancelIfQueued(): boolean;
begin
  Result := RequestCancel(true);
end;

function TWebUIJob.RequestCancel(OnlyQueued: boolean): boolean;
var
  WasQueued: boolean;
begin
  WasQueued := false;
  FLock.Enter;
  try
    Result := not IsFinishedJobState(FState) and not FIsCancelEnded and
      (not OnlyQueued or (FState = wjsQueued));
    if Result and (InterLockedExchange(FCancelRequested, 1) = 0) then
    begin
      // A queued job never reaches its lane: MarkRunning refuses it from now
      // on, so only this call finishes it, after Finished().
      if FState = wjsQueued then WasQueued := true
      else if Assigned(FCancelTarget) then
        FCancelTarget();
    end;
  finally
    FLock.Leave;
  end;
  if WasQueued then
  begin
    Finished();
    FLock.Enter;
    try
      FState := wjsCancelled;
      FFinishedMs := WebUIUnixMs();
    finally
      FLock.Leave;
    end;
    FFinishedEvent.SetEvent;
    CallOnEnded();
  end;
end;

function TWebUIJob.SnapshotJSON(QueuePosition: integer): TJSONObject;
var
  Phases: TJSONArray;
  PhasePos: integer;
  Rate: double;

  // A byte count, null when negative (unknown).
  function BytesJSON(Bytes: int64): TJSONData;
  begin
    if Bytes < 0 then Result := TJSONNull.Create()
    else Result := TJSONInt64Number.Create(Bytes);
  end;

begin
  FLock.Enter;
  try
    Result := TJSONObject.Create([
      'id', FId,
      'kind', FKind,
      'lane', csWebUIJobLaneNames[FLane],
      'title', FTitle,
      'state', csWebUIJobStateNames[FState],
      'step', FStepIndex,
      'step_count', FStepCount,
      'detail', FDetail,
      'error', FErrorText,
      'cancel_requested', FCancelRequested <> 0,
      'queue_position', QueuePosition]);
    if FFraction < 0 then Result.Add('fraction', TJSONNull.Create())
    else Result.Add('fraction', FFraction);
    Phases := TJSONArray.Create();
    for PhasePos := 0 to FPhases.Count - 1 do Phases.Add(FPhases[PhasePos]);
    Result.Add('phases', Phases);
    Result.Add('created_ms', TimeStampJSON(FCreatedMs));
    Result.Add('started_ms', TimeStampJSON(FStartedMs));
    Result.Add('finished_ms', TimeStampJSON(FFinishedMs));
    Result.Add('result', FResultData.Clone);
    Result.Add('bytes_done', BytesJSON(FBytesDone));
    Result.Add('bytes_total', BytesJSON(FBytesTotal));
    Rate := -1;
    if FState = wjsRunning then Rate := BytesPerSecond();
    if Rate < 0 then
    begin
      Result.Add('bytes_per_second', TJSONNull.Create());
      Result.Add('eta_seconds', TJSONNull.Create());
    end
    else
    begin
      Result.Add('bytes_per_second', TJSONInt64Number.Create(Round(Rate)));
      if (Rate > 0) and (FBytesTotal >= FBytesDone) and (FBytesDone >= 0) then
        Result.Add('eta_seconds', TJSONInt64Number.Create(
          Round((FBytesTotal - FBytesDone) / Rate)))
      else Result.Add('eta_seconds', TJSONNull.Create());
    end;
  finally
    FLock.Leave;
  end;
end;

{ TWebUIJobList }

constructor TWebUIJobList.Create(AMaxFinishedJobs: integer);
var
  Lane: TWebUIJobLane;
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FJobs := TFPList.Create;
  FNextId := FirstJobId(WebUIUnixMs());
  FMaxFinishedJobs := AMaxFinishedJobs;
  for Lane := Low(TWebUIJobLane) to High(TWebUIJobLane) do
    FLaneWake[Lane] := RTLEventCreate;
end;

destructor TWebUIJobList.Destroy;
var
  JobPos: integer;
  Lane: TWebUIJobLane;
begin
  for JobPos := 0 to FJobs.Count - 1 do
    TWebUIJob(FJobs[JobPos]).Release();
  FJobs.Free;
  for Lane := Low(TWebUIJobLane) to High(TWebUIJobLane) do
    RTLEventDestroy(FLaneWake[Lane]);
  FLock.Free;
  inherited Destroy;
end;

function TWebUIJobList.IndexOfId(JobId: integer): integer;
begin
  for Result := 0 to FJobs.Count - 1 do
    if TWebUIJob(FJobs[Result]).FId = JobId then exit;
  Result := -1;
end;

// 1 for the next queued job of its lane, 0 when Job is not queued. Caller
// holds FLock.
function TWebUIJobList.QueuePosition(Job: TWebUIJob): integer;
var
  JobPos: integer;
  Other: TWebUIJob;
begin
  Result := 0;
  if Job.State <> wjsQueued then exit;
  for JobPos := 0 to FJobs.Count - 1 do
  begin
    Other := TWebUIJob(FJobs[JobPos]);
    if (Other.FLane = Job.FLane) and (Other.State = wjsQueued) then
      Inc(Result);
    if Other = Job then exit;
  end;
end;

function TWebUIJobList.Add(Job: TWebUIJob): integer;
var
  JobLane: TWebUIJobLane;
begin
  // After the unlock a lane may run, finish and prune Job: read it before.
  JobLane := Job.FLane;
  FLock.Enter;
  try
    if FStopping then raise EWebUIJobsStopping.Create(csWebUIStoppingText);
    Job.FId := FNextId;
    Inc(FNextId);
    FJobs.Add(Job);
    Result := Job.FId;
  finally
    FLock.Leave;
  end;
  PruneFinished();
  WakeLane(JobLane);
end;

function TWebUIJobList.FindById(JobId: integer): TWebUIJob;
var
  JobPos: integer;
begin
  Result := nil;
  FLock.Enter;
  try
    JobPos := IndexOfId(JobId);
    if JobPos >= 0 then
    begin
      Result := TWebUIJob(FJobs[JobPos]);
      Result.AddRef();
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUIJobList.SnapshotJSON(JobId: integer): TJSONObject;
var
  JobPos: integer;
  Job: TWebUIJob;
begin
  Result := nil;
  FLock.Enter;
  try
    JobPos := IndexOfId(JobId);
    if JobPos < 0 then exit;
    Job := TWebUIJob(FJobs[JobPos]);
    Result := Job.SnapshotJSON(QueuePosition(Job));
  finally
    FLock.Leave;
  end;
end;

function TWebUIJobList.SnapshotAllJSON(): TJSONArray;
var
  JobPos: integer;
  Job: TWebUIJob;
begin
  Result := TJSONArray.Create();
  FLock.Enter;
  try
    for JobPos := FJobs.Count - 1 downto 0 do
    begin
      Job := TWebUIJob(FJobs[JobPos]);
      Result.Add(Job.SnapshotJSON(QueuePosition(Job)));
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUIJobList.RequestCancel(JobId: integer;
  out WasActive: boolean): boolean;
var
  Job: TWebUIJob;
begin
  WasActive := false;
  Job := FindById(JobId);
  Result := Job <> nil;
  if not Result then exit;
  try
    WasActive := Job.RequestCancel();
  finally
    Job.Release();
  end;
end;

procedure TWebUIJobList.CancelAll();
var
  HeldJobs: TFPList;
  JobPos: integer;
begin
  HeldJobs := TFPList.Create;
  try
    FLock.Enter;
    try
      FStopping := true;
      for JobPos := 0 to FJobs.Count - 1 do
      begin
        TWebUIJob(FJobs[JobPos]).AddRef();
        HeldJobs.Add(FJobs[JobPos]);
      end;
    finally
      FLock.Leave;
    end;
    for JobPos := 0 to HeldJobs.Count - 1 do
    begin
      try
        TWebUIJob(HeldJobs[JobPos]).RequestCancel();
      except
        // One failing cancel target must not keep the others running.
        on E: Exception do
          WriteLn('[cancel failed] job ', TWebUIJob(HeldJobs[JobPos]).Id, ': ',
            E.Message);
      end;
      TWebUIJob(HeldJobs[JobPos]).Release();
    end;
  finally
    HeldJobs.Free;
  end;
end;

procedure TWebUIJobList.PruneFinished();
var
  PrunedJobs: TFPList;
  FinishedCount, JobPos, OldestPos: integer;
  Job, OldestJob: TWebUIJob;
begin
  PrunedJobs := TFPList.Create;
  try
    FLock.Enter;
    try
      repeat
        FinishedCount := 0;
        OldestJob := nil;
        OldestPos := -1;
        for JobPos := 0 to FJobs.Count - 1 do
        begin
          Job := TWebUIJob(FJobs[JobPos]);
          if not IsFinishedJobState(Job.State) then continue;
          Inc(FinishedCount);
          if (OldestJob = nil) or (Job.FFinishedMs < OldestJob.FFinishedMs) then
          begin
            OldestJob := Job;
            OldestPos := JobPos;
          end;
        end;
        if FinishedCount <= FMaxFinishedJobs then break;
        FJobs.Delete(OldestPos);
        PrunedJobs.Add(OldestJob);
      until false;
    finally
      FLock.Leave;
    end;
    for JobPos := 0 to PrunedJobs.Count - 1 do
      TWebUIJob(PrunedJobs[JobPos]).Release();
  finally
    PrunedJobs.Free;
  end;
end;

function TWebUIJobList.TakeNextQueued(Lane: TWebUIJobLane): TWebUIJob;
var
  JobPos: integer;
  Job: TWebUIJob;
begin
  Result := nil;
  FLock.Enter;
  try
    for JobPos := 0 to FJobs.Count - 1 do
    begin
      Job := TWebUIJob(FJobs[JobPos]);
      if (Job.FLane = Lane) and Job.MarkRunning() then
      begin
        Job.AddRef();
        Exit(Job);
      end;
    end;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIJobList.WaitForWork(Lane: TWebUIJobLane; TimeoutMs: cardinal);
begin
  RTLEventWaitFor(FLaneWake[Lane], TimeoutMs);
end;

procedure TWebUIJobList.WakeLane(Lane: TWebUIJobLane);
begin
  RTLEventSetEvent(FLaneWake[Lane]);
end;

function TWebUIJobList.ActiveCount(const Kind: string): integer;
var
  JobPos: integer;
begin
  Result := 0;
  FLock.Enter;
  try
    for JobPos := 0 to FJobs.Count - 1 do
      if not IsFinishedJobState(TWebUIJob(FJobs[JobPos]).State) and
        ((Kind = '') or (TWebUIJob(FJobs[JobPos]).Kind = Kind)) then
        Inc(Result);
  finally
    FLock.Leave;
  end;
end;

function TWebUIJobList.Count(): integer;
begin
  FLock.Enter;
  try
    Result := FJobs.Count;
  finally
    FLock.Leave;
  end;
end;

{ TWebUIJobLaneWorker }

constructor TWebUIJobLaneWorker.Create(AList: TWebUIJobList;
  ALane: TWebUIJobLane);
begin
  FList := AList;
  FLane := ALane;
  FreeOnTerminate := false;
  inherited Create(false);
end;

procedure TWebUIJobLaneWorker.Execute();
var
  Job: TWebUIJob;
begin
  while not Terminated do
  begin
    Job := FList.TakeNextQueued(FLane);
    if Job = nil then
    begin
      FList.WaitForWork(FLane, 250);
      continue;
    end;
    try
      Job.RunOnLane();
    finally
      Job.Release();
    end;
    FList.PruneFinished();
  end;
end;

{ TWebUILoadedCheckpoint }

constructor TWebUILoadedCheckpoint.Create(const AId, ADisplayName: string);
begin
  inherited Create;
  FId := AId;
  FDisplayName := ADisplayName;
end;

procedure TWebUILoadedCheckpoint.Unload();
begin
end;

{ TWebUICheckpointSlot }

constructor TWebUICheckpointSlot.Create(AOwnerThreadId: TThreadID);
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FOwnerThreadId := AOwnerThreadId;
  FState := wcsEmpty;
end;

destructor TWebUICheckpointSlot.Destroy;
begin
  UnloadCurrent();
  FLock.Free;
  inherited Destroy;
end;

procedure TWebUICheckpointSlot.CheckOwnerThread();
begin
  if GetCurrentThreadId() <> FOwnerThreadId then
    raise EWebUIWrongThread.Create('the loaded checkpoint is used off the' +
      ' compute lane; run this code inside a compute job');
end;

function TWebUICheckpointSlot.GetCurrent: TWebUILoadedCheckpoint;
begin
  CheckOwnerThread();
  Result := FCurrent;
end;

procedure TWebUICheckpointSlot.SetSnapshot(AState: TWebUICheckpointSlotState;
  const AId, AName: string);
begin
  FLock.Enter;
  try
    FState := AState;
    FSnapshotId := AId;
    FSnapshotName := AName;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUICheckpointSlot.UnloadCurrent();
var
  Unloading: TWebUILoadedCheckpoint;
begin
  if FCurrent = nil then exit;
  Unloading := FCurrent;
  FCurrent := nil;
  FLastUnloadedName := Unloading.DisplayName;
  SetSnapshot(wcsEmpty, '', '');
  try
    Unloading.Unload();
  finally
    Unloading.Free;
  end;
end;

procedure TWebUICheckpointSlot.Unload();
begin
  CheckOwnerThread();
  UnloadCurrent();
end;

function TWebUICheckpointSlot.EnsureLoaded(Job: TWebUIJob;
  const CheckpointId: string; Factory: TWebUICheckpointFactory;
  const Settings: TWebUIEngineSettingValues;
  Kinds: TWebUIEngineSettingSet): TWebUILoadedCheckpoint;
begin
  CheckOwnerThread();
  FLastUnloadedName := '';
  if (FCurrent <> nil) and (FEngineSettingKinds = Kinds) and
    IsLoadedWith(CheckpointId, Settings) then Exit(FCurrent);
  if FCurrent <> nil then
  begin
    UnloadCurrent();
    Job.AddPhase('Unloaded ' + FLastUnloadedName);
  end;
  FLock.Enter;
  try
    FEngineSettings := Settings;
    FEngineSettingKinds := Kinds;
    FHasNewFiles := false;
  finally
    FLock.Leave;
  end;
  SetSnapshot(wcsLoading, CheckpointId, '');
  try
    Result := Factory(Job, CheckpointId);
    if Result = nil then
      raise Exception.Create('the loader for ' + CheckpointId +
        ' returned nothing');
  except
    SetSnapshot(wcsEmpty, '', '');
    raise;
  end;
  FCurrent := Result;
  SetSnapshot(wcsLoaded, Result.Id, Result.DisplayName);
end;

procedure TWebUICheckpointSlot.ReadState(out StateName, CheckpointId: string);
begin
  FLock.Enter;
  try
    StateName := csWebUICheckpointSlotStateNames[FState];
    if FState = wcsEmpty then CheckpointId := ''
    else CheckpointId := FSnapshotId;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUICheckpointSlot.NoteNewFiles(const CheckpointId: string);
begin
  FLock.Enter;
  try
    if (FState <> wcsEmpty) and (FSnapshotId = CheckpointId) then
      FHasNewFiles := true;
  finally
    FLock.Leave;
  end;
end;

function TWebUICheckpointSlot.IsLoadedWith(const CheckpointId: string;
  const Settings: TWebUIEngineSettingValues): boolean;
begin
  FLock.Enter;
  try
    Result := (FState = wcsLoaded) and (FSnapshotId = CheckpointId) and
      not FHasNewFiles and
      IsSameEngineSettings(FEngineSettings, Settings, FEngineSettingKinds);
  finally
    FLock.Leave;
  end;
end;

function TWebUICheckpointSlot.IsBuiltWithOther(
  const Settings: TWebUIEngineSettingValues; out CheckpointId: string): boolean;
begin
  FLock.Enter;
  try
    CheckpointId := FSnapshotId;
    Result := (FState <> wcsEmpty) and
      not IsSameEngineSettings(FEngineSettings, Settings, FEngineSettingKinds);
  finally
    FLock.Leave;
  end;
end;

function TWebUICheckpointSlot.SnapshotJSON(): TJSONObject;
begin
  FLock.Enter;
  try
    Result := TJSONObject.Create(['state',
      csWebUICheckpointSlotStateNames[FState]]);
    if FState = wcsEmpty then
    begin
      Result.Add('id', TJSONNull.Create());
      Result.Add('name', TJSONNull.Create());
    end
    else
    begin
      Result.Add('id', FSnapshotId);
      if FSnapshotName = '' then Result.Add('name', TJSONNull.Create())
      else Result.Add('name', FSnapshotName);
    end;
  finally
    FLock.Leave;
  end;
end;

{ TWebUIJobSystem }

constructor TWebUIJobSystem.Create(MaxFinishedJobs: integer);
var
  Lane: TWebUIJobLane;
begin
  inherited Create;
  Jobs := TWebUIJobList.Create(MaxFinishedJobs);
  for Lane := Low(TWebUIJobLane) to High(TWebUIJobLane) do
    FWorkers[Lane] := TWebUIJobLaneWorker.Create(Jobs, Lane);
  CheckpointSlot := TWebUICheckpointSlot.Create(FWorkers[wjlCompute].ThreadID);
end;

destructor TWebUIJobSystem.Destroy;
begin
  Jobs.CancelAll();
  StopWorkers();
  CheckpointSlot.Free;
  Jobs.Free;
  inherited Destroy;
end;

procedure TWebUIJobSystem.StopWorkers();
var
  Lane: TWebUIJobLane;
begin
  for Lane := Low(TWebUIJobLane) to High(TWebUIJobLane) do
    if FWorkers[Lane] <> nil then
    begin
      FWorkers[Lane].Terminate;
      Jobs.WakeLane(Lane);
    end;
  for Lane := Low(TWebUIJobLane) to High(TWebUIJobLane) do
    if FWorkers[Lane] <> nil then
    begin
      FWorkers[Lane].WaitFor;
      FreeAndNil(FWorkers[Lane]);
    end;
end;

function TWebUIJobSystem.Submit(Job: TWebUIJob): integer;
begin
  try
    Result := Jobs.Add(Job);
  except
    Job.Free;
    raise;
  end;
end;

{ TWebUIHeldJobs }

constructor TWebUIHeldJobs.Create;
begin
  inherited Create;
  FJobs := TStringList.Create;
end;

destructor TWebUIHeldJobs.Destroy;
var
  JobPos: integer;
begin
  // A job never calls back into its holder, so it may still run after this.
  for JobPos := 0 to FJobs.Count - 1 do
    TWebUIJob(FJobs.Objects[JobPos]).Release();
  FJobs.Free;
  inherited Destroy;
end;

procedure TWebUIHeldJobs.ReleaseFinished(OnReleased: TWebUIHeldJobEvent);
var
  JobPos: integer;
  Job: TWebUIJob;
begin
  for JobPos := FJobs.Count - 1 downto 0 do
  begin
    Job := TWebUIJob(FJobs.Objects[JobPos]);
    if not IsFinishedJobState(Job.State) then continue;
    if Assigned(OnReleased) then OnReleased(FJobs[JobPos], Job);
    Job.Release();
    FJobs.Delete(JobPos);
  end;
end;

function TWebUIHeldJobs.Active(const Key: string;
  SkipCancelRequested: boolean): TWebUIJob;
var
  JobPos: integer;
begin
  for JobPos := FJobs.Count - 1 downto 0 do
  begin
    if FJobs[JobPos] <> Key then continue;
    Result := TWebUIJob(FJobs.Objects[JobPos]);
    if IsFinishedJobState(Result.State) then continue;
    if SkipCancelRequested and Result.CancelRequested then continue;
    Exit;
  end;
  Result := nil;
end;

function TWebUIHeldJobs.ActiveKeys(): TStringArray;
var
  JobPos, KeyPos: integer;
  IsListed: boolean;
begin
  Result := nil;
  for JobPos := 0 to FJobs.Count - 1 do
  begin
    if IsFinishedJobState(TWebUIJob(FJobs.Objects[JobPos]).State) then continue;
    IsListed := false;
    for KeyPos := 0 to High(Result) do
      IsListed := IsListed or (Result[KeyPos] = FJobs[JobPos]);
    if not IsListed then
    begin
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)] := FJobs[JobPos];
    end;
  end;
end;

procedure TWebUIHeldJobs.Add(const Key: string; Job: TWebUIJob);
begin
  FJobs.AddObject(Key, Job);
end;

procedure TWebUIHeldJobs.ClearOnEnded();
var
  JobPos: integer;
begin
  for JobPos := 0 to FJobs.Count - 1 do
    TWebUIJob(FJobs.Objects[JobPos]).OnEnded := nil;
end;

function TWebUIJobSystem.SubmitHeld(Job: TWebUIJob): TWebUIJob;
begin
  Job.AddRef();
  try
    Jobs.Add(Job);
  except
    Job.Free;
    raise;
  end;
  Result := Job;
end;

end.
