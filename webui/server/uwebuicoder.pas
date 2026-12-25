unit uwebuicoder;

(*
uwebuicoder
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

// uwebuicoder -- NeuralCoder in the web UI: one agent session in the memory of
// the server, off unless the program is started with --coder FOLDER.
//   GET  /api/coder?after=N    state, pending approval, events after N
//   POST /api/coder/task       {"model": id, "task": text} -> starts a turn
//   POST /api/coder/approval   {"id": N, "approve": true|false}
//   POST /api/coder/undo       {"approval": N} -> the file as before that save
//   POST /api/coder/stop       ends the running turn
//   POST /api/coder/new        a new conversation
// The loop, the approval rules and the command runner are the units of
// neuralcoder/. A turn has a thread of its own; only its model replies are
// compute jobs, so the lane is free while an approval or a command is pending.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver, neuralchathttp,
  uwebuijobs, uwebuihttp, uwebuicheckpoints, uwebuichat, uwebuisettings,
  ncbackend, ncapproval, ncagent, ncfiles, nctools;

const
  // The events kept for the page; the oldest go first.
  csWebUICoderMaxEvents = 2000;
  csWebUICoderMaxEventBytes = 4 * 1024 * 1024;
  // The saves that can be undone, with their old content; the oldest go first.
  csWebUICoderMaxUndoSaves = 500;
  csWebUICoderMaxUndoBytes = 32 * 1024 * 1024;
  // How often a waiting turn looks for a stop request.
  csWebUICoderPollMs = 100;

type
  // One model reply on the borrowed engine of the checkpoint slot.
  // Coded by Claude (AI).
  TWebUICoderReplyJob = class(TWebUIChatEngineJob)
  private
    FMessages: TNCMessages;
    FStopStrings: array of string;
    FOnText: TNCTextEvent;
    FStopCheck: TNCStopCheck;
    FTokenCount: integer;
    function ShouldStop(): boolean;
    procedure DecodeStep();
  protected
    procedure Execute(); override;
  public
    // Read them once the job is done.
    Reply: TNCReply;
    InputTokens, OutputTokens: integer;
    ContextLength: integer; // set before the reply starts; 0 = not loaded
    TakesPictures: boolean; // set with ContextLength
    // Of the request, set before the job is submitted; see TNCBackend.
    MaxReplyTokens: integer;
    AvoidsReasoning: boolean;
    // OnText (may be nil) is called on the compute thread.
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings;
      const AMessages: TNCMessages; const AStopStrings: array of string;
      AOnText: TNCTextEvent; AStopCheck: TNCStopCheck);
  end;

  // Submits each reply as a compute job and waits for it.
  // Coded by Claude (AI).
  TWebUICoderBackend = class(TNCBackend)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FJobSystem: TWebUIJobSystem;
    FEngineSettings: TWebUIEngineSettings;
    FModelId, FJobTitle: string;
    // Of the last reply: the engine itself belongs to the compute thread.
    FContextLength: integer;
    FTokensPerByte: double;
    // Of the files of the model until its first reply, then of the engine.
    FTakesPictures: boolean;
  public
    // Owns none of them.
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AJobSystem: TWebUIJobSystem; AEngineSettings: TWebUIEngineSettings);
    // Between turns: the model and the job title of the next one.
    procedure SetTask(const ModelId, Task: string);
    function Generate(const Messages: TNCMessages;
      const StopStrings: array of string;
      OnText: TNCTextEvent): TNCReply; override;
    function ContextLength(): integer; override;
    // Scaled from the last reply's exact count; an estimate before it.
    function CountTokens(const Messages: TNCMessages): integer; override;
    function TakesPictures(): boolean; override;
  end;

  TWebUICoderSession = class;

  // Asks in the browser; AutoApprove has no effect here.
  // Coded by Claude (AI).
  TWebUICoderApproval = class(TNCApproval)
  private
    FSession: TWebUICoderSession; // not owned
    // What the last request for a file showed; only the turn's thread uses them.
    FShownTarget: TNCTargetInfo;
    FIsAppend: boolean;
  public
    constructor Create(ASession: TWebUICoderSession);
    function Approved(const TagType, Content: string; const WriteTarget: string = '';
      const Change: string = ''): boolean; override;
    // JSON has no place for a byte that is not UTF-8: the card would hide it.
    function WriteProblem(const Content, WriteTarget: string): string; override;
    function ChangeProblem(const WriteTarget: string): string; override;
  end;

  // The thread of one turn.
  // Coded by Claude (AI).
  TWebUICoderTurn = class(TThread)
  private
    FSession: TWebUICoderSession; // not owned
    FTask: string;
  protected
    procedure Execute(); override;
  public
    constructor Create(ASession: TWebUICoderSession; const ATask: string);
  end;

  // What Undo needs of one save.
  TWebUICoderSave = record
    ApprovalId: Int64;
    Target: string;       // the resolved path
    HadFile: boolean;     // false: the save created the file
    OldContent: string;
    NewDigest: string;    // of the whole file as the save left it
  end;

  TWebUICoderUndoResult = (wurDone, wurBusy, wurGone, wurPathChanged,
    wurFileChanged, wurFailed);

  // The conversation, its events, the pending approval and the running turn.
  // Any thread may call the public methods.
  // Coded by Claude (AI).
  TWebUICoderSession = class(TObject)
  private
    FLock: TCriticalSection;      // guards every field below but FLoop
    FBackend: TNCBackend;
    FApproval: TWebUICoderApproval;
    FLoop: TNCAgentLoop;          // the turn's thread uses it while FIsRunning
    FTools: TNCTools;             // all that were found, for models of any kind
    FTurn: TWebUICoderTurn;       // the last one, nil before the first
    FIsRunning, FIsStopping: boolean;
    FSessionId: Int64;
    FModelId, FModelName: string;
    FEvents: TJSONArray;          // the last one has number FLastNumber
    FEventBytes, FLastNumber: Int64;
    FDroppedCount: integer;
    FReplyText: string;           // of step FReplyStep, not yet an event
    FReplyStep: integer;
    FPendingApproval: TJSONObject; // nil = none
    // Starts at the clock: a page left open from an earlier run of the program
    // cannot answer a request of this one.
    FLastApprovalId: Int64;
    FIsApproved: boolean;         // the answer to the last approval
    FAnswered: TEvent;
    FSaves: array of TWebUICoderSave; // the oldest first
    // The caller of the next six holds FLock. Fields becomes owned.
    procedure AppendEvent(const Kind: string; Fields: TJSONObject);
    procedure AddEvent(const Kind: string; Fields: TJSONObject);
    // Makes FReplyText an event, without a cut character unless IsWhole.
    procedure FlushReply(IsWhole: boolean);
    procedure AnswerPending(IsApproved, IsStopped: boolean);
    function StateName(): string;
    procedure KeepSave(const Event: TNCAgentEvent);
    procedure TakeAgentEvent(const Event: TNCAgentEvent);
    // Target is of a file tag, else ignored.
    function WaitForApproval(const TagType, Content, WriteTarget, Change: string;
      const Target: TNCTargetInfo): boolean;
    procedure RunTask(const Task: string);
  public
    MaxEvents: integer;           // csWebUICoderMaxEvents; the selftest sets less
    MaxUndoBytes: Int64;          // csWebUICoderMaxUndoBytes, likewise
    // Owns Backend. Folder is absolute.
    constructor Create(ABackend: TNCBackend; const Folder: string);
    // Ends a running turn and waits for its thread.
    destructor Destroy; override;
    // False while a turn runs.
    function StartTask(const ModelId, ModelName, Task: string): boolean;
    // False when Id is not the pending approval.
    function AnswerApproval(Id: Int64; IsApproved: boolean): boolean;
    // False when no turn runs.
    function Stop(): boolean;
    // Puts the file back as it was before the save, only while it holds exactly what
    // the save left. HasDeleted: the save had created it. Reason is of wurFailed.
    function Undo(ApprovalId: Int64; out HasDeleted: boolean;
      out Reason: string): TWebUICoderUndoResult;
    // Forgets the conversation and its events; false while a turn runs.
    function Clear(): boolean;
    // Adds the session fields of GET /api/coder, with the events after After.
    procedure AddSnapshot(Target: TJSONObject; After: Int64);
    property SessionId: Int64 read FSessionId;
  end;

  // The /api/coder routes.
  // Coded by Claude (AI).
  TWebUICoderFeature = class(TWebUIFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue; // not owned
    FFolder: string;                       // '' = the feature is off
    FScriptedBackend: TNCBackend;          // until the session owns it
    FSession: TWebUICoderSession;          // nil when the feature is off
    // False after it sent 409 because the feature is off.
    function IsOn(AResponse: TFPHTTPConnectionResponse): boolean;
    // The request object with the fields Known only; false after it sent 400.
    function ReadRequest(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const Known: array of string;
      out RequestObject: TJSONObject): boolean;
    procedure HandleGet(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleTask(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleApproval(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleUndo(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleStop(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleNew(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    // Folder is the value of --coder. ScriptedBackend is for the selftest only:
    // it takes the place of TWebUICoderBackend and becomes owned.
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      const AFolder: string; AScriptedBackend: TNCBackend = nil);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
    procedure AddSystemFields(Reply: TJSONObject); override;
    property Session: TWebUICoderSession read FSession;
  end;

implementation

uses
  neuralchatengine, uwebuiuploads, nctags, ncconversation, nclocalbackend,
  // JSONString only: the web UI has no provider.
  nchttpbackend;

const
  csCoderOffText = 'The coding agent is off. To use it, start the program with' +
    ' --coder FOLDER, where FOLDER is the folder it works in.';
  csCoderBusyText = 'The coding agent is working on a task. Wait until it ends' +
    ' or stop it, then try again.';
  csReplyCancelledText = 'The reply of the model was cancelled. Send a task to' +
    ' go on with this conversation.';
  csSameReplyText = 'The model wrote the same reply several times in a row, without' +
    ' commands or an answer.';
  csFileChangedText = 'the file changed while this waited for approval. Read it' +
    ' again, then save.';
  csPathChangedText = 'the path leads to another place since this waited for' +
    ' approval. Look at the path again, then save.';
  csTargetStateNames: array[TNCTargetState] of string = ('new', 'exists',
    'unreadable');
  csTurnResultNames: array[TNCTurnResult] of string = ('answered', 'step_limit',
    'not_approved', 'context_full', 'stopped');
  csWriteResultNames: array[TNCWriteResult] of string = ('done', 'failed',
    'not_attempted', 'not_approved', 'stopped');
  csUndoProblemNames: array[TNCUndoProblem] of string = ('', 'too_large',
    'unreadable');
  csReductionStageNames: array[TNCReductionStage] of string = ('shortened',
    'summarized', 'failed');

// Text from the model, a command or a file name; null when it is ''.
function TextOrNull(const Text: string): TJSONData;
begin
  if Text = '' then Result := TJSONNull.Create()
  else Result := TJSONString.Create(JSONString(Text));
end;

// JSONString puts the three bytes of U+FFFD in the place of each byte that is not.
function IsUtf8(const Text: string): boolean;
begin
  Result := Length(JSONString(Text)) = Length(Text);
end;

// Adds what is at the Target of a write to the pending approval, and with IsSave the
// text that it replaces.
procedure AddTargetFields(Approval: TJSONObject; const Target: TNCTargetInfo;
  IsSave: boolean);
var
  Problem: string;
begin
  Approval.Add('target_state', csTargetStateNames[Target.State]);
  if Target.State = ntsExists then Approval.Add('target_size', Target.Size)
  else Approval.Add('target_size', TJSONNull.Create());
  Problem := '';
  if IsSave and (Target.State <> ntsNew) then
  begin
    if not Target.IsRead then Problem := 'unreadable'
    else if (Target.Digest = '') or (Target.Size > csMaxOldTextBytes) then
      Problem := 'too_large'
    else if (Pos(#0, Target.Text) > 0) or not IsUtf8(Target.Text) then
      Problem := 'not_text';
  end;
  if not IsSave or (Target.State = ntsNew) or (Problem <> '') then
    Approval.Add('old_text', TJSONNull.Create())
  else Approval.Add('old_text', JSONString(Target.Text));
  Approval.Add('old_text_problem', TextOrNull(Problem));
end;

// The "pictures" of an output event: names and sizes, no pixels.
function PicturesJSON(const Pictures: TNCPictures): TJSONArray;
var
  Picture: TNCPicture;
  Fields: TJSONObject;
begin
  Result := TJSONArray.Create();
  for Picture in Pictures do
  begin
    Fields := TJSONObject.Create();
    Fields.Add('name', JSONString(Picture.Name));
    if (Picture.OriginalWidth > 0) and (Picture.OriginalHeight > 0) then
    begin
      Fields.Add('original_width', Picture.OriginalWidth);
      Fields.Add('original_height', Picture.OriginalHeight);
    end
    else
    begin
      Fields.Add('original_width', TJSONNull.Create());
      Fields.Add('original_height', TJSONNull.Create());
    end;
    Fields.Add('width', Picture.Width);
    Fields.Add('height', Picture.Height);
    Result.Add(Fields);
  end;
end;

// {"step": Step, "text": Text}
function StepText(Step: integer; const Text: string): TJSONObject;
begin
  Result := TJSONObject.Create(['step', Step]);
  Result.Add('text', JSONString(Text));
end;

{ TWebUICoderReplyJob }

constructor TWebUICoderReplyJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings;
  const AMessages: TNCMessages; const AStopStrings: array of string;
  AOnText: TNCTextEvent; AStopCheck: TNCStopCheck);
var
  StopPos: integer;
begin
  inherited Create('coder', ATitle, ACatalogue, ASlot, AEntry, AEngineSettings);
  FMessages := AMessages;
  SetLength(FStopStrings, Length(AStopStrings));
  for StopPos := 0 to High(AStopStrings) do
    FStopStrings[StopPos] := AStopStrings[StopPos];
  FOnText := AOnText;
  FStopCheck := AStopCheck;
end;

function TWebUICoderReplyJob.ShouldStop(): boolean;
begin
  Result := CancelRequested or (Assigned(FStopCheck) and FStopCheck());
end;

procedure TWebUICoderReplyJob.DecodeStep();
begin
  Inc(FTokenCount);
  ReportProgress(-1, 0, 0, Format('%d tokens', [FTokenCount]));
end;

procedure TWebUICoderReplyJob.Execute();
var
  Engine: TChatEngine;
  Backend: TNCLocalBackend;
begin
  Engine := EnsureEngine();
  CheckCancelled();
  SetResultValue('stage', TJSONString.Create('generating'));
  ReportProgress(-1, 0, 0, 'Reading the conversation');
  Backend := TNCLocalBackend.CreateBorrowed(Engine);
  try
    ContextLength := Backend.ContextLength();
    TakesPictures := Backend.TakesPictures();
    Backend.StopCheck := @ShouldStop;
    Backend.MaxReplyTokens := MaxReplyTokens;
    Backend.AvoidsReasoning := AvoidsReasoning;
    // The backend calls the handler it finds on the engine.
    Engine.OnDecodeStep := @DecodeStep;
    try
      Reply := Backend.Generate(FMessages, FStopStrings, FOnText);
    finally
      Engine.OnDecodeStep := nil;
    end;
    InputTokens := Backend.InputTokens;
    OutputTokens := Backend.OutputTokens;
  finally
    Backend.Free;
  end;
  CheckCancelled();
end;

{ TWebUICoderBackend }

constructor TWebUICoderBackend.Create(ACatalogue: TWebUICheckpointCatalogue;
  AJobSystem: TWebUIJobSystem; AEngineSettings: TWebUIEngineSettings);
begin
  inherited Create();
  FCatalogue := ACatalogue;
  FJobSystem := AJobSystem;
  FEngineSettings := AEngineSettings;
end;

procedure TWebUICoderBackend.SetTask(const ModelId, Task: string);
var
  Local: TWebUICheckpointLocal;
  ErrorText: string;
begin
  FJobTitle := WebUIJobTitle('Coder', Task);
  // The system prompt is written before the first reply loads the model. Read
  // for every task: a file the model lacked may be there now.
  FTakesPictures := FCatalogue.ResolveLocal(ModelId, Local, ErrorText) and
    IsStringInList(csWebUIAttachmentKindNames[wukImage],
    ChatAttachmentKindsOnDisk(Local.SourceDirs[0]));
  if FModelId = ModelId then exit;
  FModelId := ModelId;
  FContextLength := 0;
  FTokensPerByte := 0;
end;

function TWebUICoderBackend.TakesPictures(): boolean;
begin
  Result := FTakesPictures;
end;

function TWebUICoderBackend.ContextLength(): integer;
begin
  Result := FContextLength;
end;

function TWebUICoderBackend.CountTokens(const Messages: TNCMessages): integer;
begin
  if FTokensPerByte > 0 then
    Result := Round(MessageBytes(Messages) * FTokensPerByte)
  else Result := inherited CountTokens(Messages);
end;

function TWebUICoderBackend.Generate(const Messages: TNCMessages;
  const StopStrings: array of string; OnText: TNCTextEvent): TNCReply;
var
  Local: TWebUICheckpointLocal;
  ErrorText: string;
  Job: TWebUICoderReplyJob;
  WasActive: boolean;
begin
  FInputTokens := 0;
  FOutputTokens := 0;
  // Again for each reply: the model may have been deleted meanwhile.
  if not FCatalogue.ResolveLocal(FModelId, Local, ErrorText) then
    raise ENCBackendError.Create(ErrorText);
  Job := TWebUICoderReplyJob.Create(FJobTitle, FCatalogue,
    FJobSystem.CheckpointSlot, Local.Entry, FEngineSettings, Messages,
    StopStrings, OnText, StopCheck);
  Job.MaxReplyTokens := MaxReplyTokens;
  Job.AvoidsReasoning := AvoidsReasoning;
  try
    FJobSystem.SubmitHeld(Job); // frees Job when it raises
  except
    on E: EWebUIJobsStopping do raise ENCBackendError.Create(E.Message);
  end;
  try
    // The job calls OnText and StopCheck, so nothing leaves before it ended.
    while not Job.WaitUntilFinished(csWebUICoderPollMs) do
      if StopRequested() then
        FJobSystem.Jobs.RequestCancel(Job.Id, WasActive);
    if Job.ContextLength > 0 then
    begin
      FContextLength := Job.ContextLength;
      FTakesPictures := Job.TakesPictures;
    end;
    if Job.State = wjsDone then
    begin
      Result := Job.Reply;
      FInputTokens := Job.InputTokens;
      FOutputTokens := Job.OutputTokens;
      if FInputTokens > 0 then
        FTokensPerByte := FInputTokens / MessageBytes(Messages);
    end
    else if StopRequested() then
    begin
      Result.Text := '';
      Result.StopReason := nsrStopped;
    end
    else if Job.State = wjsCancelled then
      raise ENCBackendError.Create(csReplyCancelledText)
    else raise ENCBackendError.Create(Job.ErrorText());
  finally
    Job.Release();
  end;
end;

{ TWebUICoderApproval }

constructor TWebUICoderApproval.Create(ASession: TWebUICoderSession);
begin
  inherited Create(nil, {UseStyles=}false);
  FSession := ASession;
end;

function TWebUICoderApproval.Approved(const TagType, Content: string;
  const WriteTarget, Change: string): boolean;
begin
  FIsAppend := TagType = csTagNames[ntkAppendToFile];
  FShownTarget := Default(TNCTargetInfo);
  if WriteTarget <> '' then
    FShownTarget := InspectWriteTarget(WriteTarget, {ReadsContent=}not FIsAppend);
  Result := FSession.WaitForApproval(TagType, Content, WriteTarget, Change,
    FShownTarget);
  FShownTarget.Text := '';
end;

function TWebUICoderApproval.ChangeProblem(const WriteTarget: string): string;
begin
  Result := '';
  // A resolved path resolves to itself until a link takes the place of a part of it.
  if ResolveWriteTarget(WriteTarget, '') <> WriteTarget then
    Result := csPathChangedText
  else if TargetHasChanged(FShownTarget, InspectWriteTarget(WriteTarget,
    {ReadsContent=}not FIsAppend), FIsAppend) then Result := csFileChangedText;
end;

function TWebUICoderApproval.WriteProblem(const Content,
  WriteTarget: string): string;
begin
  Result := '';
  if not IsUtf8(WriteTarget) then
    Result := 'the path holds a byte that is not UTF-8, which cannot be shown for' +
      ' approval as it is. Use a path in UTF-8.'
  else if not IsUtf8(Content) then
    Result := 'the content holds a byte that is not UTF-8, which cannot be shown' +
      ' for approval as it is. Write the file as UTF-8, or write such a byte with a' +
      ' command as an escape, for example printf ''\377''.';
end;

{ TWebUICoderTurn }

constructor TWebUICoderTurn.Create(ASession: TWebUICoderSession;
  const ATask: string);
begin
  FSession := ASession;
  FTask := ATask;
  FreeOnTerminate := false;
  inherited Create(false);
end;

procedure TWebUICoderTurn.Execute();
begin
  FSession.RunTask(FTask);
end;

{ TWebUICoderSession }

constructor TWebUICoderSession.Create(ABackend: TNCBackend; const Folder: string);
var
  Notice: string;
begin
  inherited Create();
  MaxEvents := csWebUICoderMaxEvents;
  MaxUndoBytes := csWebUICoderMaxUndoBytes;
  FLock := TCriticalSection.Create;
  FAnswered := TEvent.Create(nil, {ManualReset=}true, false, '');
  FEvents := TJSONArray.Create();
  FSessionId := WebUIUnixMs();
  FLastApprovalId := FSessionId;
  FBackend := ABackend;
  FApproval := TWebUICoderApproval.Create(Self);
  FLoop := TNCAgentLoop.Create(FBackend, FApproval, '', nil);
  FLoop.WorkingDirectory := Folder;
  FTools := FindInstalledTools(Notice);
  if Notice <> '' then WriteLn(MarkControlCharacters(Notice, false));
  if FApproval.WriteProblem('', ResolveWriteTarget('a', Folder)) <> '' then
    WriteLn('Warning: the path of the --coder folder holds a byte that is not' +
      ' UTF-8, so the coding agent cannot write files in it. Use another folder.');
  FLoop.OnEvent := @TakeAgentEvent;
  FLoop.KeepsOldContent := true;
end;

destructor TWebUICoderSession.Destroy;
begin
  if FLock <> nil then Stop();
  if FTurn <> nil then FTurn.WaitFor;
  FTurn.Free;
  FLoop.Free;
  FApproval.Free;
  FBackend.Free;
  FPendingApproval.Free;
  FEvents.Free;
  FAnswered.Free;
  FLock.Free;
  inherited Destroy;
end;

procedure TWebUICoderSession.AppendEvent(const Kind: string; Fields: TJSONObject);
begin
  Inc(FLastNumber);
  Fields.Add('number', FLastNumber);
  Fields.Add('kind', Kind);
  Fields.Add('time_ms', WebUIUnixMs());
  FEvents.Add(Fields);
  Inc(FEventBytes, Length(Fields.AsJSON));
  while (FEvents.Count > MaxEvents) or
    ((FEventBytes > csWebUICoderMaxEventBytes) and (FEvents.Count > 1)) do
  begin
    Dec(FEventBytes, Length(FEvents.Items[0].AsJSON));
    FEvents.Delete(0);
    Inc(FDroppedCount);
  end;
end;

procedure TWebUICoderSession.FlushReply(IsWhole: boolean);
var
  HeldBytes: integer;
  Text: string;
begin
  HeldBytes := 0;
  if not IsWhole then HeldBytes := UnsettledTailLength(FReplyText);
  Text := Copy(FReplyText, 1, Length(FReplyText) - HeldBytes);
  if Text = '' then exit;
  Delete(FReplyText, 1, Length(Text));
  AppendEvent('reply', StepText(FReplyStep, Text));
end;

procedure TWebUICoderSession.AddEvent(const Kind: string; Fields: TJSONObject);
begin
  FlushReply({IsWhole=}true);
  AppendEvent(Kind, Fields);
end;

procedure TWebUICoderSession.KeepSave(const Event: TNCAgentEvent);
var
  Save: TWebUICoderSave;
  KeptBytes: Int64;
  DropCount: integer;
begin
  // The turn waits for one approval at a time, so the last one is of this file.
  Save.ApprovalId := FLastApprovalId;
  Save.Target := Event.WriteTarget;
  Save.HadFile := Event.HadFile;
  Save.OldContent := Event.OldContent;
  Save.NewDigest := Event.NewDigest;
  Insert(Save, FSaves, Length(FSaves));
  KeptBytes := 0;
  for Save in FSaves do Inc(KeptBytes, Length(Save.OldContent));
  DropCount := 0;
  while (DropCount < Length(FSaves)) and ((KeptBytes > MaxUndoBytes) or
    (Length(FSaves) - DropCount > csWebUICoderMaxUndoSaves)) do
  begin
    Dec(KeptBytes, Length(FSaves[DropCount].OldContent));
    Inc(DropCount);
  end;
  Delete(FSaves, 0, DropCount);
end;

procedure TWebUICoderSession.TakeAgentEvent(const Event: TNCAgentEvent);
var
  Fields: TJSONObject;
begin
  FLock.Enter;
  try
    case Event.Kind of
      nakReplyText:
      begin
        // One event per request of the page, not one per token.
        if FReplyStep <> Event.Step then FlushReply({IsWhole=}true);
        FReplyStep := Event.Step;
        FReplyText := FReplyText + Event.Text;
      end;
      nakCommands: AddEvent('commands', StepText(Event.Step, Event.Text));
      nakFinalAnswer: AddEvent('answer', StepText(Event.Step, Event.Text));
      nakCommandOutput:
      begin
        Fields := StepText(Event.Step, Event.CommandResult.Output);
        Fields.Add('exit_code', Event.CommandResult.ExitCode);
        Fields.Add('timed_out', Event.CommandResult.TimedOut);
        Fields.Add('stopped', Event.CommandResult.Stopped);
        Fields.Add('pictures', PicturesJSON(Event.Pictures));
        AddEvent('output', Fields);
      end;
      nakFileOutcome:
      begin
        Fields := TJSONObject.Create(['step', Event.Step,
          'tag', csTagNames[Event.FileTagKind],
          'result', csWriteResultNames[Event.WriteResult]]);
        Fields.Add('file_name', JSONString(Event.FileName));
        Fields.Add('write_target', TextOrNull(Event.WriteTarget));
        Fields.Add('error', TextOrNull(Event.WriteError));
        if Event.WriteResult = nwrDone then
        begin
          Fields.Add('file_size', Event.FileSize);
          Fields.Add('undo_problem',
            TextOrNull(csUndoProblemNames[Event.UndoProblem]));
          if Event.UndoProblem = nupNone then KeepSave(Event);
        end
        else
        begin
          Fields.Add('file_size', TJSONNull.Create());
          Fields.Add('undo_problem', TJSONNull.Create());
        end;
        AddEvent('file', Fields);
      end;
      nakReduction:
      begin
        Fields := StepText(Event.Step, Event.Text);
        Fields.Add('stage', csReductionStageNames[Event.Reduction.Stage]);
        Fields.Add('step_count', Event.Reduction.StepCount);
        Fields.Add('tokens_before', Event.Reduction.TokensBefore);
        Fields.Add('tokens_after', Event.Reduction.TokensAfter);
        AddEvent('reduction', Fields);
      end;
      nakTurnEnd: ; // RunTask adds "ended", also when RunTurn raises.
    end;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUICoderSession.AnswerPending(IsApproved, IsStopped: boolean);
begin
  AddEvent('decision', TJSONObject.Create(['approval',
    FPendingApproval.Int64s['id'], 'approved', IsApproved,
    'stopped', IsStopped]));
  FreeAndNil(FPendingApproval);
  FIsApproved := IsApproved;
  FAnswered.SetEvent;
end;

function TWebUICoderSession.WaitForApproval(const TagType, Content, WriteTarget,
  Change: string; const Target: TNCTargetInfo): boolean;
var
  Fields: TJSONObject;
begin
  FLock.Enter;
  try
    if FIsStopping then exit(false);
    FAnswered.ResetEvent;
    Inc(FLastApprovalId);
    FPendingApproval := TJSONObject.Create(['id', FLastApprovalId,
      'tag', TagType]);
    FPendingApproval.Add('content', JSONString(Content));
    FPendingApproval.Add('write_target', TextOrNull(WriteTarget));
    FPendingApproval.Add('change', TextOrNull(Change));
    Fields := TJSONObject(FPendingApproval.Clone);
    Fields.Delete('id');
    Fields.Add('approval', FLastApprovalId);
    AddEvent('approval', Fields);
    // After the clone: the event log keeps no old text.
    if WriteTarget <> '' then
      AddTargetFields(FPendingApproval, Target,
        TagType = csTagNames[ntkSaveToFile]);
  finally
    FLock.Leave;
  end;
  while (FAnswered.WaitFor(csWebUICoderPollMs) <> wrSignaled) and
    not FLoop.StopRequested() do ;
  FLock.Enter;
  try
    // A stop that did not come through Stop().
    if FPendingApproval <> nil then
      AnswerPending({IsApproved=}false, {IsStopped=}true);
    Result := FIsApproved;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUICoderSession.RunTask(const Task: string);
var
  ResultName, ErrorText: string;
begin
  ResultName := 'error';
  ErrorText := '';
  try
    ResultName := csTurnResultNames[FLoop.RunTurn(Task)];
    if FLoop.EndedOnSameReply then
    begin
      ResultName := 'error';
      ErrorText := csSameReplyText;
    end;
  except
    on E: ENCBackendError do ErrorText := E.Message;
    on E: Exception do
    begin
      WriteLn(Format('Error: the coding agent failed: %s: %s', [E.ClassName,
        E.Message]));
      ErrorText := csWebUIInternalErrorText;
    end;
  end;
  FLock.Enter;
  try
    AddEvent('ended', TJSONObject.Create(['result', ResultName,
      'error', TextOrNull(ErrorText), 'steps', FLoop.TurnSteps,
      'input_tokens', FLoop.TurnInputTokens,
      'output_tokens', FLoop.TurnOutputTokens]));
    FIsRunning := false;
    FIsStopping := false;
  finally
    FLock.Leave;
  end;
end;

function TWebUICoderSession.StartTask(const ModelId, ModelName,
  Task: string): boolean;
var
  Fields: TJSONObject;
begin
  FLock.Enter;
  try
    if FIsRunning then exit(false);
    // The last turn only has to leave its thread.
    if FTurn <> nil then FTurn.WaitFor;
    FreeAndNil(FTurn);
    // A stop request may have followed the end of the last turn.
    FLoop.ClearStopRequest();
    FModelId := ModelId;
    FModelName := ModelName;
    if FBackend is TWebUICoderBackend then
      TWebUICoderBackend(FBackend).SetTask(ModelId, Task);
    // The loop leaves ncshow out when this model takes no pictures.
    FLoop.Tools := FTools;
    FIsRunning := true;
    try
      FTurn := TWebUICoderTurn.Create(Self, Task); // its events need the lock
    except
      FIsRunning := false;
      raise;
    end;
    Fields := TJSONObject.Create(['model', ModelId, 'model_name', ModelName]);
    Fields.Add('text', JSONString(Task));
    AddEvent('task', Fields);
    Result := true;
  finally
    FLock.Leave;
  end;
end;

function TWebUICoderSession.AnswerApproval(Id: Int64;
  IsApproved: boolean): boolean;
begin
  FLock.Enter;
  try
    Result := (FPendingApproval <> nil) and (FPendingApproval.Int64s['id'] = Id);
    if Result then AnswerPending(IsApproved, {IsStopped=}false);
  finally
    FLock.Leave;
  end;
end;

function TWebUICoderSession.Stop(): boolean;
begin
  FLock.Enter;
  try
    Result := FIsRunning;
    if not Result then exit;
    FIsStopping := true;
    // The backend and the command runner ask for it often.
    FLoop.RequestStop();
    if FPendingApproval <> nil then
      AnswerPending({IsApproved=}false, {IsStopped=}true);
  finally
    FLock.Leave;
  end;
end;

function TWebUICoderSession.Undo(ApprovalId: Int64; out HasDeleted: boolean;
  out Reason: string): TWebUICoderUndoResult;
var
  SavePos: integer;
  Save: TWebUICoderSave;
  Target: TNCTargetInfo;
  Outcome: string;
begin
  HasDeleted := false;
  Reason := '';
  // Held to the end: no task can start and write meanwhile.
  FLock.Enter;
  try
    if FIsRunning then exit(wurBusy);
    SavePos := High(FSaves);
    while (SavePos >= 0) and (FSaves[SavePos].ApprovalId <> ApprovalId) do
      Dec(SavePos);
    if SavePos < 0 then exit(wurGone);
    Save := FSaves[SavePos];
    if ResolveWriteTarget(Save.Target, '') <> Save.Target then
      exit(wurPathChanged);
    Target := InspectWriteTarget(Save.Target, {ReadsContent=}true);
    // Without a digest nobody knows what the file holds.
    if (Target.State <> ntsExists) or (Target.Digest = '') or
      (Target.Digest <> Save.NewDigest) then exit(wurFileChanged);
    try
      if Save.HadFile then
        WriteTextFile(Save.Target, Save.OldContent, {IsAppend=}false)
      else if not DeleteFile(Save.Target) then
        raise EInOutError.Create(SysErrorMessage(GetLastOSError()));
    except
      on E: Exception do
      begin
        Reason := E.Message;
        // A write in place can fail halfway: the next try has to know what is there now.
        Target := InspectWriteTarget(Save.Target, {ReadsContent=}true);
        if Target.Digest <> '' then FSaves[SavePos].NewDigest := Target.Digest;
        exit(wurFailed);
      end;
    end;
    HasDeleted := not Save.HadFile;
    Delete(FSaves, SavePos, 1);
    if HasDeleted then Outcome := 'the file you created was deleted.'
    else Outcome := 'the file has its earlier content again.';
    FLoop.AddReport('The user undid your save of ''' +
      MarkControlCharacters(Save.Target, false) + ''': ' + Outcome);
    AddEvent('undone', TJSONObject.Create(['approval', ApprovalId,
      'write_target', TextOrNull(Save.Target), 'deleted', HasDeleted]));
    Result := wurDone;
  finally
    FLock.Leave;
  end;
end;

function TWebUICoderSession.Clear(): boolean;
begin
  FLock.Enter;
  try
    Result := not FIsRunning;
    if not Result then exit;
    FLoop.RestoreConversation(Default(TNCConversation));
    FSaves := nil;
    FEvents.Clear;
    FEventBytes := 0;
    FDroppedCount := 0;
    // Always another id, also after a clock change.
    if WebUIUnixMs() > FSessionId then FSessionId := WebUIUnixMs()
    else Inc(FSessionId);
  finally
    FLock.Leave;
  end;
end;

function TWebUICoderSession.StateName(): string;
begin
  if not FIsRunning then Result := 'idle'
  else if FIsStopping then Result := 'stopping'
  else if FPendingApproval <> nil then Result := 'waiting_for_approval'
  else Result := 'running';
end;

procedure TWebUICoderSession.AddSnapshot(Target: TJSONObject; After: Int64);
var
  Events, UndoIds: TJSONArray;
  Save: TWebUICoderSave;
  DroppedNumber: Int64; // of the last dropped event
  EventPos: integer;
begin
  FLock.Enter;
  try
    FlushReply({IsWhole=}false);
    Target.Add('session', FSessionId);
    Target.Add('state', StateName());
    Target.Add('model', TextOrNull(FModelId));
    Target.Add('model_name', TextOrNull(FModelName));
    if FPendingApproval = nil then Target.Add('approval', TJSONNull.Create())
    else Target.Add('approval', FPendingApproval.Clone);
    UndoIds := TJSONArray.Create();
    Target.Add('undo_ids', UndoIds);
    for Save in FSaves do UndoIds.Add(Save.ApprovalId);
    Target.Add('last_number', FLastNumber);
    Events := TJSONArray.Create();
    Target.Add('events', Events);
    DroppedNumber := FLastNumber - FEvents.Count;
    if (FDroppedCount > 0) and (After < DroppedNumber) then
      Events.Add(TJSONObject.Create(['number', DroppedNumber, 'kind', 'dropped',
        'count', FDroppedCount]));
    for EventPos := 0 to FEvents.Count - 1 do
      if DroppedNumber + EventPos + 1 > After then
        Events.Add(FEvents.Items[EventPos].Clone);
  finally
    FLock.Leave;
  end;
end;

{ TWebUICoderFeature }

constructor TWebUICoderFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  const AFolder: string; AScriptedBackend: TNCBackend);
begin
  inherited Create();
  FCatalogue := ACatalogue;
  FFolder := AFolder;
  FScriptedBackend := AScriptedBackend;
end;

destructor TWebUICoderFeature.Destroy;
begin
  FSession.Free;
  FScriptedBackend.Free;
  inherited Destroy;
end;

procedure TWebUICoderFeature.RegisterRoutes();
var
  Backend: TNCBackend;
begin
  if FFolder <> '' then
  begin
    Backend := FScriptedBackend;
    FScriptedBackend := nil;
    if Backend = nil then
      Backend := TWebUICoderBackend.Create(FCatalogue, Handler.JobSystem,
        Handler.EngineSettings);
    FSession := TWebUICoderSession.Create(Backend, FFolder);
  end;
  Handler.AddRoute('GET', '/api/coder', @HandleGet);
  Handler.AddRoute('POST', '/api/coder/task', @HandleTask);
  Handler.AddRoute('POST', '/api/coder/approval', @HandleApproval);
  Handler.AddRoute('POST', '/api/coder/undo', @HandleUndo);
  Handler.AddRoute('POST', '/api/coder/stop', @HandleStop);
  Handler.AddRoute('POST', '/api/coder/new', @HandleNew);
end;

procedure TWebUICoderFeature.AddSystemFields(Reply: TJSONObject);
var
  Fields: TJSONObject;
begin
  Fields := TJSONObject.Create(['available', FSession <> nil]);
  if FSession = nil then Fields.Add('unavailable_text', csCoderOffText)
  else Fields.Add('unavailable_text', TJSONNull.Create());
  Reply.Add('coder', Fields);
end;

function TWebUICoderFeature.IsOn(AResponse: TFPHTTPConnectionResponse): boolean;
begin
  Result := FSession <> nil;
  if not Result then SendError(AResponse, 409, csCoderOffText, 'coder_off');
end;

function TWebUICoderFeature.ReadRequest(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const Known: array of string;
  out RequestObject: TJSONObject): boolean;
var
  FieldName: string;
begin
  Result := ParseRequestObject(ARequest, AResponse, RequestObject);
  if not Result then exit;
  FieldName := FirstUnknownField(RequestObject, Known);
  if FieldName = '' then exit;
  FreeAndNil(RequestObject);
  SendError(AResponse, 400, Format('"%s" is not a field of this request.' +
    ' Leave it out.', [WebUIOneLineStart(FieldName, 40)]), 'unknown_field');
  Result := false;
end;

procedure TWebUICoderFeature.HandleGet(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  AfterText: string;
  Reply: TJSONObject;
begin
  if not IsOn(AResponse) then exit;
  AfterText := ARequest.QueryFields.Values['after'];
  if AfterText = '' then AfterText := '0';
  if not IsDecimalDigits(AfterText, 15) then
  begin
    SendError(AResponse, 400, '"after" must be the number of an event. Leave' +
      ' it out to get every event.', 'after_invalid');
    exit;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'enabled', true]);
  try
    Reply.Add('folder', JSONString(FFolder));
    FSession.AddSnapshot(Reply, StrToInt64(AfterText));
  except
    Reply.Free;
    raise;
  end;
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUICoderFeature.HandleTask(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry;
  ModelNode, TaskNode: TJSONData;
  ModelId, Task: string;
begin
  if not IsOn(AResponse) or not ReadRequest(ARequest, AResponse,
    ['model', 'task'], RequestObject) then exit;
  ModelId := '';
  Task := '';
  try
    ModelNode := RequestObject.Find('model');
    if (ModelNode <> nil) and not (ModelNode is TJSONString) then
    begin
      SendError(AResponse, 400, '"model" must be the id of a chat model, as' +
        ' text. Leave it out to use the model in memory.', 'model_invalid');
      exit;
    end;
    if ModelNode <> nil then ModelId := ModelNode.AsString;
    TaskNode := RequestObject.Find('task');
    if TaskNode is TJSONString then Task := TaskNode.AsString;
  finally
    RequestObject.Free;
  end;
  if Trim(Task) = '' then
  begin
    SendError(AResponse, 400, 'The task is empty. Write what the coding agent' +
      ' has to do.', 'task_empty');
    exit;
  end;
  if not FindWebUIChatEntry(FCatalogue, Handler.JobSystem.CheckpointSlot,
    ModelId, AResponse, Entry) then exit;
  if not FSession.StartTask(Entry.Id, Entry.Name, Task) then
  begin
    SendError(AResponse, 409, csCoderBusyText, 'coder_busy');
    exit;
  end;
  SendJSON(AResponse, 200, TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'started', true, 'model', Entry.Id]));
end;

procedure TWebUICoderFeature.HandleApproval(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  IdNode, ApproveNode: TJSONData;
  Id: Int64;
  IsApproved: boolean;
begin
  if not IsOn(AResponse) or not ReadRequest(ARequest, AResponse,
    ['id', 'approve'], RequestObject) then exit;
  try
    IdNode := RequestObject.Find('id');
    ApproveNode := RequestObject.Find('approve');
    if not ((IdNode is TJSONIntegerNumber) or (IdNode is TJSONInt64Number)) or
      not (ApproveNode is TJSONBoolean) then
    begin
      SendError(AResponse, 400, 'Name the request and the answer:' +
        ' {"id": 1, "approve": true}.', 'approval_invalid');
      exit;
    end;
    Id := IdNode.AsInt64;
    IsApproved := ApproveNode.AsBoolean;
  finally
    RequestObject.Free;
  end;
  if not FSession.AnswerApproval(Id, IsApproved) then
  begin
    SendError(AResponse, 409, 'This request is no longer waiting for an answer.' +
      ' Look at the newest one.', 'approval_stale');
    exit;
  end;
  SendJSON(AResponse, 200, TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'id', Id, 'approved', IsApproved]));
end;

procedure TWebUICoderFeature.HandleUndo(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  IdNode: TJSONData;
  Id: Int64;
  HasDeleted: boolean;
  Reason: string;
begin
  if not IsOn(AResponse) or not ReadRequest(ARequest, AResponse,
    ['approval'], RequestObject) then exit;
  try
    IdNode := RequestObject.Find('approval');
    if not ((IdNode is TJSONIntegerNumber) or (IdNode is TJSONInt64Number)) then
    begin
      SendError(AResponse, 400, 'Name the save to undo: {"approval": 1}.',
        'undo_invalid');
      exit;
    end;
    Id := IdNode.AsInt64;
  finally
    RequestObject.Free;
  end;
  case FSession.Undo(Id, HasDeleted, Reason) of
    wurDone: SendJSON(AResponse, 200, TJSONObject.Create(['now_ms',
      WebUIUnixMs(), 'approval', Id, 'deleted', HasDeleted]));
    wurBusy: SendError(AResponse, 409, csCoderBusyText, 'coder_busy');
    wurGone: SendError(AResponse, 409, 'This save can no longer be undone. The' +
      ' program keeps only the newest saves of this conversation.', 'undo_gone');
    wurPathChanged: SendError(AResponse, 409, 'The path now leads to another' +
      ' place, so nothing was changed.', 'path_changed');
    wurFileChanged: SendError(AResponse, 409, 'The file changed after this save,' +
      ' so it was left as it is. Undo works only while the file still holds what' +
      ' the Coder wrote.', 'file_changed');
    wurFailed: SendError(AResponse, 500, Format('The file could not be put back' +
      ' (%s). Check the disk space and the folder''s rights, then try again.',
      [Reason]), 'undo_failed');
  end;
end;

procedure TWebUICoderFeature.HandleStop(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
begin
  if not IsOn(AResponse) or not ReadRequest(ARequest, AResponse, [],
    RequestObject) then exit;
  RequestObject.Free;
  SendJSON(AResponse, 200, TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'stopped', FSession.Stop()]));
end;

procedure TWebUICoderFeature.HandleNew(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
begin
  if not IsOn(AResponse) or not ReadRequest(ARequest, AResponse, [],
    RequestObject) then exit;
  RequestObject.Free;
  if not FSession.Clear() then
  begin
    SendError(AResponse, 409, csCoderBusyText, 'coder_busy');
    exit;
  end;
  SendJSON(AResponse, 200, TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'session', FSession.SessionId]));
end;

end.
