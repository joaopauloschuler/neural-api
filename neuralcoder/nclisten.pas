unit nclisten;

(*
nclisten: NeuralCoder without a user: it waits for messages of other agents, works
on them and waits again. The behaviour is the one of "bpsa listen" in bp_cli.py
and bp_messages.py of beyond-python-smolagents (bpsa).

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

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, ncbackend, ncagent, ncmessages;

type
  // New messages of one check of one folder.
  TNCMessageBatch = record
    FolderPos: integer;
    Messages: TNCAgentMessages;
    ReadIds: TNCReadIds;  // of the reader once these messages are read
    ResetCount: integer;  // the checks with a reset before this one
  end;
  TNCMessageBatches = array of TNCMessageBatch;

  TNCPendingReset = record
    FolderPos: integer;
    Reset: TNCAgentMessage;
    ReadIds: TNCReadIds;    // once the reset is done
    ResetCount: integer;    // batches with a lower one came before this reset
    DiscardedCount: integer; // messages found with it that it makes obsolete
  end;
  TNCPendingResets = array of TNCPendingReset;

  // Checks the message folders in a thread of its own. The other methods are for
  // the thread that runs the agent. A reset requests a stop of the agent loop.
  // Coded by Claude (AI).
  TNCMessagePoller = class(TThread)
  private
    FAgentLoop: TNCAgentLoop;
    FSettings: TNCMessageSettings;
    FEndEvent: TSimpleEvent;
    FLock: TCriticalSection; // guards the next four
    FQueued: TNCMessageBatches;
    FPendingResets: TNCPendingResets;
    FNotices: string;
    FProblems: array of string; // why the last check of each folder failed
    FQueuedIds: array of TNCReadIds; // up to which the thread has queued
    FWasListed: array of boolean;
    FResetCount: integer;
    procedure AddNotice(const Notice: string);
    procedure CheckFolder(FolderPos: integer);
    // Never lowers an id: a ncmsg command of the model may have read further.
    procedure SaveIds(FolderPos: integer; const ReadIds: TNCReadIds);
    function LoadIds(FolderPos: integer): TNCReadIds;
  protected
    procedure Execute(); override;
  public
    constructor Create(const Settings: TNCMessageSettings; AgentLoop: TNCAgentLoop);
    destructor Destroy(); override;
    // False while a reset is pending: it may discard what is queued.
    function HasMessages(): boolean;
    function HasPendingReset(): boolean;
    // Takes the queue, without what ncmsg has printed meanwhile. RecordAsRead
    // follows when the model has the messages.
    function TakeQueued(): TNCMessageBatches;
    procedure RecordAsRead(const Batches: TNCMessageBatches);
    // For after the conversation was cleared. Discards the messages before the
    // resets and records them as read; DiscardedCount is their number.
    function TakePendingResets(out DiscardedCount: integer): TNCPendingResets;
    // Lines on checks and saves that failed.
    function TakeNotices(): string;
  end;

  // Writes the status file of a listener in each of its folders.
  // Coded by Claude (AI).
  TNCListenerStatus = class(TObject)
  private
    FSettings: TNCMessageSettings;
    FOnText: TNCTextEvent;
    FState: string;
    FRunNumber: integer;
    FShownProblems: string;
    FCompletedRuns: integer;
    FInputTokens, FOutputTokens: Int64;
    function UsedTokens(): Int64;
  public
    constructor Create(const Settings: TNCMessageSettings; OnText: TNCTextEvent);
    // Writes nothing when neither the state nor the run changed.
    procedure Enter(const State: string; RunNumber: integer = 0;
      const Detail: string = '');
    procedure AddRun(InputTokens, OutputTokens: Int64);
    // Input and output of all runs, as the backend reported them.
    property Tokens: Int64 read UsedTokens;
  end;

  // Coded by Claude (AI).
  TNCListener = class(TObject)
  private
    FAgentLoop: TNCAgentLoop;
    FSettings: TNCMessageSettings;
    FStatus: TNCListenerStatus;
    FOnText, FOnModelText: TNCTextEvent;
    FPoller: TNCMessagePoller;
    FInstructions: string;
    FEndReason: string;     // set before FIsEnding
    FIsEnding, FIsRunning, FIsInterrupted: boolean;
    FIsNewConversation, FIsAfterReset: boolean;
    FRunNumber: integer;
    FActivity: string;
    FMaxTokens: Int64;
    FHasWarnedOfBudget: boolean;
    FTaken: TNCMessageBatches; // until the model has them
    procedure PrintLine(const Line: string);
    procedure PrintNotices();
    // The text of Batches for the model, which is shown too; '' without messages.
    function DeliveredText(const Batches: TNCMessageBatches): string;
    // The model gets the taken messages now.
    procedure RecordTaken();
    function TakeArrivedText(): string;
    // Tells the agent after a reset which members it had started.
    function LiveMembersNote(): string;
    procedure ClearConversation();
    procedure RunTask(const Task: string);
    // Between two runs: warns near MaxTokens and ends the listener from there on.
    procedure CheckBudget();
    function HasSpentBudget(): boolean;
    procedure RunQueued();
    procedure Finish();
  public
    // The objects stay owned by the caller.
    constructor Create(AgentLoop: TNCAgentLoop; Status: TNCListenerStatus;
      OnText, OnModelText: TNCTextEvent);
    // Works until RequestEnd, then stops the members of this agent.
    procedure Run();
    // These two only set flags: a signal handler may call them. Interrupt ends the
    // task in progress or, without one, the listener.
    procedure RequestEnd(const Reason: string);
    procedure Interrupt();
    // Given to the model with the first task of each conversation.
    property Instructions: string read FInstructions write FInstructions;
    // For all runs together, also over resets; 0: no limit.
    property MaxTokens: Int64 read FMaxTokens write FMaxTokens;
    // Whether MaxTokens ended the listener.
    property IsBudgetSpent: boolean read HasSpentBudget;
  end;

const
  csMaxSessionTokensVariable = 'NEURALCODER_MAX_SESSION_TOKENS';
  csListenerNeedsMessages = 'NeuralCoder listen needs ' + csAgentNameVariable +
    ' and ' + csMessageFoldersVariable + ': messages of other agents are its only' +
    ' input.';

// The name, the folders and the limits on one line.
function MessageSettingsText(const Settings: TNCMessageSettings): string;
// The value of csMaxSessionTokensVariable, 0 for no limit. Warning: '' or that the
// value is ignored.
function MaxSessionTokens(out Warning: string): Int64;
{$IFDEF UNIX}
// SIGTERM ends Listener and SIGINT interrupts it; nil gives the signals back.
procedure CatchListenerSignals(Listener: TNCListener);
{$ENDIF}

implementation

uses
  {$IFDEF UNIX}BaseUnix, ctypes,{$ENDIF}
  StrUtils, nccommand, ncconversation, ncmembers, ncmemberstart, ncprompt, ncrepl,
  nctext;

const
  csTaskHeading =
    'You run without a user: nobody reads your final answer and nobody can be asked a' +
    ' question. Send every reply and every result with ncmsg send before you finish.' +
    #10#10;
  csMessagesHeading = 'Messages from other agents follow. The user did not write' +
    ' them.'#10;
  csNotDeliveredAgain = 'its messages are not delivered again.';
  csSessionBudget = 'its session budget';
  csBudgetWarningFraction = 0.8;
  csIdleMilliseconds = 100;
  csMaxShownMessageBytes = 2000;

function MessageSettingsText(const Settings: TNCMessageSettings): string;
var
  Folder: TNCMessageFolder;
  Folders: string;
begin
  Folders := '';
  for Folder in Settings.Folders do
    Folders := Folders + IfThen(Folders <> '', ', ') + Folder.FolderLabel + ' (' +
      Folder.Path + ')';
  Result := Format('agent %s, folders %s, checked every %s s, may start %d agents',
    [Settings.AgentName, Folders, FloatToStrF(Settings.PollSeconds, ffGeneral, 6, 0),
    Settings.MaxGroupMembers]);
end;

function MaxSessionTokens(out Warning: string): Int64;
var
  Setting: string;
begin
  Warning := '';
  Setting := Trim(GetEnvironmentVariable(csMaxSessionTokensVariable));
  if (Setting = '') or TryStrToInt64(Setting, Result) and (Result >= 0) then
  begin
    if Setting = '' then Result := 0;
    exit;
  end;
  Result := 0;
  Warning := csMaxSessionTokensVariable + ' is ignored: it is no whole number, 0 or more';
end;

{ TNCMessagePoller }

constructor TNCMessagePoller.Create(const Settings: TNCMessageSettings;
  AgentLoop: TNCAgentLoop);
begin
  inherited Create({CreateSuspended=}true);
  FSettings := Settings;
  FAgentLoop := AgentLoop;
  FEndEvent := TSimpleEvent.Create();
  FLock := TCriticalSection.Create();
  SetLength(FProblems, Length(Settings.Folders));
  SetLength(FQueuedIds, Length(Settings.Folders));
  SetLength(FWasListed, Length(Settings.Folders));
  Start();
end;

destructor TNCMessagePoller.Destroy();
begin
  Terminate();
  FEndEvent.SetEvent();
  WaitFor();
  FEndEvent.Free;
  FLock.Free;
  inherited Destroy();
end;

procedure TNCMessagePoller.Execute();
const
  csMaxPauseSeconds = 86400;
var
  FolderPos: integer;
  PauseSeconds: double;
begin
  PauseSeconds := FSettings.PollSeconds;
  if PauseSeconds > csMaxPauseSeconds then PauseSeconds := csMaxPauseSeconds;
  while not Terminated do
  begin
    for FolderPos := 0 to High(FSettings.Folders) do
    try
      CheckFolder(FolderPos);
      FProblems[FolderPos] := '';
    except
      on E: Exception do
      begin
        if FProblems[FolderPos] <> E.Message then
          AddNotice('Message folder ' + FSettings.Folders[FolderPos].FolderLabel +
            ' could not be checked: ' + E.Message);
        FProblems[FolderPos] := E.Message;
      end;
    end;
    FEndEvent.WaitFor(Trunc(PauseSeconds * 1000) + 1);
  end;
end;

procedure TNCMessagePoller.AddNotice(const Notice: string);
begin
  FLock.Acquire();
  try
    FNotices := FNotices + VisibleLine(Notice) + #10;
  finally
    FLock.Release();
  end;
end;

function TNCMessagePoller.TakeNotices(): string;
begin
  FLock.Acquire();
  try
    Result := FNotices;
    FNotices := '';
  finally
    FLock.Release();
  end;
end;

function TNCMessagePoller.LoadIds(FolderPos: integer): TNCReadIds;
var
  Warning: string;
begin
  Result := LoadReadIds(FSettings.Folders[FolderPos].Path, FSettings.AgentName, Warning);
  if (Warning <> '') and not FWasListed[FolderPos] then AddNotice(Warning);
end;

procedure TNCMessagePoller.SaveIds(FolderPos: integer; const ReadIds: TNCReadIds);
var
  Ids: TNCReadIds;
begin
  try
    Ids := LoadIds(FolderPos);
    RaiseReadIds(Ids, ReadIds);
    SaveReadIds(FSettings.Folders[FolderPos].Path, FSettings.AgentName, Ids);
  except
    on E: Exception do
      AddNotice(Format('Message folder %s: could not record the delivered messages as' +
        ' read (%s); a restarted agent receives them again.',
        [FSettings.Folders[FolderPos].FolderLabel, E.Message]));
  end;
end;

procedure TNCMessagePoller.CheckFolder(FolderPos: integer);
var
  Batch: TNCMessageBatch;
  Pending: TNCPendingReset;
  NewResets: TNCPendingResets;
  Messages, Resets: TNCAgentMessages;
  Message, Reset: TNCAgentMessage;
  PreviousIds, ResetIds: TNCReadIds;
  WasListed, HasNewIds, HasOldResetsOnly: boolean;
begin
  WasListed := FWasListed[FolderPos];
  if WasListed then PreviousIds := FQueuedIds[FolderPos]
  else PreviousIds := LoadIds(FolderPos);
  Batch := Default(TNCMessageBatch);
  Batch.FolderPos := FolderPos;
  Batch.ReadIds := Copy(PreviousIds);
  HasNewIds := ReadNewMessages(FSettings.Folders[FolderPos].Path, FSettings.AgentName,
    Batch.ReadIds, Messages, Resets);
  FQueuedIds[FolderPos] := Batch.ReadIds;
  FWasListed[FolderPos] := true;
  if not HasNewIds then exit;
  NewResets := nil;
  // This process starts with a new conversation: it owes no reset to older requests.
  if WasListed and (Length(Resets) > 0) then
  begin
    ResetIds := nil;
    for Reset in Resets do SetReadId(ResetIds, Reset.Sender, Reset.Id);
    // Of the sender of a reset, only what follows the reset is for the new
    // conversation; the messages of the others are delivered rather than lost.
    for Message in Messages do
      if Message.Id > ReadIdOf(ResetIds, Message.Sender) then
        Insert(Message, Batch.Messages, Length(Batch.Messages));
    Inc(FResetCount);
    for Reset in Resets do
    begin
      Pending := Default(TNCPendingReset);
      Pending.FolderPos := FolderPos;
      Pending.Reset := Reset;
      Pending.ResetCount := FResetCount;
      Pending.ReadIds := PreviousIds;
      RaiseReadIds(Pending.ReadIds, ResetIds);
      if Length(NewResets) = 0 then
        Pending.DiscardedCount := Length(Messages) - Length(Batch.Messages);
      Insert(Pending, NewResets, Length(NewResets));
    end;
  end
  else Batch.Messages := Messages;
  Batch.ResetCount := FResetCount;
  HasOldResetsOnly := not WasListed and (Length(Resets) > 0) and
    (Length(Messages) = 0);
  FLock.Acquire();
  try
    for Pending in NewResets do
      Insert(Pending, FPendingResets, Length(FPendingResets));
    if Length(Batch.Messages) > 0 then Insert(Batch, FQueued, Length(FQueued));
    // Under the lock: later it could stop the first run after the reset.
    if Length(NewResets) > 0 then FAgentLoop.RequestStop();
  finally
    FLock.Release();
  end;
  // No message follows whose delivery would save their ids.
  if HasOldResetsOnly then SaveIds(FolderPos, Batch.ReadIds);
end;

function TNCMessagePoller.HasMessages(): boolean;
begin
  FLock.Acquire();
  try
    Result := (Length(FQueued) > 0) and (Length(FPendingResets) = 0);
  finally
    FLock.Release();
  end;
end;

function TNCMessagePoller.HasPendingReset(): boolean;
begin
  FLock.Acquire();
  try
    Result := Length(FPendingResets) > 0;
  finally
    FLock.Release();
  end;
end;

function TNCMessagePoller.TakeQueued(): TNCMessageBatches;
var
  BatchPos: integer;
  PrintedIds: TNCReadIds;
  Unread: TNCAgentMessages;
  Message: TNCAgentMessage;
begin
  Result := nil;
  FLock.Acquire();
  try
    if Length(FPendingResets) > 0 then exit;
    Result := FQueued;
    FQueued := nil;
  finally
    FLock.Release();
  end;
  for BatchPos := 0 to High(Result) do
  begin
    try
      PrintedIds := LoadIds(Result[BatchPos].FolderPos);
    except
      on E: Exception do PrintedIds := nil; // SaveIds tells about it
    end;
    Unread := nil;
    for Message in Result[BatchPos].Messages do
      if Message.Id > ReadIdOf(PrintedIds, Message.Sender) then
        Insert(Message, Unread, Length(Unread));
    Result[BatchPos].Messages := Unread;
  end;
end;

procedure TNCMessagePoller.RecordAsRead(const Batches: TNCMessageBatches);
var
  Batch: TNCMessageBatch;
begin
  for Batch in Batches do SaveIds(Batch.FolderPos, Batch.ReadIds);
end;

function TNCMessagePoller.TakePendingResets(
  out DiscardedCount: integer): TNCPendingResets;
var
  ReadIds, ResetIds: array of TNCReadIds; // per folder
  HasChanged: array of boolean;
  Kept: TNCMessageBatches;
  KeptMessages: TNCAgentMessages;
  Pending: TNCPendingReset;
  Batch: TNCMessageBatch;
  Message: TNCAgentMessage;
  FolderPos, BatchPos: integer;
begin
  DiscardedCount := 0;
  ReadIds := nil;
  ResetIds := nil;
  HasChanged := nil;
  Kept := nil;
  SetLength(ReadIds, Length(FSettings.Folders));
  SetLength(ResetIds, Length(FSettings.Folders));
  SetLength(HasChanged, Length(FSettings.Folders));
  FLock.Acquire();
  try
    Result := FPendingResets;
    FPendingResets := nil;
    if Length(Result) = 0 then exit;
    for Pending in Result do
    begin
      FolderPos := Pending.FolderPos;
      if Pending.Reset.Id > ReadIdOf(ResetIds[FolderPos], Pending.Reset.Sender) then
        SetReadId(ResetIds[FolderPos], Pending.Reset.Sender, Pending.Reset.Id);
      RaiseReadIds(ReadIds[FolderPos], Pending.ReadIds);
      HasChanged[FolderPos] := true;
      Inc(DiscardedCount, Pending.DiscardedCount);
    end;
    for Batch in FQueued do
    begin
      FolderPos := Batch.FolderPos;
      KeptMessages := nil;
      if Batch.ResetCount >= Result[0].ResetCount then
        for Message in Batch.Messages do
          if Message.Id > ReadIdOf(ResetIds[FolderPos], Message.Sender) then
            Insert(Message, KeptMessages, Length(KeptMessages));
      if Length(KeptMessages) < Length(Batch.Messages) then
        HasChanged[FolderPos] := true;
      Inc(DiscardedCount, Length(Batch.Messages) - Length(KeptMessages));
      RaiseReadIds(ReadIds[FolderPos], Batch.ReadIds);
      if Length(KeptMessages) = 0 then continue;
      Insert(Batch, Kept, Length(Kept));
      Kept[High(Kept)].Messages := KeptMessages;
    end;
    // A restarted agent has to receive the kept messages.
    for Batch in Kept do
      for Message in Batch.Messages do
        if ReadIdOf(ReadIds[Batch.FolderPos], Message.Sender) >= Message.Id then
          SetReadId(ReadIds[Batch.FolderPos], Message.Sender, Message.Id - 1);
    for BatchPos := 0 to High(Kept) do
      RaiseReadIds(Kept[BatchPos].ReadIds, ReadIds[Kept[BatchPos].FolderPos]);
    FQueued := Kept;
  finally
    FLock.Release();
  end;
  for FolderPos := 0 to High(ReadIds) do
    if HasChanged[FolderPos] then SaveIds(FolderPos, ReadIds[FolderPos]);
end;

{ TNCListenerStatus }

constructor TNCListenerStatus.Create(const Settings: TNCMessageSettings;
  OnText: TNCTextEvent);
begin
  inherited Create();
  FSettings := Settings;
  FOnText := OnText;
end;

procedure TNCListenerStatus.Enter(const State: string; RunNumber: integer;
  const Detail: string);
var
  Folder: TNCMessageFolder;
  Problem: string;
begin
  if (State = FState) and (RunNumber = FRunNumber) then exit;
  FState := State;
  FRunNumber := RunNumber;
  for Folder in FSettings.Folders do
  try
    SaveAgentStatus(Folder, FSettings.AgentName, State, Detail, RunNumber,
      FCompletedRuns, FInputTokens, FOutputTokens);
  except
    on E: Exception do
    begin
      Problem := VisibleLine(Format('Message folder %s: the status file could not be' +
        ' written (%s); ncmsg status shows the state of this agent as unknown.',
        [Folder.FolderLabel, E.Message])) + #10;
      if Pos(Problem, FShownProblems) > 0 then continue;
      FShownProblems := FShownProblems + Problem;
      FOnText(Problem);
    end;
  end;
end;

procedure TNCListenerStatus.AddRun(InputTokens, OutputTokens: Int64);
begin
  Inc(FCompletedRuns);
  Inc(FInputTokens, InputTokens);
  Inc(FOutputTokens, OutputTokens);
end;

function TNCListenerStatus.UsedTokens(): Int64;
begin
  Result := FInputTokens + FOutputTokens;
end;

{ TNCListener }

constructor TNCListener.Create(AgentLoop: TNCAgentLoop; Status: TNCListenerStatus;
  OnText, OnModelText: TNCTextEvent);
begin
  inherited Create();
  FAgentLoop := AgentLoop;
  FSettings := AgentLoop.MessageSettings;
  FStatus := Status;
  FOnText := OnText;
  FOnModelText := OnModelText;
  FIsNewConversation := true;
end;

procedure TNCListener.RequestEnd(const Reason: string);
begin
  if FIsEnding then exit;
  FEndReason := Reason;
  FIsEnding := true;
  FAgentLoop.RequestStop();
end;

procedure TNCListener.Interrupt();
begin
  if FIsRunning then
  begin
    FIsInterrupted := true;
    FAgentLoop.RequestStop();
  end
  else RequestEnd('SIGINT');
end;

procedure TNCListener.PrintLine(const Line: string);
begin
  FOnText(VisibleLine(Line) + #10);
end;

procedure TNCListener.PrintNotices();
var
  Notices: string;
begin
  Notices := FPoller.TakeNotices();
  if Notices <> '' then FOnText(Notices);
end;

function TNCListener.DeliveredText(const Batches: TNCMessageBatches): string;
var
  Batch: TNCMessageBatch;
begin
  Result := '';
  for Batch in Batches do
    Result := Result + MessagesText(Batch.Messages,
      FSettings.Folders[Batch.FolderPos].FolderLabel);
  if Result = '' then exit;
  Result := csMessagesHeading + Result;
  FOnText('Delivered to the agent:'#10 + TrimRight(CutHeadAndTail(Result,
    csMaxShownMessageBytes, 'the messages')) + #10);
end;

procedure TNCListener.RecordTaken();
begin
  FPoller.RecordAsRead(FTaken);
  FTaken := nil;
end;

function TNCListener.TakeArrivedText(): string;
var
  Arrived: TNCMessageBatches;
begin
  PrintNotices();
  Arrived := FPoller.TakeQueued();
  Result := DeliveredText(Arrived);
  FTaken := Concat(FTaken, Arrived);
end;

function TNCListener.LiveMembersNote(): string;
var
  Members: TNCMemberRecords;
  Member: TNCMemberRecord;
  Problems: string;
begin
  Members := LiveMembers(OwnMembers(FSettings.Folders, FSettings.AgentName, Problems));
  if Problems <> '' then FOnText(Problems);
  Result := '';
  for Member in Members do
    Result := Result + IfThen(Result <> '', ', ') + Member.Name + ' (folder ' +
      ExtractFileName(Member.RecordFolder) + ')';
  if Result <> '' then
    Result := 'Before your context was reset you started these agents, and they still' +
      ' run: ' + Result + '. They kept their own context and know nothing of your' +
      ' reset; stop those you no longer need with ncmsg stop.'#10#10;
end;

procedure TNCListener.ClearConversation();
var
  Resets: TNCPendingResets;
  Pending: TNCPendingReset;
  DiscardedCount: integer;
  Discarded, Line, Folder: string;
begin
  FActivity := 'during a reset';
  FStatus.Enter('resetting');
  FAgentLoop.RestoreConversation(Default(TNCConversation));
  FIsNewConversation := true;
  FIsAfterReset := true;
  Resets := FPoller.TakePendingResets(DiscardedCount);
  Discarded := Format('%d unread message%s discarded', [DiscardedCount,
    IfThen(DiscardedCount <> 1, 's')]);
  if Length(Resets) > 1 then
    Discarded := Discarded + Format(' in total for the %d reset requests served by' +
      ' this one replacement', [Length(Resets)]);
  for Pending in Resets do
  begin
    Folder := FSettings.Folders[Pending.FolderPos].Path;
    Line := Format('Reset %d from %s in folder %s: conversation cleared, %s',
      [Pending.Reset.Id, Pending.Reset.Sender,
      FSettings.Folders[Pending.FolderPos].FolderLabel, Discarded]);
    try
      Line := Line + ', confirmed with ' + SendMessage(Folder, FSettings.AgentName,
        Pending.Reset.Sender, Format('Reset done: agent %s cleared its conversation on' +
        ' reset %d from %s (%s). Its next task starts in a fresh context.',
        [FSettings.AgentName, Pending.Reset.Id, Pending.Reset.Sender, Discarded]));
    except
      on E: Exception do
        Line := Line + '; the confirmation could not be sent (' + E.Message + ')';
    end;
    PrintLine(Line + '. Waiting for messages.');
  end;
end;

procedure TNCListener.RunTask(const Task: string);
var
  TurnResult: TNCTurnResult;
  Failure, RunName, CachedText: string;
  StartTime: QWord;
begin
  RunName := 'Run ' + IntToStr(FRunNumber);
  Failure := '';
  TurnResult := ntrStopped;
  StartTime := GetTickCount64();
  FIsInterrupted := false;
  FIsRunning := true;
  try
    TurnResult := FAgentLoop.RunTurn(Task);
  except
    on E: Exception do Failure := E.Message;
  end;
  FIsRunning := false;
  FOnText(#10);
  if FIsEnding and (TurnResult = ntrStopped) then
  begin
    // Without a request to the model the messages stay unread.
    if (Length(FTaken) > 0) and (FAgentLoop.TurnSteps <= 1) then
      FActivity := 'before ' + LowerCase(RunName);
    exit;
  end;
  RecordTaken();
  if Failure <> '' then
    PrintLine(RunName + ' failed: ' + Failure + '; ' + csNotDeliveredAgain +
      ' Waiting for messages.')
  else
  case TurnResult of
    ntrAnswered:
    begin
      FOnText('Final answer:'#10);
      FOnModelText(FAgentLoop.FinalAnswer);
      FOnText(#10);
    end;
    ntrStepLimit:
      if FAgentLoop.EndedOnSameReply then
      begin
        FOnText('Final answer:'#10);
        PrintLine(TurnProblem(FAgentLoop, TurnResult));
      end
      else PrintLine(Format('%s reached the limit of %d steps without' +
      ' finishing; %s Waiting for messages.', [RunName, FAgentLoop.MaxSteps,
      csNotDeliveredAgain]));
    ntrStopped:
      if FIsInterrupted then
        PrintLine(RunName + ' interrupted by SIGINT; ' + csNotDeliveredAgain +
          ' Waiting for messages.')
      else PrintLine(RunName + ' ended by a reset request; ' + csNotDeliveredAgain);
  else PrintLine(RunName + ' failed: ' + TurnProblem(FAgentLoop, TurnResult) +
    '; ' + csNotDeliveredAgain + ' Waiting for messages.');
  end;
  FStatus.AddRun(FAgentLoop.TurnInputTokens, FAgentLoop.TurnOutputTokens);
  CachedText := '';
  if FAgentLoop.TurnCachedTokens > 0 then
    CachedText := Format(' (%d of them cached)', [FAgentLoop.TurnCachedTokens]);
  PrintLine(Format('%s: %d steps, %.1f s, %d input tokens%s, %d output tokens', [RunName,
    FAgentLoop.TurnSteps, (GetTickCount64() - StartTime) / 1000,
    FAgentLoop.TurnInputTokens, CachedText, FAgentLoop.TurnOutputTokens]));
end;

function TNCListener.HasSpentBudget(): boolean;
begin
  Result := FEndReason = csSessionBudget;
end;

procedure TNCListener.CheckBudget();
var
  Usage: string;
begin
  if FIsEnding or (FMaxTokens <= 0) or
    (FStatus.Tokens < FMaxTokens * csBudgetWarningFraction) then exit;
  Usage := Format('Session tokens: %.0n of %.0n (%d%%)', [FStatus.Tokens * 1.0,
    FMaxTokens * 1.0, Trunc(100.0 * FStatus.Tokens / FMaxTokens)]);
  if FStatus.Tokens >= FMaxTokens then
  begin
    PrintLine('Session budget exceeded: ' + Usage + '. The listener ends; messages' +
      ' that arrive from now on stay unread.');
    FActivity := 'after run ' + IntToStr(FRunNumber);
    RequestEnd(csSessionBudget);
  end
  else if not FHasWarnedOfBudget then
  begin
    PrintLine('Session budget warning: ' + Usage);
    FHasWarnedOfBudget := true;
  end;
end;

procedure TNCListener.RunQueued();
var
  Task: string;
begin
  FTaken := FPoller.TakeQueued();
  Task := DeliveredText(FTaken);
  if Task = '' then
  begin
    RecordTaken();
    exit;
  end;
  Inc(FRunNumber);
  FActivity := 'during run ' + IntToStr(FRunNumber);
  if FIsAfterReset then Task := LiveMembersNote() + Task;
  Task := csTaskHeading + Task;
  if FIsNewConversation then Task := PrependInstructions(Task, FInstructions);
  FIsNewConversation := false;
  FIsAfterReset := false;
  FStatus.Enter('busy', FRunNumber);
  RunTask(Task);
  CheckBudget();
end;

procedure TNCListener.Finish();
var
  Line: string;
begin
  FreeAndNil(FPoller);
  FAgentLoop.OnTakeArrivedText := nil;
  FAgentLoop.OnReplyRequest := nil;
  if FEndReason = '' then FEndReason := 'an error';
  Line := '';
  try
    Line := StopOwnMembers(FSettings);
  except
    on E: Exception do PrintLine('Could not stop the agents started by ' +
      FSettings.AgentName + ': ' + E.Message);
  end;
  if Line <> '' then FOnText(Line);
  FStatus.Enter('ended', 0, 'stopped by ' + FEndReason + ' ' + FActivity);
  Line := 'Listener stopped by ' + FEndReason + ' ' + FActivity;
  if AnsiStartsStr('during run', FActivity) then
    Line := Line + '; the messages of that run are not delivered again' +
      IfThen(Length(FTaken) > 0, ', except the last ones, which the model did not get');
  PrintLine(Line + '.');
end;

procedure TNCListener.Run();
begin
  FActivity := 'while waiting for messages';
  PrintLine(csListenerReadyPrefix + MessageSettingsText(FSettings) + '.');
  FAgentLoop.OnTakeArrivedText := @TakeArrivedText;
  FAgentLoop.OnReplyRequest := @RecordTaken;
  FPoller := TNCMessagePoller.Create(FSettings, FAgentLoop);
  try
    repeat
      // Before the two checks: a request that comes later stops the next turn.
      FAgentLoop.ClearStopRequest();
      if FIsEnding then break;
      PrintNotices();
      if FPoller.HasPendingReset() then
      begin
        ClearConversation();
        continue;
      end;
      FActivity := 'while waiting for messages';
      FStatus.Enter('idle');
      if FPoller.HasMessages() then RunQueued()
      else Sleep(csIdleMilliseconds);
    until false;
  finally
    Finish();
  end;
end;

{$IFDEF UNIX}
var
  SignalledListener: TNCListener = nil;

procedure HandleListenerSignal(Signal: cint); cdecl;
begin
  if SignalledListener = nil then exit;
  if Signal = SIGTERM then SignalledListener.RequestEnd('SIGTERM')
  else SignalledListener.Interrupt();
end;

procedure CatchListenerSignals(Listener: TNCListener);
begin
  SignalledListener := Listener;
  if Listener = nil then
  begin
    FpSignal(SIGTERM, SignalHandler(SIG_DFL));
    FpSignal(SIGINT, SignalHandler(SIG_DFL));
    exit;
  end;
  FpSignal(SIGTERM, @HandleListenerSignal);
  // A shell starts a background job with SIGINT ignored; it stays ignored.
  if Pointer(ReplaceSignalHandler(SIGINT, @HandleListenerSignal)) = Pointer(SIG_IGN) then
    FpSignal(SIGINT, SignalHandler(SIG_IGN));
end;
{$ENDIF}

end.
