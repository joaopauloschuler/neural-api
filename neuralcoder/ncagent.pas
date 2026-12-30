unit ncagent;

(*
ncagent: the agent loop: model reply, file tags, shell commands, their output,
next reply.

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
  nctags, ncbackend, nccommand, ncoutput, ncapproval, nctools, ncconversation,
  ncmessages;

const
  csDefaultMaxSteps = 50;
  csMaxSameReplies = 3; // in a row and without a tag; then the turn ends
  csMaxEditedBytes = 64 * 1024 * 1024; // of a file that <replaceinfile> changes
  csMaxKeptOldBytes = 4 * 1024 * 1024; // of a file that KeepsOldContent keeps

type
  TNCTurnResult = (
    ntrAnswered,      // FinalAnswer holds the answer
    ntrStepLimit,     // MaxSteps replies without a final answer, or fewer when
                      // EndedOnSameReply
    ntrNotApproved,   // the user rejected a block; the model is not told
    ntrContextFull,   // the conversation no longer fits the context length
    ntrStopped        // RequestStop; the next task tells the model
  );

  TNCWriteResult = (
    nwrDone,
    nwrFailed,
    nwrNotAttempted,  // a write before it failed
    nwrNotApproved,
    nwrStopped        // the turn was stopped before the write
  );

  TNCAgentEventKind = (
    nakReplyText,     // Text: the next piece of the reply, tags included
    nakCommands,      // Text: a command block, before it is asked for and run; one
                      // with a CommandsProblem gets its nakCommandOutput at once
    nakFileOutcome,   // one file tag: File...
    nakCommandOutput, // CommandResult
    nakReduction,     // Reduction; Text: the line that tells the user
    nakFinalAnswer,   // Text: the answer
    nakTurnEnd        // TurnResult; not sent when RunTurn raises an exception
  );

  // Why an event has no OldContent.
  TNCUndoProblem = (nupNone, nupTooLarge, nupUnreadable);

  TNCReductionStage = (
    nrsShortened,     // long outputs and file bodies were cut to head and tail, or
                      // the steps left out; the text of the event says which
    nrsSummarized,    // one summary took the place of the steps
    nrsFailed         // no summary: the conversation is unchanged
  );

  TNCReduction = record
    Stage: TNCReductionStage;
    StepCount: integer; // the steps shortened or summarised
    TokensBefore, TokensAfter: integer;
  end;

  // The fields without a note of a kind above are empty in its events. No text
  // is marked or shortened for display.
  TNCAgentEvent = record
    Kind: TNCAgentEventKind;
    Step: integer;              // which reply of the turn, from 1
    Text: string;
    FileTagKind: TNCFileTagKind;
    FileName: string;           // as the model wrote it
    WriteTarget: string;        // the resolved path; '' when it was not resolved
    WriteResult: TNCWriteResult;
    WriteError: string;         // the reason of nwrFailed
    FileSize: Int64;            // of the whole file after nwrDone
    // The next four after nwrDone with KeepsOldContent; HadFile, OldContent and
    // NewDigest only without an UndoProblem.
    UndoProblem: TNCUndoProblem;
    HadFile: boolean;           // false: the write created the file
    OldContent: string;         // the bytes before the write
    NewDigest: string;          // the ContentDigest of the whole file after it
    CommandResult: TNCCommandResult;
    Pictures: TNCPictures;      // that go to the model with CommandResult; no bytes
    TurnResult: TNCTurnResult;
    Reduction: TNCReduction;
  end;
  TNCAgentEventHandler = procedure(const Event: TNCAgentEvent) of object;

  // Text for the model that arrived meanwhile, '' for none.
  TNCArrivedTextSource = function(): string of object;
  TNCReplyRequestEvent = procedure() of object;

  // The lines behind LastLine of a file moved by AddedLines.
  TNCLineShift = record
    WriteTarget: string;
    LastLine, AddedLines: integer;
  end;

  // Runs tasks on a backend, keeping one conversation.
  // Coded by Claude (AI).
  TNCAgentLoop = class(TObject)
  private
    FBackend: TNCBackend;
    FApproval: TNCApproval;
    FOnText: TNCTextEvent;
    FOnEvent: TNCAgentEventHandler;
    FOnTakeArrivedText: TNCArrivedTextSource;
    FOnReplyRequest: TNCReplyRequestEvent;
    FExtraInstructions, FWorkingDirectory, FProgramNotes: string;
    FTools: TNCTools;
    FMessageSettings: TNCMessageSettings;
    FStopFlag: longint; // 1 after RequestStop
    FKeepsOldContent: boolean;
    FStep: integer;
    FMessages: TNCMessages;
    FSteps: TNCStepMarks;
    FPendingReport: string; // what goes in front of the next task
    FTurnInputTokens, FTurnOutputTokens: Int64;
    FTurnCachedTokens, FTurnCacheWriteTokens: Int64;
    FMaxSteps: integer;
    FCommandTimeoutSeconds: integer;
    FOutputFiles: TNCOutputFiles;
    FFinalAnswer: string;
    FEndedOnSameReply: boolean;
    FLineShifts: array of TNCLineShift; // by the <replaceinfile> tags of this reply
    FNextReductionStep: integer; // StepCount from which ReduceIfNeeded acts again
    procedure UpdateSystemPrompt();
    procedure SetWorkingDirectory(const Directory: string);
    procedure SetCommandTimeoutSeconds(Seconds: integer);
    procedure SetTools(const Tools: TNCTools);
    procedure SetMessageSettings(const Settings: TNCMessageSettings);
    procedure MarkStep();
    procedure ClearTurnTokens();
    // Joins a user message to a user message before it: the chat templates of
    // Gemma, Mistral and Llama 2 refuse two in a row.
    procedure AddMessage(Role: TNCRole; const Content: string;
      const Pictures: TNCPictures = nil);
    procedure Print(const S: string);
    function NewEvent(Kind: TNCAgentEventKind; const Text: string = ''): TNCAgentEvent;
    procedure SendEvent(const Event: TNCAgentEvent);
    procedure TakeReplyText(const S: string);
    // Calls the model and adds up its tokens.
    function Generate(const Messages: TNCMessages;
      const StopStrings: array of string; OnText: TNCTextEvent): TNCReply;
    function GenerateReply(): TNCReply;
    // The tokens from which the conversation is reduced, 0 when unknown.
    function ReductionLimit(): integer;
    // csMinReducedBytes, or less for a short context.
    function MinReducedBytes(): integer;
    // Whether the next output may not fit any more.
    function IsAlmostFull(Tokens: integer): boolean;
    // Tells the user and the front end. Detail: the reason of nrsFailed, or what was
    // done to the steps for nrsShortened, '' when their texts were cut.
    procedure ReportReduction(Stage: TNCReductionStage; StepCount,
      TokensBefore: integer; const Detail: string = '');
    // The share of the recent steps in a conversation of Tokens.
    function KeptBytes(Tokens: integer): Int64;
    // Request for a summary of the old steps, cut when the context length needs it.
    function SummaryRequest(var Reduced: TNCConversation;
      FirstKept: integer): TNCMessages;
    // False when there are no old steps worth a summary.
    function SummarizeOldSteps(FirstKept: integer): boolean;
    // Leaves out the old steps without a summary, and all steps but the last one when
    // that is not enough.
    procedure LeaveOutSteps();
    // Before a reply above the limit: shortens the old steps, then summarises them
    // when that is not enough, then leaves them out when the context is almost full.
    // Else the conversation and its KV cache stay.
    procedure ReduceIfNeeded();
    // Above csMaxPictures, takes all but the last csKeptPictures out.
    procedure DropOldPictures();
    procedure AddArrivedText();
    // No request names an output file that is gone.
    procedure DropRemovedOutputs();
    // Asks for approval unless a stop was requested, before or meanwhile.
    function MayAct(const TagType, Content: string;
      const WriteTarget: string = ''; const Change: string = ''): boolean;
    // Where Line of the file, counted before the first <replaceinfile> of the reply, is
    // now. 0 stays 0.
    function LineNow(const WriteTarget: string; Line: integer): integer;
    // Fills the file fields of Event; returns the line about the file for the model.
    function WriteFile(const FileTag: TNCFileTag; var Event: TNCAgentEvent): string;
    // A reminder when Prose names a program as a tag, else ''. OnlyTools leaves the
    // programs on PATH out, whose names are also words and HTML tags.
    function TagReminder(const Prose: string; OnlyTools: boolean): string;
    function TakeSteps(const Task: string; const Pictures: TNCPictures): TNCTurnResult;
    // Report is what the model has to know of the stopped step.
    function StopTurn(const Report: string): TNCTurnResult;
  protected
    // Writes the <savetofile> tags, then the other ones, each group in the order of
    // the reply, asking for each, up to the first failure, rejection or stop. Report
    // holds the outcomes.
    function WriteFiles(const Files: TNCFileTags; out Report: string): TNCWriteResult;
    // Runs an approved block; returns the user message that reports it, and the
    // pictures that go with it.
    function RunCommands(const Commands: string; out Pictures: TNCPictures): string;
  public
    // Backend and Approval stay owned by the caller. OnText (may be nil) receives
    // the streamed replies and the command output as text to show.
    constructor Create(Backend: TNCBackend; Approval: TNCApproval;
      const ExtraInstructions: string; OnText: TNCTextEvent);
    // Removes the output files.
    destructor Destroy(); override;
    // Works on Task until the model gives its final answer, a limit is reached
    // or RequestStop is called. Pictures belong to Task.
    function RunTurn(const Task: string;
      const Pictures: TNCPictures = nil): TNCTurnResult;
    // Ends the running turn soon. Only sets a flag: it may be called from any
    // thread and from a signal handler. With no turn running it ends the next one.
    procedure RequestStop();
    // Drops a request. RunTurn does it at its end; a front end does it before it
    // hands over a task when a late request may have followed the last turn.
    procedure ClearStopRequest();
    function StopRequested(): boolean;
    // The methods below are for the time between turns.
    // Removes the last step: a reply with its outcome, or a task. False when
    // there is none.
    function UndoStep(out Removed: TNCMessage): boolean;
    function StepCount(): integer;
    // Tells the model Line with the next task, after what it does not know yet.
    procedure AddReport(const Line: string);
    // The system prompt stays the one of this loop. Default(TNCConversation)
    // starts a new conversation. The output files of the old one are removed.
    procedure RestoreConversation(const Conversation: TNCConversation);
    function Conversation(): TNCConversation;
    // Puts a summary in the place of all but the tasks and the recent steps, also
    // below the limit. False when there is too little to summarise. RequestStop ends it.
    function Compress(): boolean;
    // Tokens of the conversation as the backend counts them.
    function ContextTokens(): integer;
    // Tokens the model can hold, 0 when unknown.
    function ContextLength(): integer;
    // The same events as data, for a front end that does not show OnText. Called
    // in the thread of RunTurn.
    property OnEvent: TNCAgentEventHandler read FOnEvent write FOnEvent;
    // Whether nakFileOutcome holds what an undo of the write needs. Default: false.
    property KeepsOldContent: boolean read FKeepsOldContent write FKeepsOldContent;
    // Asked before each reply of a turn, in the thread of RunTurn. The text joins the
    // user message at the end of the conversation: the task, or the last outcome.
    property OnTakeArrivedText: TNCArrivedTextSource read FOnTakeArrivedText
      write FOnTakeArrivedText;
    // Called when the model is about to receive the conversation, with all the text
    // taken so far; a turn that is stopped before does not call it.
    property OnReplyRequest: TNCReplyRequestEvent read FOnReplyRequest
      write FOnReplyRequest;
    // Where commands run and relative file names start; the system prompt names
    // it. Default: the current directory at creation. Set it between turns.
    property WorkingDirectory: string read FWorkingDirectory
      write SetWorkingDirectory;
    // The tool programs the system prompt names, without ncshow when the backend takes
    // no pictures. Default: none, and no other program either. Set it between turns.
    property Tools: TNCTools read FTools write SetTools;
    // The name and the folders of this agent for messages, which the system prompt
    // then explains. Default: none. Set it between turns.
    property MessageSettings: TNCMessageSettings read FMessageSettings
      write SetMessageSettings;
    property Messages: TNCMessages read FMessages;
    property FinalAnswer: string read FFinalAnswer;
    // Whether the last turn ended because csMaxSameReplies replies were the same.
    property EndedOnSameReply: boolean read FEndedOnSameReply;
    // Of the last turn: its replies, and their tokens when the backend reports them.
    // The tokens include those of summaries; after Compress they are only those.
    property TurnSteps: integer read FStep;
    // TurnInputTokens is the whole input: with the tokens that the provider read from
    // its prompt cache and those that it wrote there.
    property TurnInputTokens: Int64 read FTurnInputTokens;
    property TurnCachedTokens: Int64 read FTurnCachedTokens;
    property TurnCacheWriteTokens: Int64 read FTurnCacheWriteTokens;
    property TurnOutputTokens: Int64 read FTurnOutputTokens;
    property MaxSteps: integer read FMaxSteps write FMaxSteps;
    // The system prompt names it. Set it between turns.
    property CommandTimeoutSeconds: integer read FCommandTimeoutSeconds
      write SetCommandTimeoutSeconds;
    // The bytes to which the output of commands is cut; see OutputLimit.
    function MaxOutputChars(): integer;
    // Keeps the whole outputs of the commands. Owned.
    property OutputFiles: TNCOutputFiles read FOutputFiles;
  end;

// The user message that reports a command run to the model.
function CommandReport(const Commands: string; const CommandResult: TNCCommandResult;
  TimeoutSeconds: integer): string;

implementation

uses
  SysUtils, StrUtils, Math, ncprompt, ncfiles, ncreplace, ncstartrequest;

function CommandReport(const Commands: string; const CommandResult: TNCCommandResult;
  TimeoutSeconds: integer): string;
begin
  if Trim(CommandResult.Output) = '' then Result := csNoOutputMessage
  else Result := 'Execution logs:' + LineEnding + TrimRight(CommandResult.Output);
  Result := Result + LineEnding;
  if CommandResult.Stopped then
    Result := Result + 'The commands were stopped by the user.'
  else if CommandResult.TimedOut then
    Result := Result + Format('The commands were stopped at the time limit of' +
      ' %d seconds.', [TimeoutSeconds])
  else
  begin
    Result := Result + 'Exit code: ' + IntToStr(CommandResult.ExitCode);
    {$IFDEF UNIX}
    // Only a 0 hides the failure of an earlier program.
    if (CommandResult.ExitCode = 0) and PipesOutput(Commands) then
      Result := Result + LineEnding + csPipeNote;
    {$ENDIF}
  end;
end;

{ TNCAgentLoop }

constructor TNCAgentLoop.Create(Backend: TNCBackend; Approval: TNCApproval;
  const ExtraInstructions: string; OnText: TNCTextEvent);
begin
  inherited Create();
  FBackend := Backend;
  FApproval := Approval;
  FOnText := OnText;
  FMaxSteps := csDefaultMaxSteps;
  FCommandTimeoutSeconds := csDefaultCommandTimeoutSeconds;
  FOutputFiles := TNCOutputFiles.Create();
  FExtraInstructions := ExtraInstructions;
  FWorkingDirectory := GetCurrentDir();
  AddMessage(nrSystem, NCSystemPrompt(FExtraInstructions, FWorkingDirectory,
    FCommandTimeoutSeconds));
end;

destructor TNCAgentLoop.Destroy();
begin
  FOutputFiles.Free;
  inherited Destroy();
end;

procedure TNCAgentLoop.UpdateSystemPrompt();
begin
  FMessages[0].Content := NCSystemPrompt(FExtraInstructions, FWorkingDirectory,
    FCommandTimeoutSeconds, FProgramNotes,
    MessageNotes(FMessageSettings, FCommandTimeoutSeconds));
end;

procedure TNCAgentLoop.SetWorkingDirectory(const Directory: string);
begin
  FWorkingDirectory := ExpandFileName(Directory);
  UpdateSystemPrompt();
end;

procedure TNCAgentLoop.SetCommandTimeoutSeconds(Seconds: integer);
begin
  FCommandTimeoutSeconds := Seconds;
  UpdateSystemPrompt();
end;

procedure TNCAgentLoop.SetTools(const Tools: TNCTools);
begin
  FTools := Tools;
  if not FBackend.TakesPictures() then FTools := WithoutTool(Tools, csShowToolName);
  FProgramNotes := ProgramNotes(FTools);
  UpdateSystemPrompt();
end;

procedure TNCAgentLoop.SetMessageSettings(const Settings: TNCMessageSettings);
begin
  FMessageSettings := Settings;
  UpdateSystemPrompt();
end;

procedure TNCAgentLoop.RequestStop();
begin
  InterlockedExchange(FStopFlag, 1);
end;

procedure TNCAgentLoop.ClearStopRequest();
begin
  InterlockedExchange(FStopFlag, 0);
end;

function TNCAgentLoop.StopRequested(): boolean;
begin
  Result := FStopFlag <> 0;
end;

procedure TNCAgentLoop.ClearTurnTokens();
begin
  FTurnInputTokens := 0;
  FTurnCachedTokens := 0;
  FTurnCacheWriteTokens := 0;
  FTurnOutputTokens := 0;
end;

procedure TNCAgentLoop.MarkStep();
var
  Mark: TNCStepMark;
begin
  Mark.MessageCount := Length(FMessages);
  Mark.LastLength := Length(FMessages[High(FMessages)].Content);
  Mark.PictureCount := Length(FMessages[High(FMessages)].Pictures);
  Mark.PendingReport := FPendingReport;
  SetLength(FSteps, StepCount() + 1);
  FSteps[StepCount() - 1] := Mark;
end;

function TNCAgentLoop.StepCount(): integer;
begin
  Result := Length(FSteps);
end;

procedure TNCAgentLoop.AddReport(const Line: string);
begin
  FPendingReport := FPendingReport + Line + LineEnding;
end;

function TNCAgentLoop.UndoStep(out Removed: TNCMessage): boolean;
var
  Mark: TNCStepMark;
begin
  Removed := NCMessage(nrUser, '');
  if StepCount() = 0 then exit(false);
  Mark := FSteps[StepCount() - 1];
  SetLength(FSteps, StepCount() - 1);
  if Mark.MessageCount < Length(FMessages) then
    Removed := FMessages[Mark.MessageCount]
  else Removed.Content :=
    Copy(FMessages[High(FMessages)].Content, Mark.LastLength + 1, MaxInt);
  FNextReductionStep := 0;
  SetLength(FMessages, Mark.MessageCount);
  if FMessages[High(FMessages)].Role = nrUser then
  begin
    SetLength(FMessages[High(FMessages)].Content, Mark.LastLength);
    SetLength(FMessages[High(FMessages)].Pictures, Mark.PictureCount);
  end;
  FPendingReport := Mark.PendingReport;
  Result := true;
end;

function TNCAgentLoop.Conversation(): TNCConversation;
begin
  Result.Messages := FMessages;
  Result.Steps := FSteps;
  Result.PendingReport := FPendingReport;
end;

procedure TNCAgentLoop.RestoreConversation(const Conversation: TNCConversation);
var
  SystemPrompt: TNCMessage;
begin
  SystemPrompt := FMessages[0];
  FOutputFiles.Clear();
  FMessages := Copy(Conversation.Messages);
  FSteps := Copy(Conversation.Steps);
  FPendingReport := Conversation.PendingReport;
  FNextReductionStep := 0;
  if Length(FMessages) = 0 then SetLength(FMessages, 1);
  FMessages[0] := SystemPrompt;
end;

procedure TNCAgentLoop.AddMessage(Role: TNCRole; const Content: string;
  const Pictures: TNCPictures);
begin
  if (Role = nrUser) and (FMessages[High(FMessages)].Role = nrUser) then
  begin
    FMessages[High(FMessages)].Content := FMessages[High(FMessages)].Content +
      LineEnding + LineEnding + Content;
    AddPictures(FMessages[High(FMessages)].Pictures, Pictures);
    exit;
  end;
  SetLength(FMessages, Length(FMessages) + 1);
  FMessages[High(FMessages)] := NCMessage(Role, Content);
  FMessages[High(FMessages)].Pictures := Pictures;
end;

procedure TNCAgentLoop.Print(const S: string);
begin
  if Assigned(FOnText) then FOnText(S);
end;

function TNCAgentLoop.NewEvent(Kind: TNCAgentEventKind;
  const Text: string): TNCAgentEvent;
begin
  Result := Default(TNCAgentEvent);
  Result.Kind := Kind;
  Result.Step := FStep;
  Result.Text := Text;
  Result.FileTagKind := Low(TNCFileTagKind);
end;

procedure TNCAgentLoop.SendEvent(const Event: TNCAgentEvent);
begin
  if Assigned(FOnEvent) then FOnEvent(Event);
end;

procedure TNCAgentLoop.TakeReplyText(const S: string);
begin
  Print(S);
  if S <> '' then SendEvent(NewEvent(nakReplyText, S));
end;

function TNCAgentLoop.Generate(const Messages: TNCMessages;
  const StopStrings: array of string; OnText: TNCTextEvent): TNCReply;
var
  PreviousStopCheck: TNCStopCheck;
begin
  PreviousStopCheck := FBackend.StopCheck;
  FBackend.StopCheck := @StopRequested;
  try
    Result := FBackend.Generate(Messages, StopStrings, OnText);
  finally
    FBackend.StopCheck := PreviousStopCheck;
    Inc(FTurnInputTokens, FBackend.InputTokens);
    Inc(FTurnCachedTokens, FBackend.CachedTokens);
    Inc(FTurnCacheWriteTokens, FBackend.CacheWriteTokens);
    Inc(FTurnOutputTokens, FBackend.OutputTokens);
  end;
end;

function TNCAgentLoop.GenerateReply(): TNCReply;
begin
  Result := Generate(FMessages, [csRunCodeClose, csFinalAnswerClose], @TakeReplyText);
end;

function TNCAgentLoop.ContextTokens(): integer;
begin
  Result := FBackend.CountTokens(FMessages);
end;

function TNCAgentLoop.ContextLength(): integer;
begin
  Result := FBackend.ContextLength();
end;

function TNCAgentLoop.MaxOutputChars(): integer;
begin
  Result := OutputLimit(ContextLength());
end;

function TNCAgentLoop.MinReducedBytes(): integer;
begin
  Result := csMinReducedBytes;
  if ContextLength() > 0 then Result := Min(Result,
    Trunc(ContextLength() * csMinReducedFraction * csBytesPerToken));
end;

function TNCAgentLoop.IsAlmostFull(Tokens: integer): boolean;
begin
  Result := ContextPercent(Tokens, ContextLength()) >= csContextAlertPercent;
end;

function TNCAgentLoop.ReductionLimit(): integer;
begin
  Result := Trunc(FBackend.ContextLength() * csContextFraction);
end;

procedure TNCAgentLoop.ReportReduction(Stage: TNCReductionStage; StepCount,
  TokensBefore: integer; const Detail: string);
var
  Event: TNCAgentEvent;
  Change, Steps: string;
begin
  Event := NewEvent(nakReduction);
  Event.Reduction.Stage := Stage;
  Event.Reduction.StepCount := StepCount;
  Event.Reduction.TokensBefore := TokensBefore;
  Event.Reduction.TokensAfter := ContextTokens();
  Steps := IntToStr(StepCount) + ' step';
  if StepCount <> 1 then Steps := Steps + 's';
  Change := Format('%s, %d -> %d tokens]', [Steps, TokensBefore,
    Event.Reduction.TokensAfter]);
  case Stage of
    nrsShortened: Event.Text := '[context: ' + IfThen(Detail <> '', Detail,
      'shortened the outputs and files of') + ' ' + Change;
    nrsSummarized: Event.Text := '[context: summarized ' + Change;
    nrsFailed: Event.Text := Format('[context: no summary of %s: %s]',
      [Steps, Detail]);
  end;
  Print(Event.Text + LineEnding);
  SendEvent(Event);
end;

function TNCAgentLoop.KeptBytes(Tokens: integer): Int64;
begin
  if (FBackend.ContextLength() = 0) or (Tokens = 0) then exit(High(Int64));
  Result := Trunc(FBackend.ContextLength() * csKeptFraction *
    MessageBytes(FMessages) / Tokens);
end;

function TNCAgentLoop.SummaryRequest(var Reduced: TNCConversation;
  FirstKept: integer): TNCMessages;
var
  OldSteps: string;
  OldStepCount, Tokens, MaxBytes: integer;

  procedure Build();
  begin
    Result[0] := NCMessage(nrUser, SummaryPrompt(FirstTask(Reduced), OldSteps));
    Tokens := FBackend.CountTokens(Result);
  end;

begin
  SetLength(Result, 1);
  OldSteps := OldStepsText(Reduced, FirstKept, OldStepCount);
  Build();
  if Tokens <= ReductionLimit() then exit;
  if ShortenSteps(Reduced, FirstKept, High(Int64), MinReducedBytes()) > 0 then
  begin
    OldSteps := OldStepsText(Reduced, FirstKept, OldStepCount);
    Build();
  end;
  if (ReductionLimit() = 0) or (Tokens <= ReductionLimit()) then exit;
  MaxBytes := Length(OldSteps) - Round((Tokens - ReductionLimit()) *
    (MessageBytes(Result) / Tokens));
  if MaxBytes < MinReducedBytes() then MaxBytes := MinReducedBytes();
  OldSteps := CutHeadAndTail(OldSteps, MaxBytes, 'the history');
  Build();
end;

function TNCAgentLoop.SummarizeOldSteps(FirstKept: integer): boolean;
var
  Reduced: TNCConversation;
  Request: TNCMessages;
  Reply: TNCReply;
  OldSteps, Summary, Failure: string;
  OldStepCount, TokensBefore: integer;
begin
  Reduced := Conversation();
  OldSteps := OldStepsText(Reduced, FirstKept, OldStepCount);
  if (OldStepCount = 0) or (Length(OldSteps) < MinReducedBytes()) then exit(false);
  Result := true;
  TokensBefore := ContextTokens();
  Request := SummaryRequest(Reduced, FirstKept);
  Summary := '';
  Failure := 'the reply holds none';
  FBackend.AvoidsReasoning := true;
  FBackend.IsSingleRequest := true;
  FBackend.MaxReplyTokens := Trunc(ContextLength() * csSummaryFraction);
  try
    try
      Reply := Generate(Request, [csSummaryTagClose], nil);
      if Reply.StopReason = nsrContextFull then
        Failure := 'the context length is too short for it'
      else Summary := SummaryFromReply(Reply.Text);
      if (AnswerStart(Reply.Text) = 0) or ((Trim(Reply.Text) <> '') and
        (Trim(Copy(Reply.Text, AnswerStart(Reply.Text), MaxInt)) = '')) then
        Failure := 'the reply holds only reasoning';
    except
      on E: ENCBackendError do Failure := E.Message;
    end;
  finally
    FBackend.AvoidsReasoning := false;
    FBackend.IsSingleRequest := false;
    FBackend.MaxReplyTokens := 0;
  end;
  if StopRequested() then
  begin
    Summary := '';
    Failure := 'stopped by the user';
  end
  else if Length(Summary) >= Length(OldSteps) then
  begin
    Summary := '';
    Failure := 'it is longer than the steps';
  end;
  if Summary = '' then
  begin
    ReportReduction(nrsFailed, OldStepCount, TokensBefore, Failure);
    exit;
  end;
  ReplaceOldSteps(Reduced, FirstKept, Summary);
  FMessages := Reduced.Messages;
  FSteps := Reduced.Steps;
  ReportReduction(nrsSummarized, OldStepCount, TokensBefore);
end;

procedure TNCAgentLoop.LeaveOutSteps();
type
  TAttempt = (atOldSteps, atAllButLastStep, atSummaryToo);
var
  Reduced, Best: TNCConversation;
  Attempt: TAttempt;
  TokensBefore, FewestTokens, Tokens, FirstKept, StepsLeftOut, OldStepCount: integer;
  Change: string;
begin
  TokensBefore := ContextTokens();
  FewestTokens := TokensBefore;
  StepsLeftOut := 0;
  Change := '';
  for Attempt := Low(TAttempt) to High(TAttempt) do
  begin
    Reduced := Conversation();
    if Attempt = atOldSteps then
      FirstKept := FirstKeptStep(Reduced, KeptBytes(TokensBefore))
    else FirstKept := FirstKeptStep(Reduced, 0);
    if FirstKept <= 1 then continue;
    OldStepsText(Reduced, FirstKept, OldStepCount);
    LeaveOutOldSteps(Reduced, FirstKept, {KeepsSummary=}Attempt <> atSummaryToo);
    Tokens := FBackend.CountTokens(Reduced.Messages);
    if Tokens >= FewestTokens then continue;
    FewestTokens := Tokens;
    StepsLeftOut := OldStepCount;
    Change := 'left out';
    if Attempt = atSummaryToo then Change := 'left out the earlier summary and';
    Best := Reduced;
    if not IsAlmostFull(Tokens) then break;
  end;
  if FewestTokens = TokensBefore then exit;
  FMessages := Best.Messages;
  FSteps := Best.Steps;
  ReportReduction(nrsShortened, StepsLeftOut, TokensBefore, Change);
end;

procedure TNCAgentLoop.ReduceIfNeeded();
var
  Reduced: TNCConversation;
  Tokens, ShortenedCount, FirstKept, EnoughTokens: integer;
  RecentBytes: Int64;
  HasTried: boolean;
begin
  if ReductionLimit() = 0 then exit;
  Tokens := ContextTokens();
  if (Tokens <= ReductionLimit()) or ((StepCount() < FNextReductionStep) and
    not IsAlmostFull(Tokens)) then exit;
  Reduced := Conversation();
  RecentBytes := KeptBytes(Tokens);
  FirstKept := FirstKeptStep(Reduced, RecentBytes);
  ShortenedCount := ShortenSteps(Reduced, FirstKept, RecentBytes, MinReducedBytes());
  if ShortenedCount > 0 then
  begin
    FMessages := Reduced.Messages;
    FSteps := Reduced.Steps;
    ReportReduction(nrsShortened, ShortenedCount, Tokens);
  end;
  EnoughTokens := Trunc(FBackend.ContextLength() * csReducedFraction);
  if (ShortenedCount > 0) and (ContextTokens() <= EnoughTokens) then exit;
  HasTried := SummarizeOldSteps(FirstKept) or (ShortenedCount > 0);
  if not StopRequested() and IsAlmostFull(ContextTokens()) then LeaveOutSteps();
  // A wait only after a try that won little: else the next output may need another.
  if HasTried and (ContextTokens() > EnoughTokens) then
    FNextReductionStep := StepCount() + csStepsBetweenReductions;
end;

procedure TNCAgentLoop.DropOldPictures();
var
  Reduced: TNCConversation;
  DroppedCount: integer;
begin
  if PictureCount(FMessages) <= csMaxPictures then exit;
  Reduced := Conversation();
  DroppedCount := DropPictures(Reduced, csKeptPictures);
  FMessages := Reduced.Messages;
  FSteps := Reduced.Steps;
  Print(Format('[context: the %d oldest pictures are no longer sent]',
    [DroppedCount]) + LineEnding);
end;

procedure TNCAgentLoop.DropRemovedOutputs();
var
  Current: TNCConversation;
begin
  Current := Conversation();
  ForgetOutputFiles(Current, {OnlyRemoved=}true);
  FMessages := Current.Messages;
  FSteps := Current.Steps;
end;

procedure TNCAgentLoop.AddArrivedText();
var
  ArrivedText: string;
begin
  if not Assigned(FOnTakeArrivedText) then exit;
  ArrivedText := FOnTakeArrivedText();
  if ArrivedText <> '' then AddMessage(nrUser, ArrivedText);
end;

function TNCAgentLoop.Compress(): boolean;
begin
  ClearTurnTokens();
  try
    Result := SummarizeOldSteps(FirstKeptStep(Conversation(),
      KeptBytes(ContextTokens())));
  finally
    ClearStopRequest();
  end;
end;

function TNCAgentLoop.MayAct(const TagType, Content: string;
  const WriteTarget, Change: string): boolean;
begin
  Result := not StopRequested() and
    FApproval.Approved(TagType, Content, WriteTarget, Change) and not StopRequested();
end;

// The change of a <replaceinfile>, which is not written yet. Raises an exception with
// the reason when there is none. StartLine and EndLine take the place of those of FileTag.
function PlanReplaceTag(const FileTag: TNCFileTag; const WriteTarget: string;
  StartLine, EndLine: integer): TNCReplacement;
var
  Request: TNCReplaceRequest;
  Content, OldText, NewText: string;
begin
  if not ReadReplacedTexts(FileTag.Content, OldText, NewText) then
    raise EEditError.Create(csReplacedTextsAdvice);
  Request := TagReplaceRequest(OldText, NewText);
  if Request.OldText = '' then
    raise EEditError.Create('the old text is empty. Use <appendtofile> to add to the' +
      ' end of a file.');
  if Pos(#0, Request.NewText) > 0 then
    raise EEditError.Create('the new text holds a NUL byte.');
  Request.StartLine := StartLine;
  Request.EndLine := EndLine;
  if FileTag.StartLine = 0 then Request.Advice := ', or add startline="N" to the tag';
  Content := ReadEditedFile(WriteTarget, csMaxEditedBytes);
  if Pos(#0, Content) > 0 then
    raise EEditError.Create('the file is not text: it holds a NUL byte.');
  Result := PlanReplacement(Content, Request);
end;

function TNCAgentLoop.LineNow(const WriteTarget: string; Line: integer): integer;
var
  Shift: TNCLineShift;
begin
  Result := Line;
  for Shift in FLineShifts do
    if (Shift.WriteTarget = WriteTarget) and (Result > Shift.LastLine) then
      Inc(Result, Shift.AddedLines);
end;

function TNCAgentLoop.WriteFile(const FileTag: TNCFileTag;
  var Event: TNCAgentEvent): string;
var
  TagName, ShownName, ShownContent, Question, Problem: string;
  Change: TNCWriteChange;
  Replacement: TNCReplacement;
  IsReplacement, IsAllowed: boolean;
  StartLine: integer;

  function Failure(const Reason: string): string;
  begin
    Event.WriteResult := nwrFailed;
    Event.WriteError := Reason;
    Result := 'Could not write file ''' + ShownName + ''' from <' + TagName +
      '>: ' + Reason;
  end;

  // Right before the write. A failure leaves an UndoProblem and the write goes on.
  procedure KeepOldContent();
  var
    Target: TNCTargetInfo;
    NewContent: string;
  begin
    if not FKeepsOldContent then exit;
    Event.UndoProblem := nupUnreadable;
    try
      if IsReplacement then
      begin
        Event.HadFile := true;
        Event.OldContent := Replacement.OldContent;
        NewContent := Replacement.NewContent;
      end
      else
      begin
        Target := InspectWriteTarget(Event.WriteTarget, {ReadsContent=}false);
        if Target.State = ntsUnreadable then exit;
        Event.HadFile := Target.State = ntsExists;
        if Event.HadFile then
        begin
          if Target.Size > csMaxKeptOldBytes then
          begin
            Event.UndoProblem := nupTooLarge;
            exit;
          end;
          Event.OldContent := ReadTextFile(Event.WriteTarget, csMaxKeptOldBytes);
        end;
        NewContent := FileTag.Content;
        if FileTag.Kind = ntkAppendToFile then
          NewContent := Event.OldContent + NewContent;
      end;
      // InspectWriteTarget gives no digest of a larger file.
      if (Length(Event.OldContent) > csMaxKeptOldBytes) or
        (Length(NewContent) > csMaxDigestBytes) then
      begin
        Event.OldContent := '';
        Event.UndoProblem := nupTooLarge;
        exit;
      end;
      Event.NewDigest := ContentDigest(NewContent);
      Event.UndoProblem := nupNone;
    except
      on E: Exception do Event.OldContent := '';
    end;
  end;

begin
  TagName := csTagNames[FileTag.Kind];
  IsReplacement := FileTag.Kind = ntkReplaceInFile;
  ShownName := MarkControlCharacters(FileTag.FileName, false);
  if FileTag.FileName = '' then
    exit(Failure('the opening tag has to be <' + TagName +
      ' filename="path">, with the path on one line' + IfThen(IsReplacement,
      '; startline="N" and endline="N", line numbers from 1, may follow') + '.' +
      IfThen(FileTag.Doubt <> nfdNone, ' Also: ' + FileDoubtText(FileTag.Doubt))));
  // It is the same for all files of the reply, so the first one ends the step.
  if FileTag.Doubt <> nfdNone then exit(Failure(FileDoubtText(FileTag.Doubt)));
  if not FileTag.HasClosingTag then
    exit(Failure('the response has no ' + ClosingTag(FileTag.Kind) + ' for it.' +
      ' ' + IfThen(IsReplacement, csLongReplacementAdvice, csLongFileAdvice)));
  if (ExtractFileName(FileTag.FileName) = '') or
    (ExtractFileName(FileTag.FileName) = '.') then
    exit(Failure('the path names a directory.'));
  Event.WriteTarget := ResolveWriteTarget(FileTag.FileName, FWorkingDirectory);
  if IsReplacement then
  begin
    StartLine := LineNow(Event.WriteTarget, FileTag.StartLine);
    try
      Replacement := PlanReplaceTag(FileTag, Event.WriteTarget, StartLine,
        LineNow(Event.WriteTarget, FileTag.EndLine));
    except
      on E: Exception do exit(Failure(E.Message + IfThen(StartLine <> FileTag.StartLine,
        Format('. The changes before it in this response moved line %d to line %d',
        [FileTag.StartLine, StartLine]))));
    end;
    ShownContent := ReplacementDiff(Replacement);
    Question := ReplacementQuestionText(Replacement);
  end
  else
  begin
    ShownContent := FileTag.Content;
    Question := WriteQuestionText(ChangeOfWrite(Event.WriteTarget, FileTag.Content,
      FileTag.Kind = ntkAppendToFile));
  end;
  Problem := FApproval.WriteProblem(ShownContent, Event.WriteTarget);
  if Problem <> '' then exit(Failure(Problem));
  IsAllowed := MayAct(TagName, ShownContent, Event.WriteTarget, Question);
  if IsAllowed then Problem := FApproval.ChangeProblem(Event.WriteTarget);
  // ChangeProblem may read a large file: a stop during it counts too.
  if not IsAllowed or StopRequested() then
  begin
    if StopRequested() then Event.WriteResult := nwrStopped
    else Event.WriteResult := nwrNotApproved;
    exit('');
  end;
  if Problem <> '' then exit(Failure(Problem));
  try
    if IsReplacement then
    begin
      if ReadEditedFile(Event.WriteTarget, csMaxEditedBytes) <>
        Replacement.OldContent then raise EEditError.Create('the file was changed by' +
        ' something else before this change was approved. Look at it again.');
      KeepOldContent();
      ReplaceFile(Event.WriteTarget, Replacement.NewContent);
      SetLength(FLineShifts, Length(FLineShifts) + 1);
      with FLineShifts[High(FLineShifts)] do
      begin
        WriteTarget := Event.WriteTarget;
        LastLine := Replacement.LastLine;
        AddedLines := LineCount(Replacement.NewContent) -
          LineCount(Replacement.OldContent);
      end;
      Event.FileSize := Length(Replacement.NewContent);
      Event.WriteResult := nwrDone;
      exit(ReplacementOutcomeText(Replacement, ShownName));
    end;
    // Not the change that was asked for: the file may be another one by now.
    Change := ChangeOfWrite(Event.WriteTarget, FileTag.Content,
      FileTag.Kind = ntkAppendToFile);
    KeepOldContent();
    Event.FileSize := WriteTextFile(Event.WriteTarget, FileTag.Content,
      FileTag.Kind = ntkAppendToFile);
  except
    on E: Exception do exit(Failure(E.Message));
  end;
  Result := WriteOutcomeText(Change, ShownName);
  Event.WriteResult := nwrDone;
end;

function TNCAgentLoop.WriteFiles(const Files: TNCFileTags;
  out Report: string): TNCWriteResult;
var
  IsAfterSaving: boolean;
  FilePos: integer;
  Outcome: string;
  Event: TNCAgentEvent;
begin
  Result := nwrDone;
  Report := '';
  FLineShifts := nil;
  for IsAfterSaving := false to true do
    for FilePos := 0 to High(Files) do
    begin
      if (Files[FilePos].Kind <> ntkSaveToFile) <> IsAfterSaving then continue;
      Event := NewEvent(nakFileOutcome);
      Event.FileTagKind := Files[FilePos].Kind;
      Event.FileName := Files[FilePos].FileName;
      if Result = nwrFailed then
      begin
        Event.WriteResult := nwrNotAttempted;
        Outcome := 'Not attempted: <' + csTagNames[Files[FilePos].Kind] + '> ''' +
          MarkControlCharacters(Files[FilePos].FileName, false) + '''.';
      end
      else
      begin
        Outcome := WriteFile(Files[FilePos], Event);
        Result := Event.WriteResult;
      end;
      SendEvent(Event);
      if Result in [nwrNotApproved, nwrStopped] then exit;
      Print(Outcome + LineEnding);
      Report := Report + Outcome + LineEnding;
    end;
end;

function TNCAgentLoop.RunCommands(const Commands: string;
  out Pictures: TNCPictures): string;
var
  Event: TNCAgentEvent;
  PicturePos: integer;
begin
  Event := NewEvent(nakCommandOutput);
  Event.CommandResult := RunCommandBlock(Commands, FBackend.TakesPictures(),
    FCommandTimeoutSeconds, MaxOutputChars(), FWorkingDirectory, @StopRequested,
    Pictures, nil, FOutputFiles);
  // TakeSteps drops the message of a turn that was stopped after the commands ended.
  if StopRequested() then Pictures := nil;
  Event.Pictures := Copy(Pictures);
  for PicturePos := 0 to High(Event.Pictures) do Event.Pictures[PicturePos].PNG := '';
  Result := CommandReport(Commands, Event.CommandResult, FCommandTimeoutSeconds);
  Print(Result + LineEnding);
  SendEvent(Event);
end;

function TNCAgentLoop.StopTurn(const Report: string): TNCTurnResult;
begin
  FPendingReport := Report + csTurnStoppedMessage + LineEnding;
  Result := ntrStopped;
end;

function TNCAgentLoop.RunTurn(const Task: string;
  const Pictures: TNCPictures): TNCTurnResult;
var
  Event: TNCAgentEvent;
begin
  FFinalAnswer := '';
  FEndedOnSameReply := false;
  FStep := 0;
  ClearTurnTokens();
  try
    Result := TakeSteps(Task, Pictures);
  finally
    ClearStopRequest();
  end;
  Event := NewEvent(nakTurnEnd);
  Event.TurnResult := Result;
  SendEvent(Event);
end;

// Whether Arguments are those of an HTML or XML tag: some of these tags, such as link,
// script and time, have the name of a program.
function AreAttributes(const Arguments: string): boolean;
var
  Argument: string;
  EqualPos, CharPos: integer;
begin
  if Arguments = '/' then exit(true);
  for Argument in Arguments.Split([' ', #9, #10, #13]) do
  begin
    EqualPos := Pos('=', Argument);
    if (EqualPos < 2) or not (Argument[1] in ['A'..'Z', 'a'..'z', '_']) then continue;
    Result := true;
    for CharPos := 2 to EqualPos - 1 do
      Result := Result and (Argument[CharPos] in ['A'..'Z', 'a'..'z', '0'..'9', '_',
        '-', ':', '.']);
    if Result then exit;
  end;
  Result := false;
end;

function TNCAgentLoop.TagReminder(const Prose: string; OnlyTools: boolean): string;
var
  FromPos: integer;
  Name, Arguments: string;
  Tool: TNCTool;
  IsProgram: boolean;
begin
  FromPos := 1;
  while NextOtherTag(Prose, FromPos, Name, Arguments) do
  begin
    IsProgram := not OnlyTools and (Arguments <> '') and
      not AreAttributes(Arguments) and IsOnSearchPath(Name);
    for Tool in FTools do IsProgram := IsProgram or (Tool.Name = Name);
    if IsProgram then exit(ProgramTagReminder(Name, Arguments,
      Pos('</' + Name + '>', Prose) > 0));
  end;
  Result := '';
end;

function TNCAgentLoop.TakeSteps(const Task: string;
  const Pictures: TNCPictures): TNCTurnResult;
var
  BlockPictures: TNCPictures;
  StepCnt, SameReplyCount: integer;
  Reply: TNCReply;
  ParsedReply: TNCParsedReply;
  WriteReport, Reminder, PreviousText: string;
  OfferedAnswer: string; // what csPreviousAnswerTag in the next reply stands for
  HasReturnedAnswer, HasActed: boolean;

  // The reply without its reasoning.
  function ReplyText(): string;
  begin
    Result := Trim(Copy(Reply.Text, AnswerStart(Reply.Text), MaxInt));
  end;

  // The reply when it may be the final answer without its tag, else ''.
  function UntaggedAnswer(): string;
  var
    Tag: TNCOpeningTag;
  begin
    if (AnswerStart(Reply.Text) = 0) or (Pos(csPreviousAnswerTag, Reply.Text) > 0) or
      (NextOpeningTag(Reply.Text, AnswerStart(Reply.Text), {MayContinue=}false,
      Tag) <> otsNone) then exit('');
    Result := ReplyText();
  end;

  // Whether the reply is csPreviousAnswerTag, alone or inside of <final_answer>.
  function IsConfirmation(): boolean;
  var
    Text: string;
  begin
    if ParsedReply.Kind = nrkFinalAnswer then Text := ParsedReply.Body
    else Text := ReplyText();
    Result := DelSpace(Text) = csPreviousAnswerTag;
  end;

  // AnswerStep is the step of the reply that holds Answer.
  function EndWithAnswer(const Answer: string; AnswerStep: integer): TNCTurnResult;
  var
    Event: TNCAgentEvent;
  begin
    FFinalAnswer := Answer;
    FPendingReport := WriteReport;
    Event := NewEvent(nakFinalAnswer, FFinalAnswer);
    Event.Step := AnswerStep;
    SendEvent(Event);
    Result := ntrAnswered;
  end;

  // The previous reply gets its tag, and the reminder and the confirmation go: the
  // next turn shows the model an answer as it should be. All stay when something else
  // came with them, such as a message of another agent.
  procedure TagPreviousReply();
  var
    ReplyPos: integer;
  begin
    ReplyPos := High(FMessages) - 2;
    if (WriteReport <> '') or (FMessages[ReplyPos + 1].Content <>
      csNoTagReminder + csPreviousAnswerReminder) then exit;
    with FMessages[ReplyPos] do
      Content := Copy(Content, 1, AnswerStart(Content) - 1) + csFinalAnswerOpen +
        OfferedAnswer + csFinalAnswerClose;
    SetLength(FMessages, ReplyPos + 1);
    SetLength(FSteps, StepCount() - 1);
  end;

  // Counts the replies in a row that hold no tag and the same text.
  procedure CountSameReply();
  var
    Text: string;
  begin
    // The reasoning may differ; a reply that is nothing else counts with it.
    Text := ReplyText();
    if (ParsedReply.Kind <> nrkNoTag) or (Length(ParsedReply.Files) > 0) then
      SameReplyCount := 0
    else if (SameReplyCount > 0) and (Text = PreviousText) then Inc(SameReplyCount)
    else SameReplyCount := 1;
    PreviousText := Text;
  end;

begin
  SameReplyCount := 0;
  PreviousText := '';
  OfferedAnswer := '';
  HasReturnedAnswer := false;
  HasActed := false;
  MarkStep();
  if FPendingReport <> '' then FPendingReport := FPendingReport + LineEnding;
  AddMessage(nrUser, FPendingReport + Task, Pictures);
  FPendingReport := '';
  for StepCnt := 1 to FMaxSteps do
  begin
    if StopRequested() then exit(StopTurn(''));
    FStep := StepCnt;
    AddArrivedText();
    DropOldPictures();
    DropRemovedOutputs();
    ReduceIfNeeded();
    if StopRequested() then exit(StopTurn(''));
    if Assigned(FOnReplyRequest) then FOnReplyRequest();
    Reply := GenerateReply();
    Print(LineEnding);
    // A reply that was cut is dropped: its tags would read as if they had run.
    if StopRequested() then exit(StopTurn(''));
    if Reply.StopReason = nsrContextFull then exit(ntrContextFull);
    ParsedReply := ParseReply(Reply.Text, Reply.StopReason = nsrTokenLimit);
    if (ParsedReply.Kind = nrkRunCode) and not ParsedReply.HasClosingTag then
      Reply.Text := Reply.Text + csRunCodeClose;
    MarkStep();
    AddMessage(nrAssistant, Reply.Text);
    case WriteFiles(ParsedReply.Files, WriteReport) of
      nwrStopped: exit(StopTurn(WriteReport));
      nwrNotApproved:
      begin
        FPendingReport := WriteReport;
        exit(ntrNotApproved);
      end;
      nwrFailed:
      begin
        AddMessage(nrUser, WriteReport + csWriteFailedMessage);
        continue;
      end;
    end;
    if IsConfirmation() then
    begin
      // It counts only right after the reminder that offers it.
      if OfferedAnswer <> '' then
      begin
        TagPreviousReply();
        exit(EndWithAnswer(OfferedAnswer, StepCnt - 1));
      end;
      ParsedReply.Kind := nrkNoTag; // it is no answer, also inside of <final_answer>
    end;
    OfferedAnswer := '';
    HasActed := HasActed or (Length(ParsedReply.Files) > 0);
    CountSameReply();
    if SameReplyCount = csMaxSameReplies then
    begin
      FEndedOnSameReply := true;
      exit(ntrStepLimit);
    end;
    Reminder := TagReminder(ParsedReply.Prose, ParsedReply.Kind <> nrkNoTag);
    case ParsedReply.Kind of
      nrkFinalAnswer:
      begin
        // The answer may rest on a program that did not run, but asking once is enough,
        // and the last step has no other reply that could bring the answer.
        if (Reminder <> '') and not HasReturnedAnswer and (StepCnt < FMaxSteps) then
        begin
          HasReturnedAnswer := true;
          AddMessage(nrUser, WriteReport + Reminder);
          continue;
        end;
        exit(EndWithAnswer(ParsedReply.Body, StepCnt));
      end;
      nrkRunCode:
      begin
        SendEvent(NewEvent(nakCommands, ParsedReply.Body));
        // Nobody is asked about commands that RunCommands only reports.
        if (CommandsProblem(ParsedReply.Body) = '') and
          not MayAct('runcode', ParsedReply.Body) then
        begin
          if StopRequested() then exit(StopTurn(WriteReport));
          FPendingReport := WriteReport;
          exit(ntrNotApproved);
        end;
        HasActed := true;
        WriteReport := WriteReport + RunCommands(ParsedReply.Body, BlockPictures);
        if StopRequested() then exit(StopTurn(WriteReport + LineEnding));
        if Reminder <> '' then
          WriteReport := WriteReport + LineEnding + LineEnding + Reminder;
        AddMessage(nrUser, WriteReport, BlockPictures);
      end;
      nrkCutRunCode: AddMessage(nrUser, WriteReport + csCutCommandsMessage);
      nrkNoTag:
        if Reply.StopReason = nsrTokenLimit then
          AddMessage(nrUser, WriteReport + csCutReplyMessage)
        else if Reminder <> '' then AddMessage(nrUser, WriteReport + Reminder)
        else if WriteReport <> '' then AddMessage(nrUser, TrimRight(WriteReport))
        else
        begin
          // Before any step a reply without a tag is rather a plan than the answer.
          if HasActed then OfferedAnswer := UntaggedAnswer();
          AddMessage(nrUser, csNoTagReminder +
            IfThen(OfferedAnswer <> '', csPreviousAnswerReminder));
        end;
    end;
  end;
  Result := ntrStepLimit;
end;

end.
