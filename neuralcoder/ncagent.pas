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
  nctags, ncbackend, nccommand, ncapproval;

const
  csDefaultMaxSteps = 50;
  csDefaultCommandTimeoutSeconds = 120;
  csDefaultMaxOutputChars = 20000;

type
  TNCTurnResult = (
    ntrAnswered,      // FinalAnswer holds the answer
    ntrStepLimit,     // MaxSteps replies without a final answer
    ntrNotApproved,   // the user rejected a block; the model is not told
    ntrContextFull    // the conversation no longer fits the context length
  );

  TNCWriteResult = (nwrDone, nwrFailed, nwrNotApproved);

  // Runs tasks on a backend, keeping one conversation.
  // Coded by Claude (AI).
  TNCAgentLoop = class(TObject)
  private
    FBackend: TNCBackend;
    FApproval: TNCApproval;
    FOnText: TNCTextEvent;
    FMessages: TNCMessages;
    FMaxSteps: integer;
    FCommandTimeoutSeconds: integer;
    FMaxOutputChars: integer;
    FFinalAnswer: string;
    FPendingReport: string; // file outcomes that go in front of the next task
    procedure AddMessage(Role: TNCRole; const Content: string);
    procedure Print(const S: string);
    // Outcome is the line about this file for the model.
    function WriteFile(const FileTag: TNCFileTag; out Outcome: string): TNCWriteResult;
  protected
    // Writes the <savetofile> tags, then the <appendtofile> tags, asking for each,
    // up to the first failure or rejection. Report holds the outcomes.
    function WriteFiles(const Files: TNCFileTags; out Report: string): TNCWriteResult;
    // Runs an approved block; returns the user message that reports it.
    function RunCommands(const Commands: string): string;
  public
    // Backend and Approval stay owned by the caller. OnText receives the
    // streamed replies and the command output.
    constructor Create(Backend: TNCBackend; Approval: TNCApproval;
      const SystemPrompt: string; OnText: TNCTextEvent);
    // Works on Task until the model gives its final answer or a limit ends
    // the turn.
    function RunTurn(const Task: string): TNCTurnResult;
    property Messages: TNCMessages read FMessages;
    property FinalAnswer: string read FFinalAnswer;
    property MaxSteps: integer read FMaxSteps write FMaxSteps;
    property CommandTimeoutSeconds: integer read FCommandTimeoutSeconds
      write FCommandTimeoutSeconds;
    property MaxOutputChars: integer read FMaxOutputChars write FMaxOutputChars;
  end;

// The user message that reports a command run to the model.
function CommandReport(const CommandResult: TNCCommandResult;
  TimeoutSeconds: integer): string;

implementation

uses
  SysUtils, ncprompt, ncfiles;

function CommandReport(const CommandResult: TNCCommandResult;
  TimeoutSeconds: integer): string;
begin
  if Trim(CommandResult.Output) = '' then Result := csNoOutputMessage
  else Result := 'Execution logs:' + LineEnding + TrimRight(CommandResult.Output);
  Result := Result + LineEnding;
  if CommandResult.TimedOut then
    Result := Result + Format('The commands were stopped at the time limit of' +
      ' %d seconds.', [TimeoutSeconds])
  else Result := Result + 'Exit code: ' + IntToStr(CommandResult.ExitCode);
end;

{ TNCAgentLoop }

constructor TNCAgentLoop.Create(Backend: TNCBackend; Approval: TNCApproval;
  const SystemPrompt: string; OnText: TNCTextEvent);
begin
  inherited Create();
  FBackend := Backend;
  FApproval := Approval;
  FOnText := OnText;
  FMaxSteps := csDefaultMaxSteps;
  FCommandTimeoutSeconds := csDefaultCommandTimeoutSeconds;
  FMaxOutputChars := csDefaultMaxOutputChars;
  AddMessage(nrSystem, SystemPrompt);
end;

procedure TNCAgentLoop.AddMessage(Role: TNCRole; const Content: string);
begin
  SetLength(FMessages, Length(FMessages) + 1);
  FMessages[High(FMessages)] := NCMessage(Role, Content);
end;

procedure TNCAgentLoop.Print(const S: string);
begin
  if Assigned(FOnText) then FOnText(S);
end;

function TNCAgentLoop.WriteFile(const FileTag: TNCFileTag;
  out Outcome: string): TNCWriteResult;
var
  WriteTarget, TagName, ShownName: string;
  FileSize: Int64;

  function Failure(const Reason: string): TNCWriteResult;
  begin
    Outcome := 'Could not write file ''' + ShownName + ''' from <' + TagName +
      '>: ' + Reason;
    Result := nwrFailed;
  end;

begin
  TagName := csTagNames[FileTag.Kind];
  ShownName := MarkControlCharacters(FileTag.FileName, false);
  if FileTag.FileName = '' then
    exit(Failure('the opening tag has to be <' + TagName +
      ' filename="path">, with the path on one line.'));
  if not FileTag.HasClosingTag then
    exit(Failure('the response has no ' + ClosingTag(FileTag.Kind) + ' for it.' +
      ' ' + csLongFileAdvice));
  if (ExtractFileName(FileTag.FileName) = '') or
    (ExtractFileName(FileTag.FileName) = '.') then
    exit(Failure('the path names a directory.'));
  WriteTarget := ResolveWriteTarget(FileTag.FileName);
  if not FApproval.Approved(TagName, FileTag.Content, WriteTarget) then
    exit(nwrNotApproved);
  try
    FileSize := WriteTextFile(WriteTarget, FileTag.Content,
      FileTag.Kind = ntkAppendToFile);
  except
    on E: Exception do exit(Failure(E.Message));
  end;
  if FileTag.Kind = ntkSaveToFile then
    Outcome := Format('Saved ''%s'' with %d bytes.', [ShownName, FileSize])
  else Outcome := Format('Appended to ''%s''. Total size: %d bytes.',
    [ShownName, FileSize]);
  Result := nwrDone;
end;

function TNCAgentLoop.WriteFiles(const Files: TNCFileTags;
  out Report: string): TNCWriteResult;
var
  Kind: TNCFileTagKind;
  FilePos: integer;
  Outcome: string;
begin
  Result := nwrDone;
  Report := '';
  for Kind := Low(TNCFileTagKind) to High(TNCFileTagKind) do
    for FilePos := 0 to High(Files) do
    begin
      if Files[FilePos].Kind <> Kind then continue;
      if Result = nwrFailed then
        Outcome := 'Not attempted: <' + csTagNames[Kind] + '> ''' +
          MarkControlCharacters(Files[FilePos].FileName, false) + '''.'
      else Result := WriteFile(Files[FilePos], Outcome);
      if Result = nwrNotApproved then exit;
      Print(Outcome + LineEnding);
      Report := Report + Outcome + LineEnding;
    end;
end;

function TNCAgentLoop.RunCommands(const Commands: string): string;
begin
  Result := CommandReport(RunShellCommands(Commands, FCommandTimeoutSeconds,
    FMaxOutputChars), FCommandTimeoutSeconds);
  Print(Result + LineEnding);
end;

function TNCAgentLoop.RunTurn(const Task: string): TNCTurnResult;
var
  StepCnt: integer;
  Reply: TNCReply;
  ParsedReply: TNCParsedReply;
  WriteReport: string;
begin
  FFinalAnswer := '';
  if FPendingReport <> '' then FPendingReport := FPendingReport + LineEnding;
  AddMessage(nrUser, FPendingReport + Task);
  FPendingReport := '';
  for StepCnt := 1 to FMaxSteps do
  begin
    Reply := FBackend.Generate(FMessages, [csRunCodeClose, csFinalAnswerClose],
      FOnText);
    Print(LineEnding);
    if Reply.StopReason = nsrContextFull then exit(ntrContextFull);
    ParsedReply := ParseReply(Reply.Text, Reply.StopReason = nsrTokenLimit);
    if (ParsedReply.Kind = nrkRunCode) and not ParsedReply.HasClosingTag then
      Reply.Text := Reply.Text + csRunCodeClose;
    AddMessage(nrAssistant, Reply.Text);
    case WriteFiles(ParsedReply.Files, WriteReport) of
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
    case ParsedReply.Kind of
      nrkFinalAnswer:
      begin
        FFinalAnswer := ParsedReply.Body;
        FPendingReport := WriteReport;
        exit(ntrAnswered);
      end;
      nrkRunCode:
      begin
        if not FApproval.Approved('runcode', ParsedReply.Body) then
        begin
          FPendingReport := WriteReport;
          exit(ntrNotApproved);
        end;
        AddMessage(nrUser, WriteReport + RunCommands(ParsedReply.Body));
      end;
      nrkCutRunCode: AddMessage(nrUser, WriteReport + csCutCommandsMessage);
      nrkNoTag:
        if Reply.StopReason = nsrTokenLimit then
          AddMessage(nrUser, WriteReport + csCutReplyMessage)
        else if WriteReport <> '' then AddMessage(nrUser, TrimRight(WriteReport))
        else AddMessage(nrUser, csNoTagReminder);
    end;
  end;
  Result := ntrStepLimit;
end;

end.
