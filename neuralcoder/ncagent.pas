unit ncagent;

(*
ncagent: the agent loop: model reply, shell commands, their output, next reply.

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
  ncbackend, nccommand;

const
  csDefaultMaxSteps = 50;
  csDefaultCommandTimeoutSeconds = 120;
  csDefaultMaxOutputChars = 20000;

type
  TNCTurnResult = (
    ntrAnswered,      // FinalAnswer holds the answer
    ntrStepLimit,     // MaxSteps replies without a final answer
    ntrNotApproved,   // a <runcode> block was not approved
    ntrContextFull    // the conversation no longer fits the context length
  );

  // Runs tasks on a backend, keeping one conversation.
  // Coded by Claude (AI).
  TNCAgentLoop = class(TObject)
  private
    FBackend: TNCBackend;
    FOnText: TNCTextEvent;
    FMessages: TNCMessages;
    FAutoApprove: boolean;
    FMaxSteps: integer;
    FCommandTimeoutSeconds: integer;
    FMaxOutputChars: integer;
    FFinalAnswer: string;
    procedure AddMessage(Role: TNCRole; const Content: string);
    procedure Print(const S: string);
  protected
    // The one place that decides whether a <runcode> block may run: the
    // approval question of the terminal belongs here.
    function CommandsApproved(const Commands: string): boolean; virtual;
    // Runs an approved block; returns the user message that reports it.
    function RunCommands(const Commands: string): string;
  public
    // Backend stays owned by the caller. OnText receives all that the user
    // sees: the streamed replies and the command output.
    constructor Create(Backend: TNCBackend; const SystemPrompt: string;
      OnText: TNCTextEvent);
    // Works on Task until the model gives its final answer or a limit ends
    // the turn.
    function RunTurn(const Task: string): TNCTurnResult;
    property Messages: TNCMessages read FMessages;
    property FinalAnswer: string read FFinalAnswer;
    property AutoApprove: boolean read FAutoApprove write FAutoApprove;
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
  SysUtils, nctags, ncprompt;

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

constructor TNCAgentLoop.Create(Backend: TNCBackend; const SystemPrompt: string;
  OnText: TNCTextEvent);
begin
  inherited Create();
  FBackend := Backend;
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

function TNCAgentLoop.CommandsApproved(const Commands: string): boolean;
begin
  Result := FAutoApprove;
  if not Result then
    Print('[the commands were not run: the approval prompt is not available' +
      ' yet, use --auto-approve on]' + LineEnding);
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
begin
  FFinalAnswer := '';
  AddMessage(nrUser, Task);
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
    case ParsedReply.Kind of
      nrkFinalAnswer:
      begin
        FFinalAnswer := ParsedReply.Body;
        exit(ntrAnswered);
      end;
      nrkRunCode:
      begin
        if not CommandsApproved(ParsedReply.Body) then exit(ntrNotApproved);
        AddMessage(nrUser, RunCommands(ParsedReply.Body));
      end;
      nrkCutRunCode: AddMessage(nrUser, csCutCommandsMessage);
      nrkNoTag:
        if Reply.StopReason = nsrTokenLimit then
          AddMessage(nrUser, csCutReplyMessage)
        else AddMessage(nrUser, csNoTagReminder);
    end;
  end;
  Result := ntrStepLimit;
end;

end.
