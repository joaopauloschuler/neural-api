program NeuralCoder;
(*
NeuralCoder: a terminal coding agent. A language model works on a task by
writing shell commands inside <runcode></runcode>; the program runs them, sends
their output back to the model, and repeats until the model gives its
<final_answer></final_answer>.

  NeuralCoder /path/to/model --auto-approve on -p "list the largest files"

The model is a checkpoint loaded into this process (nclocalbackend.pas) and
takes the options of ChatTerminal. The loop is in ncagent.pas, the tag parser
in nctags.pas, the command runner in nccommand.pas and the prompts in
ncprompt.pas; ncapproval.pas asks before commands run.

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

uses
  // cmem is skipped in the Debug build mode: it enables Valgrind (-gv), and
  // FPC then pulls in cmem itself, so naming it here is a duplicate.
  {$IFDEF UNIX}{$IFNDEF Debug}cmem,{$ENDIF} cthreads,{$ENDIF}
  Classes, SysUtils,
  neuralchatengine, ncbackend, ncprompt, ncapproval, ncagent, nclocalbackend,
  ncselftest;

type
  TAgentOptions = record
    AutoApprove: TNCSwitch;
    MaxSteps: integer;
    CommandTimeoutSeconds: integer;
  end;

  // Coded by Claude (AI).
  TTerminalOutput = class(TObject)
  private
    FMarker: TNCTextMarker; // nil: PrintModelText changes nothing
    procedure WriteText(const S: string);
  public
    constructor Create(MarksModelText: boolean);
    destructor Destroy(); override;
    // Text of NeuralCoder itself, which may hold ANSI styles.
    procedure PrintText(const S: string);
    // Text that holds output of the model or of a command.
    procedure PrintModelText(const S: string);
    procedure PrintNotice(const S: string);
  end;

constructor TTerminalOutput.Create(MarksModelText: boolean);
begin
  inherited Create();
  if MarksModelText then
    FMarker := TNCTextMarker.Create(@WriteText, OutputShowsStyles());
end;

destructor TTerminalOutput.Destroy();
begin
  FMarker.Free;
  inherited Destroy();
end;

procedure TTerminalOutput.WriteText(const S: string);
begin
  Write(S);
  Flush(System.Output);
end;

procedure TTerminalOutput.PrintText(const S: string);
begin
  if Assigned(FMarker) then FMarker.Finish();
  WriteText(S);
end;

procedure TTerminalOutput.PrintModelText(const S: string);
begin
  if Assigned(FMarker) then FMarker.Add(S)
  else WriteText(S);
end;

procedure TTerminalOutput.PrintNotice(const S: string);
begin
  WriteLn(StdErr, S);
end;

procedure PrintUsage();
begin
  WriteLn('Usage: NeuralCoder <model> [options] -p "task"');
  WriteLn('       echo "task" | NeuralCoder <model> [options]');
  WriteLn('       NeuralCoder --selftest');
  WriteLn;
  WriteLn('<model> is a HuggingFace-style model directory or a .gguf file.');
  WriteLn;
  WriteLn('Agent options:');
  WriteLn('  -p "task"             the task; without it, the text piped into stdin');
  WriteLn('  --auto-approve on|off run the commands of the model without asking');
  WriteLn('                        (default: ', csAutoApproveVariable, ', else off)');
  WriteLn('  --max-steps N         model replies before the turn ends without an');
  WriteLn('                        answer (default ', csDefaultMaxSteps, ')');
  WriteLn('  --command-timeout N   seconds before running commands are killed');
  WriteLn('                        (default ', csDefaultCommandTimeoutSeconds, ')');
  WriteLn('  --system "msg"        is appended to the system prompt of NeuralCoder');
  WriteLn;
  PrintChatOptionsHelp();
end;

procedure Fail(const ErrorMsg: string);
begin
  WriteLn(StdErr, 'Error: ', ErrorMsg);
  Halt(1);
end;

// Takes the agent options out of Args; what stays is for ParseArgs.
procedure ExtractAgentOptions(Args: TStringList; out Options: TAgentOptions);
var
  ArgPos: integer;
  Flag: string;

  function TakeValue(): string;
  begin
    if ArgPos + 1 >= Args.Count then Fail(Flag + ' needs a value');
    Result := Args[ArgPos + 1];
    Args.Delete(ArgPos + 1);
    Args.Delete(ArgPos);
  end;

  function TakePositiveInteger(): integer;
  begin
    if not TryStrToInt(TakeValue(), Result) or (Result < 1) then
      Fail(Flag + ' needs a whole number above 0');
  end;

  function TakeOnOff(): TNCSwitch;
  var
    Value: string;
  begin
    Value := LowerCase(TakeValue());
    if (Value <> 'on') and (Value <> 'off') then Fail(Flag + ' takes on or off');
    if Value = 'on' then Result := nswOn else Result := nswOff;
  end;

begin
  Options.AutoApprove := nswUnset;
  Options.MaxSteps := csDefaultMaxSteps;
  Options.CommandTimeoutSeconds := csDefaultCommandTimeoutSeconds;
  ArgPos := 0;
  while ArgPos < Args.Count do
  begin
    Flag := Args[ArgPos];
    if Flag = '--auto-approve' then Options.AutoApprove := TakeOnOff()
    else if Flag = '--max-steps' then Options.MaxSteps := TakePositiveInteger()
    else if Flag = '--command-timeout' then
      Options.CommandTimeoutSeconds := TakePositiveInteger()
    // The value of -p or --system may read like a flag.
    else if (Flag = '-p') or (Flag = '--system') then Inc(ArgPos, 2)
    else Inc(ArgPos);
  end;
end;

function ReadStdin(): string;
var
  Source: THandleStream;
  Text: TStringStream;
  Buffer: array[0..4095] of byte;
  ByteCount: integer;
begin
  Source := THandleStream.Create(StdInputHandle);
  Text := TStringStream.Create('');
  try
    repeat
      ByteCount := Source.Read(Buffer, SizeOf(Buffer));
      if ByteCount > 0 then Text.WriteBuffer(Buffer, ByteCount);
    until ByteCount <= 0;
    Result := Text.DataString;
  finally
    Text.Free;
    Source.Free;
  end;
end;

// Runs the one-shot task and prints its outcome; true when it was answered.
function RunOneShot(const ChatOptions: TChatOptions;
  const AgentOptions: TAgentOptions; AutoApprove: boolean;
  const Task: string): boolean;
var
  Terminal: TTerminalOutput;
  Backend: TNCBackend;
  Approval: TNCApproval;
  AgentLoop: TNCAgentLoop;
  TurnResult: TNCTurnResult;
begin
  Backend := nil;
  AgentLoop := nil;
  // A script that captures stdout gets the bytes as they are. When approval is
  // asked, a pipe may still end at the terminal of the user ("| tee log").
  Terminal := TTerminalOutput.Create(HandleIsTerminal(StdOutputHandle) or
    not AutoApprove);
  Approval := TNCApproval.Create(@Terminal.PrintText, OutputShowsStyles());
  try
    Backend := TNCLocalBackend.Create(ChatOptions, @Terminal.PrintNotice);
    Approval.AutoApprove := AutoApprove;
    AgentLoop := TNCAgentLoop.Create(Backend, Approval,
      NCSystemPrompt(ChatOptions.SystemPrompt), @Terminal.PrintModelText);
    AgentLoop.MaxSteps := AgentOptions.MaxSteps;
    AgentLoop.CommandTimeoutSeconds := AgentOptions.CommandTimeoutSeconds;
    TurnResult := AgentLoop.RunTurn(Task);
    case TurnResult of
      ntrAnswered:
      begin
        Terminal.PrintText(LineEnding + 'Final answer:' + LineEnding);
        Terminal.PrintModelText(AgentLoop.FinalAnswer);
        Terminal.PrintText(LineEnding);
      end;
      ntrStepLimit:
        WriteLn(StdErr, '[no final answer after ', AgentLoop.MaxSteps,
          ' steps; --max-steps raises the limit]');
      ntrContextFull:
        WriteLn(StdErr, '[no final answer: the conversation fills the context' +
          ' length; --ctx sets it]');
      ntrNotApproved:
        WriteLn(StdErr, LineEnding, 'Execution rejected by user.');
    end;
    Result := TurnResult = ntrAnswered;
  finally
    AgentLoop.Free;
    Backend.Free;
    Approval.Free;
    Terminal.Free;
  end;
end;

var
  Args: TStringList;
  ChatOptions: TChatOptions;
  AgentOptions: TAgentOptions;
  Task, Warning: string;
  ArgPos: integer;
  AutoApprove, Answered: boolean;
begin
  Args := TStringList.Create();
  for ArgPos := 1 to ParamCount do Args.Add(ParamStr(ArgPos));
  ExtractAgentOptions(Args, AgentOptions);
  if not ParseArgs(Args, ChatOptions) then Fail(ChatOptions.ErrorMsg);
  Args.Free;
  if ChatOptions.SelfTest then
  begin
    if RunSelfTest() then Halt(0);
    Halt(1);
  end;
  if ChatOptions.ShowHelp or (ChatOptions.ModelDir = '') then
  begin
    PrintUsage();
    if ChatOptions.ShowHelp then Halt(0);
    Halt(1);
  end;
  Task := ChatOptions.Prompt;
  if (Task = '') and not HandleIsTerminal(StdInputHandle) then Task := ReadStdin();
  if Trim(Task) = '' then Fail('no task: use -p "task" or pipe the task in');
  AutoApprove := ResolveAutoApprove(AgentOptions.AutoApprove,
    GetEnvironmentVariable(csAutoApproveVariable), Warning);
  if Warning <> '' then WriteLn(StdErr, Warning);
  if not AutoApprove and (ApprovalKeySource() = nksNone) then
    Fail('cannot ask for approval: no terminal to read a key from. ' +
      csNoTerminalAdvice);
  Answered := false;
  try
    Answered := RunOneShot(ChatOptions, AgentOptions, AutoApprove, Task);
  except
    on E: Exception do Fail(E.Message);
  end;
  if not Answered then Halt(1);
end.
