program NeuralCoder;
(*
NeuralCoder: a terminal coding agent. A language model works on a task by
writing shell commands inside <runcode></runcode>; the program runs them, sends
their output back to the model, and repeats until the model gives its
<final_answer></final_answer>.

  NeuralCoder /path/to/model --auto-approve on -p "list the largest files"

The model is a checkpoint loaded into this process (nclocalbackend.pas), which
takes the options of ChatTerminal, or a model of an OpenAI-style or Anthropic
server (ncproviders.pas). The loop is in ncagent.pas, the tag parser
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
  nchttpbackend, ncproviders, ncselftest;

type
  TAgentOptions = record
    AutoApprove: TNCSwitch;
    MaxSteps: integer;
    CommandTimeoutSeconds: integer;
    HasMaxNewTokens: boolean;
    Provider: TNCProviderOptions;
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
  WriteLn('       NeuralCoder --provider openai|anthropic [options] -p "task"');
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
  WriteLn('Provider options:');
  WriteLn('  --provider NAME       local (default), openai or anthropic');
  WriteLn('  --model NAME          model of the provider (anthropic: default');
  WriteLn('                        ', csAnthropicModel, ')');
  WriteLn('  --endpoint URL        base URL (default ', csOpenAIEndpoint, ' or');
  WriteLn('                        ', csAnthropicEndpoint, ')');
  WriteLn('  --effort LEVEL        low|medium|high|xhigh|max (anthropic: default ',
    csAnthropicEffort, ';');
  WriteLn('                        openai: sent only when given), or ', csOmittedEffort,
    ' to send none,');
  WriteLn('                        for a model that does not take an effort');
  WriteLn('  The key comes from ', csKeyVariables[npOpenAI], ' or ',
    csKeyVariables[npAnthropic], '; openai with');
  WriteLn('  --endpoint works without one. The commands of the model run without these');
  WriteLn('  two variables. The certificate of an https server has to be one OpenSSL');
  WriteLn('  trusts; SSL_CERT_FILE names another file of trusted certificates.');
  WriteLn('  Of the options below, the providers use');
  WriteLn('  --max-new-tokens (openai: no limit is sent unless given; anthropic:');
  WriteLn('  default ', csAnthropicMaxTokens,
    '; a model with a lower maximum needs a lower number)');
  WriteLn('  and, openai only, --temperature (sent only when given).');
  WriteLn;
  PrintChatOptionsHelp();
end;

procedure Fail(const ErrorMsg: string);
begin
  // The message may come from a server.
  WriteLn(StdErr, 'Error: ', MarkControlCharacters(ErrorMsg, false));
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
  Options.HasMaxNewTokens := false;
  Options.Provider := Default(TNCProviderOptions);
  ArgPos := 0;
  while ArgPos < Args.Count do
  begin
    Flag := Args[ArgPos];
    if Flag = '--auto-approve' then Options.AutoApprove := TakeOnOff()
    else if Flag = '--max-steps' then Options.MaxSteps := TakePositiveInteger()
    else if Flag = '--command-timeout' then
      Options.CommandTimeoutSeconds := TakePositiveInteger()
    else if Flag = '--provider' then
    begin
      if not NCProviderFromName(TakeValue(), Options.Provider.Provider) then
        Fail('--provider takes local, openai or anthropic');
    end
    else if Flag = '--model' then Options.Provider.Model := TakeValue()
    else if Flag = '--endpoint' then Options.Provider.Endpoint := TakeValue()
    else if Flag = '--effort' then
      Options.Provider.Effort := LowerCase(TakeValue())
    else if Flag = '--max-new-tokens' then
    begin
      Options.HasMaxNewTokens := true; // ParseArgs reads the value
      Inc(ArgPos, 2);
    end
    // The value of -p or --system may read like a flag.
    else if (Flag = '-p') or (Flag = '--system') then Inc(ArgPos, 2)
    else Inc(ArgPos);
  end;
end;

// Completes Options with what ParseArgs and the environment gave.
procedure ResolveProvider(var Options: TAgentOptions;
  const ChatOptions: TChatOptions);
var
  Problem: string;
begin
  with Options.Provider do
    if Provider <> npLocal then
    begin
      if ChatOptions.ModelDir <> '' then
        Fail('--provider ' + csProviderNames[Provider] + ' takes no model path: ' +
          ChatOptions.ModelDir + ' (--model names the model)');
      Key := Trim(GetEnvironmentVariable(csKeyVariables[Provider]));
      if Options.HasMaxNewTokens then
      begin
        if ChatOptions.MaxNewTokens < 1 then
          Fail('--max-new-tokens needs a whole number above 0');
        MaxTokens := ChatOptions.MaxNewTokens;
      end;
      HasTemperature := ChatOptions.TemperatureSet;
      // The option is a single: 0.7 is not to be sent as 0.699999988.
      Temperature := Round(ChatOptions.Temperature * 1E6) / 1E6;
    end;
  Problem := CompleteProviderOptions(Options.Provider);
  if Problem <> '' then Fail(Problem);
end;

function CreateBackend(const ChatOptions: TChatOptions;
  const Options: TNCProviderOptions; OnNotice: TNCTextEvent): TNCBackend;
begin
  if Options.Provider = npLocal then
    exit(TNCLocalBackend.Create(ChatOptions, OnNotice));
  Result := CreateProviderBackend(Options);
  TNCHttpBackend(Result).OnNotice := OnNotice;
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
  Terminal := TTerminalOutput.Create(ModelTextIsMarked(
    HandleIsTerminal(StdOutputHandle), AutoApprove));
  Approval := TNCApproval.Create(@Terminal.PrintText, OutputShowsStyles());
  try
    Backend := CreateBackend(ChatOptions, AgentOptions.Provider,
      @Terminal.PrintNotice);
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
  if ChatOptions.ShowHelp or ((ChatOptions.ModelDir = '') and
    (AgentOptions.Provider.Provider = npLocal)) then
  begin
    PrintUsage();
    if ChatOptions.ShowHelp then Halt(0);
    Halt(1);
  end;
  ResolveProvider(AgentOptions, ChatOptions);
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
