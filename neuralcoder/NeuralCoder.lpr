program NeuralCoder;
(*
NeuralCoder: a terminal coding agent. A language model works on a task by
writing shell commands inside <runcode></runcode>; the program runs them, sends
their output back to the model, and repeats until the model gives its
<final_answer></final_answer>.

  NeuralCoder /path/to/model
  NeuralCoder /path/to/model --auto-approve on -p "list the largest files"

The model is a checkpoint loaded into this process (nclocalbackend.pas), which
takes the options of ChatTerminal, or a model of an OpenAI-style or Anthropic
server (ncproviders.pas). Without a task it starts an interactive session
(ncrepl.pas). The loop is in ncagent.pas, the tag parser
in nctags.pas, the command runner in nccommand.pas and the prompts in
ncprompt.pas; ncapproval.pas asks before commands run. nctools.pas finds the tool
programs the model may call (nctree.lpr, ncedit.lpr and the ones of the user).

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
  {$IFDEF UNIX}BaseUnix,{$ENDIF} Classes, SysUtils,
  neuralchatengine, ncbackend, ncapproval, ncagent, nclocalbackend,
  nchttpbackend, ncproviders, ncprompt, StrUtils, nccommand, ncfiles, nctools, ncmessages,
  ncmemberstart, ncstartrequest, ncrepl, nclisten, ncselftest;

type
  TAgentOptions = record
    AutoApprove: TNCSwitch;
    MaxSteps: integer;
    CommandTimeoutSeconds: integer;
    HasMaxNewTokens: boolean;
    HasTask: boolean; // -p was given
    LoadsInstructions: boolean;
    Provider: TNCProviderOptions;
  end;

  // Coded by Claude (AI).
  TTerminal = class(TNCReplTerminal)
  private
    FMarker: TNCTextMarker; // nil: PrintModelText changes nothing
    {$IFDEF UNIX}
    FPendingInput: string;  // read, but behind the last line
    {$ENDIF}
    procedure WriteText(const S: string);
  public
    constructor Create(MarksModelText: boolean);
    destructor Destroy(); override;
    // Text of NeuralCoder itself, which may hold ANSI styles.
    procedure PrintText(const S: string); override;
    // Text that holds output of the model or of a command.
    procedure PrintModelText(const S: string); override;
    procedure PrintNotice(const S: string);
    // Leaves the editing of the line to the terminal.
    function ReadLine(const Prompt: string; out Line: string): TNCLineResult;
      override;
  end;

constructor TTerminal.Create(MarksModelText: boolean);
begin
  inherited Create();
  if MarksModelText then
    FMarker := TNCTextMarker.Create(@WriteText, OutputShowsStyles());
end;

destructor TTerminal.Destroy();
begin
  FMarker.Free;
  inherited Destroy();
end;

procedure TTerminal.WriteText(const S: string);
begin
  Write(S);
  Flush(System.Output);
end;

procedure TTerminal.PrintText(const S: string);
begin
  if Assigned(FMarker) then FMarker.Finish();
  WriteText(S);
end;

procedure TTerminal.PrintModelText(const S: string);
begin
  if Assigned(FMarker) then FMarker.Add(S)
  else WriteText(S);
end;

procedure TTerminal.PrintNotice(const S: string);
begin
  WriteLn(StdErr, S);
  Flush(StdErr); // the log file of a listener gets the lines in their order
end;

function TTerminal.ReadLine(const Prompt: string; out Line: string): TNCLineResult;
{$IFDEF UNIX}
// Not ReadLn: it goes on reading when Ctrl-C interrupts it.
var
  Buffer: array[0..4095] of char;
  Piece: string;
  ByteCount: TSSize;
  LineLength: integer;
begin
  PrintText(Prompt);
  Line := '';
  repeat
    LineLength := Pos(#10, FPendingInput) - 1;
    if LineLength >= 0 then
    begin
      Line := Copy(FPendingInput, 1, LineLength);
      Delete(FPendingInput, 1, LineLength + 1);
      exit(nlrLine);
    end;
    ByteCount := FpRead(StdInputHandle, Buffer, SizeOf(Buffer));
    if (ByteCount < 0) and (FpGetErrno() = ESysEINTR) then
    begin
      FPendingInput := '';
      PrintText(LineEnding);
      exit(nlrInterrupted);
    end;
    if ByteCount <= 0 then
    begin
      Line := FPendingInput;
      FPendingInput := '';
      if Line = '' then exit(nlrEnd);
      exit(nlrLine);
    end;
    SetString(Piece, PChar(@Buffer), ByteCount);
    FPendingInput := FPendingInput + Piece;
  until false;
end;
{$ELSE}
begin
  PrintText(Prompt);
  Line := '';
  if EOF(System.Input) then exit(nlrEnd);
  System.ReadLn(Line);
  Result := nlrLine;
end;
{$ENDIF}

procedure PrintUsage();
begin
  WriteLn('Usage: NeuralCoder <model> [options]             (interactive)');
  WriteLn('       NeuralCoder <model> [options] -p "task"');
  WriteLn('       echo "task" | NeuralCoder <model> [options]');
  WriteLn('       NeuralCoder --provider openai|anthropic [options] [-p "task"]');
  WriteLn('       NeuralCoder ', csListenCommand, ' <model>|--provider NAME [options]');
  WriteLn('       NeuralCoder --selftest');
  WriteLn;
  WriteLn('<model> is a HuggingFace-style model directory or a .gguf file.');
  WriteLn;
  WriteLn('Agent options:');
  WriteLn('  -p "task"             the task; without it, the text piped into stdin or,');
  WriteLn('                        on a terminal, an interactive session (see /help)');
  WriteLn('  --auto-approve on|off run the commands of the model without asking');
  WriteLn('                        (default: ', csAutoApproveVariable, ', else off)');
  WriteLn('  --max-steps N         model replies before the turn ends without an');
  WriteLn('                        answer (default ', csDefaultMaxSteps, ')');
  WriteLn('  --command-timeout N   seconds before running commands are killed');
  WriteLn('                        (default ', csDefaultCommandTimeoutSeconds, ')');
  WriteLn('  --load-instructions   give the model the notes in ', csInstructionFiles[0],
    ' or ', csInstructionFiles[1]);
  WriteLn('                        of the working directory');
  WriteLn('  --system "msg"        is appended to the system prompt of NeuralCoder');
  WriteLn('  The model may call the tool programs beside NeuralCoder and the executables in');
  WriteLn('  the directories of ', csToolDirectoriesVariable, ', which answer --describe and --help.');
  WriteLn('  With an agent name in ', csAgentNameVariable, ' it exchanges messages with');
  WriteLn('  other agents (', csMessageToolName, ') in the folders of');
  WriteLn('  ', csMessageFoldersVariable, ', one per line. NeuralCoder ', csListenCommand, ' works');
  WriteLn('  without a user: each new message is a task. It needs both variables and');
  WriteLn('  auto-approve on, and looks for messages every ', csMessagePollVariable);
  WriteLn('  (default ', csDefaultMessagePollSeconds, '). SIGTERM ends it, and so do as many tokens as');
  WriteLn('  ', csMaxSessionTokensVariable, ' allows, with exit code 1.');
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
  WriteLn('  --prompt-cache on|1h|off  anthropic: the server keeps the conversation for');
  WriteLn('                        5 minutes (on) or an hour after each request, so');
  WriteLn('                        that the next one costs less (default: on, with');
  WriteLn('                        another --endpoint off)');
  WriteLn('  --pictures on|off     send the pictures that ', csShowToolName, ' shows to the model');
  WriteLn('                        (default: anthropic and local vision checkpoints on,');
  WriteLn('                        openai off)');
  WriteLn('  --context-length N    tokens the model can hold: old steps are shortened');
  WriteLn('                        before the conversation exceeds it (default:');
  WriteLn('                        ', csContextLengthVariable, ', else unknown)');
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

var
  // Of NeuralCoder listen, from when it starts.
  ListenerStatus: TNCListenerStatus = nil;
  StatusOutput: TTerminal = nil;

procedure Fail(const ErrorMsg: string);
begin
  // The message may come from a server.
  WriteLn(StdErr, 'Error: ', MarkControlCharacters(ErrorMsg, false));
  if Assigned(ListenerStatus) then
    ListenerStatus.Enter('ended', 0, 'stopped by an error while starting');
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
  Options.HasTask := false;
  Options.LoadsInstructions := false;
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
    else if Flag = '--pictures' then Options.Provider.Pictures := TakeOnOff()
    else if Flag = csContextLengthFlag then
      Options.Provider.ContextLength := TakePositiveInteger()
    else if Flag = '--effort' then
      Options.Provider.Effort := LowerCase(TakeValue())
    else if Flag = '--prompt-cache' then
      Options.Provider.PromptCache := LowerCase(TakeValue())
    else if Flag = '--max-new-tokens' then
    begin
      Options.HasMaxNewTokens := true; // ParseArgs reads the value
      Inc(ArgPos, 2);
    end
    else if Flag = '--load-instructions' then
    begin
      Options.LoadsInstructions := true;
      Args.Delete(ArgPos);
    end
    // The value of -p or --system may read like a flag.
    else if (Flag = '-p') or (Flag = '--system') then
    begin
      if Flag = '-p' then Options.HasTask := true;
      Inc(ArgPos, 2);
    end
    else Inc(ArgPos);
  end;
end;

// Completes Options with what ParseArgs and the environment gave.
procedure ResolveProvider(var Options: TAgentOptions;
  const ChatOptions: TChatOptions);
var
  Problem, Warning: string;
begin
  ResolveContextLength(Options.Provider,
    GetEnvironmentVariable(csContextLengthVariable), Warning);
  if Warning <> '' then WriteLn(StdErr, Warning);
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
var
  LocalOptions: TChatOptions;
begin
  if Options.Provider = npLocal then
  begin
    LocalOptions := ChatOptions;
    if Options.Pictures = nswOff then LocalOptions.NoVision := true;
    exit(TNCLocalBackend.Create(LocalOptions, OnNotice));
  end;
  Result := CreateProviderBackend(Options);
  TNCHttpBackend(Result).OnNotice := OnNotice;
end;

// Works on the task and prints its outcome, then its usage, also after an error of
// the model; true when it was answered.
function RunOneShot(AgentLoop: TNCAgentLoop; Terminal: TTerminal;
  const Task: string): boolean;
var
  TurnResult: TNCTurnResult;
begin
  try
    BeginInterruptible(AgentLoop);
    try
      TurnResult := AgentLoop.RunTurn(Task);
    finally
      EndInterruptible();
    end;
    Result := TurnResult = ntrAnswered;
    if Result then
    begin
      Terminal.PrintText(LineEnding + 'Final answer:' + LineEnding);
      Terminal.PrintModelText(AgentLoop.FinalAnswer);
      Terminal.PrintText(LineEnding);
    end
    else Terminal.PrintNotice(LineEnding + TurnProblem(AgentLoop, TurnResult));
  finally
    Terminal.PrintNotice(TurnUsage(AgentLoop));
  end;
end;

procedure RunInteractive(AgentLoop: TNCAgentLoop; Backend: TNCBackend;
  Approval: TNCApproval; Terminal: TTerminal; const LocalModel, Instructions: string);
var
  Repl: TNCRepl;
begin
  Repl := TNCRepl.Create(AgentLoop, Backend, Approval, Terminal, LocalModel);
  try
    Repl.Instructions := Instructions;
    Repl.Run();
  finally
    Repl.Free;
  end;
end;

// False when its session budget ended the listener.
function RunListener(AgentLoop: TNCAgentLoop; Terminal: TTerminal;
  const Instructions: string): boolean;
var
  Listener: TNCListener;
  Warning: string;
begin
  Listener := TNCListener.Create(AgentLoop, ListenerStatus, @Terminal.PrintText,
    @Terminal.PrintModelText);
  try
    Listener.Instructions := Instructions;
    Listener.MaxTokens := MaxSessionTokens(Warning);
    if Warning <> '' then Terminal.PrintNotice(Warning);
    {$IFDEF UNIX}
    CatchListenerSignals(Listener);
    {$ENDIF}
    Listener.Run();
    Result := not Listener.IsBudgetSpent;
  finally
    {$IFDEF UNIX}
    CatchListenerSignals(nil);
    {$ENDIF}
    Listener.Free;
  end;
end;

// The agents that this one started end with it.
procedure StopMembersAtExit(const Settings: TNCMessageSettings; Terminal: TTerminal);
begin
  if Settings.AgentName = '' then exit;
  try
    Terminal.PrintText(StopOwnMembers(Settings));
  except
    on E: Exception do Terminal.PrintNotice('Could not stop the agents started by ' +
      Settings.AgentName + ': ' + E.Message);
  end;
end;

// Runs the task, a session when IsInteractive, or the listener when there is a
// ListenerStatus; false for a task without answer or a spent session budget.
function RunAgent(const ChatOptions: TChatOptions; const AgentOptions: TAgentOptions;
  const MessageSettings: TNCMessageSettings; AutoApprove, IsInteractive: boolean;
  const Task: string): boolean;
var
  Terminal: TTerminal;
  Backend: TNCBackend;
  Approval: TNCApproval;
  AgentLoop: TNCAgentLoop;
  Instructions, Notice: string;
begin
  Result := true;
  Backend := nil;
  AgentLoop := nil;
  // A session is always marked: auto-approve may change while it runs.
  Terminal := TTerminal.Create(IsInteractive or ModelTextIsMarked(
    HandleIsTerminal(StdOutputHandle), AutoApprove));
  Approval := TNCApproval.Create(@Terminal.PrintText, OutputShowsStyles());
  try
    Backend := CreateBackend(ChatOptions, AgentOptions.Provider,
      @Terminal.PrintNotice);
    Approval.AutoApprove := AutoApprove;
    AgentLoop := TNCAgentLoop.Create(Backend, Approval,
      ChatOptions.SystemPrompt, @Terminal.PrintModelText);
    AgentLoop.MaxSteps := AgentOptions.MaxSteps;
    AgentLoop.CommandTimeoutSeconds := AgentOptions.CommandTimeoutSeconds;
    AgentLoop.Tools := FindInstalledTools(Notice);
    if Notice <> '' then Terminal.PrintNotice(MarkControlCharacters(Notice, false));
    AgentLoop.MessageSettings := MessageSettings;
    Instructions := '';
    if AgentOptions.LoadsInstructions then
    begin
      Instructions := LoadInstructions(AgentLoop.WorkingDirectory, Notice);
      Terminal.PrintNotice(MarkControlCharacters(Notice, false));
    end;
    if Assigned(ListenerStatus) then
      exit(RunListener(AgentLoop, Terminal, Instructions));
    {$IFDEF UNIX}
    CatchInterrupts();
    {$ENDIF}
    try
      if IsInteractive then
        RunInteractive(AgentLoop, Backend, Approval, Terminal, ChatOptions.ModelDir,
          Instructions)
      else Result := RunOneShot(AgentLoop, Terminal,
        PrependInstructions(Task, Instructions));
    finally
      StopMembersAtExit(MessageSettings, Terminal);
    end;
  finally
    AgentLoop.Free;
    Backend.Free;
    Approval.Free;
    Terminal.Free;
  end;
end;

// What NeuralCoder listen checks and does before it loads the model.
procedure PrepareListener(var Settings: TNCMessageSettings; AutoApprove: boolean);
{$IFDEF UNIX}
var
  NullFile: THandle;
{$ENDIF}
begin
  if Settings.AgentName = '' then Fail(csListenerNeedsMessages);
  if not AutoApprove then
    Fail('NeuralCoder ' + csListenCommand + ' has nobody to ask for approval. ' +
      csNoTerminalAdvice);
  Settings.IsListener := true;
  {$IFDEF UNIX}
  // Neither the listener nor its commands read the input of the caller.
  NullFile := FpOpen('/dev/null', O_RDONLY);
  FpDup2(NullFile, StdInputHandle);
  if NullFile > StdErrorHandle then FpClose(NullFile);
  {$ENDIF}
  // The terminal of RunAgent does not exist yet.
  StatusOutput := TTerminal.Create({MarksModelText=}false);
  ListenerStatus := TNCListenerStatus.Create(Settings, @StatusOutput.PrintText);
  ListenerStatus.Enter('starting');
end;

var
  Args: TStringList;
  Arguments: TStringArray;
  MessageSettings: TNCMessageSettings;
  ChatOptions: TChatOptions;
  AgentOptions: TAgentOptions;
  Task, Warning: string;
  ArgPos: integer;
  AutoApprove, IsInteractive, IsListener, Succeeded: boolean;
begin
  Args := TStringList.Create();
  Arguments := nil;
  SetLength(Arguments, ParamCount);
  for ArgPos := 1 to ParamCount do
  begin
    Args.Add(ParamStr(ArgPos));
    Arguments[ArgPos - 1] := ParamStr(ArgPos);
  end;
  IsListener := ParamStr(1) = csListenCommand;
  if IsListener then Args.Delete(0);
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
  AutoApprove := ResolveAutoApprove(AgentOptions.AutoApprove,
    GetEnvironmentVariable(csAutoApproveVariable), Warning);
  if Warning <> '' then WriteLn(StdErr, Warning);
  try
    MessageSettings := LoadMessageSettings();
  except
    on E: ENCMessageError do Fail(E.Message);
  end;
  if IsListener then
  begin
    if AgentOptions.HasTask then
      Fail('NeuralCoder ' + csListenCommand + ' takes no -p: its tasks are messages');
    PrepareListener(MessageSettings, AutoApprove);
  end;
  if MessageSettings.AgentName <> '' then
  begin
    ClaimLeadership(MessageSettings, Warning);
    Write(StdErr, Warning);
  end;
  ResolveProvider(AgentOptions, ChatOptions);
  if MessageSettings.AgentName <> '' then
  begin
    ExportMemberSettings(MemberArguments(Arguments, ChatOptions.ModelDir),
      IfThen(AgentOptions.Provider.Key <> '',
      csKeyVariables[AgentOptions.Provider.Provider]));
    ServeStartRequests(MessageSettings.AgentName,
      csKeyVariables[AgentOptions.Provider.Provider], AgentOptions.Provider.Key);
  end;
  Task := ChatOptions.Prompt;
  IsInteractive := not IsListener and not AgentOptions.HasTask and
    HandleIsTerminal(StdInputHandle);
  if not IsListener then
  begin
    if (Task = '') and not HandleIsTerminal(StdInputHandle) then Task := ReadStdin();
    if not IsInteractive and (Trim(Task) = '') then
      Fail('no task: use -p "task" or pipe the task in');
  end;
  if not AutoApprove and (ApprovalKeySource() = nksNone) then
    Fail('cannot ask for approval: no terminal to read a key from. ' +
      csNoTerminalAdvice);
  Succeeded := false;
  try
    Succeeded := RunAgent(ChatOptions, AgentOptions, MessageSettings, AutoApprove,
      IsInteractive, Task);
  except
    on E: Exception do Fail(E.Message);
  end;
  if not Succeeded then Halt(1);
end.
