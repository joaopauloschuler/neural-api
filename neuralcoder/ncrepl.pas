unit ncrepl;

(*
ncrepl: the interactive session of NeuralCoder: tasks, slash commands and shell
commands typed by the user, on one conversation. The commands follow the ones of
beyond-python-smolagents (bpsa).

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
  ncbackend, ncapproval, ncagent, ncsession;

type
  TNCLineResult = (
    nlrLine,
    nlrInterrupted, // Ctrl-C at the prompt: what was typed is dropped
    nlrEnd          // Ctrl-D, or the end of the input
  );

  // What the session reads from and writes to.
  // Coded by Claude (AI).
  TNCReplTerminal = class(TObject)
  public
    // Text of NeuralCoder itself.
    procedure PrintText(const S: string); virtual; abstract;
    // Text of the model or of a command: control characters have to be marked.
    procedure PrintModelText(const S: string); virtual; abstract;
    function ReadLine(const Prompt: string; out Line: string): TNCLineResult;
      virtual; abstract;
  end;

  TNCSlashCommand = (nscAutoApprove, nscCd, nscClear, nscCompress, nscExit,
    nscHelp, nscModel, nscPwd, nscSessionLoad, nscSessionSave, nscShowConfig, nscShowStats,
    nscUndoSteps, nscUnknown);

  // Coded by Claude (AI).
  TNCRepl = class(TObject)
  private
    FAgentLoop: TNCAgentLoop;
    FBackend: TNCBackend;
    FApproval: TNCApproval;
    FTerminal: TNCReplTerminal;
    FLocalModel: string;
    FInstructions: string;
    FNeedsInstructions: boolean; // the conversation does not hold them yet
    FShellReports: string;       // of !!cmd, for the next task
    FShellPictures: TNCPictures; // and what ncshow showed in them
    FStats: TNCSessionStats;
    // One or more lines of NeuralCoder, control characters marked.
    procedure PrintLine(const S: string);
    // As PrintLine, then Styled as it is.
    procedure PrintStyledLine(const S, Styled: string);
    procedure PrintSetting(const Name, Value: string);
    procedure PrintBanner();
    procedure PrintHelp();
    procedure PrintStats();
    procedure PrintConfig();
    procedure PrintTurnSummary(Seconds: double);
    // Adds the tokens of the last turn to FStats.
    procedure CountTokens();
    function ProviderName(): string;
    function ModelName(): string;
    // '45%' of the context length, or the tokens when it is unknown.
    function ContextUse(): string;
    function ContextLengthText(): string;
    function UserPath(const Path: string): string;
    // Joins continued lines; false at the end of the input.
    function ReadInput(out Text: string): boolean;
    // Runs a command of the user; returns the text that reports it to the model, and
    // the pictures that go with it.
    function RunUserCommand(const Command: string; IsForModel: boolean;
      out Pictures: TNCPictures): string;
    procedure RunTask(const Task: string; const Pictures: TNCPictures = nil);
    procedure ChangeDirectory(const Directory: string);
    procedure ChangeModel(const Name: string);
    procedure ChangeAutoApprove(const Value: string);
    procedure ClearConversation();
    procedure CompressConversation();
    procedure UndoSteps(const CountText: string);
    procedure SaveSessionFile(const FileName: string);
    procedure LoadSessionFile(const FileName: string);
    procedure RunSlashCommand(Command: TNCSlashCommand; const Arguments: string);
  public
    // The objects stay owned by the caller; Backend is the one of AgentLoop.
    // LocalModel names the model when Backend is not a provider.
    constructor Create(AgentLoop: TNCAgentLoop; Backend: TNCBackend;
      Approval: TNCApproval; Terminal: TNCReplTerminal; const LocalModel: string);
    // Shows the banner and takes input until /exit or the end of the input.
    procedure Run();
    // Handles one input; false for /exit. No exception leaves it.
    function TakeInput(const Input: string): boolean;
    // Given to the model with the first task of each new conversation.
    property Instructions: string read FInstructions write FInstructions;
    property Stats: TNCSessionStats read FStats;
  end;

// Splits '/name arguments'; Line starts with '/'.
function ParseSlashCommand(const Line: string; out Arguments: string): TNCSlashCommand;
// The start and the end of a key, '****' for a short one.
function MaskSecret(const Value: string): string;
// The first instruction file with text in Directory as text for the model, ''
// when there is none. Notice says what was found.
function LoadInstructions(const Directory: string; out Notice: string): string;
// The percentage, with UseStyles green, yellow from csContextWarnPercent on and red
// from csContextAlertPercent on.
function ContextPercentText(Percent: integer; UseStyles: boolean): string;
// 'Steps: 3 | In: 200 | Cached: 900 | Cache write: 100 | Out: 80 | Total: 1,280' for
// the last turn of AgentLoop, without the tokens when the backend reported none. In is
// the input outside of the prompt cache; a cache count of 0 is left out.
function TurnUsage(AgentLoop: TNCAgentLoop): string;
// Why a turn ended without an answer, '' for ntrAnswered.
function TurnProblem(AgentLoop: TNCAgentLoop; TurnResult: TNCTurnResult): string;

// From here until EndInterruptible, Ctrl-C stops the work of AgentLoop, and a
// second one that comes before the work has ended ends the program.
procedure BeginInterruptible(AgentLoop: TNCAgentLoop);
procedure EndInterruptible();
{$IFDEF UNIX}
// Takes Ctrl-C over; outside of interruptible work it does nothing but end a
// read of the terminal. ReleaseInterrupts gives it back.
procedure CatchInterrupts();
procedure ReleaseInterrupts();
{$ENDIF}

implementation

uses
  {$IFDEF UNIX}BaseUnix, ctypes,{$ENDIF}
  SysUtils, StrUtils, nccommand, ncoutput, ncfiles, ncprompt, nctools, nchttpbackend,
  ncproviders, ncconversation, ncmessages, ncmemberstart, ncstartrequest;

type
  TCommandHelp = record
    Name, Parameters, Description: string;
  end;

const
  csPrompt = '> ';
  csContinuedPrompt = '. ';
  csContinuation = '\';
  csSessionExtension = '.json';
  csCommands: array[nscAutoApprove..nscUndoSteps] of TCommandHelp = (
    (Name: '/auto-approve'; Parameters: '[on|off]';
     Description: 'Toggle or set auto-approve of commands and file writes'),
    (Name: '/cd'; Parameters: 'DIR'; Description: 'Change the working directory'),
    (Name: '/clear'; Parameters: ''; Description: 'Start a new conversation'),
    (Name: '/compress'; Parameters: '';
     Description: 'Let the model summarise the old steps of the conversation'),
    (Name: '/exit'; Parameters: ''; Description: 'End NeuralCoder'),
    (Name: '/help'; Parameters: ''; Description: 'Show this help'),
    (Name: '/model'; Parameters: '[NAME]';
     Description: 'Show the model, or switch it and keep the conversation'),
    (Name: '/pwd'; Parameters: ''; Description: 'Show the working directory'),
    (Name: '/session-load'; Parameters: 'FILE';
     Description: 'Load a conversation from a JSON file'),
    (Name: '/session-save'; Parameters: 'FILE';
     Description: 'Save the conversation to a JSON file'),
    (Name: '/show-config'; Parameters: '';
     Description: 'Show the effective settings (key masked)'),
    (Name: '/show-stats'; Parameters: ''; Description: 'Show the session statistics'),
    (Name: '/undo-steps'; Parameters: '[N]';
     Description: 'Remove the last N steps from the conversation (default 1)'));

var
  InterruptibleLoop: TNCAgentLoop = nil;

procedure BeginInterruptible(AgentLoop: TNCAgentLoop);
begin
  AgentLoop.ClearStopRequest();
  InterruptibleLoop := AgentLoop;
end;

procedure EndInterruptible();
begin
  InterruptibleLoop := nil;
end;

{$IFDEF UNIX}
procedure HandleInterrupt(Signal: cint); cdecl;
var
  AgentLoop: TNCAgentLoop;
begin
  AgentLoop := InterruptibleLoop;
  if AgentLoop = nil then exit;
  if AgentLoop.StopRequested() then KillCommandsAndExit(Signal)
  else AgentLoop.RequestStop();
end;

procedure CatchInterrupts();
begin
  // An ignored SIGINT (nohup, a background job) stays ignored.
  if Pointer(ReplaceSignalHandler(SIGINT, @HandleInterrupt)) = Pointer(SIG_IGN) then
    FpSignal(SIGINT, SignalHandler(SIG_IGN));
end;

procedure ReleaseInterrupts();
begin
  FpSignal(SIGINT, SignalHandler(SIG_DFL));
end;
{$ENDIF}

function ParseSlashCommand(const Line: string; out Arguments: string): TNCSlashCommand;
var
  NameLength: integer;
  Name: string;
begin
  NameLength := 0;
  while (NameLength < Length(Line)) and (Line[NameLength + 1] > ' ') do
    Inc(NameLength);
  Name := LowerCase(Copy(Line, 1, NameLength));
  Arguments := Trim(Copy(Line, NameLength + 1, MaxInt));
  for Result := Low(csCommands) to High(csCommands) do
    if csCommands[Result].Name = Name then exit;
  Result := nscUnknown;
end;

function MaskSecret(const Value: string): string;
begin
  if Value = '' then Result := '(not set)'
  else if Length(Value) < 12 then Result := '****'
  else Result := Copy(Value, 1, 4) + '...' + RightStr(Value, 4);
end;

function LoadInstructions(const Directory: string; out Notice: string): string;
var
  FilePos: integer;
  FileName, Content: string;
begin
  Result := '';
  Notice := '';
  for FilePos := 0 to High(csInstructionFiles) do
  begin
    FileName := IncludeTrailingPathDelimiter(Directory) + csInstructionFiles[FilePos];
    if not FileExists(FileName) then continue;
    try
      Content := Trim(ReadTextFile(FileName));
    except
      on E: Exception do
      begin
        Notice := Notice + 'Not loaded: ' + E.Message + LineEnding;
        continue;
      end;
    end;
    if Content = '' then continue;
    Notice := Notice + 'Loaded: ' + FileName;
    exit(InstructionNotes(csInstructionFiles[FilePos], Content));
  end;
  Notice := Notice + 'No instruction file found in ' + Directory;
end;

function TurnProblem(AgentLoop: TNCAgentLoop; TurnResult: TNCTurnResult): string;
begin
  case TurnResult of
    ntrAnswered: Result := '';
    ntrStepLimit:
      if AgentLoop.EndedOnSameReply then Result := Format('[no final answer: the model' +
        ' wrote the same reply %d times, without commands or an answer]',
        [csMaxSameReplies])
      else Result := '[no final answer after ' + IntToStr(AgentLoop.MaxSteps) +
        ' steps; --max-steps raises the limit]';
    ntrNotApproved: Result := 'Execution rejected by user.';
    ntrContextFull:
      if (AgentLoop.ContextLength() = 0) or
        (AgentLoop.ContextTokens() < AgentLoop.ContextLength()) then
        Result := '[no final answer: the model reports that the conversation does not' +
          ' fit its context length; ' + csContextLengthFlag + ' N tells NeuralCoder' +
          ' that length, so that old steps are shortened in time]'
      else Result := Format('[no final answer: the system prompt, the tasks and the last' +
        ' step take %d tokens and do not fit the context length of %d tokens; --ctx' +
        ' sets it for a local model, %s for a provider]', [AgentLoop.ContextTokens(),
        AgentLoop.ContextLength(), csContextLengthFlag]);
    ntrStopped: Result := 'Stopped by the user.';
  end;
end;

function ContextPercentText(Percent: integer; UseStyles: boolean): string;
var
  Color: string;
begin
  Result := IntToStr(Percent) + '%';
  if not UseStyles then exit;
  if Percent >= csContextAlertPercent then Color := '31'
  else if Percent >= csContextWarnPercent then Color := '33'
  else Color := '32';
  Result := #27'[' + Color + 'm' + Result + #27'[0m';
end;

function WithThousands(Value: Int64): string;
begin
  Result := Format('%.0n', [Value * 1.0]);
end;

function TurnUsage(AgentLoop: TNCAgentLoop): string;
begin
  Result := 'Steps: ' + IntToStr(AgentLoop.TurnSteps);
  with AgentLoop do
  begin
    if TurnInputTokens + TurnOutputTokens = 0 then exit;
    Result := Result + ' | In: ' + WithThousands(TurnInputTokens - TurnCachedTokens -
      TurnCacheWriteTokens);
    if TurnCachedTokens > 0 then
      Result := Result + ' | Cached: ' + WithThousands(TurnCachedTokens);
    if TurnCacheWriteTokens > 0 then
      Result := Result + ' | Cache write: ' + WithThousands(TurnCacheWriteTokens);
    Result := Result + ' | Out: ' + WithThousands(TurnOutputTokens) + ' | Total: ' +
      WithThousands(TurnInputTokens + TurnOutputTokens);
  end;
end;

function OnOff(Value: boolean): string;
begin
  Result := IfThen(Value, 'on', 'off');
end;

function StepsText(Count: integer): string;
begin
  Result := IntToStr(Count) + IfThen(Count = 1, ' step', ' steps');
end;

// The start of S on one line.
function OneLinePreview(const S: string): string;
const
  csPreviewBytes = 60;
begin
  Result := CutLine(StringReplace(Trim(S), #10, ' ', [rfReplaceAll]), csPreviewBytes);
end;

{ TNCRepl }

constructor TNCRepl.Create(AgentLoop: TNCAgentLoop; Backend: TNCBackend;
  Approval: TNCApproval; Terminal: TNCReplTerminal; const LocalModel: string);
begin
  inherited Create();
  FAgentLoop := AgentLoop;
  FBackend := Backend;
  FApproval := Approval;
  FTerminal := Terminal;
  FLocalModel := LocalModel;
  FNeedsInstructions := true;
end;

procedure TNCRepl.PrintStyledLine(const S, Styled: string);
begin
  FTerminal.PrintText(MarkControlCharacters(S, false) + Styled + LineEnding);
end;

procedure TNCRepl.PrintLine(const S: string);
begin
  PrintStyledLine(S, '');
end;

procedure TNCRepl.PrintSetting(const Name, Value: string);
begin
  PrintLine('  ' + PadRight(Name, 20) + Value);
end;

function TNCRepl.ProviderName(): string;
begin
  if FBackend is TNCHttpBackend then
    Result := csProviderNames[TNCHttpBackend(FBackend).Options.Provider]
  else Result := csProviderNames[npLocal];
end;

function TNCRepl.ModelName(): string;
begin
  if FBackend is TNCHttpBackend then Result := TNCHttpBackend(FBackend).Model
  else Result := FLocalModel;
end;

function TNCRepl.ContextUse(): string;
begin
  if FBackend.ContextLength() = 0 then
    Result := WithThousands(FAgentLoop.ContextTokens()) + ' tokens'
  else Result := ContextPercentText(ContextPercent(FAgentLoop.ContextTokens(),
    FBackend.ContextLength()), OutputShowsStyles());
end;

function TNCRepl.ContextLengthText(): string;
begin
  if FBackend.ContextLength() = 0 then
    exit('unknown (' + csContextLengthFlag + ' or ' + csContextLengthVariable +
      ' tells it)');
  Result := WithThousands(FBackend.ContextLength()) + ' tokens (';
  if FBackend is TNCHttpBackend then
    Result := Result + TNCHttpBackend(FBackend).Options.ContextLengthSource + ')'
  else Result := Result + 'the loaded model; --ctx)';
end;

function TNCRepl.UserPath(const Path: string): string;
begin
  Result := Path;
  if (Path = '~') or AnsiStartsStr('~/', Path) then
    Result := ExcludeTrailingPathDelimiter(GetUserDir()) + Copy(Path, 2, MaxInt);
  Result := ResolveWriteTarget(Result, FAgentLoop.WorkingDirectory);
end;

procedure TNCRepl.PrintBanner();
begin
  PrintLine('NeuralCoder');
  PrintSetting('Provider', ProviderName());
  PrintSetting('Model', ModelName());
  PrintSetting('Working directory', FAgentLoop.WorkingDirectory);
  PrintSetting('Auto-approve', OnOff(FApproval.AutoApprove));
  PrintLine('Type /help for commands, /exit to quit. A ' + csContinuation +
    ' at the end of a line continues the task on the next line.');
end;

procedure TNCRepl.PrintHelp();
var
  Command: TNCSlashCommand;

  procedure PrintEntry(const Name, Description: string);
  begin
    PrintLine('  ' + PadRight(Name, 26) + Description);
  end;

begin
  PrintEntry('!COMMAND', 'Run an OS command (the agent does not see the output)');
  PrintEntry('!!COMMAND', 'Run an OS command; the output goes to the agent with' +
    ' the next task');
  PrintEntry('!!!COMMAND', 'Run an OS command and send the output to the agent' +
    ' at once');
  for Command := Low(csCommands) to High(csCommands) do
    with csCommands[Command] do
      PrintEntry(Trim(Name + ' ' + Parameters), Description);
  PrintLine('  Any other line is a task. A ' + csContinuation + ' at its end' +
    ' continues it on the next line.');
  PrintLine('  Ctrl-C stops the running task and keeps the conversation; Ctrl-D' +
    ' quits.');
end;

procedure TNCRepl.PrintStats();
var
  TotalTokens: Int64;
begin
  TotalTokens := FStats.InputTokens + FStats.OutputTokens;
  PrintLine('Session statistics');
  PrintSetting('Turns', IntToStr(FStats.Turns));
  PrintSetting('Total time', Format('%.1fs', [FStats.Seconds]));
  if TotalTokens > 0 then
  begin
    PrintSetting('Input tokens', WithThousands(FStats.InputTokens -
      FStats.CachedTokens - FStats.CacheWriteTokens));
    if FStats.CachedTokens > 0 then
      PrintSetting('Cached tokens', WithThousands(FStats.CachedTokens));
    if FStats.CacheWriteTokens > 0 then
      PrintSetting('Cache write tokens', WithThousands(FStats.CacheWriteTokens));
    PrintSetting('Output tokens', WithThousands(FStats.OutputTokens));
    PrintSetting('Total tokens', WithThousands(TotalTokens));
  end;
  if FStats.Turns > 0 then
  begin
    PrintSetting('Average time/turn', Format('%.1fs', [FStats.Seconds / FStats.Turns]));
    if TotalTokens > 0 then
      PrintSetting('Average tokens/turn', WithThousands(TotalTokens div FStats.Turns));
  end;
  PrintSetting('Conversation', StepsText(FAgentLoop.StepCount()));
  if FBackend.ContextLength() = 0 then PrintSetting('Context', ContextUse())
  else PrintStyledLine('  ' + PadRight('Context', 20) +
    WithThousands(FAgentLoop.ContextTokens()) + ' of ' +
    WithThousands(FBackend.ContextLength()) + ' tokens, ', ContextUse());
end;

procedure TNCRepl.PrintConfig();
var
  Folder: TNCMessageFolder;
  Options: TNCProviderOptions;
begin
  PrintLine('Effective settings');
  PrintSetting('Provider', ProviderName());
  PrintSetting('Model', ModelName());
  if FBackend is TNCHttpBackend then
  begin
    Options := TNCHttpBackend(FBackend).Options;
    PrintSetting('Endpoint', Options.Endpoint);
    PrintSetting('API key', MaskSecret(Options.Key));
    PrintSetting('Effort', IfThen(Options.Effort = '', '(not sent)', Options.Effort));
    if Options.PromptCache <> '' then
      PrintSetting('Prompt cache', Options.PromptCache);
    if (Options.MaxTokens = 0) and (Options.Provider = npAnthropic) then
      Options.MaxTokens := csAnthropicMaxTokens;
    PrintSetting('Max new tokens', IfThen(Options.MaxTokens = 0, '(not sent)',
      IntToStr(Options.MaxTokens)));
    if Options.HasTemperature then
      PrintSetting('Temperature', FormatFloat('0.######', Options.Temperature));
  end;
  PrintSetting('Pictures', IfThen(FBackend.TakesPictures(),
    'sent to the model (' + csShowToolName + ')', 'not sent'));
  PrintSetting('Context length', ContextLengthText());
  PrintSetting('Command output', 'up to ' + WithThousands(FAgentLoop.MaxOutputChars()) +
    ' bytes');
  PrintSetting('Max steps', IntToStr(FAgentLoop.MaxSteps));
  PrintSetting('Command timeout', IntToStr(FAgentLoop.CommandTimeoutSeconds) + 's');
  PrintSetting('Auto-approve', OnOff(FApproval.AutoApprove));
  PrintSetting('Working directory', FAgentLoop.WorkingDirectory);
  PrintSetting('Tools', ToolNames(FAgentLoop.Tools));
  PrintSetting('Agent name', IfThen(FAgentLoop.MessageSettings.AgentName = '',
    '(not set)', FAgentLoop.MessageSettings.AgentName));
  for Folder in FAgentLoop.MessageSettings.Folders do
    PrintSetting('Message folder', Folder.Path);
  PrintSetting('Instructions', IfThen(FInstructions = '', 'none', 'loaded'));
end;

procedure TNCRepl.CountTokens();
begin
  Inc(FStats.InputTokens, FAgentLoop.TurnInputTokens);
  Inc(FStats.CachedTokens, FAgentLoop.TurnCachedTokens);
  Inc(FStats.CacheWriteTokens, FAgentLoop.TurnCacheWriteTokens);
  Inc(FStats.OutputTokens, FAgentLoop.TurnOutputTokens);
end;

procedure TNCRepl.PrintTurnSummary(Seconds: double);
begin
  PrintStyledLine(Format('Turn %d | %.1fs | ', [FStats.Turns, Seconds]) +
    TurnUsage(FAgentLoop) + ' | Memory: ' + StepsText(FAgentLoop.StepCount()) +
    ' | Auto-approve: ' + OnOff(FApproval.AutoApprove) + ' | Context: ', ContextUse());
end;

function TNCRepl.RunUserCommand(const Command: string; IsForModel: boolean;
  out Pictures: TNCPictures): string;
var
  CommandResult: TNCCommandResult;
  OutputFiles: TNCOutputFiles;
  Note: string;
begin
  OutputFiles := nil;
  if IsForModel then OutputFiles := FAgentLoop.OutputFiles;
  BeginInterruptible(FAgentLoop);
  try
    CommandResult := RunCommandBlock(Command, FBackend.TakesPictures(),
      FAgentLoop.CommandTimeoutSeconds, FAgentLoop.MaxOutputChars(),
      FAgentLoop.WorkingDirectory, @FAgentLoop.StopRequested, Pictures,
      @FTerminal.PrintModelText, OutputFiles);
  finally
    EndInterruptible();
  end;
  Result := CommandResult.Output;
  if (Result <> '') and not AnsiEndsStr(#10, Result) then
  begin
    Result := Result + LineEnding;
    FTerminal.PrintText(LineEnding);
  end;
  Note := '';
  if CommandResult.Stopped then Note := '[stopped by the user]'
  else if CommandResult.TimedOut then
    Note := Format('[stopped at the time limit of %d seconds]',
      [FAgentLoop.CommandTimeoutSeconds])
  else if CommandResult.ExitCode <> 0 then
    Note := '[exit code ' + IntToStr(CommandResult.ExitCode) + ']';
  if Note <> '' then
  begin
    PrintLine(Note);
    Result := Result + Note + LineEnding;
  end;
  Result := '<shell>' + LineEnding + '<cmd>' + Command + '</cmd>' + LineEnding +
    '<output>' + LineEnding + Result + '</output>' + LineEnding + '</shell>';
end;

procedure TNCRepl.RunTask(const Task: string; const Pictures: TNCPictures);
var
  TaskPictures: TNCPictures;
  FullTask, Failure: string;
  TurnResult: TNCTurnResult;
  StartTime: QWord;
  Seconds: double;
begin
  FullTask := Task;
  if FNeedsInstructions then FullTask := PrependInstructions(Task, FInstructions);
  FNeedsInstructions := false;
  FullTask := FullTask + FShellReports;
  FShellReports := '';
  // In the order of the text.
  TaskPictures := Copy(Pictures);
  AddPictures(TaskPictures, FShellPictures);
  FShellPictures := nil;
  Failure := '';
  StartTime := GetTickCount64();
  BeginInterruptible(FAgentLoop);
  try
    TurnResult := FAgentLoop.RunTurn(FullTask, TaskPictures);
    Failure := TurnProblem(FAgentLoop, TurnResult);
    if TurnResult = ntrStopped then
      Failure := Failure + ' The conversation is kept.'
    else if TurnResult = ntrContextFull then
      Failure := Failure + LineEnding + '/compress summarises the old steps,' +
        ' /undo-steps makes room, /clear starts a new conversation.';
  except
    on E: Exception do Failure := 'Error: ' + E.Message;
  end;
  EndInterruptible();
  Seconds := (GetTickCount64() - StartTime) / 1000;
  Inc(FStats.Turns);
  FStats.Seconds := FStats.Seconds + Seconds;
  CountTokens();
  FTerminal.PrintText(LineEnding);
  if Failure <> '' then PrintLine(Failure)
  else
  begin
    PrintLine('Final answer:');
    FTerminal.PrintModelText(FAgentLoop.FinalAnswer);
    FTerminal.PrintText(LineEnding);
  end;
  PrintTurnSummary(Seconds);
end;

procedure TNCRepl.ChangeDirectory(const Directory: string);
var
  Target: string;
begin
  if Directory = '' then
  begin
    PrintLine('Usage: /cd DIR');
    exit;
  end;
  Target := UserPath(Directory);
  if not DirectoryExists(Target) then PrintLine('Error: no directory ' + Target)
  {$IFDEF UNIX}
  else if FpAccess(Target, X_OK) <> 0 then
    PrintLine('Error: no permission to enter ' + Target)
  {$ENDIF}
  else
  begin
    FAgentLoop.WorkingDirectory := Target;
    PrintLine('Changed to ' + FAgentLoop.WorkingDirectory);
  end;
end;

procedure TNCRepl.ChangeModel(const Name: string);
var
  PreviousName: string;
begin
  PreviousName := ModelName();
  if Name = '' then
    PrintLine('Current model: ' + PreviousName + ' (' + ProviderName() + ')')
  else if FBackend is TNCHttpBackend then
  begin
    TNCHttpBackend(FBackend).Model := Name;
    ExportMemberModel(Name);
    PrintLine('Model switched: ' + PreviousName + ' -> ' + Name);
  end
  else PrintLine('Model unchanged: ' + PreviousName + '. A local model is chosen' +
    ' when NeuralCoder starts.');
end;

procedure TNCRepl.ChangeAutoApprove(const Value: string);
begin
  case LowerCase(Value) of
    'on': FApproval.AutoApprove := true;
    'off': FApproval.AutoApprove := false;
    '': FApproval.AutoApprove := not FApproval.AutoApprove;
  else
    PrintLine('Usage: /auto-approve [on|off]');
    exit;
  end;
  PrintLine('Auto-approve: ' + OnOff(FApproval.AutoApprove));
end;

procedure TNCRepl.ClearConversation();
begin
  FAgentLoop.RestoreConversation(Default(TNCConversation));
  FStats := Default(TNCSessionStats);
  FShellReports := '';
  FShellPictures := nil;
  FNeedsInstructions := true;
  PrintBanner();
end;

procedure TNCRepl.CompressConversation();
var
  IsWorthIt: boolean;
begin
  BeginInterruptible(FAgentLoop);
  try
    IsWorthIt := FAgentLoop.Compress();
  finally
    EndInterruptible();
  end;
  CountTokens();
  if not IsWorthIt then
    PrintLine('Nothing to summarise: the first task and the recent steps stay as' +
      ' they are, and there is too little between them.');
end;

procedure TNCRepl.UndoSteps(const CountText: string);
var
  RequestedCount, UndoneCount: integer;
  Removed: TNCMessage;
  Kind: string;
begin
  RequestedCount := 1;
  if (CountText <> '') and (not TryStrToInt(CountText, RequestedCount) or
    (RequestedCount < 1)) then
  begin
    PrintLine('Usage: /undo-steps [N], N above 0');
    exit;
  end;
  UndoneCount := 0;
  while (UndoneCount < RequestedCount) and FAgentLoop.UndoStep(Removed) do
  begin
    Inc(UndoneCount);
    if IsSummary(Removed.Content) then Kind := 'summary'
    else Kind := IfThen(Removed.Role = nrUser, 'task', 'reply');
    PrintLine('  Removed: ' + Kind + ' - ' + OneLinePreview(Removed.Content));
  end;
  if UndoneCount = 0 then PrintLine('No steps in the conversation.')
  else PrintLine('Undone ' + StepsText(UndoneCount) + '. ' +
    StepsText(FAgentLoop.StepCount()) + ' left.');
  if FAgentLoop.StepCount() = 0 then FNeedsInstructions := true;
end;

procedure TNCRepl.SaveSessionFile(const FileName: string);
var
  Target: string;
begin
  if FileName = '' then
  begin
    PrintLine('Usage: /session-save FILE');
    exit;
  end;
  Target := UserPath(FileName);
  if not AnsiEndsStr(csSessionExtension, Target) then
    Target := Target + csSessionExtension;
  SaveSession(Target, FAgentLoop, FStats, ProviderName(), ModelName());
  PrintLine('Session saved to ' + Target + ' (' +
    StepsText(FAgentLoop.StepCount()) + ').');
end;

procedure TNCRepl.LoadSessionFile(const FileName: string);
var
  Source, SavedDirectory: string;
  LoadedStats: TNCSessionStats;
begin
  if FileName = '' then
  begin
    PrintLine('Usage: /session-load FILE');
    exit;
  end;
  Source := UserPath(FileName);
  if not FileExists(Source) and FileExists(Source + csSessionExtension) then
    Source := Source + csSessionExtension;
  if not FileExists(Source) then
  begin
    PrintLine('File not found: ' + Source);
    exit;
  end;
  LoadSession(Source, FAgentLoop, LoadedStats, SavedDirectory);
  FStats := LoadedStats;
  FNeedsInstructions := FAgentLoop.StepCount() = 0;
  PrintLine('Session loaded from ' + Source + ' (' +
    StepsText(FAgentLoop.StepCount()) + ').');
  if (SavedDirectory <> '') and (SavedDirectory <> FAgentLoop.WorkingDirectory) then
    PrintLine('It was saved in another working directory: /cd ' + SavedDirectory);
end;

procedure TNCRepl.RunSlashCommand(Command: TNCSlashCommand; const Arguments: string);
begin
  case Command of
    nscAutoApprove: ChangeAutoApprove(Arguments);
    nscCd: ChangeDirectory(Arguments);
    nscClear: ClearConversation();
    nscCompress: CompressConversation();
    nscExit: if FStats.Turns > 0 then PrintStats();
    nscHelp: PrintHelp();
    nscModel: ChangeModel(Arguments);
    nscPwd: PrintLine(FAgentLoop.WorkingDirectory);
    nscSessionLoad: LoadSessionFile(Arguments);
    nscSessionSave: SaveSessionFile(Arguments);
    nscShowConfig: PrintConfig();
    nscShowStats: PrintStats();
    nscUndoSteps: UndoSteps(Arguments);
  end;
end;

function TNCRepl.TakeInput(const Input: string): boolean;
var
  Text, Arguments, ShellCommand: string;
  Command: TNCSlashCommand;
  MarkCount: integer;
  Pictures: TNCPictures;
begin
  Result := true;
  Text := Trim(Input);
  if Text = '' then exit;
  try
    if Text[1] = '/' then
    begin
      Command := ParseSlashCommand(Text, Arguments);
      if Command = nscUnknown then
        PrintLine('Unknown command: ' + ExtractWord(1, Text, [#9, #10, ' ']) +
          '. Type /help for the commands.')
      else RunSlashCommand(Command, Arguments);
      exit(Command <> nscExit);
    end;
    if Text[1] <> '!' then
    begin
      RunTask(Text);
      exit;
    end;
    MarkCount := 1;
    while (MarkCount < 3) and (MarkCount < Length(Text)) and
      (Text[MarkCount + 1] = '!') do Inc(MarkCount);
    ShellCommand := Trim(Copy(Text, MarkCount + 1, MaxInt));
    if ShellCommand = '' then exit;
    Arguments := RunUserCommand(ShellCommand, {IsForModel=}MarkCount > 1, Pictures);
    if MarkCount = 2 then
    begin
      FShellReports := FShellReports + LineEnding + Arguments;
      AddPictures(FShellPictures, Pictures);
    end
    else if MarkCount = 3 then
      RunTask('Analyze the output of the command above.' + LineEnding + Arguments,
        Pictures);
  except
    on E: Exception do PrintLine('Error: ' + E.Message);
  end;
end;

function TNCRepl.ReadInput(out Text: string): boolean;
var
  Line: string;
  IsContinued: boolean;
begin
  Result := true;
  Text := '';
  repeat
    case FTerminal.ReadLine(IfThen(Text = '', csPrompt, csContinuedPrompt), Line) of
      nlrEnd: exit(false);
      nlrInterrupted:
      begin
        Text := '';
        exit;
      end;
    end;
    Text := Text + Line;
    // A path of Windows may end with it.
    IsContinued := AnsiEndsStr(csContinuation, Text) and (Text[1] <> '/');
    if IsContinued then
    begin
      // The shell reads the \ of its commands itself.
      if Text[1] <> '!' then SetLength(Text, Length(Text) - 1);
      Text := Text + LineEnding;
    end;
  until not IsContinued;
end;

procedure TNCRepl.Run();
var
  Text: string;
begin
  PrintBanner();
  repeat
    FTerminal.PrintText(LineEnding);
    if not ReadInput(Text) then
    begin
      FTerminal.PrintText(LineEnding);
      break;
    end;
  until not TakeInput(Text);
  PrintLine('Goodbye!');
end;

end.
