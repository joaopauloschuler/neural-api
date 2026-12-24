unit nccommand;

(*
nccommand: runs shell commands with a time limit and cuts long output.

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
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  Classes, SysUtils, ncbackend;

const
  csDefaultCommandTimeoutSeconds = 120;
  // Directories with tool programs of the user, separated as in PATH.
  csToolDirectoriesVariable = 'NEURALCODER_TOOLS';
  csAutoApproveVariable = 'NEURALCODER_AUTO_APPROVE';

type
  // Called again and again while commands run.
  TNCWaitEvent = procedure() of object;

  TNCCommandResult = record
    Output: string;      // stdout and stderr merged, cut to head and tail
    ExitCode: integer;   // 128 + signal number when a signal ended the shell
    TimedOut: boolean;
    Stopped: boolean;    // the stop check ended the run
  end;

  // Collects text, keeping the first and the last MaxChars div 2 bytes.
  // Coded by Claude (AI).
  TNCOutputCut = class(TObject)
  private
    FHalfLimit: integer;
    FHead, FTail: string;
    FOmittedBytes: Int64;
    procedure DropTailStart(ByteCount: integer);
  public
    constructor Create(MaxChars: integer);
    procedure Add(const Chunk: string);
    // The text; when bytes of What were left out, a line in the middle says how many.
    function Text(const What: string = 'output'): string;
  end;

// S cut by TNCOutputCut.
function CutHeadAndTail(const S: string; MaxChars: integer;
  const What: string = 'output'): string;
// Line, or its start with '...' when it is longer than MaxBytes.
function CutLine(const Line: string; MaxBytes: integer): string;
// The file of this program, symbolic links resolved.
function OwnExecutable(): string;
// The directory of this program, '' when its name cannot be a part of PATH.
function OwnDirectory(): string;
// The directories of csToolDirectoriesVariable, as absolute paths.
function UserToolDirectories(): TStringArray;
// The PATH of the commands: both of the above, then the PATH of this program.
function CommandSearchPath(): string;
// Why the shell would not run Commands as they are shown, '' when it would. They are
// one argument of the shell, which ends at a NUL byte and has a largest length; the
// page of the web UI shows any byte that is not UTF-8 as the same character.
function CommandsProblem(const Commands: string): string;
// Whether a | outside of quotes, comments and here-documents sends the output of a
// program to another one. The shell is not parsed further: the | of a case pattern
// counts, one inside "$(...)" does not. False when Commands name PIPESTATUS or
// pipefail: they look after the exit codes themselves.
function PipesOutput(const Commands: string): boolean;
// Runs Commands through the shell of the platform in WorkingDirectory ('' is the
// current directory of the process), with empty stdin, CommandSearchPath as PATH and
// without the API keys in the environment. With a CommandsProblem nothing runs and
// Output is that text. A run past the time limit, or during
// which StopCheck becomes true, is killed with its children. OnOutput gets the
// whole output as it arrives. OnWait must neither wait nor raise an exception.
function RunShellCommands(const Commands: string;
  TimeoutSeconds, MaxOutputChars: integer; const WorkingDirectory: string = '';
  StopCheck: TNCStopCheck = nil; OnOutput: TNCTextEvent = nil;
  OnWait: TNCWaitEvent = nil): TNCCommandResult;
// Adds the environment of the commands: the one of this program without the API keys,
// with CommandSearchPath and the variables of SetCommandVariable.
procedure FillCommandEnvironment(Target: TStrings);
// Gives the commands the variable Name with Value in the place of an inherited one;
// '' takes it away from them.
procedure SetCommandVariable(const Name, Value: string);
// The absolute path of the shell. Never a bare name: TProcess would look for it
// in the current directory first.
function ShellExecutable(): string;

{$IFDEF UNIX}
type
  TNCSignalHandlers = array[0..2] of SignalHandler; // SIGINT, SIGTERM, SIGHUP

// For a child between fork and exec: a session of its own, SIGPIPE as usual and
// no file of the parent above stderr. System calls only.
procedure BecomeSessionLeader();
// Installs Handler and returns the handler before it.
function ReplaceSignalHandler(Signal: cint; Handler: SignalHandler): SignalHandler;
// Moves SIGINT, SIGTERM and SIGHUP from FromHandler to ToHandler; a signal that
// has another handler keeps it.
procedure SetSignalHandlers(FromHandler, ToHandler: SignalHandler);
// Gives the three signals to Handler, whoever handled them; an ignored one stays
// ignored. RestoreSignals undoes it.
procedure TakeSignals(Handler: SignalHandler; out Previous: TNCSignalHandlers);
procedure RestoreSignals(const Previous: TNCSignalHandlers);
// A signal handler: kills the running commands, then ends this program.
procedure KillCommandsAndExit(Signal: cint); cdecl;
// For the end of a signal handler: the signal ends this program after all.
procedure EndBySignal(Signal: cint);
{$ENDIF}

implementation

uses
  {$IFDEF LINUX}Syscall,{$ENDIF}
  {$IFDEF UNIX}ctypes,{$ENDIF}
  process, StrUtils, ncfiles, nctext;

const
  {$IFDEF UNIX}
  csShellParameters: array[0..0] of string = ('-c');
  {$ELSE}
  csShellParameters: array[0..1] of string = ('-NoProfile', '-Command');
  {$ENDIF}
  csReadBufferBytes = 65536;
  csPollMilliseconds = 5;
  csCannotRunExitCode = 127; // as a shell for a command it cannot find
  {$IFDEF LINUX}
  csMaxCommandBytes = 131071; // MAX_ARG_STRLEN with pages of 4 KB, without the NUL
  {$ENDIF}

function ShellExecutable(): string;
begin
  {$IFDEF UNIX}
  Result := '/bin/bash';
  if not FileExists(Result) then Result := '/bin/sh';
  {$ELSE}
  Result := GetEnvironmentVariable('SystemRoot') +
    '\System32\WindowsPowerShell\v1.0\powershell.exe';
  {$ENDIF}
end;

function IsUtf8Continuation(C: char): boolean;
begin
  Result := (Ord(C) and $C0) = $80;
end;

{ TNCOutputCut }

constructor TNCOutputCut.Create(MaxChars: integer);
begin
  inherited Create();
  FHalfLimit := MaxChars div 2;
  if FHalfLimit < 1 then FHalfLimit := 1;
end;

procedure TNCOutputCut.DropTailStart(ByteCount: integer);
begin
  Delete(FTail, 1, ByteCount);
  Inc(FOmittedBytes, ByteCount);
end;

procedure TNCOutputCut.Add(const Chunk: string);
var
  HeadBytes: integer;
begin
  // Not Min(): fpc 3.2.2 -O2 loses its result here (HeadBytes stays unset).
  HeadBytes := FHalfLimit - Length(FHead);
  if HeadBytes > Length(Chunk) then HeadBytes := Length(Chunk);
  FHead := FHead + Copy(Chunk, 1, HeadBytes);
  FTail := FTail + Copy(Chunk, HeadBytes + 1, MaxInt);
  // Trimmed at twice its size, so that short chunks do not move it each time.
  if Length(FTail) > 2 * FHalfLimit then
    DropTailStart(Length(FTail) - FHalfLimit);
end;

function TNCOutputCut.Text(const What: string): string;
var
  HeadBytes, SkippedBytes: integer;
begin
  if Length(FTail) > FHalfLimit then DropTailStart(Length(FTail) - FHalfLimit);
  if FOmittedBytes = 0 then exit(FHead + FTail);
  // Neither side of the cut keeps a part of a UTF-8 character.
  HeadBytes := Length(FHead);
  while (HeadBytes > 1) and (Length(FHead) - HeadBytes < 3) and
    IsUtf8Continuation(FHead[HeadBytes]) do Dec(HeadBytes);
  if Ord(FHead[HeadBytes]) >= $C0 then Dec(HeadBytes)
  else HeadBytes := Length(FHead);
  SkippedBytes := 0;
  while (SkippedBytes < 3) and (SkippedBytes < Length(FTail)) and
    IsUtf8Continuation(FTail[SkippedBytes + 1]) do Inc(SkippedBytes);
  Result := Copy(FHead, 1, HeadBytes) + LineEnding +
    Format('... [%d bytes of %s left out here] ...', [FOmittedBytes +
      Length(FHead) - HeadBytes + SkippedBytes, What]) + LineEnding +
    Copy(FTail, SkippedBytes + 1, MaxInt);
end;

function CutHeadAndTail(const S: string; MaxChars: integer;
  const What: string): string;
var
  OutputCut: TNCOutputCut;
begin
  OutputCut := TNCOutputCut.Create(MaxChars);
  try
    OutputCut.Add(S);
    Result := OutputCut.Text(What);
  finally
    OutputCut.Free;
  end;
end;

function CutLine(const Line: string; MaxBytes: integer): string;
var
  ByteCount: integer;
begin
  if Length(Line) <= MaxBytes then exit(Line);
  ByteCount := MaxBytes;
  while (ByteCount > 0) and IsUtf8Continuation(Line[ByteCount + 1]) do Dec(ByteCount);
  Result := Copy(Line, 1, ByteCount) + '...';
end;

function OwnExecutable(): string;
begin
  Result := ParamStr(0);
  // A bare name was found on PATH; it does not mean the current directory.
  if ExtractFilePath(Result) = '' then Result := ExeSearch(Result, '');
  if Result <> '' then Result := ResolveWriteTarget(Result, GetCurrentDir());
end;

function OwnDirectory(): string;
begin
  Result := ExtractFileDir(OwnExecutable());
  if Pos(PathSeparator, Result) > 0 then Result := '';
end;

function UserToolDirectories(): TStringArray;
var
  Directory: string;
begin
  Result := nil;
  for Directory in
    GetEnvironmentVariable(csToolDirectoriesVariable).Split([PathSeparator]) do
    if Directory <> '' then
      Insert(ExpandFileName(Directory), Result, Length(Result));
end;

function CommandSearchPath(): string;
var
  Directory: string;
begin
  Result := GetEnvironmentVariable('PATH');
  {$IFDEF UNIX}
  // The shell has a default of its own only when PATH is not set.
  if Result = '' then Result := '/usr/local/bin:/usr/bin:/bin';
  {$ENDIF}
  Directory := string.Join(PathSeparator, UserToolDirectories());
  if Directory <> '' then Result := Directory + PathSeparator + Result;
  Directory := OwnDirectory();
  if Directory <> '' then Result := Directory + PathSeparator + Result;
end;

{$IFDEF UNIX}
const
  csForwardedSignals: array[0..High(TNCSignalHandlers)] of cint =
    (SIGINT, SIGTERM, SIGHUP);

var
  RunningProcessGroup: TPid = 0;

procedure EndBySignal(Signal: cint);
begin
  FpSignal(Signal, SignalHandler(SIG_DFL));
  FpKill(FpGetPid(), Signal);
end;

// The commands run in their own session, so Ctrl-C does not reach them: end
// them here, then let the signal end this program as it would have.
procedure KillCommandsAndExit(Signal: cint); cdecl;
begin
  if RunningProcessGroup > 0 then FpKill(-RunningProcessGroup, SIGKILL);
  EndBySignal(Signal);
end;

function ReplaceSignalHandler(Signal: cint; Handler: SignalHandler): SignalHandler;
begin
  // FpSignal returns nil when an earlier call left an error number.
  FpSetErrno(0);
  Result := FpSignal(Signal, Handler);
end;

procedure TakeSignals(Handler: SignalHandler; out Previous: TNCSignalHandlers);
var
  SignalPos: integer;
begin
  for SignalPos := 0 to High(csForwardedSignals) do
  begin
    Previous[SignalPos] := ReplaceSignalHandler(csForwardedSignals[SignalPos], Handler);
    if Pointer(Previous[SignalPos]) = Pointer(SIG_IGN) then
      FpSignal(csForwardedSignals[SignalPos], SignalHandler(SIG_IGN));
  end;
end;

procedure RestoreSignals(const Previous: TNCSignalHandlers);
var
  SignalPos: integer;
begin
  for SignalPos := 0 to High(csForwardedSignals) do
    FpSignal(csForwardedSignals[SignalPos], Previous[SignalPos]);
end;

procedure SetSignalHandlers(FromHandler, ToHandler: SignalHandler);
var
  SignalPos: integer;
  Current: SigActionRec;
begin
  for SignalPos := 0 to High(csForwardedSignals) do
    // A signal somebody else handles or ignores (nohup) is not touched: FpSignal
    // would put its handler back without its flags.
    if (FpSigAction(csForwardedSignals[SignalPos], nil, @Current) = 0) and
      (Pointer(Current.sa_handler) = Pointer(FromHandler)) then
      FpSignal(csForwardedSignals[SignalPos], ToHandler);
end;
{$ENDIF}

type
  // TProcess whose child leads a session of its own, so that the shell and
  // everything it started can be killed together.
  // Coded by Claude (AI).
  TNCShellProcess = class(TProcess)
  private
    FStartDirectory: string; // '' is the current directory of this program
    {$IFDEF UNIX}
    procedure PrepareChild(Sender: TObject);
    {$ENDIF}
  public
    procedure Start();
    procedure KillWithChildren();
    function FinalExitCode(): integer;
  end;

{$IFDEF UNIX}
// Closes every file above stderr. System calls only: it runs between fork and
// exec, where another thread of the parent may hold the lock of the heap.
procedure CloseInheritedFiles();
const
  csFirstFile = 3;
  csMaxClosedFile = 65535;
  {$IFDEF LINUX}
  csSyscallCloseRange = 436;
  {$ENDIF}
var
  Limit: TRLimit;
  LastFile, FilePos: cint;
begin
  {$IFDEF LINUX}
  if Do_SysCall(csSyscallCloseRange, csFirstFile, TSysParam(High(cuint)), 0) = 0 then
    exit;
  {$ENDIF}
  LastFile := csMaxClosedFile;
  if (FpGetRLimit(RLIMIT_NOFILE, @Limit) = 0) and
    (Limit.rlim_cur <= csMaxClosedFile) then LastFile := cint(Limit.rlim_cur) - 1;
  for FilePos := csFirstFile to LastFile do FpClose(FilePos);
end;

procedure BecomeSessionLeader();
begin
  FpSetsid();
  // exec keeps an ignored signal ignored: "yes | head" would report errors.
  FpSignal(SIGPIPE, SignalHandler(SIG_DFL));
  CloseInheritedFiles();
end;

procedure TNCShellProcess.PrepareChild(Sender: TObject);
begin
  // Not TProcess.CurrentDirectory: its ChDir may allocate in the child.
  if (FStartDirectory <> '') and (FpChdir(PChar(FStartDirectory)) <> 0) then
    FpExit(csCannotRunExitCode);
  BecomeSessionLeader();
end;
{$ENDIF}

procedure TNCShellProcess.Start();
begin
  {$IFDEF UNIX}
  OnForkEvent := @PrepareChild;
  {$ELSE}
  CurrentDirectory := FStartDirectory;
  {$ENDIF}
  Execute();
  {$IFDEF UNIX}
  RunningProcessGroup := ProcessID;
  {$ENDIF}
end;

procedure TNCShellProcess.KillWithChildren();
begin
  {$IFDEF UNIX}
  FpKill(-TPid(ProcessID), SIGKILL);
  {$ENDIF}
  Terminate(1);
  WaitOnExit();
end;

function TNCShellProcess.FinalExitCode(): integer;
begin
  {$IFDEF UNIX}
  if WIfSignaled(ExitStatus) then exit(128 + WTermSig(ExitStatus));
  {$ENDIF}
  Result := ExitCode;
end;

function IsSearchPathVariable(const Name: string): boolean;
begin
  {$IFDEF UNIX}
  Result := Name = 'PATH';
  {$ELSE}
  Result := SameText(Name, 'PATH');
  {$ENDIF}
end;

type
  TCommandVariable = record
    Name, Value: string;
  end;

var
  CommandVariables: array of TCommandVariable;

function CommandVariablePos(const Name: string): integer;
begin
  Result := High(CommandVariables);
  while (Result >= 0) and (CommandVariables[Result].Name <> Name) do Dec(Result);
end;

procedure SetCommandVariable(const Name, Value: string);
var
  VariablePos: integer;
begin
  VariablePos := CommandVariablePos(Name);
  if VariablePos < 0 then
  begin
    VariablePos := Length(CommandVariables);
    SetLength(CommandVariables, VariablePos + 1);
    CommandVariables[VariablePos].Name := Name;
  end;
  CommandVariables[VariablePos].Value := Value;
end;

procedure FillCommandEnvironment(Target: TStrings);
var
  VariablePos: integer;
  Variable, Name: string;
  Own: TCommandVariable;
begin
  for VariablePos := 1 to GetEnvironmentVariableCount() do
  begin
    Variable := GetEnvironmentString(VariablePos);
    Name := Copy(Variable, 1, Pos('=', Variable) - 1);
    // TProcess takes an empty string for the end of the list.
    if (Variable <> '') and not SameText(Name, csOpenAIKeyVariable) and
      not SameText(Name, csAnthropicKeyVariable) and
      not IsSearchPathVariable(Name) and (CommandVariablePos(Name) < 0) then
      Target.Add(Variable);
  end;
  for Own in CommandVariables do
    if Own.Value <> '' then Target.Add(Own.Name + '=' + Own.Value);
  Target.Add('PATH=' + CommandSearchPath());
end;

function IsUtf8(const S: string): boolean;
var
  Position, ByteCount: integer;
begin
  Position := 1;
  while Position <= Length(S) do
  begin
    ByteCount := ValidCharacterLength(S, Position);
    if ByteCount = 0 then exit(false);
    Inc(Position, ByteCount);
  end;
  Result := true;
end;

function CommandsProblem(const Commands: string): string;
begin
  Result := '';
  if Pos(#0, Commands) > 0 then
    Result := 'they hold a NUL byte, where the shell would cut them. Write them' +
      ' without it.'
  else if not IsUtf8(Commands) then
    Result := 'they hold a byte that is not UTF-8, which cannot be shown as it is.' +
      ' Write such a byte as an escape, for example printf ''\377''.'
  {$IFDEF LINUX}
  else if Length(Commands) > csMaxCommandBytes then
    Result := Format('they have %d bytes, and the system takes at most %d. Write long' +
      ' content to a file in parts, then use the file.',
      [Length(Commands), csMaxCommandBytes])
  {$ENDIF};
  if Result <> '' then Result := 'The commands were not run: ' + Result;
end;

function PipesOutput(const Commands: string): boolean;
var
  Position: integer;
  HereEnd: string; // the line that ends the here-document of this line, '' for none

  function IsAt(Offset: integer; const Characters: TSysCharSet): boolean;
  begin
    Result := (Position + Offset >= 1) and (Position + Offset <= Length(Commands)) and
      (Commands[Position + Offset] in Characters);
  end;

  // Moves to the next Quote, or behind the end.
  procedure SkipTo(Quote: char; HasEscapes: boolean);
  begin
    repeat
      if HasEscapes and IsAt(0, ['\']) then Inc(Position);
      Inc(Position);
    until (Position > Length(Commands)) or (Commands[Position] = Quote);
  end;

  // Reads the END of <<END, <<-END or << 'END', and moves to its last character.
  procedure TakeHereEnd();
  const
    csWordEnds = [' ', #9, #10, ';', '&', '|', '<', '>', '(', ')'];
  begin
    Inc(Position, 2);
    if IsAt(0, ['-']) then Inc(Position);
    while IsAt(0, [' ', #9]) do Inc(Position);
    HereEnd := '';
    while (Position <= Length(Commands)) and not IsAt(0, csWordEnds) do
    begin
      if not IsAt(0, ['''', '"', '\']) then HereEnd := HereEnd + Commands[Position];
      Inc(Position);
    end;
    Dec(Position);
  end;

  // From the end of a line to the end of the line HereEnd. Without such a line the <<
  // was no here-document, as in $((1 << 2)), and nothing is skipped.
  procedure SkipHereDocument();
  var
    LineStart, LineEnd: integer;
  begin
    LineStart := Position + 1;
    while LineStart <= Length(Commands) do
    begin
      LineEnd := PosEx(#10, Commands, LineStart);
      if LineEnd = 0 then LineEnd := Length(Commands) + 1;
      if Trim(Copy(Commands, LineStart, LineEnd - LineStart)) = HereEnd then
      begin
        Position := LineEnd - 1;
        break;
      end;
      LineStart := LineEnd + 1;
    end;
    HereEnd := '';
  end;

begin
  Result := false;
  if (Pos('PIPESTATUS', Commands) > 0) or (Pos('pipefail', Commands) > 0) then exit;
  HereEnd := '';
  Position := 1;
  while Position <= Length(Commands) do
  begin
    case Commands[Position] of
      '\': Inc(Position);
      '''': SkipTo('''', {HasEscapes=}false);
      '"': SkipTo('"', {HasEscapes=}true);
      '#': if (Position = 1) or IsAt(-1, [' ', #9, #10, ';', '&', '|', '(', ')']) then
      begin
        SkipTo(#10, {HasEscapes=}false);
        Dec(Position); // the end of the line is read too
      end;
      '<':
        if IsAt(1, ['<']) and IsAt(2, ['<']) then Inc(Position, 2) // <<< takes a word
        else if IsAt(1, ['<']) then TakeHereEnd();
      #10: if HereEnd <> '' then SkipHereDocument();
      '|':
        if IsAt(1, ['|']) then Inc(Position)
        else if not IsAt(-1, ['>']) then exit(true); // >| writes to a file
    end;
    Inc(Position);
  end;
end;

function RunShellCommands(const Commands: string;
  TimeoutSeconds, MaxOutputChars: integer; const WorkingDirectory: string;
  StopCheck: TNCStopCheck; OnOutput: TNCTextEvent;
  OnWait: TNCWaitEvent): TNCCommandResult;
var
  Shell: TNCShellProcess;
  OutputCut: TNCOutputCut;
  Buffer: string;
  Deadline: QWord;
  ParameterPos: integer;

  // Moves what the pipe holds now into OutputCut; false when it held nothing.
  function ReadAvailable(): boolean;
  var
    ByteCount: integer;
  begin
    ByteCount := Shell.Output.NumBytesAvailable;
    if ByteCount > csReadBufferBytes then ByteCount := csReadBufferBytes;
    if ByteCount > 0 then
    begin
      SetLength(Buffer, ByteCount);
      ByteCount := Shell.Output.Read(Buffer[1], ByteCount);
      SetLength(Buffer, ByteCount);
      OutputCut.Add(Buffer);
      if Assigned(OnOutput) then OnOutput(Buffer);
    end;
    Result := ByteCount > 0;
  end;

begin
  Result := Default(TNCCommandResult);
  Result.Output := CommandsProblem(Commands);
  // A process whose own current directory was deleted still runs commands in it.
  if (Result.Output = '') and (WorkingDirectory <> '') and
    not DirectoryExists(WorkingDirectory) and (GetCurrentDir() <> '') then
    Result.Output := 'The commands were not run: the working directory ' +
      WorkingDirectory + ' does not exist.';
  if Result.Output <> '' then
  begin
    Result.ExitCode := csCannotRunExitCode;
    if Assigned(OnOutput) then OnOutput(Result.Output);
    exit;
  end;
  Shell := TNCShellProcess.Create(nil);
  OutputCut := TNCOutputCut.Create(MaxOutputChars);
  try
    Shell.Executable := ShellExecutable();
    for ParameterPos := 0 to High(csShellParameters) do
      Shell.Parameters.Add(csShellParameters[ParameterPos]);
    Shell.Parameters.Add(Commands);
    FillCommandEnvironment(Shell.Environment);
    if DirectoryExists(WorkingDirectory) then
      Shell.FStartDirectory := WorkingDirectory;
    Shell.Options := [poUsePipes, poStderrToOutPut];
    {$IFDEF UNIX}
    SetSignalHandlers(SignalHandler(SIG_DFL), @KillCommandsAndExit);
    try
    {$ENDIF}
      Shell.Start();
      Shell.CloseInput();
      Deadline := GetTickCount64() + QWord(TimeoutSeconds) * 1000;
      while Shell.Running do
      begin
        Result.Stopped := Assigned(StopCheck) and StopCheck();
        Result.TimedOut := not Result.Stopped and (GetTickCount64() >= Deadline);
        if Result.Stopped or Result.TimedOut then
        begin
          Shell.KillWithChildren();
          break;
        end;
        if Assigned(OnWait) then OnWait();
        if not ReadAvailable() then Sleep(csPollMilliseconds);
      end;
      // One read empties the pipe (64 KB at most) of what the shell wrote; a
      // background process may hold the pipe open, or never stop writing.
      ReadAvailable();
      Result.ExitCode := Shell.FinalExitCode();
    {$IFDEF UNIX}
    finally
      RunningProcessGroup := 0;
      SetSignalHandlers(@KillCommandsAndExit, SignalHandler(SIG_DFL));
    end;
    {$ENDIF}
    Result.Output := OutputCut.Text();
  finally
    OutputCut.Free;
    Shell.Free;
  end;
end;

end.
