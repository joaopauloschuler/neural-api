unit ncmemberstart;

(*
ncmemberstart: starting and stopping the agents that another agent leads, each a
"NeuralCoder listen" process. Names, waits and texts follow bp_messages.py of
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
  SysUtils, ncmessages, ncmembers;

const
  // The arguments of NeuralCoder for a member, one per line: provider, model and
  // engine flags. NeuralCoder sets it for its commands.
  csMemberArgumentsVariable = 'NEURALCODER_MEMBER_ARGUMENTS';
  // The variable whose key such a member needs; the commands do not get the key.
  csMemberKeyVariable = 'NEURALCODER_MEMBER_KEY_VARIABLE';
  csListenCommand = 'listen';
  // What a listener prints once it waits for messages, then 'agent NAME, '.
  csListenerReadyPrefix = 'Listening for messages: ';

type
  // Coded by Claude (AI).
  ENCStartInterrupted = class(Exception);

  TNCInterruptCheck = function(): boolean;

  TNCStartOptions = record
    ParentName: string;
    Folder: TNCMessageFolder;       // holds the records and the logs
    FurtherFolders: TNCMessageFolders; // each member reads them too
    WorkingDirectory: string;       // absolute
    Count: integer;
    MaxMembers: integer;            // how many agents each may start itself
  end;

  TNCMemberStart = record
    Member: TNCMemberRecord;
    Problem: string; // '' for a member that listens; the others were stopped
  end;
  TNCMemberStarts = array of TNCMemberStart;

// The value of csMemberArgumentsVariable for a NeuralCoder with Arguments: without
// what belongs to one run or to one agent, paths made absolute.
function MemberArguments(const Arguments: TStringArray;
  const ModelPath: string): string;
// Give the two variables to the commands of this NeuralCoder.
procedure ExportMemberSettings(const Arguments, KeyVariable: string);
procedure ExportMemberModel(const Model: string);
// The variable whose key the new agents need and this process does not have, or ''.
function MissingKeyVariable(): string;
// How long StartMembers waits for Count agents.
function StartTimeoutSeconds(Count: integer): Int64;

// Starts the members at the same time and waits until each listens or has failed.
// Raises an exception when it started none, or when IsInterrupted became true.
function StartMembers(const Options: TNCStartOptions;
  IsInterrupted: TNCInterruptCheck): TNCMemberStarts;
// SIGTERM, then SIGKILL for what still runs after a time; no signal to a process
// that is not the listener the record is for. One line per member.
function StopMembers(const Members: TNCMemberRecords): string;
// The agents that ParentName started in Folders. Problems has a line for each
// folder that cannot be listed.
function OwnMembers(const Folders: TNCMessageFolders; const ParentName: string;
  out Problems: string): TNCMemberRecords;
function LiveMembers(const Members: TNCMemberRecords): TNCMemberRecords;
// Records this process as the leader of the agents of its name. Returns the folders
// of Settings where it is recorded now: not those where another running process is,
// such as the NeuralCoder of which this one is a command. Problems has a line for
// each folder whose record failed.
function ClaimLeadership(const Settings: TNCMessageSettings;
  out Problems: string): TNCMessageFolders;
// Stops the agents of Settings where this process is their leader or, after the end
// of the recorded one, becomes it; one line per member.
function StopOwnMembers(const Settings: TNCMessageSettings): string;
// For a member that has ended: stops the agents that it left running. A line about
// them, or '' when there were none.
function StopMembersLeftBy(const Member: TNCMemberRecord;
  WasStoppedNow: boolean): string;

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  Classes, StrUtils, Math, process, nccommand, ncfiles, nctext;

const
  csListenerProgram = 'NeuralCoder';
  csStartTimeoutSeconds = 120;
  csStartTimeoutSecondsPerFurtherMember = 30; // they share the processors
  csStopTimeoutSeconds = 20;
  csKillTimeoutSeconds = 2;
  csCheckMilliseconds = 250;
  csBytesPerMegabyte = 1024 * 1024;
  csMemberBytes = 260 * csBytesPerMegabyte; // of a member with a remote model
  csLogStartBytes = 1000000; // the ready line is looked for in them
  csLogTailLines = 6;
  csLogTailLineBytes = 200;
  {$IFNDEF LINUX}
  csNeedsLinux = 'starting and stopping agents needs /proc, which only Linux has.';
  {$ENDIF}

{ Settings of the members }

var
  ExportedArguments: string;

function MemberArguments(const Arguments: TStringArray;
  const ModelPath: string): string;
var
  ArgPos: integer;
  Argument: string;
begin
  Result := '';
  ArgPos := 0;
  while ArgPos <= High(Arguments) do
  begin
    Argument := Arguments[ArgPos];
    Inc(ArgPos);
    if AnsiMatchStr(Argument, ['-p', '--system', '--auto-approve']) then
    begin
      Inc(ArgPos);
      continue;
    end;
    if (Argument = csListenCommand) and (ArgPos = 1) then continue;
    if (ModelPath <> '') and (Argument = ModelPath) then
      Argument := ExpandFileName(Argument)
    else if (Argument = '--grammar') and (ArgPos <= High(Arguments)) then
    begin
      Argument := Argument + #10 + ExpandFileName(Arguments[ArgPos]);
      Inc(ArgPos);
    end;
    Result := Result + Argument + #10;
  end;
  Result := TrimRightSet(Result, [#10]);
end;

procedure ExportMemberSettings(const Arguments, KeyVariable: string);
begin
  SetCommandVariable(csMemberArgumentsVariable, Arguments);
  SetCommandVariable(csMemberKeyVariable, KeyVariable);
  ExportedArguments := Arguments;
end;

procedure ExportMemberModel(const Model: string);
begin
  // The last --model counts.
  if ExportedArguments <> '' then
    SetCommandVariable(csMemberArgumentsVariable, ExportedArguments + #10'--model'#10 +
      Model);
end;

function MissingKeyVariable(): string;
begin
  Result := GetEnvironmentVariable(csMemberKeyVariable);
  if (Result <> '') and (GetEnvironmentVariable(Result) <> '') then Result := '';
end;

function StartTimeoutSeconds(Count: integer): Int64;
begin
  Result := csStartTimeoutSeconds + Int64(Count - 1) *
    csStartTimeoutSecondsPerFurtherMember;
end;

{ Records }

function OwnMembers(const Folders: TNCMessageFolders; const ParentName: string;
  out Problems: string): TNCMemberRecords;
var
  Folder: TNCMessageFolder;
  Member: TNCMemberRecord;
  MemberPos: integer;
begin
  Result := nil;
  Problems := '';
  for Folder in Folders do
  try
    for Member in MemberRecords(Folder, ParentName) do
    begin
      MemberPos := Length(Result);
      while (MemberPos > 0) and (MemberNumber(ParentName, Result[MemberPos - 1].Name) >
        MemberNumber(ParentName, Member.Name)) do Dec(MemberPos);
      // The record in the first folder counts.
      if (MemberPos = 0) or (Result[MemberPos - 1].Name <> Member.Name) then
        Insert(Member, Result, MemberPos);
    end;
  except
    on E: Exception do
      Problems := Problems + Format('Message folder %s could not be checked for the' +
        ' agents of %s: %s'#10, [VisibleLine(Folder.FolderLabel), ParentName,
        VisibleLine(E.Message)]);
  end;
end;

function LiveMembers(const Members: TNCMemberRecords): TNCMemberRecords;
var
  Member: TNCMemberRecord;
begin
  Result := nil;
  for Member in Members do
    if IsMemberLive(Member) then Insert(Member, Result, Length(Result));
end;

function NamesOf(const Members: TNCMemberRecords): string;
var
  Member: TNCMemberRecord;
begin
  Result := '';
  for Member in Members do
    Result := Result + IfThen(Result <> '', ', ') + Member.Name;
end;

{ The leader }

{$IFDEF LINUX}
const
  // Of .LEADER.members.lock: no agent name holds a dot, so it is no sender's lock.
  // The file holds the process id and the start time of the leader.
  csMembersLockSuffix = '.members';
  csMaxLeaderBytes = 50;

type
  TNCLocks = array of THandle;

procedure CloseLocks(const Locks: TNCLocks);
var
  Lock: THandle;
begin
  for Lock in Locks do FileClose(Lock);
end;

// Locks the members of LeaderName in all Folders. Every process takes the locks in
// one order, so that no two wait for each other, and one lock for two paths of
// the same folder, which would wait for itself.
function LockMembers(const Folders: TNCMessageFolders;
  const LeaderName: string): TNCLocks;
var
  Keys: TStringList;
  Info: TStat;
  FolderPos, KeyPos: integer;
begin
  Result := nil;
  Keys := TStringList.Create();
  try
    Keys.Sorted := true; // which drops duplicates
    for FolderPos := 0 to High(Folders) do
    begin
      if FpStat(Folders[FolderPos].Path, Info) <> 0 then
        raise ENCMessageError.CreateFmt('%s: %s.', [SysErrorMessage(FpGetErrno()),
          QuotedStr(Folders[FolderPos].Path)]);
      Keys.AddObject(HexStr(Info.st_dev, 16) + HexStr(Info.st_ino, 16),
        TObject(PtrInt(FolderPos)));
    end;
    try
      for KeyPos := 0 to Keys.Count - 1 do
        Insert(OpenLockInFolder(Folders[PtrInt(Keys.Objects[KeyPos])].Path,
          LeaderName + csMembersLockSuffix), Result, Length(Result));
    except
      CloseLocks(Result);
      raise;
    end;
  finally
    Keys.Free;
  end;
end;

function IsOtherLiveProcess(const LeaderText: string): boolean;
var
  Numbers: TStringArray;
  ProcessId, StartTicks: Int64;
begin
  Numbers := Trim(LeaderText).Split([' ']);
  Result := (Length(Numbers) = 2) and TryStrToInt64(Numbers[0], ProcessId) and
    TryStrToInt64(Numbers[1], StartTicks) and (ProcessId <> GetProcessID()) and
    IsProcessLive(ProcessId, StartTicks);
end;

function ClaimLeadership(const Settings: TNCMessageSettings;
  out Problems: string): TNCMessageFolders;
var
  Folder: TNCMessageFolder;
  Lock: THandle;
  OwnText, LeaderText: string;
begin
  Result := nil;
  Problems := '';
  OwnText := Format('%d %d'#10, [GetProcessID(), ProcessStartTicks(GetProcessID())]);
  for Folder in Settings.Folders do
  try
    Lock := OpenLockInFolder(Folder.Path, Settings.AgentName + csMembersLockSuffix);
    try
      LeaderText := LockFileText(Lock, csMaxLeaderBytes);
      if IsOtherLiveProcess(LeaderText) then continue;
      if (LeaderText <> OwnText) and not SetLockFileText(Lock, OwnText) then
        raise ENCMessageError.Create(SysErrorMessage(GetLastOSError()));
      Insert(Folder, Result, Length(Result));
    finally
      FileClose(Lock);
    end;
  except
    on E: Exception do
      Problems := Problems + VisibleLine(Format('Message folder %s: %s could not be' +
        ' recorded as the leader of its agents, so its end does not stop them: %s',
        [Folder.FolderLabel, Settings.AgentName, E.Message])) + #10;
  end;
end;
{$ELSE}
function ClaimLeadership(const Settings: TNCMessageSettings;
  out Problems: string): TNCMessageFolders;
begin
  Result := nil; // it can start no agents
  Problems := '';
end;
{$ENDIF}

{ Stopping }

{$IFDEF LINUX}
// Waits until none of Members runs, or the time is over.
procedure WaitForEnd(const Members: TNCMemberRecords; TimeoutSeconds: integer);
var
  Deadline: QWord;
begin
  Deadline := GetTickCount64() + QWord(TimeoutSeconds) * 1000;
  while (Length(LiveMembers(Members)) > 0) and (GetTickCount64() < Deadline) do
    Sleep(csCheckMilliseconds);
end;

function AreSameFolder(const Path, OtherPath: string): boolean;
var
  Info, OtherInfo: TStat;
begin
  Result := (FpStat(Path, Info) = 0) and (FpStat(OtherPath, OtherInfo) = 0) and
    (Info.st_dev = OtherInfo.st_dev) and (Info.st_ino = OtherInfo.st_ino);
end;

// Whether the process is NeuralCoder listen with the name of Member, reading the
// folder of its record: anybody who writes to that folder can forge a record.
function IsListenerOfRecord(const Member: TNCMemberRecord): boolean;
const
  csFoldersStart = csMessageFoldersVariable + '=';
var
  Arguments, Variables: TStringArray;
  Variable, Path: string;
  ProgramPos: integer;
begin
  Result := false;
  try
    Arguments := ReadTextFile(Format('/proc/%d/cmdline', [Member.ProcessId])).Split([#0]);
    Variables := ReadTextFile(Format('/proc/%d/environ', [Member.ProcessId])).Split([#0]);
  except
    on E: EStreamError do exit; // it has ended, or belongs to another user
  end;
  // A script comes after its interpreter.
  ProgramPos := 0;
  if (Length(Arguments) > 0) and (ExtractFileName(Arguments[0]) <> csListenerProgram) then
    ProgramPos := 1;
  if (ProgramPos + 1 > High(Arguments)) or
    (ExtractFileName(Arguments[ProgramPos]) <> csListenerProgram) or
    (Arguments[ProgramPos + 1] <> csListenCommand) or
    not AnsiMatchStr(csAgentNameVariable + '=' + Member.Name, Variables) then exit;
  for Variable in Variables do
    if AnsiStartsStr(csFoldersStart, Variable) then
      for Path in Copy(Variable, Length(csFoldersStart) + 1, MaxInt).Split([#10, #13]) do
        if AreSameFolder(Trim(Path), Member.RecordFolder) then exit(true);
end;

// ChecksProcess is false for the children of this process, which it knows.
function EndMembers(const Members: TNCMemberRecords; ChecksProcess: boolean): string;
var
  Lines: TStringArray;
  Signalled, Killed: TNCMemberRecords;
  Member: TNCMemberRecord;
  MemberPos: integer;

  function Contains(const Candidates: TNCMemberRecords; const Name: string): boolean;
  var
    Candidate: TNCMemberRecord;
  begin
    for Candidate in Candidates do
      if Candidate.Name = Name then exit(true);
    Result := false;
  end;

begin
  Lines := nil;
  SetLength(Lines, Length(Members));
  Signalled := nil;
  for MemberPos := 0 to High(Members) do
  begin
    Member := Members[MemberPos];
    if not IsMemberLive(Member) then
      Lines[MemberPos] := Member.Name + ' was not running.'
    else if ChecksProcess and not IsListenerOfRecord(Member) then
      Lines[MemberPos] := Format('%s was not stopped: process %d is no NeuralCoder' +
        ' listener of that name in this folder.', [Member.Name, Member.ProcessId])
    else if FpKill(Member.ProcessId, SIGTERM) = 0 then
      Insert(Member, Signalled, Length(Signalled))
    else Lines[MemberPos] := Format('%s (process %d) could not be signalled: %s.',
      [Member.Name, Member.ProcessId, SysErrorMessage(FpGetErrno())]);
  end;
  WaitForEnd(Signalled, csStopTimeoutSeconds);
  Killed := LiveMembers(Signalled);
  for Member in Killed do FpKill(Member.ProcessId, SIGKILL);
  WaitForEnd(Killed, csKillTimeoutSeconds);
  Result := '';
  for MemberPos := 0 to High(Members) do
  begin
    Member := Members[MemberPos];
    if Lines[MemberPos] = '' then
    begin
      if not Contains(Killed, Member.Name) then
        Lines[MemberPos] := Format('Stopped %s (process %d).', [Member.Name,
          Member.ProcessId])
      else Lines[MemberPos] := Format('%s (process %d) did not end within %d s of' +
        ' SIGTERM and ', [Member.Name, Member.ProcessId, csStopTimeoutSeconds]) +
        IfThen(IsMemberLive(Member), Format('still ran %d s after SIGKILL.',
        [csKillTimeoutSeconds]), 'was killed.');
    end;
    Result := Result + Lines[MemberPos] + #10;
  end;
end;

function StopMembers(const Members: TNCMemberRecords): string;
begin
  Result := EndMembers(Members, {ChecksProcess=}true);
end;
{$ELSE}
function StopMembers(const Members: TNCMemberRecords): string;
begin
  Result := '';
  if Length(Members) > 0 then raise ENCMessageError.Create(csNeedsLinux);
end;
{$ENDIF}

function StopOwnMembers(const Settings: TNCMessageSettings): string;
var
  Folders: TNCMessageFolders;
  LeaderProblems, Problems: string;
begin
  Folders := ClaimLeadership(Settings, LeaderProblems);
  Result := StopMembers(LiveMembers(OwnMembers(Folders, Settings.AgentName, Problems)));
  Result := LeaderProblems + Problems + Result;
end;

function StopMembersLeftBy(const Member: TNCMemberRecord;
  WasStoppedNow: boolean): string;
var
  Folders: TNCMessageFolders;
  Members, Live: TNCMemberRecords;
  Path, Problems: string;
  FolderPos: integer;
begin
  Result := '';
  if (Member.MaxMembers = 0) or IsMemberLive(Member) then exit;
  Folders := nil;
  SetLength(Folders, Length(Member.FolderPaths));
  for FolderPos := 0 to High(Folders) do
  begin
    Path := Member.FolderPaths[FolderPos];
    Folders[FolderPos].Path := Path;
    Folders[FolderPos].FolderLabel := ExtractFileName(ExcludeTrailingPathDelimiter(Path));
  end;
  Members := OwnMembers(Folders, Member.Name, Problems);
  Live := LiveMembers(Members);
  if Length(Live) > 0 then
    Result := Format('%s left %d of the agents it started running: %s'#10,
      [Member.Name, Length(Live), StringReplace(Trim(StopMembers(Live)), #10, ' ',
      [rfReplaceAll])])
  else if WasStoppedNow and (Length(Members) > 0) then
    Result := Format('The agents that %s had started have ended: %s.'#10,
      [Member.Name, NamesOf(Members)]);
end;

{ Starting }

{$IFDEF LINUX}
type
  // A listener in a session of its own that writes to a log file.
  // Coded by Claude (AI).
  TNCMemberProcess = class(TProcess)
  private
    FLogFile, FNullFile: THandle;
    FStartDirectory: string;
    procedure PrepareChild(Sender: TObject);
  public
    // As a shell gives it, negative for the signal that ended the process.
    function EndStatus(): integer;
  end;

procedure TNCMemberProcess.PrepareChild(Sender: TObject);
begin
  // System calls only, as in the command runner.
  if (FpDup2(FNullFile, StdInputHandle) < 0) or (FpDup2(FLogFile, StdOutputHandle) < 0) or
    (FpDup2(FLogFile, StdErrorHandle) < 0) or (FpChdir(PChar(FStartDirectory)) <> 0) then
    FpExit(127);
  BecomeSessionLeader();
end;

function TNCMemberProcess.EndStatus(): integer;
begin
  if WIfSignaled(ExitStatus) then Result := -WTermSig(ExitStatus)
  else Result := ExitCode;
end;

// Up to MaxBytes bytes from the start or, when IsEnd, from the end of the file.
function PartOfFile(const Path: string; MaxBytes: integer; IsEnd: boolean): string;
var
  Source: TFileStream;
begin
  Source := TFileStream.Create(Path, fmOpenRead or fmShareDenyNone);
  try
    if IsEnd and (Source.Size > MaxBytes) then Source.Position := Source.Size - MaxBytes;
    SetLength(Result, MaxBytes);
    SetLength(Result, Source.Read(Result[1], MaxBytes));
  finally
    Source.Free;
  end;
end;

// The last lines of a log on one line.
function LogTail(const LogPath: string): string;
var
  Lines: TStringArray;
  LinePos, LineCount: integer;
begin
  Result := '';
  try
    Lines := PartOfFile(LogPath, csLogTailLines * 4 * csLogTailLineBytes, true).Split(
      [#10, #13]);
  except
    on E: Exception do exit('(log not readable: ' + VisibleLine(E.Message) + ')');
  end;
  LineCount := 0;
  for LinePos := High(Lines) downto 0 do
  begin
    if (Trim(Lines[LinePos]) = '') or (LineCount = csLogTailLines) then continue;
    Inc(LineCount);
    Result := VisibleLine(CutLine(Trim(Lines[LinePos]), csLogTailLineBytes)) +
      IfThen(Result <> '', ' | ') + Result;
  end;
  if Result = '' then Result := '(log empty)';
end;

function IsListening(const Member: TNCMemberRecord): boolean;
begin
  Result := Pos(#10 + csListenerReadyPrefix + 'agent ' + Member.Name + ', ',
    #10 + PartOfFile(Member.LogPath, csLogStartBytes, false)) > 0;
end;

// The bytes that programs can still take, -1 when unknown.
function AvailableMemoryBytes(): Int64;
const
  csField = 'MemAvailable:';
var
  Lines: TStringList;
  LinePos: integer;
begin
  Result := -1;
  Lines := TStringList.Create();
  try
    try
      Lines.LoadFromFile('/proc/meminfo');
    except
      on E: EStreamError do exit;
    end;
    for LinePos := 0 to Lines.Count - 1 do
      if AnsiStartsStr(csField, Lines[LinePos]) then
        exit(StrToInt64Def(Trim(StringReplace(Copy(Lines[LinePos], Length(csField) + 1,
          MaxInt), 'kB', '', [])), -1024) * 1024);
  finally
    Lines.Free;
  end;
end;

// The memory a local model takes depends on its checkpoint: no check for it.
procedure CheckMemory(const Arguments: TStringArray; Count: integer);
var
  AvailableBytes: Int64;
  ProviderPos: integer;
begin
  ProviderPos := High(Arguments) - 1;
  while (ProviderPos >= 0) and (Arguments[ProviderPos] <> '--provider') do
    Dec(ProviderPos);
  if (ProviderPos < 0) or SameText(Arguments[ProviderPos + 1], 'local') then exit;
  AvailableBytes := AvailableMemoryBytes();
  if (AvailableBytes < 0) or (Int64(Count) * csMemberBytes <= AvailableBytes) then exit;
  raise ENCMessageError.CreateFmt('starting %d agent(s) needs about %.0n MB of memory' +
    ' (%d MB each) and this machine has %.0n MB available: you may start %d now.',
    [Count, Int64(Count) * csMemberBytes / csBytesPerMegabyte,
    csMemberBytes div csBytesPerMegabyte,
    Int(AvailableBytes / csBytesPerMegabyte), AvailableBytes div csMemberBytes]);
end;

// Starts one member without waiting for it.
function LaunchMember(const Options: TNCStartOptions; const Arguments: TStringArray;
  PollSeconds: double; var Member: TNCMemberRecord): TNCMemberProcess;
var
  Argument: string;

  procedure SetVariable(const Name, Value: string);
  var
    VariablePos: integer;
  begin
    for VariablePos := Result.Environment.Count - 1 downto 0 do
      if AnsiStartsStr(Name + '=', Result.Environment[VariablePos]) then
        Result.Environment.Delete(VariablePos);
    Result.Environment.Add(Name + '=' + Value);
  end;

  function OpenFile(const Path: string; Flags: cint): THandle;
  begin
    Result := FpOpen(Path, Flags, &666);
    if Result < 0 then
      raise ENCMessageError.CreateFmt('%s: %s.', [SysErrorMessage(FpGetErrno()),
        QuotedStr(Path)]);
  end;

  procedure FillEnvironment();
  var
    VariablePos: integer;
  begin
    for VariablePos := 1 to GetEnvironmentVariableCount() do
      // TProcess takes an empty string for the end of the list.
      if GetEnvironmentString(VariablePos) <> '' then
        Result.Environment.Add(GetEnvironmentString(VariablePos));
    SetVariable(csAgentNameVariable, Member.Name);
    SetVariable(csMessageFoldersVariable, string.Join(#10, Member.FolderPaths));
    SetVariable(csMessagePollVariable, FloatToStrF(PollSeconds, ffGeneral, 15, 0));
    SetVariable(csMaxGroupMembersVariable, IntToStr(Options.MaxMembers));
    SetVariable(csAutoApproveVariable, 'on');
  end;

begin
  Result := TNCMemberProcess.Create(nil);
  Result.FLogFile := -1;
  Result.FNullFile := -1;
  try
    try
      Result.Executable := OwnDirectory() + '/' + csListenerProgram;
      Result.Parameters.Add(csListenCommand);
      for Argument in Arguments do Result.Parameters.Add(Argument);
      FillEnvironment();
      Result.FStartDirectory := Options.WorkingDirectory;
      Result.FNullFile := OpenFile('/dev/null', O_RDONLY);
      Result.FLogFile := OpenFile(Member.LogPath, O_WRONLY or O_CREAT or O_TRUNC);
      Result.OnForkEvent := @Result.PrepareChild;
      Result.Execute();
    finally
      if Result.FNullFile >= 0 then FpClose(Result.FNullFile);
      if Result.FLogFile >= 0 then FpClose(Result.FLogFile);
    end;
  except
    Result.Free;
    raise;
  end;
  Member.ProcessId := Result.ProcessID;
  Member.StartTicks := ProcessStartTicks(Member.ProcessId);
end;

// The arguments from the environment; raises ENCMessageError when no member can be
// started with them.
function LoadMemberArguments(): TStringArray;
begin
  Result := GetEnvironmentVariable(csMemberArgumentsVariable).Split([#10]);
  if (Length(Result) = 0) or (Trim(Result[0]) = '') then
    raise ENCMessageError.CreateFmt('%s is not set: it holds the arguments of' +
      ' NeuralCoder that name the model of the new agents, one per line, such as' +
      ' the path of a model.', [csMemberArgumentsVariable]);
  if MissingKeyVariable() <> '' then
    raise ENCMessageError.CreateFmt('the new agents need the key in %s, which this' +
      ' process does not have, and no variable names the folder in which ncmsg asks' +
      ' NeuralCoder for the start. Call ncmsg start directly in a command block, or in' +
      ' a shell that has the key.', [MissingKeyVariable()]);
  if not FileExists(OwnDirectory() + '/' + csListenerProgram) then
    raise ENCMessageError.CreateFmt('there is no program %s in %s.',
      [csListenerProgram, OwnDirectory()]);
end;

procedure CheckMemberLimit(const Options: TNCStartOptions;
  const Live: TNCMemberRecords);
var
  Limit, LiveCount: integer;
  MayStart: string;
begin
  Limit := MaxGroupMembers();
  LiveCount := Length(Live);
  if Options.Count <= Limit - LiveCount then exit;
  if Options.Count = 1 then MayStart := 'you cannot start another'
  else MayStart := Format('you may start %d more, not %d', [Max(Limit - LiveCount, 0),
    Options.Count]);
  if LiveCount > 0 then
    MayStart := MayStart + IfThen(Options.Count > 1, ',') +
      ' before you stop one with ncmsg stop';
  raise ENCMessageError.CreateFmt('%d of your agents run (%s) and %s is %d: %s.',
    [LiveCount, IfThen(LiveCount > 0, NamesOf(Live), 'none'), csMaxGroupMembersVariable,
    Limit, MayStart]);
end;

// Options.Folder and the folders of ParentName in the environment: the member limit
// and the numbers count over all of them.
function LeaderFolders(const Options: TNCStartOptions): TNCMessageFolders;
begin
  Result := nil;
  if GetEnvironmentVariable(csAgentNameVariable) = Options.ParentName then
    Result := MessageFoldersOfPaths(MessageFolderPaths());
  Insert(Options.Folder, Result, 0);
end;

function ExistingMembers(const Options: TNCStartOptions;
  const Folders: TNCMessageFolders): TNCMemberRecords;
var
  Problems: string;
begin
  Result := OwnMembers(Folders, Options.ParentName, Problems);
  if Problems <> '' then raise ENCMessageError.Create(Trim(Problems) + '.');
end;

function StartMembers(const Options: TNCStartOptions;
  IsInterrupted: TNCInterruptCheck): TNCMemberStarts;
var
  Processes: array of TNCMemberProcess;
  IsPending: array of boolean;
  Arguments: TStringArray;
  LedFolders: TNCMessageFolders;
  Locks: TNCLocks;
  StartPos, TimeoutSeconds: integer;
  PollSeconds: double;
  Deadline: QWord;
  HasPending, IsTimeOver: boolean;

  procedure StopFailed(IncludingListening: boolean);
  var
    FailedPos: integer;
    Failed: TNCMemberRecords;
  begin
    Failed := nil;
    for FailedPos := 0 to High(Processes) do
      if (Processes[FailedPos] <> nil) and
        (IncludingListening or (Result[FailedPos].Problem <> '')) then
      begin
        // Without a start time StopMembers would not touch it.
        if Result[FailedPos].Member.StartTicks < 0 then
          FpKill(Result[FailedPos].Member.ProcessId, SIGKILL);
        Insert(Result[FailedPos].Member, Failed, Length(Failed));
      end;
    EndMembers(Failed, {ChecksProcess=}false);
  end;

  procedure Launch(var Start: TNCMemberStart; out Process: TNCMemberProcess);
  begin
    Process := nil;
    try
      Process := LaunchMember(Options, Arguments, PollSeconds, Start.Member);
      if Start.Member.StartTicks < 0 then
        raise ENCMessageError.CreateFmt('/proc/%d/stat could not be read, so %s could' +
          ' not be told from a later process with its id; it was stopped.',
          [Start.Member.ProcessId, Start.Member.Name]);
      SaveMemberRecord(Options.Folder, Start.Member, Options.WorkingDirectory);
    except
      on E: Exception do Start.Problem := E.Message;
    end;
  end;

  // Whether Start needs no more waiting: it listens, or has a Problem now.
  function IsSettled(var Start: TNCMemberStart; Process: TNCMemberProcess): boolean;
  var
    HasEnded: boolean;
    LogText: string;
  begin
    HasEnded := not Process.Running;
    try
      if IsListening(Start.Member) then exit(true);
    except
      on E: Exception do
      begin
        Start.Problem := E.Message;
        exit(true);
      end;
    end;
    Result := HasEnded or IsTimeOver;
    if not Result then exit;
    LogText := Format(' Its log %s ends: %s (end of log).', [Start.Member.LogPath,
      LogTail(Start.Member.LogPath)]);
    if HasEnded then
      Start.Problem := Format('%s ended with status %d before it listened.',
        [Start.Member.Name, Process.EndStatus()]) + LogText
    else Start.Problem := Format('%s did not listen within %d s and was stopped.',
      [Start.Member.Name, TimeoutSeconds]) + LogText;
  end;

  // Checks the limits and gives each member its name and what its record holds.
  procedure PlanMembers();
  var
    Existing: TNCMemberRecords;
    Folder: TNCMessageFolder;
    FirstNumber: Int64;
    PlanPos: integer;
  begin
    Existing := ExistingMembers(Options, LedFolders);
    CheckMemberLimit(Options, LiveMembers(Existing));
    FirstNumber := 1;
    if Length(Existing) > 0 then
      FirstNumber := MemberNumber(Options.ParentName, Existing[High(Existing)].Name) + 1;
    SetLength(Result, Options.Count);
    for PlanPos := 0 to High(Result) do
      with Result[PlanPos] do
      begin
        Member.Name := Options.ParentName + '-' + IntToStr(FirstNumber + PlanPos);
        if not IsValidAgentName(Member.Name) then
          raise ENCMessageError.CreateFmt('the member name %s is longer than 64' +
            ' characters; this agent''s own name leaves no room for a member number.',
            [Member.Name]);
        Member.LogPath := PathInFolder(Options.Folder.Path, Member.Name + '.log');
        Member.MaxMembers := Options.MaxMembers;
        Member.RecordFolder := Options.Folder.Path;
        Member.FolderPaths := TStringArray.Create(Options.Folder.Path);
        for Folder in Options.FurtherFolders do
          Insert(Folder.Path, Member.FolderPaths, Length(Member.FolderPaths));
      end;
    CheckMemory(Arguments, Options.Count);
  end;

begin
  Result := nil;
  Arguments := LoadMemberArguments();
  PollSeconds := MessagePollSeconds();
  LedFolders := LeaderFolders(Options);
  Processes := nil;
  IsPending := nil;
  try
    // Another start for this leader waits until the records of this one exist: they
    // take the names and, while their processes run, count for the limit.
    Locks := LockMembers(LedFolders, Options.ParentName);
    try
      PlanMembers();
      SetLength(Processes, Options.Count);
      SetLength(IsPending, Options.Count);
      for StartPos := 0 to High(Result) do
      begin
        Launch(Result[StartPos], Processes[StartPos]);
        IsPending[StartPos] := Result[StartPos].Problem = '';
      end;
      // A process without a record must not outlive the lock: its name is free.
      StopFailed({IncludingListening=}false);
    finally
      CloseLocks(Locks);
    end;
    TimeoutSeconds := StartTimeoutSeconds(Options.Count);
    Deadline := GetTickCount64() + QWord(TimeoutSeconds) * 1000;
    repeat
      if IsInterrupted() then
      begin
        StopFailed({IncludingListening=}true);
        raise ENCStartInterrupted.Create('Interrupted.');
      end;
      IsTimeOver := GetTickCount64() >= Deadline;
      HasPending := false;
      for StartPos := 0 to High(Result) do
        if IsPending[StartPos] then
        begin
          IsPending[StartPos] := not IsSettled(Result[StartPos], Processes[StartPos]);
          HasPending := HasPending or IsPending[StartPos];
        end;
      if HasPending then Sleep(csCheckMilliseconds);
    until not HasPending;
    StopFailed({IncludingListening=}false);
  finally
    for StartPos := 0 to High(Processes) do Processes[StartPos].Free;
  end;
end;
{$ELSE}
function StartMembers(const Options: TNCStartOptions;
  IsInterrupted: TNCInterruptCheck): TNCMemberStarts;
begin
  Result := nil;
  raise ENCMessageError.Create(csNeedsLinux);
end;
{$ENDIF}

end.
