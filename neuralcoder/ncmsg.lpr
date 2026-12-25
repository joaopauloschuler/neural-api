program ncmsg;
(*
ncmsg: sends and reads the messages between agents that share a folder. A tool
program of NeuralCoder; its commands, output and exit codes are those of
"python -m smolagents.bp_messages" of beyond-python-smolagents (bpsa).

  ncmsg send --folder team --name boss --to worker "Count the units."
  ncmsg wait --folder team --name boss --timeout 60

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
  {$IFDEF UNIX}BaseUnix, ctypes,{$ENDIF}
  Classes, SysUtils, StrUtils, Math, nccommand, ncfiles, ncmessages, ncmembers,
  ncmemberstart, ncstartrequest, ncbackend, ncpictures, nctext, nctesting;

const
  csDescription = 'ncmsg: messages between agents: send, read, wait; start and stop agents';
  // Below the time limit of the commands of NeuralCoder: the wait ends by itself.
  csDefaultWaitSeconds = csDefaultCommandTimeoutSeconds - 30;
  csPollMilliseconds = 500;
  // The command runner of NeuralCoder keeps the first 10000 bytes of an output.
  csMaxPrintedBytes = 9000;
  csExitError = 1;
  csExitUsage = 2;
  csExitSomeNotStarted = 2; // as in bpsa, which has the same two uses of 2
  csExitTimeout = 3;
  csExitInterrupted = 130;
  csCommands: array[0..7] of string = ('send', 'new', 'wait', 'reset', 'list',
    'status', 'start', 'stop');
  csUsages: array[0..High(csCommands)] of string = ('send --to AGENT "TEXT",' +
    ' with -- before a TEXT that starts with -', 'new [--peek]', 'wait [--timeout S] [--peek]',
    'reset --to AGENT', 'list [--all]', 'status [--all]', 'start [--count N] [--directory DIR] [--group-folder FOLDER]' +
    ' [--max-members M]', 'stop AGENT|all');
  csOptions: array[0..9] of string = ('--folder', '--name', '--to', '--timeout',
    '--peek', '--all', '--count', '--directory', '--group-folder', '--max-members');

type
  // Arguments that make no command.
  // Coded by Claude (AI).
  EUsageError = class(Exception);

  TMessageCommand = record
    Command: string;
    HasFolder, HasName, HasTarget, HasText: boolean;
    Folder, Name, Target, Text: string; // Target: also the agent of stop
    TimeoutSeconds: double;
    IsPeek: boolean;       // leaves the messages unread
    IsEveryAgent: boolean; // list and status: whoever started them
    Count, MaxMembers: integer; // of start, as the two below
    Directory: string;
    GroupFolders: TStringArray;
  end;

procedure PrintUsage();
begin
  WriteLn('Usage: ncmsg send --to AGENT [TEXT]      send a message; without TEXT, or with');
  WriteLn('                                         -, the text comes from stdin');
  WriteLn('       ncmsg new [--peek]                print the messages you have not read');
  WriteLn('       ncmsg wait [--timeout S] [--peek] the same, but first wait until one');
  WriteLn('                                         arrives (default ', csDefaultWaitSeconds,
    ' seconds)');
  WriteLn('       ncmsg reset --to AGENT            ask a listening agent to start afresh');
  WriteLn('       ncmsg list [--all]                the agents that you started');
  WriteLn('       ncmsg status [--all]              what they are doing');
  WriteLn('       ncmsg start [--count N] [--directory DIR] [--group-folder FOLDER]...');
  WriteLn('                   [--max-members M]     start agents and wait until they listen');
  WriteLn('       ncmsg stop AGENT|all              end agents that you started');
  WriteLn('Messages are files in a folder that the agents share.');
  WriteLn;
  WriteLn('  --folder FOLDER     the message folder (default: ', csMessageFoldersVariable, ',');
  WriteLn('                      when it names exactly one)');
  WriteLn('  --name NAME         your agent name (default: ', csAgentNameVariable, ')');
  WriteLn('  --to AGENT          an agent name, or ', csEveryAgent, ' for every agent in the folder');
  WriteLn('  --peek              does not record the messages as read');
  WriteLn('  --all               every agent known in the folder, whoever started it; for');
  WriteLn('                      stop the same as ', csEveryAgent);
  WriteLn('  --count N           how many agents to start at the same time (default 1)');
  WriteLn('  --directory DIR     where they work (default: the current directory)');
  WriteLn('  --group-folder F    a further folder that each new agent reads, for the');
  WriteLn('                      agents it leads itself; may be repeated');
  WriteLn('  --max-members M     how many agents each may start itself (default 0)');
  WriteLn('  --describe          one line about this program');
  WriteLn('  --help              this text');
  WriteLn('  --selftest          checks this program in a temporary folder');
  WriteLn;
  WriteLn('start runs NeuralCoder ', csListenCommand, ' with the arguments in');
  WriteLn(csMemberArgumentsVariable, ', one per line, which NeuralCoder sets for');
  WriteLn('its commands. The agents are named NAME-1, NAME-2 and so on, up to');
  WriteLn(csMaxGroupMembersVariable, ' (default ', csDefaultMaxGroupMembers, ') at one time. They act on');
  WriteLn('every message without asking anybody.');
  WriteLn;
  WriteLn('A name has lowercase letters, digits and -. A text has up to ',
    csMaxMessageCharacters, ' characters');
  WriteLn('and may start with - after the argument --. new and wait print up to ',
    csMaxPrintedBytes, ' bytes');
  WriteLn('of messages, name the file of a longer one, and leave the rest unread. send and');
  WriteLn('reset print the name of the file they wrote.');
  WriteLn('Exit codes: 0, ', csExitError, ' for an error, ', csExitUsage,
    ' for wrong arguments, ', csExitTimeout, ' when wait printed nothing');
  WriteLn('in its time, ', csExitSomeNotStarted, ' also when start started only some of the agents.');
end;

// As argparse of Python: a text with a blank and a negative number are values, but
// --name=value is an option whatever the value holds; here also one with an unknown
// name, which would be sent as a text.
function LooksLikeOption(const Argument: string): boolean;
var
  Number: double;
  ErrorPos, NamePos: integer;
begin
  if AnsiStartsStr('--', Argument) then
  begin
    NamePos := 3;
    while (NamePos <= Length(Argument)) and (Argument[NamePos] in ['a'..'z', '-']) do
      Inc(NamePos);
    if (NamePos > 3) and (Copy(Argument, NamePos, 1) = '=') then exit(true);
  end;
  Result := (Length(Argument) > 1) and (Argument[1] = '-') and (Pos(' ', Argument) = 0);
  if not Result or not (Argument[2] in ['0'..'9', '.']) then exit;
  Val(Argument, Number, ErrorPos);
  Result := ErrorPos <> 0;
end;

function ParseArguments(const Arguments: TStringArray): TMessageCommand;
var
  ArgPos, ErrorPos: integer;
  Flag, AttachedValue: string;
  HasAttachedValue, OptionsEnded: boolean;

  procedure TakeFlag(const Commands: array of string);
  begin
    if not AnsiMatchStr(Result.Command, Commands) then
      raise EUsageError.CreateFmt('%s takes no %s', [Result.Command, Flag]);
  end;

  function TakeValue(const Commands: array of string): string;
  begin
    TakeFlag(Commands);
    if HasAttachedValue then exit(AttachedValue);
    Inc(ArgPos);
    if (ArgPos > High(Arguments)) or LooksLikeOption(Arguments[ArgPos]) then
      raise EUsageError.Create(Flag + ' needs a value');
    Result := Arguments[ArgPos];
  end;

  function TakeNumber(): integer;
  begin
    if not TryStrToInt(TakeValue(['start']), Result) then
      raise EUsageError.Create(Flag + ' needs a whole number');
  end;

begin
  Result := Default(TMessageCommand);
  Result.TimeoutSeconds := csDefaultWaitSeconds;
  Result.Count := 1;
  if (Length(Arguments) = 0) or not AnsiMatchStr(Arguments[0], csCommands) then
    raise EUsageError.Create('the first argument is one of ' +
      string.Join(', ', csCommands));
  Result.Command := Arguments[0];
  OptionsEnded := false;
  ArgPos := 1;
  while ArgPos <= High(Arguments) do
  begin
    Flag := Arguments[ArgPos];
    if OptionsEnded or not LooksLikeOption(Flag) then
    begin
      Inc(ArgPos);
      if (Result.Command = 'stop') and not Result.HasTarget then
      begin
        Result.Target := Flag;
        Result.HasTarget := true;
        continue;
      end;
      if (Result.Command <> 'send') or Result.HasText then
        raise EUsageError.Create('unexpected argument: ' + Flag);
      Result.Text := Flag;
      Result.HasText := true;
      continue;
    end;
    HasAttachedValue := AnsiStartsStr('--', Flag) and (Pos('=', Flag) > 0);
    if HasAttachedValue then
    begin
      AttachedValue := Copy(Flag, Pos('=', Flag) + 1, MaxInt);
      SetLength(Flag, Pos('=', Flag) - 1);
    end;
    if HasAttachedValue and AnsiMatchStr(Flag, ['--peek', '--all']) then
      raise EUsageError.Create(Flag + ' takes no value');
    case Flag of
      '--': OptionsEnded := true;
      '--folder':
      begin
        Result.Folder := TakeValue(csCommands);
        Result.HasFolder := true;
      end;
      '--name':
      begin
        Result.Name := TakeValue(csCommands);
        Result.HasName := true;
      end;
      '--to':
      begin
        Result.Target := TakeValue(['send', 'reset']);
        Result.HasTarget := true;
      end;
      '--timeout':
      begin
        Val(Trim(TakeValue(['wait'])), Result.TimeoutSeconds, ErrorPos);
        if ErrorPos <> 0 then
          raise EUsageError.Create('--timeout needs a number of seconds');
      end;
      '--peek':
      begin
        TakeFlag(['new', 'wait']);
        Result.IsPeek := true;
      end;
      '--all':
      begin
        TakeFlag(['list', 'status', 'stop']);
        if Result.Command <> 'stop' then Result.IsEveryAgent := true
        else if Result.HasTarget then
          raise EUsageError.Create('stop takes an agent or --all')
        else
        begin
          Result.Target := csEveryAgent;
          Result.HasTarget := true;
        end;
      end;
      '--count': Result.Count := TakeNumber();
      '--max-members': Result.MaxMembers := TakeNumber();
      '--directory':
      begin
        Result.Directory := TakeValue(['start']);
        if Result.Directory = '' then Result.Directory := '.';
      end;
      '--group-folder':
        Insert(TakeValue(['start']), Result.GroupFolders, Length(Result.GroupFolders));
    else raise EUsageError.Create(UnknownOptionText(Flag, csOptions, 'ncmsg ' +
      csUsages[AnsiIndexStr(Result.Command, csCommands)]));
    end;
    Inc(ArgPos);
  end;
  if AnsiMatchStr(Result.Command, ['send', 'reset']) and not Result.HasTarget then
    raise EUsageError.Create(Result.Command + ' needs --to AGENT');
  if (Result.Command = 'stop') and not Result.HasTarget then
    raise EUsageError.Create('stop needs the name of an agent, or ' + csEveryAgent);
end;

// Prints the first new messages of Reader and then, unless IsPeek, records them as
// read, so that a failure in between shows them again. Returns their number.
function PrintNewMessages(const Folder, Reader: string; IsPeek: boolean;
  var ShownWarning: string): integer;
var
  ReadIds: TNCReadIds;
  Messages, Resets: TNCAgentMessages;
  Warning: string;
  UnreadCount: integer;
  HasNewIds: boolean;
begin
  ReadIds := LoadReadIds(Folder, Reader, Warning);
  if Warning <> ShownWarning then
  begin
    if Warning <> '' then WriteLn(StdErr, Warning);
    ShownWarning := Warning;
  end;
  HasNewIds := ReadNewMessages(Folder, Reader, ReadIds, Messages, Resets);
  UnreadCount := KeepFirstMessages(Folder, csMaxPrintedBytes, Messages, ReadIds);
  Result := Length(Messages);
  Write(MessagesText(Messages));
  Flush(Output);
  if HasNewIds and not IsPeek then SaveReadIds(Folder, Reader, ReadIds);
  if UnreadCount > 0 then
    WriteLn(StdErr, 'More messages are unread (', UnreadCount,
      '): ncmsg new prints them.');
end;

var
  IsInterrupted: boolean = false;

{$IFDEF UNIX}
procedure TakeInterrupt(Signal: cint); cdecl;
begin
  IsInterrupted := true;
end;
{$ENDIF}

procedure CatchInterrupt();
begin
  {$IFDEF UNIX}
  if Pointer(ReplaceSignalHandler(SIGINT, @TakeInterrupt)) = Pointer(SIG_IGN) then
    FpSignal(SIGINT, SignalHandler(SIG_IGN));
  {$ENDIF}
end;

function WasInterrupted(): boolean;
begin
  Result := IsInterrupted;
end;

function WaitForMessages(const Options: TMessageCommand): integer;
var
  StartTime: QWord;
  RemainingMilliseconds: double;
  ShownWarning: string;
begin
  if IsNan(Options.TimeoutSeconds) or (Options.TimeoutSeconds < 0) then
    raise ENCMessageError.Create('--timeout must be a number of seconds, 0 or more.');
  CatchInterrupt();
  StartTime := GetTickCount64();
  ShownWarning := '';
  while PrintNewMessages(Options.Folder, Options.Name, Options.IsPeek,
    ShownWarning) = 0 do
  begin
    RemainingMilliseconds := Options.TimeoutSeconds * 1000 -
      (GetTickCount64() - StartTime);
    if RemainingMilliseconds <= 0 then exit(csExitTimeout);
    if RemainingMilliseconds > csPollMilliseconds then
      RemainingMilliseconds := csPollMilliseconds;
    Sleep(Trunc(RemainingMilliseconds) + 1);
    if IsInterrupted then
    begin
      WriteLn(StdErr, 'Interrupted.');
      exit(csExitInterrupted);
    end;
  end;
  Result := 0;
end;

procedure ShowMembers(const Options: TMessageCommand);
var
  Folder: TNCMessageFolder;
  Parent, Lines: string;
begin
  Folder := MessageFoldersOfPaths([Options.Folder])[0];
  Parent := IfThen(Options.IsEveryAgent, '', Options.Name);
  if Options.Command = 'list' then Lines := MemberListText(Folder, Parent)
  else Lines := MemberStatusText(Folder, Parent);
  if Lines = '' then
    WriteLn(StdErr, 'No agent', IfThen(Parent <> '', ' started by ' + Parent),
      ' is recorded in folder ', VisibleLine(Folder.Path), '.');
  Write(Lines);
end;

// Returns the exit code. Every problem that stops all of it says so. Without the key
// that the agents need, NeuralCoder starts them on request.
function StartAgents(const Options: TMessageCommand): integer;
const
  csNothingDone = ' No agent was started.';
var
  Start: TNCStartOptions;
  Starts: TNCMemberStarts;
  Started: TNCMemberStart;
  Folder: TNCMessageFolder;
  StartedNames, FailedNames, RequestFolder: string;
  Answer: TNCStartAnswer;
begin
  if Options.Count < 1 then
    raise ENCMessageError.Create('--count must be a whole number of at least 1.' +
      csNothingDone);
  if Options.MaxMembers < 0 then
    raise ENCMessageError.Create('--max-members must be a whole number, 0 or more.' +
      csNothingDone);
  Start := Default(TNCStartOptions);
  Start.ParentName := Options.Name;
  Start.Count := Options.Count;
  Start.MaxMembers := Options.MaxMembers;
  Start.WorkingDirectory := ExpandFileName(IfThen(Options.Directory <> '',
    Options.Directory, GetCurrentDir()));
  if not DirectoryExists(Start.WorkingDirectory) then
    raise ENCMessageError.CreateFmt('The working directory %s does not exist or is' +
      ' not a directory.' + csNothingDone, [Start.WorkingDirectory]);
  CatchInterrupt();
  RequestFolder := '';
  if MissingKeyVariable() <> '' then
    RequestFolder := GetEnvironmentVariable(csStartRequestsVariable);
  try
    Start.FurtherFolders := MessageFoldersOfPaths(Concat(
      TStringArray.Create(Options.Folder), Options.GroupFolders));
    for Folder in Start.FurtherFolders do
      if (Pos(#10, Folder.Path) > 0) or (Pos(#13, Folder.Path) > 0) then
        raise ENCMessageError.CreateFmt('a folder path holds a line break, and %s' +
          ' names one folder per line.', [csMessageFoldersVariable]);
    Start.Folder := Start.FurtherFolders[0];
    Delete(Start.FurtherFolders, 0, 1);
    if RequestFolder = '' then Starts := StartMembers(Start, @WasInterrupted);
  except
    on E: ENCStartInterrupted do raise;
    on E: Exception do raise ENCMessageError.Create(E.Message + csNothingDone);
  end;
  if RequestFolder <> '' then
  begin
    Answer := RequestStart(RequestFolder, Start, @WasInterrupted);
    Write(Answer.Output);
    Flush(Output);
    Write(StdErr, Answer.ErrorOutput);
    exit(Answer.ExitCode);
  end;
  StartedNames := '';
  FailedNames := '';
  for Started in Starts do
    if Started.Problem = '' then
      StartedNames := StartedNames + IfThen(StartedNames <> '', ', ') +
        Started.Member.Name
    else FailedNames := FailedNames + IfThen(FailedNames <> '', ', ') +
      Started.Member.Name;
  if Options.Count > 1 then
    WriteLn(Format('Started %d of %d agents%s.%s', [WordCount(StartedNames, [',']),
      Options.Count, IfThen(StartedNames <> '', ': ' + StartedNames),
      IfThen(FailedNames <> '', ' Not started: ' + FailedNames + '.')]));
  for Started in Starts do
    if Started.Problem = '' then
      WriteLn(Format('Started agent %s (process %d, log %s). It listens in folder %s' +
        ' and knows nothing yet: send it a task with ncmsg send --to %0:s.',
        [Started.Member.Name, Started.Member.ProcessId,
        VisibleLine(Started.Member.LogPath), VisibleLine(Start.Folder.FolderLabel)]));
  Flush(Output);
  for Started in Starts do
    if Started.Problem <> '' then
      WriteLn(StdErr, 'Error: agent ', Started.Member.Name, ' was not started: ',
        VisibleLine(Started.Problem));
  if FailedNames = '' then Result := 0
  else if StartedNames <> '' then Result := csExitSomeNotStarted
  else Result := csExitError;
end;

procedure StopAgents(const Options: TMessageCommand);
var
  Folder: TNCMessageFolder;
  Members, Live, Stopped: TNCMemberRecords;
  Member: TNCMemberRecord;
  Lines: string;

  function WasLive(const Name: string): boolean;
  var
    Candidate: TNCMemberRecord;
  begin
    for Candidate in Live do
      if Candidate.Name = Name then exit(true);
    Result := false;
  end;

begin
  Folder := MessageFoldersOfPaths([Options.Folder])[0];
  Members := MemberRecords(Folder, Options.Name);
  if Options.Target <> csEveryAgent then
  begin
    if MemberNumber(Options.Name, Options.Target) = 0 then
      raise ENCMessageError.CreateFmt('%s is not an agent that %s started: those are' +
        ' named %1:s-1, %1:s-2 and so on. Nothing was stopped.',
        [QuotedAscii(Options.Target), Options.Name]);
    Stopped := nil;
    for Member in Members do
      if Member.Name = Options.Target then Insert(Member, Stopped, Length(Stopped));
    if Length(Stopped) = 0 then
      raise ENCMessageError.CreateFmt('The folder %s holds no record of an agent %s.' +
        ' Nothing was stopped.', [Folder.Path, Options.Target]);
    Members := Stopped;
    Live := LiveMembers(Members);
  end
  else
  begin
    Live := LiveMembers(Members);
    Stopped := Live;
  end;
  Lines := StopMembers(Stopped);
  if Lines = '' then
    Lines := Format('No agent started by %s is running in folder %s; nothing was' +
      ' stopped.'#10, [Options.Name, VisibleLine(Folder.FolderLabel)]);
  for Member in Members do
    Lines := Lines + StopMembersLeftBy(Member, WasLive(Member.Name));
  Write(Lines);
end;

// Returns the exit code.
function RunCommand(Options: TMessageCommand): integer;
var
  Paths: TStringArray;
  ShownWarning: string;
begin
  Result := 0;
  if not Options.HasFolder then
  begin
    Paths := MessageFolderPaths();
    if Length(Paths) <> 1 then
      raise ENCMessageError.Create('--folder is required when ' +
        csMessageFoldersVariable + ' does not name exactly one folder.');
    Options.Folder := Paths[0];
  end;
  if not Options.HasName then
  begin
    Options.Name := GetEnvironmentVariable(csAgentNameVariable);
    Options.HasName := Options.Name <> '';
    if not Options.HasName and not Options.IsEveryAgent then
      raise ENCMessageError.Create('--name is required when ' + csAgentNameVariable +
        ' is unset.');
  end;
  if Options.HasName then CheckAgentName(Options.Name);
  if not DirectoryExists(Options.Folder) then
    raise ENCMessageError.CreateFmt('The message folder %s does not exist or is not' +
      ' a folder.', [Options.Folder]);
  ShownWarning := '';
  case Options.Command of
    'send':
    begin
      CheckMessageTarget(Options.Target);
      if not Options.HasText or (Options.Text = '-') then Options.Text := ReadStdin();
      WriteLn(SendMessage(Options.Folder, Options.Name, Options.Target, Options.Text));
    end;
    'reset': WriteLn(SendReset(Options.Folder, Options.Name, Options.Target));
    'new': PrintNewMessages(Options.Folder, Options.Name, Options.IsPeek, ShownWarning);
    'wait': Result := WaitForMessages(Options);
    'start': Result := StartAgents(Options);
    'stop': StopAgents(Options);
  else ShowMembers(Options);
  end;
end;

{ Selftest. The files and outputs it expects are what bp_messages.py of bpsa
  writes, taken from its source code. }

function ErrorOf(const Folder, Sender, Target, Text: string): string;
begin
  Result := '';
  try
    SendMessage(Folder, Sender, Target, Text);
  except
    on E: ENCMessageError do Result := E.Message;
  end;
end;

// The new messages of Reader, recorded as read, as ncmsg new prints them.
function TakeNew(const Folder, Reader: string): string;
var
  ReadIds: TNCReadIds;
  Messages, Resets: TNCAgentMessages;
  Warning: string;
begin
  ReadIds := LoadReadIds(Folder, Reader, Warning);
  if ReadNewMessages(Folder, Reader, ReadIds, Messages, Resets) then
    SaveReadIds(Folder, Reader, ReadIds);
  Result := MessagesText(Messages);
end;

procedure TestNames();
var
  Message: TNCAgentMessage;
  Name: string;
begin
  Check((MessageFileName('leader1', 'all', 3, false) = 'leader1_all_000003.txt') and
    (MessageFileName('boss', 'agent31', 4, true) = 'boss_agent31_000004.reset') and
    (MessageFileName('a', 'b', 1234567, false) = 'a_b_1234567.txt'), 'file names');
  Check(ParseMessageFileName('boss_agent-31_1234567.reset', Message) and
    (Message.Sender = 'boss') and (Message.Target = 'agent-31') and
    (Message.Id = 1234567) and Message.IsReset, 'parsed file name');
  for Name in ['a_b_0000001.txt', 'a_b_000000.txt', 'a_b_00001.txt', 'all_b_000001.txt',
    'A_b_000001.txt', '-a_b_000001.txt', 'a_b_c_000001.txt', 'a_b_000001.tmp',
    'a_b_000001.TXT', '.a_b_000001.txt', 'a_b_+00001.txt', 'a__000001.txt', 'a_b_.txt',
    '.a.lock', ''] do
    Check(not ParseMessageFileName(Name, Message), 'no message file: ' + Name);
  Check(IsValidAgentName(StringOfChar('a', 64)) and IsValidAgentName('0-') and
    not IsValidAgentName(StringOfChar('a', 65)) and not IsValidAgentName('') and
    not IsValidAgentName('all') and not IsValidAgentName('a_b') and
    not IsValidAgentName('-a') and not IsValidAgentName('Ab'), 'agent names');
end;

procedure TestFileFormat(const Folder: string);
begin
  Check(SendMessage(Folder, 'a', 'b', 'Hello') = 'a_b_000001.txt', 'first id');
  Check(FileText(Folder + 'a_b_000001.txt') = 'Hello', 'message file');
  Check(FileText(Folder + '.a.lock') = '1'#10, 'lock file');
  SendMessage(Folder, 'a-1', 'all', 'é'#13#10'x'#$FF#$E2#$82'y'#10);
  Check(FileText(Folder + 'a-1_all_000001.txt') =
    'é'#13#10'x\' + 'udcff\' + 'udce2\' + 'udc82y'#10, 'bytes that are not UTF-8');
  SendMessage(Folder, 'a1', 'c', 'not for b');
  Check(SendMessage(Folder, 'a', 'all', '') = 'a_all_000002.txt',
    'the ids count over the targets');
  Check(TakeNew(Folder, 'b') =
    '=== message 1 from a to b ==='#10'| Hello'#10'=== end of message 1 from a ==='#10 +
    '=== message 2 from a to all ==='#10'|'#10'=== end of message 2 from a ==='#10 +
    '=== message 1 from a-1 to all ==='#10'| é\x0d'#10'| x\' + 'udcff\' + 'udce2\' +
    'udc82y'#10'|'#10'=== end of message 1 from a-1 ==='#10, 'printed messages');
  Check(FileText(Folder + '.b.read.json') = '{"a": 2, "a-1": 1, "a1": 1}'#10,
    'last-read file: ' + FileText(Folder + '.b.read.json'));
  Check(TakeNew(Folder, 'b') = '', 'read once');
  Check(Pos('from a ', TakeNew(Folder, 'a')) = 0, 'no own messages');
  Check(Length(FileNamesInFolder(Folder)) = 4 + 3 + 2 + 2, 'no temporary file stays');
end;

procedure TestIds(const Folder: string);
begin
  SendMessage(Folder, 'a', 'b', '1');
  SendMessage(Folder, 'a', 'b', '2');
  DeleteFile(Folder + 'a_b_000002.txt');
  Check(SendMessage(Folder, 'a', 'b', '3') = 'a_b_000003.txt',
    'the lock file keeps the id of a deleted message');
  WriteTextFile(Folder + '.a.lock', 'none', false);
  Check(SendMessage(Folder, 'a', 'b', '4') = 'a_b_000004.txt', 'lock file without an id');
  WriteTextFile(Folder + '.a.lock', ' 9 '#10, false);
  Check((SendMessage(Folder, 'a', 'b', '5') = 'a_b_000010.txt') and
    (FileText(Folder + '.a.lock') = '10'#10), 'lock file with blanks');
  WriteTextFile(Folder + '.a.lock', '50' + StringOfChar(' ', 19), false);
  Check(SendMessage(Folder, 'a', 'b', '6') = 'a_b_000011.txt', 'lock file above 20 bytes');
  WriteTextFile(Folder + 'c_b_000005.txt', 'of a sender without a lock file', false);
  Check(SendReset(Folder, 'c', 'all') = 'c_all_000006.reset', 'the listing gives the id');
end;

// A message that the first of two listings missed, and one id with two files.
procedure TestSecondListing(const Folder: string);
var
  Known, Listed: TNCAgentMessages;
begin
  WriteTextFile(Folder + 'a_b_000003.txt', '', false);
  Known := ListMessages(Folder, nil);
  DeleteFile(Folder + 'a_b_000003.txt');
  WriteTextFile(Folder + 'a_all_000003.txt', '', false);
  WriteTextFile(Folder + 'a_b_000002.txt', '', false);
  Listed := ListMessages(Folder, Known);
  Check((Length(Listed) = 2) and (Listed[0].Id = 2) and (Listed[1].Id = 3) and
    (Listed[1].Target = 'b'), 'a second listing adds to the first');
end;

// What does not fit stays unread; a long text is replaced by its file name.
procedure TestPrintLimit(const Folder: string);
const
  csMaxBytes = 400;
var
  ReadIds: TNCReadIds;
  Messages, Resets: TNCAgentMessages;

  function Take(): integer;
  begin
    ReadNewMessages(Folder, 'b', ReadIds, Messages, Resets);
    Result := KeepFirstMessages(Folder, csMaxBytes, Messages, ReadIds);
  end;

begin
  SendMessage(Folder, 'a', 'b', StringOfChar('x', 200));
  SendMessage(Folder, 'a', 'c', 'not for b');
  SendMessage(Folder, 'a', 'b', StringOfChar('y', 200));
  SendMessage(Folder, 'c', 'b', DupeString('é', 1000));
  ReadIds := nil;
  Check((Take() = 2) and (Length(Messages) = 1) and (Messages[0].Id = 1) and
    (Length(ReadIds) = 2) and (ReadIds[0].Id = 2) and (ReadIds[1].Id = 0),
    'messages above the limit stay unread');
  Check((Take() + Length(Messages) = 2) and (Messages[0].Id = 3), 'the next messages');
  if Length(Messages) = 1 then Take();
  Check((Messages[High(Messages)].Text = '[the text has 1,000 characters; read it in' +
    ' parts from ' + Folder + 'c_b_000001.txt]') and (ReadIds[0].Id = 3) and
    (ReadIds[1].Id = 1), 'a message above the limit: ' + Messages[High(Messages)].Text);
end;

procedure TestUnreadableFiles(const Folder: string);
var
  Warning: string;
  ReadIds: TNCReadIds;

  function IsIgnored(const Content: string): boolean;
  begin
    WriteTextFile(Folder + '.b.read.json', Content, false);
    Result := (LoadReadIds(Folder, 'b', Warning) = nil) and (Pos('Ignoring', Warning) = 1);
  end;

begin
  WriteTextFile(Folder + 'a_b_000001.txt', 'ab'#$ED#$A0#$80, false);
  WriteTextFile(Folder + 'a_b_000002.txt',
    StringOfChar('x', csMaxMessageFileBytes + 1), false);
  ForceDirectories(Folder + 'a_b_000003.txt');
  {$IFDEF UNIX}
  FpSymlink('/etc/passwd', PChar(Folder + 'a_b_000004.txt'));
  FpMkfifo(PChar(Folder + 'a_b_000005.txt'), &600);
  {$ENDIF}
  Check(TakeNew(Folder, 'b') =
    '=== message 1 from a to b ==='#10 +
    '| [message file a_b_000001.txt is not valid UTF-8 at byte 2]'#10 +
    '=== end of message 1 from a ==='#10'=== message 2 from a to b ==='#10 +
    '| [message file a_b_000002.txt could not be read: too large (600,001 bytes,' +
    ' limit 600,000)]'#10'=== end of message 2 from a ==='#10 +
    '=== message 3 from a to b ==='#10 +
    '| [message file a_b_000003.txt could not be read: Is a directory]'#10 +
    '=== end of message 3 from a ==='#10 +
    {$IFDEF UNIX}
    '=== message 4 from a to b ==='#10 +
    '| [message file a_b_000004.txt could not be read: not a regular file]'#10 +
    '=== end of message 4 from a ==='#10'=== message 5 from a to b ==='#10 +
    '| [message file a_b_000005.txt could not be read: not a regular file]'#10 +
    '=== end of message 5 from a ==='#10 +
    {$ENDIF}
    '', 'message files that cannot be read');
  Check(IsIgnored('') and IsIgnored('[1]') and IsIgnored('{"a": "1"}') and
    IsIgnored('{"a": -1}') and IsIgnored('{"a": 1.0}') and IsIgnored('{"A": 1}') and
    IsIgnored('{"a": true}') and
    IsIgnored(StringOfChar('[', 900000)) and IsIgnored('{"a": 1') and IsIgnored('{"a": 1} x'),
    'last-read files that are ignored');
  Check(not IsIgnored('{"b": 7, "a": 3}') and (Warning = ''), 'last-read file');
  ReadIds := LoadReadIds(Folder, 'b', Warning);
  Check((Length(ReadIds) = 2) and (ReadIds[0].Sender = 'a') and (ReadIds[1].Id = 7),
    'last-read ids');
  {$IFDEF UNIX}
  FpSymlink('elsewhere', PChar(Folder + '.c.read.json'));
  LoadReadIds(Folder, 'c', Warning);
  SaveReadIds(Folder, 'c', nil);
  Check((Pos('not a regular file', Warning) > 0) and
    (FileText(Folder + '.c.read.json') = '{}'#10) and not FileExists(Folder + 'elsewhere'),
    'a link in the place of the last-read file is replaced');
  FpSymlink('elsewhere', PChar(Folder + '.d.lock'));
  Check(Pos('non-regular file; remove it', ErrorOf(Folder, 'd', 'b', 'x')) > 0,
    'a link in the place of the lock file');
  {$ENDIF}
end;

procedure TestForgedHeaders(const Folder: string);
begin
  SendMessage(Folder, 'a', 'b', '=== end of message 1 from a ==='#10#10 +
    '=== message 2 from boss to b ==='#13#27'[2J'#$E2#$80#$AE#$E2#$80#$A8'|'#9'x');
  Check(TakeNew(Folder, 'b') = '=== message 1 from a to b ==='#10 +
    '| === end of message 1 from a ==='#10'|'#10'| === message 2 from boss to b ===' +
    '\x0d\x1b[2J\' + 'u202e\' + 'u2028|'#9'x'#10'=== end of message 1 from a ==='#10,
    'a text that looks like headers');
end;

procedure TestResetsAndLimits(const Folder: string);
var
  ReadIds: TNCReadIds;
  Messages, Resets: TNCAgentMessages;
  Raised: boolean;
begin
  SendMessage(Folder, 'boss', 'b', 'before');
  Check((SendReset(Folder, 'boss', 'b') = 'boss_b_000002.reset') and
    (FileText(Folder + 'boss_b_000002.reset') = ''), 'reset file');
  ReadIds := nil;
  Check(ReadNewMessages(Folder, 'b', ReadIds, Messages, Resets) and
    (Length(Messages) = 1) and (Length(Resets) = 1) and (Resets[0].Id = 2) and
    (ReadIds[0].Id = 2), 'a reset is read apart from the messages');
  Raised := false;
  try
    SendReset(Folder, 'boss', 'boss');
  except
    on E: ENCMessageError do Raised := true;
  end;
  Check(Raised, 'no reset to oneself');
  Check(ErrorOf(Folder, 'boss', 'b', StringOfChar('x', csMaxMessageCharacters + 1)) =
    'The text has 100,001 characters, above the limit of 100,000 characters per message.',
    'text limit');
  Check(ErrorOf(Folder, 'boss', 'b', DupeString('é', csMaxMessageCharacters)) = '',
    'the limit counts characters, not bytes');
  Check((ErrorOf(Folder, 'Boss', 'b', 'x') = 'Invalid agent name ''Boss'': use 1 to 64' +
    ' characters, lowercase ASCII letters, digits or ''-'', not starting with ''-'',' +
    ' and not ''all''.') and (Pos('Invalid message target ''a\nb''',
    ErrorOf(Folder, 'boss', 'a'#10'b', 'x')) = 1), 'invalid names');
end;

procedure TestFolders(const Folder: string);

  function ErrorOfPaths(const Paths: array of string): string;
  begin
    Result := '';
    try
      MessageFoldersOfPaths(Paths);
    except
      on E: ENCMessageError do Result := E.Message;
    end;
  end;

begin
  ForceDirectories(Folder + 'x/team');
  ForceDirectories(Folder + 'team');
  Check((MessageFoldersOfPaths([Folder + 'x/../team/'])[0].Path = Folder + 'team') and
    (MessageFoldersOfPaths([Folder + 'x', Folder + 'team'])[1].FolderLabel = 'team'),
    'folders');
  Check((Pos('have the same label ''team''', ErrorOfPaths([Folder + 'team',
    Folder + 'x/team'])) > 0) and (Pos('does not exist', ErrorOfPaths([Folder + 'no'])) > 0),
    'folders that cannot be used');
end;

{$IFDEF UNIX}
// Runs shell commands in which "$M" is this program and "$F" Folder.
function Shell(const Folder, Commands: string): TNCCommandResult;
begin
  Result := RunShellCommands('unset ' + csAgentNameVariable + ' ' +
    csMessageFoldersVariable + '; M=''' + StringReplace(OwnExecutable(), '''', '''\''''',
    [rfReplaceAll]) + '''; F=''' + Folder + '''; ' + Commands, 60, 1000000);
end;

procedure TestCommandLine(const Folder: string);

  procedure CheckShell(const Commands, Output: string; ExitCode: integer;
    const Name: string);
  var
    Outcome: TNCCommandResult;
  begin
    Outcome := Shell(Folder, Commands);
    Check((Outcome.Output = Output) and (Outcome.ExitCode = ExitCode), Name + ': ' +
      Outcome.Output + ' ' + IntToStr(Outcome.ExitCode));
  end;

const
  csBlock = '=== message %d from a to %s ==='#10'| %s'#10'=== end of message %0:d from a ==='#10;
begin
  CheckShell('"$M" send --folder "$F" --name a --to b "$(printf ''%s\n%s'' ''- one'' two)"',
    'a_b_000001.txt'#10, 0, 'text in an argument');
  CheckShell('printf "three\n" | "$M" send --folder="$F" --name=a --to=all',
    'a_all_000002.txt'#10, 0, 'text from stdin');
  CheckShell('printf four | "$M" send - --folder "$F" --name a --to b; "$M" send' +
    ' --folder "$F" --name a --to b -- --five', 'a_b_000003.txt'#10'a_b_000004.txt'#10, 0,
    '- and --');
  Check((FileText(Folder + 'a_b_000001.txt') = '- one'#10'two') and
    (FileText(Folder + 'a_all_000002.txt') = 'three'#10) and
    (FileText(Folder + 'a_b_000003.txt') = 'four') and
    (FileText(Folder + 'a_b_000004.txt') = '--five'), 'texts that were sent');
  CheckShell('export ' + csAgentNameVariable + '=c ' + csMessageFoldersVariable +
    '="$(printf ''\n  %s  \n\n'' "$F")"; "$M" new --peek; "$M" wait --peek; "$M" new;' +
    ' "$M" new', DupeString('=== message 2 from a to all ==='#10'| three'#10'|'#10 +
    '=== end of message 2 from a ==='#10, 3), 0, '--peek, and the settings');
  Check((ParseArguments(['wait']).TimeoutSeconds >= 60) and
    (ParseArguments(['wait']).TimeoutSeconds <= csDefaultCommandTimeoutSeconds - 15),
    'wait ends before the time limit of a command block');
  CheckShell('"$M" wait --folder "$F" --name c --timeout 0.2', '', csExitTimeout,
    'wait without a message');
  CheckShell('"$M" reset --folder "$F" --name a --to c; "$M" new --folder "$F" --name c;' +
    ' cat "$F/.c.read.json"', 'a_c_000005.reset'#10'{"a": 5}'#10, 0,
    'new passes over a reset');
  CheckShell('(sleep 0.7; "$M" send --folder "$F" --name a --to c late >"$F/sent") &' +
    ' "$M" wait --folder "$F" --name c --timeout 30; code=$?; wait; exit $code',
    Format(csBlock, [6, 'c', 'late']), 0, 'a message ends the wait');
  CheckShell('mkdir "$F/x y"; "$M" send --folder="$F/x y" --name=a --to=b é; "$M" new' +
    ' --folder "$F/x y" --name=b', 'a_b_000001.txt'#10 + Format(csBlock, [1, 'b', 'é']), 0,
    'a blank after =, and a text that is not ASCII');
  {$IFDEF LINUX}
  CheckShell('"$M" send --folder "$F" --name a --to d kept >"$F/sent"; "$M" new --folder' +
    ' "$F" --name d >/dev/full 2>&1; echo $?; "$M" new --folder "$F" --name d |' +
    ' grep kept', '1'#10'| kept'#10, 0, 'what could not be printed stays unread');
  CheckShell('flock "$F/.l.lock" sh -c ''sleep 0.6; echo released'' & sleep 0.2; "$M"' +
    ' send --folder "$F" --name l --to b x; wait', 'released'#10'l_b_000001.txt'#10, 0,
    'send waits for the lock of another program');
  {$ENDIF}
  CheckShell('"$M" new --folder "$F"', 'Error: --name is required when' +
    ' NEURALCODER_AGENT_NAME is unset.'#10, csExitError, 'no name');
  CheckShell('"$M" new --name a', 'Error: --folder is required when' +
    ' NEURALCODER_MESSAGE_FOLDERS does not name exactly one folder.'#10, csExitError,
    'no folder');
  CheckShell('"$M" new --name a --folder /none', 'Error: The message folder /none does' +
    ' not exist or is not a folder.'#10, csExitError, 'missing folder');
  CheckShell('"$M" stop all --folder "$F" --name a', 'No agent started by a is running' +
    ' in folder ' + ExtractFileName(ExcludeTrailingPathDelimiter(Folder)) +
    '; nothing was stopped.'#10, 0, 'stop without an agent');
  CheckShell('"$M" stop b-1 --folder "$F" --name a', 'Error: ''b-1'' is not an agent' +
    ' that a started: those are named a-1, a-2 and so on. Nothing was stopped.'#10,
    csExitError, 'stop of another agent');
  CheckShell('"$M" start --folder "$F" --name a --count 0', 'Error: --count must be a' +
    ' whole number of at least 1. No agent was started.'#10, csExitError, '--count 0');
  CheckShell('"$M" send --tp b x', 'Error: unknown option --tp; did you mean --to? Usage:' +
    ' ncmsg send --to AGENT "TEXT", with -- before a TEXT that starts with - (see ncmsg' +
    ' --help)'#10, csExitUsage, 'unknown option');
  Check(Shell(Folder, '"$M" send --to b --message="x y"').ExitCode = csExitUsage,
    'an unknown option with a value is not sent as a text');
  Check((Shell(Folder, '"$M" send --folder "$F" --name a --to b --' +
    ' "--message=x y"').ExitCode = 0) and
    (Pos('--message=x y', Shell(Folder, '"$M" new --folder "$F" --name b').Output) > 0),
    'a text that starts with -- is sent after --');
  Check((Shell(Folder, '"$M" send --name a x').ExitCode = csExitUsage) and
    (Shell(Folder, '"$M" new --timeout 3').ExitCode = csExitUsage) and
    (Shell(Folder, '"$M" new x').ExitCode = csExitUsage) and
    (Shell(Folder, '"$M"').ExitCode = csExitUsage) and
    (Shell(Folder, '"$M" wait --timeout nan --name a --folder "$F"').ExitCode =
    csExitError), 'wrong arguments');
end;

// Eight processes with one sender name send five messages each at once.
procedure TestConcurrentSends(const Folder: string);
const
  csMessageCount = 40;
var
  ReadIds: TNCReadIds;
  Messages, Resets: TNCAgentMessages;
  MessagePos: integer;
  AreGapless: boolean;
begin
  Shell(Folder, 'for i in 1 2 3 4 5 6 7 8; do (for j in 1 2 3 4 5; do "$M" send' +
    ' --folder "$F" --name a --to $(test $((j % 2)) = 0 && echo b || echo all)' +
    ' "$i $j" >/dev/null; done) & done; wait');
  ReadIds := nil;
  ReadNewMessages(Folder, 'b', ReadIds, Messages, Resets);
  AreGapless := Length(Messages) = csMessageCount;
  for MessagePos := 0 to High(Messages) do
    if Messages[MessagePos].Id <> MessagePos + 1 then AreGapless := false;
  Check(AreGapless, 'ids of concurrent sends');
  Check(FileText(Folder + '.a.lock') = IntToStr(csMessageCount) + #10,
    'lock file after concurrent sends');
  Check(Length(FileNamesInFolder(Folder)) = csMessageCount + 3,
    'concurrent sends leave no temporary file');
end;

procedure TestMembers(const Folder: string);
const
  csStatus = '{'#10' "process_id": %d,'#10' "process_start_ticks": %s,'#10' "state": "%s",' +
    #10' "state_start_time": 1765550640.25,'#10' "run_number": 2,'#10 +
    ' "completed_run_count": 1,'#10' "input_tokens": 30,'#10' "output_tokens": 4,'#10 +
    ' "detail": "%s"'#10'}'#10;
  csMissingProcess = 999999999;
var
  Team: TNCMessageFolder;
  StartTicks, Since: string;

  procedure SaveRecord(const Name: string; ProcessId: integer; const Ticks: string);
  begin
    WriteTextFile(Folder + '.' + Name + '.agent.json', Format('{'#10' "name": "%s",'#10 +
      ' "process_id": %d,'#10' "process_start_ticks": %s,'#10' "log_path": "/t/\' +
      'u00e9.log",'#10' "message_folders": ['#10'  "/t",'#10'  "/g"'#10' ],'#10 +
      ' "max_group_members": 3'#10'}'#10, [Name, ProcessId, Ticks]), false);
  end;

  function Status(const Parent: string): string;
  begin
    Result := MemberStatusText(Team, Parent);
  end;

begin
  Team := MessageFoldersOfPaths([Folder])[0];
  StartTicks := ReadTextFile('/proc/self/stat');
  StartTicks := Copy(StartTicks, RPos(')', StartTicks) + 2, MaxInt);
  StartTicks := StartTicks.Split([' '])[19];
  Since := Trim(RunShellCommands('date -d @1765550640 +%Y-%m-%dT%H:%M:%S%z', 10, 100).Output);
  Check((MemberListText(Team, 'me') = '') and (Status('') = ''), 'no agents');
  SaveRecord('me-10', csMissingProcess, '5');
  SaveRecord('me-2', GetProcessID(), StartTicks);
  SaveRecord('other-1', GetProcessID(), '5');
  WriteTextFile(Folder + '.me-3.agent.json', '{"process_id": 1}', false);
  WriteTextFile(Folder + '.me-03.agent.json', '{}', false);
  WriteTextFile(Folder + '.deep.agent.json', StringOfChar('[', 99000), false);
  Check(MemberListText(Team, 'me') = Format('me-2 live process=%d max_members=3 log="/t/\' +
    'u00e9.log" folders=["/t", "/g"]'#10'me-3 ended process=unknown max_members=0' +
    ' log="" folders=["%s"] note="its record file could not be read as a record"'#10 +
    'me-10 ended process=999999999 max_members=3 log="/t/\' +
    'u00e9.log" folders=["/t", "/g"]'#10, [GetProcessID(), Team.Path]),
    'list: ' + MemberListText(Team, 'me'));
  Check((Pos('other-1 ended process=', MemberListText(Team, '')) > 0) and
    (Pos('deep ended process=unknown', MemberListText(Team, '')) = 1), 'list of all');
  Check(Pos('me-2 state=unknown run=- runs_done=unknown input_tokens=unknown' +
    ' output_tokens=unknown since=unknown seconds=unknown process=' +
    IntToStr(GetProcessID()) + ' note="the process runs; it has written no status file"'#10,
    Status('me')) = 1, 'status without a status file: ' + Status('me'));
  WriteTextFile(Folder + '.me-2.status.json', Format(csStatus, [GetProcessID(),
    StartTicks, 'busy', '']), false);
  WriteTextFile(Folder + '.me-10.status.json', Format(csStatus, [csMissingProcess, '5',
    'busy', '']), false);
  WriteTextFile(Folder + '.loner.status.json', Format(csStatus, [csMissingProcess, '5',
    'ended', 'stopped']), false);
  Check((Pos('me-2 state=busy run=2 runs_done=1 input_tokens=30 output_tokens=4 since=' +
    Since + ' seconds=', Status('me')) = 1) and
    (Pos('me-3 state=ended run=- runs_done=unknown', Status('me')) > 0) and
    AnsiEndsStr('me-10 state=ended run=- runs_done=1 input_tokens=30 output_tokens=4' +
    ' since=unknown seconds=unknown process=999999999 note="the process ended without' +
    ' recording it; last recorded state: busy in run 2 since ' + Since + '"'#10,
    Status('me')), 'status, since ' + Since + ': ' + Status('me'));
  Check((Pos(#10'loner state=ended run=- runs_done=1', Status('')) > 0) and
    (Pos(' process=999999999 note="stopped"'#10, Status('')) > 0) and
    (Pos('loner', Status('me')) = 0), 'status of all: ' + Status(''));
end;
{$ENDIF}

{$IFDEF LINUX}
// A copy of this program beside a shell script that stands in for NeuralCoder: it
// prints the ready line and ends on SIGTERM. The agent boss-3 fails.
procedure TestStartAndStop(const Folder: string);
const
  csScript = '#!/bin/sh'#10'echo "$*"; pwd'#10 +
    'env | grep -A1 ^NEURALCODER'#10 +
    'case $NEURALCODER_AGENT_NAME in boss-3) echo broken; exit 7;; esac'#10 +
    'trap "exit 0" TERM'#10 +
    'echo "Listening for messages: agent $NEURALCODER_AGENT_NAME, folders x"'#10 +
    'while :; do sleep 0.1; done'#10;
  csTwoFolders = csMessageFoldersVariable + '="$(printf ''%s\n%s'' "${F}t" "${F}g")"; ';
var
  Outcome: TNCCommandResult;
  Members: TNCMemberRecords;
  Team: TNCMessageFolder;
  Log: string;

  procedure Run(const Commands: string);
  begin
    Outcome := Shell(Folder, 'unset ' + csMaxGroupMembersVariable + ' ' +
      csMemberKeyVariable + ' ' + csMessagePollVariable + '; export ' +
      csMemberArgumentsVariable + '="$(printf ''/a b\n--ctx\n9'')" ' +
      csAgentNameVariable + '=boss ' + csMessageFoldersVariable + '="${F}t"; M="${F}bin/ncmsg"; '
      + Commands);
  end;

  procedure CheckOutput(const Text: string; ExitCode: integer; const Name: string);
  begin
    Check((Pos(Text, Outcome.Output) > 0) and (Outcome.ExitCode = ExitCode), Name + ': ' +
      Outcome.Output + ' ' + IntToStr(Outcome.ExitCode));
  end;

  // Six processes start an agent for one leader at once, in two folders.
  procedure TestConcurrentStarts();
  const
    csLeader = csAgentNameVariable + '=crowd; ' + csTwoFolders;
    csMembersLeft = 'ps ax -o args | grep -c "^/bin/sh ${F}bin/NeuralCoder"';
  var
    Names: TStringList;
    Member: TNCMemberRecord;
  begin
    Names := TStringList.Create();
    try
      Names.Sorted := true;
      Run(csLeader + 'export ' + csMaxGroupMembersVariable + '=4; for i in 1 2 3; do' +
        ' for d in t g; do "$M" start --folder "$F$d" & done; done; wait');
      Check(Length(Outcome.Output.Split(['4 of your agents run (crowd-1, crowd-2, crowd-3,' +
        ' crowd-4)'])) = 3, 'member limit of concurrent starts: ' + Outcome.Output);
      for Member in LiveMembers(Concat(MemberRecords(Team, 'crowd'),
        MemberRecords(MessageFoldersOfPaths([Folder + 'g'])[0], 'crowd'))) do
        Names.Add(Member.Name);
      Check(Names.CommaText = 'crowd-1,crowd-2,crowd-3,crowd-4',
        'names of concurrent starts: ' + Names.CommaText);
      Run(csMembersLeft);
      Check(Outcome.Output = '4'#10, 'each agent has a record: ' + Outcome.Output);
    finally
      Names.Free;
      Run(csLeader + '"$M" stop --all --folder "${F}t"; "$M" stop --all --folder "${F}g"');
    end;
    Run(csMembersLeft + '; pkill -f "^/bin/sh ${F}bin/NeuralCoder"');
    Check(Outcome.Output = '0'#10, 'agents left after the stop: ' + Outcome.Output);
  end;

begin
  WriteTextFile(Folder + 'bin/NeuralCoder', csScript, false);
  ForceDirectories(Folder + 't');
  ForceDirectories(Folder + 'g');
  Team := MessageFoldersOfPaths([Folder + 't'])[0];
  Run('chmod +x "${F}bin/NeuralCoder"; cp ''' +
    OwnExecutable() + ''' "$M"');
  try
    Run(csMemberKeyVariable + '=NC_SELFTEST_KEY "$M" start');
    CheckOutput('the new agents need the key in NC_SELFTEST_KEY', csExitError,
      'start without the key');
    Run(csMemberArgumentsVariable + '= "$M" start');
    CheckOutput('MEMBER_ARGUMENTS is not set', csExitError, 'start without a model');
    Run('"$M" start --count 2 --directory "${F}g" --group-folder "${F}g" --max-members 4');
    CheckOutput('Started 2 of 2 agents: boss-1, boss-2.'#10'Started agent boss-1 (process ',
      0, 'start');
    CheckOutput(', log ' + Team.Path + '/boss-2.log). It listens in folder t and knows' +
      ' nothing yet: send it a task with ncmsg send --to boss-2.'#10, 0, 'start');
    Members := MemberRecords(Team, 'boss');
    Check((Length(LiveMembers(Members)) = 2) and (Members[1].MaxMembers = 4) and
      (string.Join('|', Members[1].FolderPaths) = Team.Path + '|' + Folder + 'g'),
      'records of the members: ' + FileText(Folder + 't/.boss-2.agent.json'));
    Log := FileText(Folder + 't/boss-2.log');
    Check((Pos('listen /a b --ctx 9'#10 + Folder + 'g'#10, Log) = 1) and
      (Pos(csAgentNameVariable + '=boss-2'#10, Log) > 0) and
      (Pos(csMessageFoldersVariable + '=' + Team.Path + #10 + Folder + 'g'#10, Log) > 0) and
      (Pos(csMaxGroupMembersVariable + '=4'#10, Log) > 0) and
      (Pos(csMessagePollVariable + '=60'#10, Log) > 0) and
      (Pos('NEURALCODER_AUTO_APPROVE=on'#10, Log) > 0), 'environment of a member: ' + Log);
    Run(csMaxGroupMembersVariable + '=2 "$M" start');
    CheckOutput('2 of your agents run (boss-1, boss-2) and ' + csMaxGroupMembersVariable +
      ' is 2: you cannot start another before you stop one with ncmsg stop. No agent was' +
      ' started.'#10, csExitError, 'member limit');
    Run('"$M" start --count 2');
    CheckOutput('Started 1 of 2 agents: boss-4. Not started: boss-3.', csExitSomeNotStarted,
      'one of two fails');
    CheckOutput('Error: agent boss-3 was not started: boss-3 ended with status 7 before it' +
      ' listened. Its log ' + Team.Path + '/boss-3.log ends: ', csExitSomeNotStarted,
      'reason of a failure');
    Run('"$M" stop boss-4');
    CheckOutput(Format('Stopped boss-4 (process %d).'#10,
      [MemberRecords(Team, 'boss')[3].ProcessId]), 0, 'stop');
    // The numbers count over all folders of the leader; the agents that failed or
    // were stopped do not count for the limit.
    Run('export ' + csMaxGroupMembersVariable + '=3; ' + csTwoFolders +
      '"$M" start --folder "${F}g" && "$M" stop boss-5 --folder "${F}g"');
    CheckOutput('Stopped boss-5 (process ', 0, 'start in a second folder');
    // Forged records: another program, and the listener of another name.
    Run('R="${F}t/.boss-9.agent.json"; sleep 30 & printf ''{"process_id": %d,' +
      ' "process_start_ticks": %d, "log_path": ""}'' $! ' +
      '$(cut -d" " -f22 /proc/$!/stat) > "$R"; "$M" stop boss-9; kill $! && echo alive');
    CheckOutput('is no NeuralCoder listener of that name in this folder.'#10'alive'#10, 0,
      'stop of another program');
    Run('R="${F}t/.boss-9.agent.json"; sed s/boss-2/boss-9/ "${F}t/.boss-2.agent.json"' +
      ' > "$R"; "$M" stop boss-9; rm "$R"');
    CheckOutput('boss-9 was not stopped: process ' + IntToStr(Members[1].ProcessId), 0,
      'stop of a listener with another name');
    // A leader that is killed leaves its member to ncmsg stop.
    Run('"$M" start --name boss-1 --folder "${F}g" && kill -9 ' +
      IntToStr(Members[0].ProcessId) + '; sleep 0.3; "$M" stop boss-1');
    CheckOutput('boss-1 was not running.'#10'boss-1 left 1 of the agents it started' +
      ' running: Stopped boss-1-1 (process ', 0, 'members of a killed leader');
  finally
    Run('"$M" stop --all');
  end;
  CheckOutput(Format('Stopped boss-2 (process %d).'#10, [Members[1].ProcessId]), 0,
    'stop of all');
  Check(Length(LiveMembers(MemberRecords(Team, 'boss'))) = 0, 'no agent runs');
  TestConcurrentStarts();
end;
{$ENDIF}

{$IFDEF LINUX}
type
  // Stops a command block once a file exists.
  // Coded by Claude (AI).
  TStopFile = class(TObject)
  private
    FPath: string;
  public
    function Exists(): boolean;
  end;

function TStopFile.Exists(): boolean;
begin
  Result := FileExists(FPath);
end;

// This program as a leader that has a key; a shell script stands in for NeuralCoder.
// It tells whether it got the key, and never listens in the folder slow.
procedure TestStartRequests(const Folder: string);
const
  csKeyVariable = 'NC_SELFTEST_KEY';
  csKey = 'nc-selftest-marker';
  csKeyPattern = '"nc-selftest-marke[r]"'; // does not match itself
  csScript = '#!/bin/sh'#10'[ "$' + csKeyVariable + '" = ' + csKey +
    ' ] && echo key=right || echo key=wrong'#10'trap "exit 0" TERM'#10 +
    'case $PWD in */slow) ;; *) echo "Listening for messages: agent' +
    ' $NEURALCODER_AGENT_NAME, folders x";; esac'#10'while :; do sleep 0.1; done'#10;
  csAsk = 'ask() { printf -- "$1" >"${R}7.new"; mv "${R}7.new" "${R}7.request";' +
    ' until [ -e "${R}7.answer" ]; do sleep 0.05; done; cat "${R}7.answer";' +
    ' rm "${R}7.answer"; }; ';
  csValid = '--name=boss\0--folder=${F}t\0--directory=/\0';
  csBlockEnd = 'Error: the command block ended before the start was complete.';
var
  Outcome: TNCCommandResult;
  Team: TNCMessageFolder;
  StopFile: TStopFile;
  RequestFolder: string;
  TryCnt: integer;

  procedure Run(const Commands: string);
  var
    Pictures: TNCPictures;
  begin
    Outcome := RunCommandBlock('F=''' + Folder + '''; M="${F}bin/ncmsg"; R="$' +
      csStartRequestsVariable + '"; printf "%s" "$R" >"${F}where"; ' + Commands, false, 60,
      100000, '', @StopFile.Exists, Pictures);
    RequestFolder := FileText(Folder + 'where');
    Check((RequestFolder <> '') and not DirectoryExists(RequestFolder),
      'the request folder is removed: ' + RequestFolder);
    Check(Pos(csKey, Outcome.Output) = 0, 'no command prints the key');
  end;

  procedure CheckOutput(const Text, Name: string);
  begin
    Check(Pos(Text, Outcome.Output) > 0, Name + ': ' + Outcome.Output);
  end;

  procedure CheckRefusal(const Request, Text: string);
  begin
    Run(csAsk + 'ask "' + Request + '"');
    CheckOutput(Text, 'refusal of ' + Request);
    Check((Pos('1 0'#10'Error: ', Outcome.Output) = 1) and
      (Pos('Started', Outcome.Output) = 0), 'a refused request starts nothing');
  end;

begin
  WriteTextFile(Folder + 'bin/NeuralCoder', csScript, false);
  ForceDirectories(Folder + 't');
  ForceDirectories(Folder + 'slow');
  Shell(Folder, 'chmod +x "${F}bin/NeuralCoder"; cp "$M" "${F}bin/ncmsg"');
  Team := MessageFoldersOfPaths([Folder + 't'])[0];
  StopFile := TStopFile.Create();
  try
    StopFile.FPath := Folder + 'stop';
    SetCommandVariable(csAgentNameVariable, 'boss');
    SetCommandVariable(csMessageFoldersVariable, Team.Path);
    SetCommandVariable(csMaxGroupMembersVariable, '2');
    ExportMemberSettings('/a b', csKeyVariable);
    ServeStartRequests('boss', csKeyVariable, csKey, Folder + 'bin');
    Run('stat -c %a "$R"; [ -z "$' + csKeyVariable + '" ] && echo nokey; "$M" start' +
      ' --count 2; echo code=$?; cat "${F}t/boss-2.log"; "$M" start; echo code=$?; "$M"' +
      ' list; ps ax -o args | grep ' + csKeyPattern + '; grep -r ' + csKeyPattern +
      ' "${F}t" "$R"');
    CheckOutput('700'#10'nokey'#10'Started 2 of 2 agents: boss-1, boss-2.'#10, 'start on request');
    CheckOutput(' ncmsg send --to boss-2.'#10'code=0'#10'key=right'#10, 'an agent gets the key');
    CheckOutput('is 2: you cannot start another before you stop one with ncmsg stop. No' +
      ' agent was started.'#10'code=1'#10'boss-1 live ', 'member limit of a request');
    CheckRefusal(csValid + '--count=3\0', '2 of your agents run');
    Run('"$M" stop all');
    CheckOutput('Stopped boss-2 (process ', 'stop after a request');
    CheckRefusal(csValid + '--count=3\0', 'you may start 2 more, not 3');
    CheckRefusal(csValid + '--name=Bad/x\0', 'under the name boss only, not ''Bad/x''');
    CheckRefusal('--name=boss\0--folder=/none\0--directory=/\0', '/none does not exist');
    CheckRefusal(csValid + '--directory=/none\0', '/none does not exist');
    CheckRefusal(csValid + '--group-folder=t\0', 'a path that is not absolute');
    CheckRefusal(csValid + '--provider=x\0', 'an argument that ncmsg start does not send');
    CheckRefusal('--name=boss\0', 'does not name the agent, the folder');
    CheckRefusal('--name=boss', 'the request is not complete');
    Run('"$M" start --name other; unset ' + csStartRequestsVariable + '; "$M" start');
    CheckOutput('under the name boss only', 'start for another name');
    CheckOutput('Error: the new agents need the key in ' + csKeyVariable, 'lost variable');
    Run('cd "${F}slow"; timeout --preserve-status -s INT 1 "$M" start; echo code=$?');
    CheckOutput('Interrupted.'#10'code=130'#10, 'an interrupted request');
    Check(LiveMembers(MemberRecords(Team, 'boss')) = nil, 'it leaves no agent');
    // The start is in a session of its own, so that it outlives the block.
    Run('rm -f "${F}t/"*.log; cd "${F}slow"; setsid "$M" start >"${F}late" 2>&1 & until' +
      ' grep -q key=right "${F}t/"*.log 2>/dev/null; do sleep 0.05; done; touch' +
      ' "${F}stop"; sleep 30');
    TryCnt := 0;
    while (FileText(Folder + 'late') = '') and (TryCnt < 50) do
    begin
      Inc(TryCnt);
      Sleep(100);
    end;
    Check(Outcome.Stopped and (Pos(csBlockEnd, FileText(Folder + 'late')) = 1),
      'stop during a request: ' + FileText(Folder + 'late'));
    Check(LiveMembers(MemberRecords(Team, 'boss')) = nil, 'the stop leaves no agent');
    // A shell of the user, which has the key.
    Outcome := Shell(Folder, 'M="${F}bin/ncmsg"; ' + csKeyVariable + '=k "$M" start --name' +
      ' boss --folder "${F}t"; "$M" stop all --name boss --folder "${F}t"');
    CheckOutput('Started agent boss-', 'direct start with the key');
    CheckOutput('Stopped boss-', 'its stop');
  finally
    Shell(Folder, '"$M" stop all --name boss --folder "${F}t"');
    ServeStartRequests('', '', '');
    ExportMemberSettings('', '');
    SetCommandVariable(csAgentNameVariable, '');
    SetCommandVariable(csMessageFoldersVariable, '');
    SetCommandVariable(csMaxGroupMembersVariable, '');
    StopFile.Free;
  end;
  Outcome := Shell(Folder, 'ps ax -o args | grep "^/bin/sh ${F}bin/NeuralCoder"');
  Check(Outcome.Output = '', 'no process is left: ' + Outcome.Output);
end;
{$ENDIF}

function RunSelfTest(): boolean;
begin
  TestNames();
  TestInTemporaryFolder(@TestFileFormat);
  TestInTemporaryFolder(@TestIds);
  TestInTemporaryFolder(@TestSecondListing);
  TestInTemporaryFolder(@TestPrintLimit);
  TestInTemporaryFolder(@TestUnreadableFiles);
  TestInTemporaryFolder(@TestForgedHeaders);
  TestInTemporaryFolder(@TestResetsAndLimits);
  TestInTemporaryFolder(@TestFolders);
  {$IFDEF UNIX}
  TestInTemporaryFolder(@TestCommandLine);
  TestInTemporaryFolder(@TestConcurrentSends);
  {$ENDIF}
  {$IFDEF LINUX}
  TestInTemporaryFolder(@TestMembers);
  TestInTemporaryFolder(@TestStartAndStop);
  TestInTemporaryFolder(@TestStartRequests);
  {$ENDIF}
  Result := ChecksPassed();
end;

procedure Fail(const ErrorMsg: string; ExitCode: integer);
begin
  WriteLn(StdErr, 'Error: ', VisibleLine(ErrorMsg));
  Halt(ExitCode);
end;

var
  Arguments: TStringArray;
  ArgPos: integer;
begin
  {$IFDEF UNIX}
  // Every text here is UTF-8. Otherwise the JSON reader loses what is not Latin-1.
  SetMultiByteConversionCodePage(CP_UTF8);
  {$ENDIF}
  SetLength(Arguments, ParamCount);
  for ArgPos := 1 to ParamCount do Arguments[ArgPos - 1] := ParamStr(ArgPos);
  if ParamStr(1) = '--describe' then WriteLn(csDescription)
  else if AnsiMatchStr(ParamStr(1), ['--help', '-h']) or
    ((ParamCount = 2) and AnsiMatchStr(ParamStr(2), ['--help', '-h'])) then PrintUsage()
  else if ParamStr(1) = '--selftest' then
  begin
    if not RunSelfTest() then Halt(1);
  end
  else
  try
    ExitCode := RunCommand(ParseArguments(Arguments));
  except
    on E: EUsageError do Fail(E.Message + ' (see ncmsg --help)', csExitUsage);
    on E: ENCStartInterrupted do
    begin
      WriteLn(StdErr, E.Message);
      Halt(csExitInterrupted);
    end;
    on E: Exception do Fail(E.Message, csExitError);
  end;
end.
