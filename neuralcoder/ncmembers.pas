unit ncmembers;

(*
ncmembers: what the files .name.agent.json and .name.status.json in a message
folder say about the agents that another agent started. The files and the lines
that show them are those of bp_messages.py of beyond-python-smolagents (bpsa).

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
  SysUtils, ncmessages;

type
  // .name.agent.json: a process that an agent started.
  TNCMemberRecord = record
    Name: string;
    ProcessId: Int64;   // 0 when the file is no such record
    StartTicks: Int64;  // tells the process from a later one with the same id
    LogPath: string;
    FolderPaths: TStringArray; // the folders the process reads
    MaxMembers: Int64;  // how many agents it may start itself
    RecordFolder: string; // the folder that holds the record, not part of it
  end;
  TNCMemberRecords = array of TNCMemberRecord;

// The number k of an agent named ParentName-k, 0 for another name.
function MemberNumber(const ParentName, MemberName: string): Int64;
// The records in Folder of the agents ParentName-1, ParentName-2 and so on, by
// number; ParentName = '' gives every record, by name.
function MemberRecords(const Folder: TNCMessageFolder;
  const ParentName: string): TNCMemberRecords;
function IsMemberLive(const Member: TNCMemberRecord): boolean;
// Whether the process with this id and start time still runs.
function IsProcessLive(ProcessId, StartTicks: Int64): boolean;
// The start time of a process in the unit of StartTicks; -1 when there is no such
// process or no /proc.
function ProcessStartTicks(ProcessId: Int64): Int64;
// Write .name.agent.json and .name.status.json with the fields of bpsa. They raise
// an exception when that fails.
procedure SaveMemberRecord(const Folder: TNCMessageFolder;
  const Member: TNCMemberRecord; const WorkingDirectory: string);
// The status is the one of this process. Detail: with State 'ended', what ended it.
procedure SaveAgentStatus(const Folder: TNCMessageFolder; const AgentName, State,
  Detail: string; RunNumber, CompletedRuns, InputTokens, OutputTokens: Int64);
// The lines of ncmsg list and ncmsg status. ParentName as in MemberRecords; for
// '' the status lines include agents that only have a status file.
function MemberListText(const Folder: TNCMessageFolder;
  const ParentName: string): string;
function MemberStatusText(const Folder: TNCMessageFolder;
  const ParentName: string): string;

implementation

uses
  {$IFDEF UNIX}BaseUnix, Unix, UnixUtil,{$ENDIF}
  Classes, DateUtils, StrUtils, fpjson, jsonscanner, ncfiles,
  nctext;

const
  csRecordSuffix = '.agent.json';
  csStatusSuffix = '.status.json';
  csMaxRecordFileBytes = 100000;
  csMaxStatusFileBytes = 10000;
  csMaxNumberDigits = 18;
  csUnknown = 'unknown';

type
  TStatusSource = (ssMissing, ssInvalid, ssValid);

  // .name.status.json: what a listening agent last wrote about itself.
  TAgentStatus = record
    Source: TStatusSource;
    Problem: string; // of ssInvalid
    ProcessId, StartTicks: Int64;
    State: string;
    StateStart: double; // seconds since 1970
    RunNumber, CompletedRuns, InputTokens, OutputTokens: Int64;
    Detail: string;
  end;

{ JSON fields; each getter raises EJSON for a missing field or another type }

// The bytes of S whatever the code page of the system is.
function RawText(const S: RawByteString): string;
var
  Bytes: RawByteString;
begin
  Bytes := S;
  SetCodePage(Bytes, CP_ACP, false);
  Result := Bytes;
end;

function FieldOf(Fields: TJSONObject; const Name: string): TJSONData;
begin
  Result := Fields.Find(Name);
  if Result = nil then raise EJSON.Create(Name);
end;

function TextField(Fields: TJSONObject; const Name: string): string;
begin
  if FieldOf(Fields, Name).JSONType <> jtString then raise EJSON.Create(Name);
  Result := RawText(FieldOf(Fields, Name).AsString);
end;

function IntegerField(Fields: TJSONObject; const Name: string): Int64;
var
  Field: TJSONData;
begin
  Field := FieldOf(Fields, Name);
  if not (Field is TJSONIntegerNumber) and not (Field is TJSONInt64Number) then
    raise EJSON.Create(Name);
  Result := Field.AsInt64;
end;

function CountField(Fields: TJSONObject; const Name: string): Int64;
begin
  Result := IntegerField(Fields, Name);
  if Result < 0 then raise EJSON.Create(Name);
end;

function ParseObject(const Content: string): TJSONObject;
var
  Data: TJSONData;
begin
  Data := ParseJson(Content);
  if Data is TJSONObject then exit(TJSONObject(Data));
  Data.Free;
  raise EJSON.Create('no object');
end;

{ Processes }

// The state letter and the start time; false when there is no such process.
function ReadProcess(ProcessId: Int64; out State: string;
  out StartTicks: Int64): boolean;
const
  csStartTicksField = 19; // counted from the state, the field after the name
var
  Fields: TStringArray;
  Content: string;
begin
  State := '';
  StartTicks := -1;
  try
    Content := ReadTextFile('/proc/' + IntToStr(ProcessId) + '/stat');
  except
    on E: EStreamError do exit(false);
  end;
  // The name in parentheses may hold blanks and parentheses.
  Fields := Trim(Copy(Content, RPos(')', Content) + 1, MaxInt)).Split([' ']);
  Result := (Length(Fields) > csStartTicksField) and
    TryStrToInt64(Fields[csStartTicksField], StartTicks);
  if Result then State := Fields[0];
end;

function ProcessStartTicks(ProcessId: Int64): Int64;
var
  State: string;
begin
  if not ReadProcess(ProcessId, State, Result) then Result := -1;
end;

// Whether the process runs and started at StartTicks; false without a /proc.
function IsProcessLive(ProcessId, StartTicks: Int64): boolean;
var
  State: string;
  FoundTicks: Int64;
begin
  Result := (ProcessId > 1) and ReadProcess(ProcessId, State, FoundTicks) and
    (State <> 'Z') and (FoundTicks = StartTicks);
end;

function IsMemberLive(const Member: TNCMemberRecord): boolean;
begin
  Result := IsProcessLive(Member.ProcessId, Member.StartTicks);
end;

{ Records }

function MemberNumber(const ParentName, MemberName: string): Int64;
var
  Digits: string;
  CharPos: integer;
begin
  Result := 0;
  if not AnsiStartsStr(ParentName + '-', MemberName) then exit;
  Digits := Copy(MemberName, Length(ParentName) + 2, MaxInt);
  if (Digits = '') or (Digits[1] = '0') or (Length(Digits) > csMaxNumberDigits) then exit;
  for CharPos := 1 to Length(Digits) do
    if not (Digits[CharPos] in ['0'..'9']) then exit;
  Result := StrToInt64(Digits);
end;

// The strings of a JSON list; nil when it holds anything else or is no list.
function TextsOf(Data: TJSONData): TStringArray;
var
  ItemPos: integer;
begin
  Result := nil;
  if not (Data is TJSONArray) then exit;
  for ItemPos := 0 to Data.Count - 1 do
  begin
    if Data.Items[ItemPos].JSONType <> jtString then exit(nil);
    Insert(RawText(Data.Items[ItemPos].AsString), Result, Length(Result));
  end;
end;

procedure ReadRecordFields(Fields: TJSONObject; var Member: TNCMemberRecord);
var
  Paths: TStringArray;
begin
  Member.StartTicks := IntegerField(Fields, 'process_start_ticks');
  Member.LogPath := TextField(Fields, 'log_path');
  Member.ProcessId := IntegerField(Fields, 'process_id');
  if Member.ProcessId <= 1 then raise EJSON.Create('process_id');
  // A record of an early version of bpsa has neither of the next two.
  Paths := TextsOf(Fields.Find('message_folders'));
  if Length(Paths) > 0 then Member.FolderPaths := Paths;
  try
    Member.MaxMembers := CountField(Fields, 'max_group_members');
  except
    on E: EJSON do Member.MaxMembers := 0;
  end;
end;

function LoadMemberRecord(const Folder: TNCMessageFolder;
  const Name: string): TNCMemberRecord;
var
  Fields: TJSONObject;
  Content, Problem: string;
  Unread: TNCMemberRecord;
begin
  Unread := Default(TNCMemberRecord);
  Unread.Name := Name;
  Unread.FolderPaths := TStringArray.Create(Folder.Path);
  Unread.RecordFolder := Folder.Path;
  Result := Unread;
  if ReadRegularFile(PathInFolder(Folder.Path, '.' + Name + csRecordSuffix),
    csMaxRecordFileBytes, Content, Problem) <> nfrRead then exit;
  Fields := nil;
  try
    try
      Fields := ParseObject(Content);
      ReadRecordFields(Fields, Result);
    except
      on E: EJSON do Result := Unread;
      on E: EParserError do Result := Unread;
    end;
  finally
    Fields.Free;
  end;
end;

// Adds each agent name for which Folder holds .name + Suffix.
procedure AddNamesOfHiddenFiles(const Folder: TNCMessageFolder; const Suffix: string;
  Names: TStrings);
var
  FileName, Name: string;
begin
  for FileName in FileNamesInFolder(Folder.Path) do
    if AnsiStartsStr('.', FileName) and AnsiEndsStr(Suffix, FileName) then
    begin
      Name := Copy(FileName, 2, Length(FileName) - Length(Suffix) - 1);
      if IsValidAgentName(Name) then Names.Add(Name);
    end;
end;

function CreateNameList(): TStringList;
begin
  Result := TStringList.Create();
  Result.CaseSensitive := true;
  Result.UseLocale := false;
  Result.Duplicates := dupIgnore;
  Result.Sorted := true;
end;

function MemberRecords(const Folder: TNCMessageFolder;
  const ParentName: string): TNCMemberRecords;
var
  Names: TStringList;
  Name: string;
  RecordPos: integer;
begin
  Result := nil;
  Names := CreateNameList();
  try
    AddNamesOfHiddenFiles(Folder, csRecordSuffix, Names);
    for Name in Names do
    begin
      RecordPos := Length(Result);
      if ParentName <> '' then
      begin
        if MemberNumber(ParentName, Name) = 0 then continue;
        while (RecordPos > 0) and (MemberNumber(ParentName, Result[RecordPos - 1].Name) >
          MemberNumber(ParentName, Name)) do Dec(RecordPos);
      end;
      Insert(LoadMemberRecord(Folder, Name), Result, RecordPos);
    end;
  finally
    Names.Free;
  end;
end;

function MemberListText(const Folder: TNCMessageFolder;
  const ParentName: string): string;
var
  Member: TNCMemberRecord;
  Path, Paths: string;
begin
  Result := '';
  for Member in MemberRecords(Folder, ParentName) do
  begin
    Paths := '';
    for Path in Member.FolderPaths do
      Paths := Paths + IfThen(Paths <> '', ', ') + JsonLiteral(Path);
    Result := Result + Format('%s %s process=%s max_members=%d log=%s folders=[%s]%s'#10,
      [Member.Name, IfThen(IsMemberLive(Member), 'live', 'ended'),
      IfThen(Member.ProcessId > 1, IntToStr(Member.ProcessId), csUnknown),
      Member.MaxMembers, JsonLiteral(Member.LogPath), Paths,
      IfThen(Member.ProcessId > 1, '',
      ' note="its record file could not be read as a record"')]);
  end;
end;

{ Status }

procedure ReadStatusFields(Fields: TJSONObject; var Status: TAgentStatus);
begin
  Status.ProcessId := CountField(Fields, 'process_id');
  Status.StartTicks := IntegerField(Fields, 'process_start_ticks');
  Status.State := TextField(Fields, 'state');
  if not AnsiMatchStr(Status.State, ['starting', 'idle', 'busy', 'resetting', 'ended'])
    then raise EJSON.Create('state');
  if FieldOf(Fields, 'state_start_time').JSONType <> jtNumber then
    raise EJSON.Create('state_start_time');
  Status.StateStart := FieldOf(Fields, 'state_start_time').AsFloat;
  if (Status.StateStart < 0) or (Status.StateStart >= 1E11) then
    raise EJSON.Create('state_start_time');
  Status.RunNumber := CountField(Fields, 'run_number');
  Status.CompletedRuns := CountField(Fields, 'completed_run_count');
  Status.InputTokens := CountField(Fields, 'input_tokens');
  Status.OutputTokens := CountField(Fields, 'output_tokens');
  Status.Detail := TextField(Fields, 'detail');
end;

function LoadAgentStatus(const Folder: TNCMessageFolder;
  const Name: string): TAgentStatus;
var
  Fields: TJSONObject;
  Content, Problem: string;
begin
  Result := Default(TAgentStatus);
  case ReadRegularFile(PathInFolder(Folder.Path, '.' + Name + csStatusSuffix),
    csMaxStatusFileBytes, Content, Problem) of
    nfrMissing: exit;
    nfrRefused, nfrFailed:
    begin
      Result.Source := ssInvalid;
      Result.Problem := 'its status file could not be read: ' + Problem;
      exit;
    end;
  end;
  Result.Source := ssInvalid;
  Result.Problem := 'its status file does not hold a status';
  Fields := nil;
  try
    try
      Fields := ParseObject(Content);
      ReadStatusFields(Fields, Result);
      Result.Source := ssValid;
    except
      on E: EJSON do ;
      on E: EParserError do ;
    end;
  finally
    Fields.Free;
  end;
end;

function CurrentUnixTime(): double;
{$IFDEF UNIX}
var
  Time: TTimeVal;
begin
  FpGetTimeOfDay(@Time, nil);
  Result := Time.tv_sec + Time.tv_usec / 1E6;
end;
{$ELSE}
begin
  Result := DateTimeToUnix(LocalTimeToUniversal(Now()));
end;
{$ENDIF}

// 2026-11-12T14:44:00-0300: the local time with the offset it had then.
function LocalTimeText(UnixTime: double): string;
var
  OffsetSeconds: Int64;
begin
  {$IFDEF UNIX}
  GetLocalTimezone(Trunc(UnixTime));
  OffsetSeconds := TZSeconds;
  GetLocalTimezone(FpTime());
  {$ELSE}
  OffsetSeconds := -GetLocalTimeOffset() * 60;
  {$ENDIF}
  Result := FormatDateTime('yyyy"-"mm"-"dd"T"hh":"nn":"ss',
    UnixToDateTime(Trunc(UnixTime) + OffsetSeconds)) +
    IfThen(OffsetSeconds < 0, '-', '+') +
    Format('%.2d%.2d', [Abs(OffsetSeconds) div 3600, Abs(OffsetSeconds) div 60 mod 60]);
end;

procedure SaveMemberRecord(const Folder: TNCMessageFolder;
  const Member: TNCMemberRecord; const WorkingDirectory: string);
var
  Path, Paths, StartTime: string;
begin
  Paths := '';
  for Path in Member.FolderPaths do
    Paths := Paths + IfThen(Paths <> '', ',') + #10'  ' + JsonLiteral(Path);
  StartTime := LocalTimeText(CurrentUnixTime());
  StartTime := Copy(StartTime, 1, 10) + ' ' + Copy(StartTime, 12, 8) + ' ' +
    Copy(StartTime, 20, MaxInt);
  ReplaceHiddenFile(PathInFolder(Folder.Path, '.' + Member.Name + csRecordSuffix),
    Format('{'#10' "name": %s,'#10' "process_id": %d,'#10' "process_start_ticks": %d,' +
    #10' "log_path": %s,'#10' "start_time": "%s",'#10' "working_directory": %s,'#10 +
    ' "message_folders": [%s'#10' ],'#10' "max_group_members": %d'#10'}'#10,
    [JsonLiteral(Member.Name), Member.ProcessId, Member.StartTicks,
    JsonLiteral(Member.LogPath), StartTime, JsonLiteral(WorkingDirectory), Paths,
    Member.MaxMembers]));
end;

procedure SaveAgentStatus(const Folder: TNCMessageFolder; const AgentName, State,
  Detail: string; RunNumber, CompletedRuns, InputTokens, OutputTokens: Int64);
var
  StateStart: string;
begin
  Str(CurrentUnixTime():0:6, StateStart);
  ReplaceHiddenFile(PathInFolder(Folder.Path, '.' + AgentName + csStatusSuffix),
    Format('{'#10' "process_id": %d,'#10' "process_start_ticks": %d,'#10' "state": %s,' +
    #10' "state_start_time": %s,'#10' "run_number": %d,'#10' "completed_run_count": %d,' +
    #10' "input_tokens": %d,'#10' "output_tokens": %d,'#10' "detail": %s'#10'}'#10,
    [GetProcessID(), ProcessStartTicks(GetProcessID()), JsonLiteral(State), StateStart,
    RunNumber, CompletedRuns, InputTokens, OutputTokens, JsonLiteral(Detail)]));
end;

// Member is Default(TNCMemberRecord) for an agent without a record.
function AgentStatusLine(const Folder: TNCMessageFolder; const Name: string;
  const Member: TNCMemberRecord): string;
var
  Status: TAgentStatus;
  State, Note, Process, Run, Since, Seconds, Counts: string;
  HasStatus, IsWriterLive, IsRecordLive: boolean;
begin
  Status := LoadAgentStatus(Folder, Name);
  HasStatus := Status.Source = ssValid;
  IsWriterLive := HasStatus and IsProcessLive(Status.ProcessId, Status.StartTicks);
  IsRecordLive := IsMemberLive(Member);
  Process := IntToStr(Status.ProcessId);
  Since := csUnknown;
  Seconds := csUnknown;
  if IsWriterLive or (HasStatus and (Status.State = 'ended') and not IsRecordLive) then
  begin
    State := Status.State;
    Note := Status.Detail;
    Since := LocalTimeText(Status.StateStart);
    Seconds := IntToStr(Trunc(CurrentUnixTime() - Status.StateStart));
    if AnsiStartsStr('-', Seconds) then Seconds := '0'; // the clock was set back
  end
  else if IsRecordLive then
  begin
    State := csUnknown;
    Process := IntToStr(Member.ProcessId);
    case Status.Source of
      ssValid: Note := 'its status file is of an earlier process';
      ssInvalid: Note := Status.Problem;
      ssMissing: Note := 'it has written no status file';
    end;
    Note := 'the process runs; ' + Note;
  end
  else
  begin
    State := 'ended';
    if HasStatus then
      Note := 'the process ended without recording it; last recorded state: ' +
        Status.State + IfThen(Status.State = 'busy',
        ' in run ' + IntToStr(Status.RunNumber)) + ' since ' +
        LocalTimeText(Status.StateStart)
    else
    begin
      Process := IfThen(Member.ProcessId > 1, IntToStr(Member.ProcessId), csUnknown);
      Note := IfThen(Status.Source = ssInvalid, Status.Problem,
        'it wrote no status file');
    end;
  end;
  Run := IfThen(HasStatus and (State = 'busy'), IntToStr(Status.RunNumber), '-');
  if HasStatus then
    Counts := Format('runs_done=%d input_tokens=%d output_tokens=%d',
      [Status.CompletedRuns, Status.InputTokens, Status.OutputTokens])
  else Counts := 'runs_done=unknown input_tokens=unknown output_tokens=unknown';
  Result := Format('%s state=%s run=%s %s since=%s seconds=%s process=%s', [Name, State,
    Run, Counts, Since, Seconds, Process]);
  if Note <> '' then Result := Result + ' note=' + JsonLiteral(Note);
end;

function MemberStatusText(const Folder: TNCMessageFolder;
  const ParentName: string): string;
var
  Members: TNCMemberRecords;
  Member: TNCMemberRecord;
  Names: TStringList;
  Name: string;

  function MemberOf(const AgentName: string): TNCMemberRecord;
  var
    Candidate: TNCMemberRecord;
  begin
    Result := Default(TNCMemberRecord);
    for Candidate in Members do
      if Candidate.Name = AgentName then exit(Candidate);
  end;

begin
  Result := '';
  Members := MemberRecords(Folder, ParentName);
  if ParentName <> '' then
  begin
    for Member in Members do
      Result := Result + AgentStatusLine(Folder, Member.Name, Member) + #10;
    exit;
  end;
  Names := CreateNameList();
  try
    for Member in Members do Names.Add(Member.Name);
    AddNamesOfHiddenFiles(Folder, csStatusSuffix, Names);
    for Name in Names do
      Result := Result + AgentStatusLine(Folder, Name, MemberOf(Name)) + #10;
  finally
    Names.Free;
  end;
end;

end.
