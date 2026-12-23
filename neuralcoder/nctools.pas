unit nctools;

(*
nctools: finds the tool programs that NeuralCoder offers to the model. A tool is
an executable that answers --describe with one line and --help with its usage.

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

const
  csOwnToolPrefix = 'nc';
  csShowToolName = 'ncshow';   // useful only when the model takes pictures
  csMaxTools = 32;             // executables asked for a description
  csMaxDescriptionBytes = 160;
  csDescribeTimeoutSeconds = 3;

type
  TNCTool = record
    Name: string;        // what a command calls
    Description: string; // one line without control characters
  end;
  TNCTools = array of TNCTool;

// The tools in OwnDirectory ('' for none; only names that start with
// csOwnToolPrefix) and UserDirectories. Notice has a line for each one left out.
function FindTools(const OwnDirectory: string;
  const UserDirectories: array of string; out Notice: string): TNCTools;
// The tools of this program and of NEURALCODER_TOOLS, without the message tool
// when messages are off.
function FindInstalledTools(out Notice: string): TNCTools;
function WithoutTool(const Tools: TNCTools; const Name: string): TNCTools;
// The names, separated by commas; 'none' without a tool.
function ToolNames(const Tools: TNCTools): string;
// Whether a command finds the program Name on its PATH.
function IsOnSearchPath(const Name: string): boolean;

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  Classes, SysUtils, StrUtils, ncapproval, nccommand, ncmessages;

function IsExecutableFile(const FileName: string): boolean;
{$IFDEF UNIX}
var
  Info: TStat;
begin
  Result := (FpStat(FileName, Info) = 0) and FpS_ISREG(Info.st_mode) and
    (FpAccess(FileName, X_OK) = 0);
end;
{$ELSE}
begin
  Result := AnsiMatchText(ExtractFileExt(FileName), ['.exe', '.cmd', '.bat']) and
    FileExists(FileName);
end;
{$ENDIF}

function IsOnSearchPath(const Name: string): boolean;
var
  Directory: string;
begin
  for Directory in CommandSearchPath().Split([PathSeparator]) do
    if (Directory <> '') and IsExecutableFile(IncludeTrailingPathDelimiter(Directory) +
      Name {$IFDEF WINDOWS}+ '.exe'{$ENDIF}) then exit(true);
  Result := false;
end;

// The command that runs a program with any characters in its file name.
function ShellCall(const FileName: string): string;
begin
  {$IFDEF UNIX}
  Result := '''' + StringReplace(FileName, '''', '''\''''', [rfReplaceAll]) + '''';
  {$ELSE}
  Result := '& ''' + StringReplace(FileName, '''', '''''', [rfReplaceAll]) + '''';
  {$ENDIF}
end;

// Asks a program for its description; returns why it is no tool, '' for a tool.
function DescribeTool(const FileName: string; var Tool: TNCTool): string;
const
  csMaxAnswerBytes = 4096;
  csAfterName = [' ', ':', '-'];
var
  Answer: TNCCommandResult;
  Line: string;
begin
  if ControlCharacterCount(Tool.Name) > 0 then
    exit('its name has control characters');
  Answer := RunShellCommands(ShellCall(FileName) + ' --describe',
    csDescribeTimeoutSeconds, csMaxAnswerBytes);
  if Answer.TimedOut then
    exit(Format('no answer to --describe in %d seconds', [csDescribeTimeoutSeconds]));
  if Answer.ExitCode <> 0 then
    exit('exit code ' + IntToStr(Answer.ExitCode) + ' for --describe');
  Line := Answer.Output;
  if AnsiEndsStr(LineEnding, Line) then
    SetLength(Line, Length(Line) - Length(LineEnding));
  if Pos(#10, Line) > 0 then exit('--describe gives more than one line');
  if (ControlCharacterCount(Line) > 0) or (Pos(#9, Line) > 0) then
    exit('--describe gives control characters');
  Line := Trim(Line);
  if AnsiStartsStr(Tool.Name, Line) and ((Length(Line) = Length(Tool.Name)) or
    (Line[Length(Tool.Name) + 1] in csAfterName)) then
    Line := TrimLeftSet(Copy(Line, Length(Tool.Name) + 1, MaxInt), csAfterName);
  if Line = '' then exit('--describe gives no description');
  Tool.Description := CutLine(Line, csMaxDescriptionBytes);
  Result := '';
end;

function FindTools(const OwnDirectory: string;
  const UserDirectories: array of string; out Notice: string): TNCTools;
var
  Found: TNCTools;
  AskedNames: TStringList;
  Notices: string;
  DirectoryPos: integer;

  procedure AddNotice(const S: string);
  begin
    Notices := Notices + IfThen(Notices <> '', LineEnding) + S;
  end;

  procedure TakeFile(const FileName: string);
  var
    Tool: TNCTool;
    Problem: string;
  begin
    Tool.Name := ExtractFileName(FileName);
    {$IFDEF WINDOWS}
    Tool.Name := ChangeFileExt(Tool.Name, '');
    {$ENDIF}
    // A command reaches only the first program with this name.
    if AskedNames.IndexOf(Tool.Name) >= 0 then exit;
    AskedNames.Add(Tool.Name);
    Problem := DescribeTool(FileName, Tool);
    if Problem = '' then Insert(Tool, Found, Length(Found))
    else AddNotice('Tool left out: ' + FileName + ' (' + Problem + ')');
  end;

  procedure TakeDirectory(const Directory, NamePrefix: string);
  var
    FileNames: TStringList;
    Entry: TSearchRec;
    FileName: string;
    FilePos: integer;
  begin
    if not DirectoryExists(Directory) then
    begin
      AddNotice('Tool directory left out: ' + Directory + ' (not a directory)');
      exit;
    end;
    FileNames := TStringList.Create();
    try
      if FindFirst(IncludeTrailingPathDelimiter(Directory) + '*', faAnyFile, Entry) = 0 then
      repeat
        FileName := IncludeTrailingPathDelimiter(Directory) + Entry.Name;
        if AnsiStartsStr(NamePrefix, Entry.Name) and (FileName <> OwnExecutable()) and
          IsExecutableFile(FileName) then FileNames.Add(FileName);
      until FindNext(Entry) <> 0;
      FindClose(Entry);
      FileNames.Sort();
      for FilePos := 0 to FileNames.Count - 1 do
      begin
        if AskedNames.Count >= csMaxTools then
        begin
          AddNotice(Format('Tools left out: %d more in %s (the limit is %d)',
            [FileNames.Count - FilePos, Directory, csMaxTools]));
          break;
        end;
        TakeFile(FileNames[FilePos]);
      end;
    finally
      FileNames.Free;
    end;
  end;

begin
  Found := nil;
  Notices := '';
  AskedNames := TStringList.Create();
  try
    AskedNames.CaseSensitive := {$IFDEF UNIX}true{$ELSE}false{$ENDIF};
    if OwnDirectory <> '' then TakeDirectory(OwnDirectory, csOwnToolPrefix);
    for DirectoryPos := 0 to High(UserDirectories) do
      TakeDirectory(UserDirectories[DirectoryPos], '');
  finally
    AskedNames.Free;
  end;
  Result := Found;
  Notice := Notices;
end;

function FindInstalledTools(out Notice: string): TNCTools;
begin
  Result := FindTools(OwnDirectory(), UserToolDirectories(), Notice);
  if GetEnvironmentVariable(csAgentNameVariable) = '' then
    Result := WithoutTool(Result, csMessageToolName);
end;

function WithoutTool(const Tools: TNCTools; const Name: string): TNCTools;
var
  Tool: TNCTool;
begin
  Result := nil;
  for Tool in Tools do
    if Tool.Name <> Name then Insert(Tool, Result, Length(Result));
end;

function ToolNames(const Tools: TNCTools): string;
var
  Tool: TNCTool;
begin
  Result := '';
  for Tool in Tools do
    Result := Result + IfThen(Result <> '', ', ') + Tool.Name;
  if Result = '' then Result := 'none';
end;

end.
