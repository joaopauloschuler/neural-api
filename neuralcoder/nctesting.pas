unit nctesting;

(*
nctesting: what the selftests of NeuralCoder and of its tool programs share.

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

type
  TNCFolderTest = procedure(const Folder: string);

// Counts a check and prints it when it failed.
procedure Check(Condition: boolean; const Name: string);
// Prints how many checks passed; true when none failed.
function ChecksPassed(): boolean;
function FileText(const FileName: string): string;
// Runs FolderTest on a new folder: empty, resolved, ending with a path delimiter.
procedure TestInTemporaryFolder(FolderTest: TNCFolderTest);

implementation

uses
  Classes, SysUtils, ncfiles;

var
  PassedCount: integer = 0;
  FailedCount: integer = 0;

procedure Check(Condition: boolean; const Name: string);
begin
  if Condition then Inc(PassedCount)
  else
  begin
    Inc(FailedCount);
    WriteLn('FAILED: ', Name);
  end;
end;

function ChecksPassed(): boolean;
begin
  WriteLn(Format('Selftest: %d passed, %d failed', [PassedCount, FailedCount]));
  Result := FailedCount = 0;
end;

function FileText(const FileName: string): string;
begin
  if FileExists(FileName) then Result := ReadTextFile(FileName)
  else Result := '(no file)';
end;

procedure DeleteFolder(const Folder: string);
var
  Found: TSearchRec;
begin
  if FindFirst(Folder + '*', faAnyFile or faSymLink, Found) = 0 then
  repeat
    if (Found.Name = '.') or (Found.Name = '..') then continue;
    if (Found.Attr and (faDirectory or faSymLink)) = faDirectory then
      DeleteFolder(Folder + Found.Name + PathDelim)
    else DeleteFile(Folder + Found.Name);
  until FindNext(Found) <> 0;
  FindClose(Found);
  RemoveDir(Folder);
end;

procedure TestInTemporaryFolder(FolderTest: TNCFolderTest);
var
  Folder: string;
begin
  Folder := GetTempFileName('', 'ncselftest');
  DeleteFile(Folder);
  Folder := ResolveWriteTarget(Folder, GetCurrentDir()) + PathDelim;
  Check(ForceDirectories(Folder), 'temporary folder');
  try
    FolderTest(Folder);
  finally
    DeleteFolder(Folder);
  end;
  Check(not DirectoryExists(Folder), 'temporary folder is removed');
end;

end.
