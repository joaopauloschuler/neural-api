unit ncfiles;

(*
ncfiles: writes the files of the <savetofile> and <appendtofile> tags.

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

// The absolute path that a write to FileName reaches, symbolic links resolved.
// A relative FileName starts at WorkingDirectory, which is absolute.
function ResolveWriteTarget(const FileName, WorkingDirectory: string): string;
// Replaces the file or appends to it, creating missing directories. Returns the
// size of the file; raises an exception with the reason when it fails.
function WriteTextFile(const WriteTarget, Content: string;
  IsAppend: boolean): Int64;
// The bytes of a file or a pipe; raises an exception when it cannot be read or has
// more than MaxBytes, which is below 2 GB: the stream routines count in 32 bits.
function ReadTextFile(const FileName: string;
  MaxBytes: longint = High(longint) - 1): string;
// The bytes of stdin up to its end.
function ReadStdin(): string;
// Deletes Folder, which ends with a path delimiter, and what it holds; a symbolic
// link is deleted, not followed.
procedure DeleteFolder(const Folder: string);

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  Classes, SysUtils;

function ResolveWriteTarget(const FileName, WorkingDirectory: string): string;
{$IFDEF UNIX}
const
  csMaxLinks = 40; // as Linux; a link beyond it stays, and the write fails
var
  Pending, Component, LinkTarget: string;
  LinkCount, SeparatorPos: integer;
begin
  Pending := FileName + '/';
  if Pending[1] <> '/' then Pending := WorkingDirectory + '/' + Pending;
  Result := '';
  LinkCount := 0;
  while Pending <> '' do
  begin
    SeparatorPos := Pos('/', Pending);
    Component := Copy(Pending, 1, SeparatorPos - 1);
    Delete(Pending, 1, SeparatorPos);
    if (Component = '') or (Component = '.') then continue;
    if Component = '..' then
    begin
      SetLength(Result, LastDelimiter('/', Result) - Ord(Result <> ''));
      continue;
    end;
    LinkTarget := '';
    if LinkCount < csMaxLinks then
      LinkTarget := FpReadLink(Result + '/' + Component);
    if LinkTarget = '' then Result := Result + '/' + Component
    else
    begin
      Inc(LinkCount);
      if LinkTarget[1] = '/' then Result := '';
      Pending := LinkTarget + '/' + Pending;
    end;
  end;
  if Result = '' then Result := '/';
end;
{$ELSE}
begin
  if ExtractFileDrive(FileName) <> '' then Result := FileName
  else if (FileName <> '') and (FileName[1] in AllowDirectorySeparators) then
    Result := ExtractFileDrive(WorkingDirectory) + FileName
  else Result := IncludeTrailingPathDelimiter(WorkingDirectory) + FileName;
  Result := ExpandFileName(Result);
end;
{$ENDIF}

function WriteTextFile(const WriteTarget, Content: string;
  IsAppend: boolean): Int64;
var
  Target: TFileStream;
  Directory: string;
begin
  Directory := ExtractFileDir(WriteTarget);
  if not ForceDirectories(Directory) then
    raise EInOutError.CreateFmt('the directory %s cannot be created: %s',
      [Directory, SysErrorMessage(GetLastOSError())]);
  if IsAppend and FileExists(WriteTarget) then
    Target := TFileStream.Create(WriteTarget, fmOpenWrite or fmShareDenyNone)
  else Target := TFileStream.Create(WriteTarget, fmCreate or fmShareDenyNone);
  try
    if IsAppend then Target.Seek(0, soEnd);
    if Content <> '' then Target.WriteBuffer(Content[1], Length(Content));
    Result := Target.Size;
  finally
    Target.Free;
  end;
end;

function ReadTextFile(const FileName: string; MaxBytes: longint): string;
var
  Source: TFileStream;
  KnownSize: Int64;
  Buffer: array[0..65535] of char;
  Piece: string;
  ByteCount: integer;

  procedure CheckSize(ByteCount: Int64);
  begin
    if ByteCount > MaxBytes then
      raise EInOutError.CreateFmt('%s is too large (more than %d bytes)',
        [FileName, MaxBytes]);
  end;

begin
  Result := '';
  Source := TFileStream.Create(FileName, fmOpenRead or fmShareDenyNone);
  try
    KnownSize := Source.Size;
    CheckSize(KnownSize);
    if KnownSize > 0 then
    begin
      SetLength(Result, KnownSize);
      Source.ReadBuffer(Result[1], KnownSize);
    end;
    // A pipe does not tell its size.
    repeat
      ByteCount := Source.Read(Buffer, SizeOf(Buffer));
      if ByteCount <= 0 then break;
      CheckSize(Int64(Length(Result)) + ByteCount);
      SetString(Piece, @Buffer[0], ByteCount);
      Result := Result + Piece;
    until false;
  finally
    Source.Free;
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

end.
