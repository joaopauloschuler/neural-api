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

const
  // How much of a file InspectWriteTarget reads and how much of it it returns.
  csMaxDigestBytes = 16 * 1024 * 1024;
  csMaxOldTextBytes = 128 * 1024;

type
  TNCTargetState = (
    ntsNew,
    ntsExists,
    ntsUnreadable // no regular file, or the system does not tell
  );

  // What is at the path of a write before it is written.
  TNCTargetInfo = record
    State: TNCTargetState;
    Size: Int64;          // of ntsExists
    ModifiedTime: Int64;  // in a unit of the system, only to compare
    IsRead: boolean;      // the content was asked for and could be read
    Digest: string;       // MD5; '' when not read or above csMaxDigestBytes
    Text: string;         // the bytes when IsRead, up to csMaxOldTextBytes, else ''
  end;

// The absolute path that a write to FileName reaches, symbolic links resolved.
// A relative FileName starts at WorkingDirectory, which is absolute.
function ResolveWriteTarget(const FileName, WorkingDirectory: string): string;
// Looks at a path of ResolveWriteTarget without waiting: a pipe or a device is not
// opened. The content is read only with ReadsContent.
function InspectWriteTarget(const WriteTarget: string;
  ReadsContent: boolean): TNCTargetInfo;
// Whether a save would now replace something else than what Before describes; with
// IsAppend only whether the file appeared or went away.
function TargetHasChanged(const Before, Now: TNCTargetInfo;
  IsAppend: boolean): boolean;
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
  {$IFDEF WINDOWS}Windows,{$ENDIF}
  Classes, SysUtils, md5;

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

// Fills the content fields of Info from Handle, which is a regular file.
procedure ReadTarget(Handle: THandle; var Info: TNCTargetInfo);
var
  Context: TMD5Context;
  Digest: TMD5Digest;
  Buffer: array[0..65535] of char;
  Piece: string;
  ByteCount: longint;
  TotalBytes: Int64;
begin
  MD5Init(Context);
  TotalBytes := 0;
  repeat
    ByteCount := FileRead(Handle, Buffer, SizeOf(Buffer));
    if ByteCount < 0 then
    begin
      Info.Text := '';
      exit;
    end;
    Inc(TotalBytes, ByteCount);
    MD5Update(Context, Buffer, ByteCount);
    if TotalBytes <= csMaxOldTextBytes then
    begin
      SetString(Piece, @Buffer[0], ByteCount);
      Info.Text := Info.Text + Piece;
    end
    else Info.Text := '';
  until (ByteCount = 0) or (TotalBytes > csMaxDigestBytes);
  Info.IsRead := true;
  if ByteCount > 0 then exit;
  MD5Final(Context, Digest);
  Info.Digest := MD5Print(Digest);
  Info.Size := TotalBytes; // the size and the content of one moment
end;

function InspectWriteTarget(const WriteTarget: string;
  ReadsContent: boolean): TNCTargetInfo;
{$IFDEF UNIX}
var
  Status: stat;
  Handle: cint;

  procedure TakeStatus();
  begin
    Result.Size := Status.st_size;
    Result.ModifiedTime := Status.st_mtime;
    {$IFDEF LINUX}
    Result.ModifiedTime := Result.ModifiedTime * 1000000000 + Status.st_mtime_nsec;
    {$ENDIF}
  end;

begin
  Result := Default(TNCTargetInfo);
  Result.State := ntsUnreadable;
  // The system would look at the part before a NUL byte only.
  if Pos(#0, WriteTarget) > 0 then exit;
  if FpStat(WriteTarget, Status) <> 0 then
  begin
    if fpgeterrno = ESysENOENT then Result.State := ntsNew;
    exit;
  end;
  if not fpS_ISREG(Status.st_mode) then exit;
  Result.State := ntsExists;
  TakeStatus();
  if not ReadsContent then exit;
  // A pipe may have taken the place of the file since: O_NONBLOCK does not wait.
  Handle := FpOpen(WriteTarget, O_RDONLY or O_NONBLOCK);
  if Handle < 0 then exit;
  try
    if (FpFStat(Handle, Status) <> 0) or not fpS_ISREG(Status.st_mode) then
    begin
      Result.State := ntsUnreadable;
      exit;
    end;
    TakeStatus();
    ReadTarget(Handle, Result);
  finally
    FpClose(Handle);
  end;
end;
{$ELSE}
const
  csFileNotFound = 2; // ERROR_FILE_NOT_FOUND
  csPathNotFound = 3; // ERROR_PATH_NOT_FOUND
var
  Found: TSearchRec;
  Handle: THandle;
  Status: longint;
begin
  Result := Default(TNCTargetInfo);
  Result.State := ntsUnreadable;
  if Pos(#0, WriteTarget) > 0 then exit;
  Status := FindFirst(WriteTarget, faAnyFile, Found);
  if Status = 0 then
  begin
    if (Found.Attr and faDirectory) = 0 then Result.State := ntsExists;
    Result.Size := Found.Size;
    Result.ModifiedTime := Found.Time;
  end
  else if (Status = csFileNotFound) or (Status = csPathNotFound) then
    Result.State := ntsNew;
  SysUtils.FindClose(Found);
  if not ReadsContent or (Result.State <> ntsExists) then exit;
  Handle := FileOpen(WriteTarget, fmOpenRead or fmShareDenyNone);
  if Handle = THandle(-1) then exit;
  try
    {$IFDEF WINDOWS}
    if GetFileType(Handle) <> FILE_TYPE_DISK then
    begin
      Result.State := ntsUnreadable;
      exit;
    end;
    {$ENDIF}
    ReadTarget(Handle, Result);
  finally
    FileClose(Handle);
  end;
end;
{$ENDIF}

function TargetHasChanged(const Before, Now: TNCTargetInfo;
  IsAppend: boolean): boolean;
begin
  if Before.State <> Now.State then exit(true);
  if IsAppend or (Now.State <> ntsExists) then exit(false);
  Result := (Before.Size <> Now.Size) or (Before.IsRead <> Now.IsRead) or
    (Before.Digest <> Now.Digest) or
    ((Now.Digest = '') and (Before.ModifiedTime <> Now.ModifiedTime));
end;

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
