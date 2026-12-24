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

type
  TNCFileKind = (fkText, fkBinary, fkUnreadable);

  // What a write does to the lines of its target.
  TNCWriteChange = record
    IsAppend, IsNewFile: boolean;
    // False for a file that is not text, is very large or cannot be read.
    HasOldLines: boolean;
    OldLines: Int64;
    NewLines: Int64;      // of the content alone without HasOldLines
  end;

// A last line without its line break counts too.
function LineCount(const S: string): Int64;
// '1 line' or '2 lines'.
function LineCountText(Count: Int64): string;
// A file with a NUL byte in its first bytes is binary. HasOpenEnd: the last line has
// no line break.
function CountFileLines(const FileName: string; out LineCount: Int64;
  out HasOpenEnd: boolean): TNCFileKind;
// To be asked before the write.
function ChangeOfWrite(const WriteTarget, Content: string;
  IsAppend: boolean): TNCWriteChange;
// The line that asks for the write, and the one that reports it.
function WriteQuestionText(const Change: TNCWriteChange): string;
function WriteOutcomeText(const Change: TNCWriteChange; const FileName: string): string;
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
// A new temporary folder that only this user can enter, with a path delimiter; ''
// when there can be none.
function CreatePrivateFolder(const Prefix: string): string;
// Deletes Folder, which ends with a path delimiter, and what it holds; a symbolic
// link is deleted, not followed.
procedure DeleteFolder(const Folder: string);

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  Classes, SysUtils;

function LineCount(const S: string): Int64;
var
  CharPos: integer;
begin
  Result := 0;
  for CharPos := 1 to Length(S) do
    if S[CharPos] = #10 then Inc(Result);
  if (S <> '') and (S[Length(S)] <> #10) then Inc(Result);
end;

function LineCountText(Count: Int64): string;
begin
  Result := IntToStr(Count) + ' line';
  if Count <> 1 then Result := Result + 's';
end;

function CountFileLines(const FileName: string; out LineCount: Int64;
  out HasOpenEnd: boolean): TNCFileKind;
var
  Buffer: array[0..65535] of char;
  Handle: THandle;
  ByteCount, BytePos: integer;
  LastByte: char;
begin
  LineCount := 0;
  HasOpenEnd := false;
  Handle := FileOpen(FileName, fmOpenRead or fmShareDenyNone);
  if Handle = feInvalidHandle then exit(fkUnreadable);
  try
    ByteCount := FileRead(Handle, Buffer, SizeOf(Buffer));
    if ByteCount < 0 then exit(fkUnreadable);
    if IndexByte(Buffer, ByteCount, 0) >= 0 then exit(fkBinary);
    LastByte := #10;
    while ByteCount > 0 do
    begin
      for BytePos := 0 to ByteCount - 1 do
        if Buffer[BytePos] = #10 then Inc(LineCount);
      LastByte := Buffer[ByteCount - 1];
      ByteCount := FileRead(Handle, Buffer, SizeOf(Buffer));
    end;
    HasOpenEnd := LastByte <> #10;
    if HasOpenEnd then Inc(LineCount);
    Result := fkText;
  finally
    FileClose(Handle);
  end;
end;

// Not a pipe or a device, where reading could wait or never end, nor a very large file:
// a write counts the lines twice, for the approval and before it writes.
function IsQuickToRead(const FileName: string): boolean;
const
  csMaxCountedBytes = 64 * 1024 * 1024;
{$IFDEF UNIX}
var
  Info: TStat;
begin
  Result := (FpStat(FileName, Info) = 0) and FpS_ISREG(Info.st_mode) and
    (Info.st_size <= csMaxCountedBytes);
end;
{$ELSE}
var
  Found: TSearchRec;
begin
  Result := (FindFirst(FileName, faAnyFile, Found) = 0) and
    (Found.Size <= csMaxCountedBytes);
  FindClose(Found);
end;
{$ENDIF}

function ChangeOfWrite(const WriteTarget, Content: string;
  IsAppend: boolean): TNCWriteChange;
var
  HasOpenEnd: boolean;
begin
  Result := Default(TNCWriteChange);
  Result.IsAppend := IsAppend;
  Result.NewLines := LineCount(Content);
  Result.IsNewFile := not FileExists(WriteTarget);
  if Result.IsNewFile then exit;
  Result.HasOldLines := IsQuickToRead(WriteTarget) and
    (CountFileLines(WriteTarget, Result.OldLines, HasOpenEnd) = fkText);
  if not Result.HasOldLines or not IsAppend then exit;
  Inc(Result.NewLines, Result.OldLines);
  // The content goes on with the last line of the file.
  if HasOpenEnd and (Content <> '') then Dec(Result.NewLines);
end;

function WriteQuestionText(const Change: TNCWriteChange): string;
begin
  if Change.IsNewFile then exit('Creates the file (' + LineCountText(Change.NewLines) + ')');
  if Change.IsAppend then Result := 'Appends to the file'
  else Result := 'Replaces the file';
  if Change.HasOldLines then
    Result := Result + Format(': it has %s and will have %d',
      [LineCountText(Change.OldLines), Change.NewLines])
  else Result := Result + ' (' + LineCountText(Change.NewLines) + ')';
end;

function WriteOutcomeText(const Change: TNCWriteChange; const FileName: string): string;
begin
  if Change.IsNewFile then Result := 'Created'
  else if Change.IsAppend then Result := 'Appended to'
  else Result := 'Replaced';
  Result := Result + ' ''' + FileName + '''';
  if Change.HasOldLines then
    Result := Result + Format(': it had %s and has %d now.',
      [LineCountText(Change.OldLines), Change.NewLines])
  else Result := Result + ' (' + LineCountText(Change.NewLines) + ').';
end;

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

function CreatePrivateFolder(const Prefix: string): string;
const
  csMaxTries = 100; // another program may take the name first
var
  TryCnt: integer;
begin
  for TryCnt := 1 to csMaxTries do
  begin
    // Not a name that others can foresee, or take with a link to nowhere. FpMkdir follows
    // no link and takes no folder that exists.
    Result := ExpandFileName(GetTempFileName('', Prefix + IntToHex(
      (Round(Now() * MSecsPerDay) * 1000 + GetProcessID() + TryCnt) and $FFFFFFFF, 8)));
    {$IFDEF UNIX}
    if FpMkdir(Result, &700) = 0 then exit(Result + PathDelim);
    {$ELSE}
    if CreateDir(Result) then exit(Result + PathDelim);
    {$ENDIF}
  end;
  Result := '';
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
