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
// Looks at a path of ResolveWriteTarget without waiting: a pipe or a device is not
// opened. The content is read only with ReadsContent.
function InspectWriteTarget(const WriteTarget: string;
  ReadsContent: boolean): TNCTargetInfo;
// The Digest that InspectWriteTarget gives for a file that holds Content.
function ContentDigest(const Content: string): string;
// Whether a save would now replace something else than what Before describes; with
// IsAppend only whether the file appeared or went away.
function TargetHasChanged(const Before, Now: TNCTargetInfo;
  IsAppend: boolean): boolean;
// Replaces the file or appends to it, creating missing directories; returns its size.
// Raises an exception with the reason when it fails; a full disk keeps the old file.
function WriteTextFile(const WriteTarget, Content: string;
  IsAppend: boolean): Int64;
// Writes into the file itself, so that its links and owner stay; returns its size. When
// that fails it puts the old bytes back, or the EInOutError says that it could not.
function WriteInPlace(const Target, Content: string; IsAppend: boolean): Int64;
// Replaces the file at Target, a path of ResolveWriteTarget, by a new one. False
// when Target has to be written in place; raises an exception when writing fails.
function ReplaceByRename(const Target, Content: string;
  FlushesToDisk: boolean): boolean;
// feInvalidHandle when the file exists or cannot be created.
function CreateNewFile(const Path: string): THandle;
// Waits for the exclusive lock, which ends when the file is closed.
function LockFile(Handle: THandle): boolean;
// Writes Content where the file stands; raises an exception with the reason.
procedure WriteAll(Handle: THandle; const Content: string);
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
  {$IFDEF UNIX}BaseUnix, Unix,{$ENDIF}
  {$IFDEF WINDOWS}Windows,{$ENDIF}
  Classes, SysUtils, Math, md5;

const
  csNotRegularFile = 'not a regular file';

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

function ContentDigest(const Content: string): string;
begin
  Result := MD5Print(MD5String(Content));
end;

function TargetHasChanged(const Before, Now: TNCTargetInfo;
  IsAppend: boolean): boolean;
begin
  if Before.State <> Now.State then exit(true);
  if IsAppend or (Now.State <> ntsExists) then exit(false);
  Result := (Before.Size <> Now.Size) or (Before.IsRead <> Now.IsRead) or
    (Before.Digest <> Now.Digest) or
    ((Now.Digest = '') and (Before.ModifiedTime <> Now.ModifiedTime));
end;

procedure RaiseSystemError();
begin
  raise EInOutError.Create(SysErrorMessage(GetLastOSError()));
end;

// Writes the bytes of Content from FirstByte to LastByte, which count from 1.
procedure WriteBytes(Handle: THandle; const Content: string;
  FirstByte, LastByte: SizeInt);
const
  csMaxChunkBytes = 1 shl 30; // FileWrite counts in 32 bits
var
  ChunkBytes: longint;
begin
  while FirstByte <= LastByte do
  begin
    ChunkBytes := FileWrite(Handle, Content[FirstByte],
      Min(LastByte - FirstByte + 1, csMaxChunkBytes));
    if ChunkBytes <= 0 then RaiseSystemError();
    Inc(FirstByte, ChunkBytes);
  end;
end;

procedure WriteAll(Handle: THandle; const Content: string);
begin
  WriteBytes(Handle, Content, 1, Length(Content));
end;

procedure FlushToDisk(Handle: THandle);
begin
  if FileFlush(Handle) then exit;
  {$IFDEF UNIX}
  // Some file systems have no flush.
  if (FpGetErrno() = ESysEINVAL) or (FpGetErrno() = ESysENOSYS) or
    (FpGetErrno() = ESysEOPNOTSUPP) then exit;
  {$ENDIF}
  RaiseSystemError();
end;

const
  // The name bpsa gives the new file; on Unix both programs lock it.
  csNewFileSuffix = '.bpsa-save.tmp';

{$IFDEF UNIX}
function CreateNewFile(const Path: string): THandle;
begin
  Result := FpOpen(Path, O_WRONLY or O_CREAT or O_EXCL, &666);
end;

function LockFile(Handle: THandle): boolean;
begin
  repeat
    Result := FpFlock(Handle, LOCK_EX) = 0;
  until Result or (FpGetErrno() <> ESysEINTR);
end;

// Whether a rename to Target, a resolved path, has the effect of writing to it.
function IsReplaceableByRename(const Target: string): boolean;
var
  Info: TStat;
begin
  if FpLstat(Target, Info) <> 0 then exit(FpGetErrno() = ESysENOENT);
  Result := FpS_ISREG(Info.st_mode) and (Info.st_nlink = 1) and
    (Info.st_uid = FpGetEUid()) and (Info.st_mode and &6000 = 0) and
    (FpAccess(Target, W_OK) = 0);
end;

function IsPathOfOpenFile(const Path: string; Handle: THandle): boolean;
var
  PathInfo, HandleInfo: TStat;
begin
  Result := (FpLstat(Path, PathInfo) = 0) and (FpFStat(Handle, HandleInfo) = 0) and
    (PathInfo.st_dev = HandleInfo.st_dev) and (PathInfo.st_ino = HandleInfo.st_ino);
end;

// Checks the locked file and gives it the mode and the group of Target.
function PrepareNewFile(const NewPath, Target: string; Handle: THandle;
  IsCreated: boolean): boolean;
var
  NewInfo, TargetInfo: TStat;
  Mask: TMode;
begin
  if (FpFStat(Handle, NewInfo) <> 0) or not FpS_ISREG(NewInfo.st_mode) or
    (NewInfo.st_nlink <> 1) or (NewInfo.st_uid <> FpGetEUid()) then exit(false);
  if FpStat(Target, TargetInfo) = 0 then
  begin
    if (NewInfo.st_gid <> TargetInfo.st_gid) and
      (FpChown(NewPath, TUid(-1), TargetInfo.st_gid) <> 0) then exit(false);
    exit(FpChmod(NewPath, TargetInfo.st_mode and &7777) = 0);
  end;
  if IsCreated then exit(true);
  Mask := FpUmask(&077);
  FpUmask(Mask);
  Result := FpChmod(NewPath, &666 and not Mask) = 0;
end;

// The locked file at NewPath, also one that a killed program left there;
// feInvalidHandle when there can be none.
function OpenNewFile(const NewPath, Target: string; out IsCreated: boolean): THandle;
var
  Mode: TMode;
begin
  // Nobody may open the new bytes of a private file before it has its mode.
  Mode := &666;
  if FileExists(Target) then Mode := &600;
  repeat
    Result := FpOpen(NewPath, O_WRONLY or O_CREAT or O_EXCL, Mode);
    IsCreated := Result <> feInvalidHandle;
    if not IsCreated then
    begin
      if FpGetErrno() <> ESysEEXIST then exit;
      Result := FpOpen(NewPath, O_WRONLY or O_NOFOLLOW or O_NONBLOCK);
      if Result = feInvalidHandle then
        if FpGetErrno() = ESysENOENT then continue else exit;
    end;
    if LockFile(Result) then
    begin
      // The program that held the lock may have renamed the file: open it again.
      if not IsPathOfOpenFile(NewPath, Result) then
      begin
        FpClose(Result);
        continue;
      end;
      if PrepareNewFile(NewPath, Target, Result, IsCreated) then exit;
    end;
    if IsCreated then FpUnlink(NewPath);
    FpClose(Result);
    exit(feInvalidHandle);
  until false;
end;

function ReplaceByRename(const Target, Content: string;
  FlushesToDisk: boolean): boolean;
var
  Handle: THandle;
  IsCreated: boolean;
begin
  if not IsReplaceableByRename(Target) then exit(false);
  Handle := OpenNewFile(Target + csNewFileSuffix, Target, IsCreated);
  if Handle = feInvalidHandle then exit(false);
  Result := false;
  try
    if FpFtruncate(Handle, 0) <> 0 then RaiseSystemError();
    WriteAll(Handle, Content);
    if FlushesToDisk then FlushToDisk(Handle);
    // A file that is a mount point cannot be renamed over, only written.
    Result := FpRename(Target + csNewFileSuffix, Target) = 0;
  finally
    // The lock is still held, so no other program uses the file.
    if not Result then FpUnlink(Target + csNewFileSuffix);
    FpClose(Handle);
  end;
end;

// Opens a regular file and keeps its bytes; does not wait for a pipe. A file that
// cannot be read is opened only for writing.
function OpenInPlace(const Target: string; out IsCreated: boolean): THandle;
var
  Info: TStat;
begin
  IsCreated := false;
  Result := FpOpen(Target, O_RDWR or O_NONBLOCK);
  if Result = feInvalidHandle then Result := FpOpen(Target, O_WRONLY or O_NONBLOCK);
  if (Result = feInvalidHandle) and (FpGetErrno() = ESysENOENT) then
  begin
    Result := CreateNewFile(Target);
    IsCreated := Result <> feInvalidHandle;
  end;
  if Result = feInvalidHandle then RaiseSystemError();
  if (FpFStat(Result, Info) = 0) and FpS_ISREG(Info.st_mode) then exit;
  FpClose(Result);
  raise EInOutError.Create(csNotRegularFile);
end;
{$ELSE}
function CreateNewFile(const Path: string): THandle;
begin
  Result := CreateFileW(PWideChar(UnicodeString(Path)), GENERIC_WRITE, 0, nil,
    CREATE_NEW, FILE_ATTRIBUTE_NORMAL, 0);
end;

// bpsa has no lock on Windows either: one process per agent name is safe.
function LockFile(Handle: THandle): boolean;
begin
  Result := true;
end;

function ReplaceByRename(const Target, Content: string;
  FlushesToDisk: boolean): boolean;
var
  Attributes: longint;
  Handle: THandle;
  NewPath: string;
begin
  Attributes := FileGetAttr(Target);
  if (Attributes <> -1) and
    (Attributes and (faSymLink or faDirectory or faReadOnly) <> 0) then exit(false);
  NewPath := Target + csNewFileSuffix;
  // Also takes the file that a killed program left; fails while one writes it.
  Handle := FileCreate(NewPath);
  if Handle = feInvalidHandle then exit(false);
  Result := false;
  try
    try
      WriteAll(Handle, Content);
      if FlushesToDisk then FlushToDisk(Handle);
    finally
      FileClose(Handle);
    end;
    // Fails while another program has Target open.
    Result := MoveFileExW(PWideChar(UnicodeString(NewPath)),
      PWideChar(UnicodeString(Target)), MOVEFILE_REPLACE_EXISTING);
  finally
    if not Result then SysUtils.DeleteFile(NewPath);
  end;
end;

// Opens a regular file and keeps its bytes. A file that cannot be read is opened
// only for writing.
function OpenInPlace(const Target: string; out IsCreated: boolean): THandle;
begin
  IsCreated := false;
  Result := FileOpen(Target, fmOpenReadWrite or fmShareDenyNone);
  if Result = feInvalidHandle then
    Result := FileOpen(Target, fmOpenWrite or fmShareDenyNone);
  if (Result = feInvalidHandle) and (GetLastOSError() = ERROR_FILE_NOT_FOUND) then
  begin
    Result := CreateNewFile(Target);
    IsCreated := Result <> feInvalidHandle;
  end;
  if Result = feInvalidHandle then RaiseSystemError();
  if GetFileType(Result) = FILE_TYPE_DISK then exit;
  FileClose(Result);
  raise EInOutError.Create(csNotRegularFile);
end;
{$ENDIF}

// The first ByteCount bytes of the file; false when they cannot all be read.
function ReadFirstBytes(Handle: THandle; ByteCount: Int64; out Bytes: string): boolean;
const
  csMaxChunkBytes = 1 shl 30; // FileRead counts in 32 bits
var
  DoneBytes: Int64;
  ChunkBytes: longint;
begin
  Bytes := '';
  if FileSeek(Handle, Int64(0), fsFromBeginning) <> 0 then exit(false);
  SetLength(Bytes, ByteCount);
  DoneBytes := 0;
  while DoneBytes < ByteCount do
  begin
    ChunkBytes := FileRead(Handle, Bytes[DoneBytes + 1],
      Min(ByteCount - DoneBytes, csMaxChunkBytes));
    if ChunkBytes <= 0 then exit(false);
    Inc(DoneBytes, ChunkBytes);
  end;
  Result := true;
end;

// The bytes beyond the old size go first: a full disk mostly fails there, where
// nothing was overwritten yet.
function WriteInPlace(const Target, Content: string; IsAppend: boolean): Int64;
var
  Handle: THandle;
  OldSize, ReplacedBytes: Int64;
  OldBytes: string;
  IsCreated, IsWritten, HasOldBytes, IsOverwriting, IsShortened: boolean;

  // Only the overwritten bytes: writing more could fail for the same reason again.
  function PutOldContentBack(): boolean;
  var
    OverwrittenBytes: Int64;
  begin
    OverwrittenBytes := 0;
    if IsOverwriting then OverwrittenBytes := FileSeek(Handle, Int64(0), fsFromCurrent);
    if IsShortened or (OverwrittenBytes < 0) or
      ((OverwrittenBytes > 0) and not HasOldBytes) then exit(false);
    // The added bytes go first: on a full disk that can free the space needed here.
    Result := (FileSeek(Handle, Int64(0), fsFromEnd) = OldSize) or
      FileTruncate(Handle, OldSize);
    try
      if OverwrittenBytes > 0 then
      begin
        if FileSeek(Handle, Int64(0), fsFromBeginning) <> 0 then exit(false);
        WriteBytes(Handle, OldBytes, 1, Min(OverwrittenBytes, ReplacedBytes));
      end;
      FlushToDisk(Handle);
    except
      on E: EInOutError do Result := false;
    end;
  end;

begin
  Handle := OpenInPlace(Target, IsCreated);
  IsWritten := false;
  IsOverwriting := false;
  IsShortened := false;
  try
    OldSize := FileSeek(Handle, Int64(0), fsFromEnd);
    if OldSize < 0 then RaiseSystemError();
    ReplacedBytes := 0;
    if not IsAppend then ReplacedBytes := Min(OldSize, Length(Content));
    HasOldBytes := ReadFirstBytes(Handle, ReplacedBytes, OldBytes);
    if FileSeek(Handle, OldSize, fsFromBeginning) <> OldSize then RaiseSystemError();
    try
      WriteBytes(Handle, Content, ReplacedBytes + 1, Length(Content));
      FlushToDisk(Handle);
      Result := Length(Content);
      if IsAppend then Inc(Result, OldSize)
      else
      begin
        if FileSeek(Handle, Int64(0), fsFromBeginning) <> 0 then RaiseSystemError();
        IsOverwriting := true;
        WriteBytes(Handle, Content, 1, ReplacedBytes);
        // The bytes that the file loses next cannot be put back.
        FlushToDisk(Handle);
        if Result < OldSize then
        begin
          if not FileTruncate(Handle, Result) then RaiseSystemError();
          IsShortened := true;
          FlushToDisk(Handle);
        end;
      end;
      IsWritten := true;
    except
      on E: EInOutError do
      begin
        if not IsCreated and not PutOldContentBack() then E.Message := E.Message +
          '; the old content could not be put back, so the file may be damaged';
        raise;
      end;
    end;
  finally
    FileClose(Handle);
    if IsCreated and not IsWritten then SysUtils.DeleteFile(Target);
  end;
end;

function WriteTextFile(const WriteTarget, Content: string;
  IsAppend: boolean): Int64;
var
  Target, Directory: string;
begin
  Target := ResolveWriteTarget(WriteTarget, GetCurrentDir());
  if InspectWriteTarget(Target, {ReadsContent=}false).State = ntsUnreadable then
    raise EInOutError.CreateFmt('%s is not a regular file or cannot be reached',
      [Target]);
  Directory := ExtractFileDir(Target);
  if not ForceDirectories(Directory) then
    raise EInOutError.CreateFmt('the directory %s cannot be created: %s',
      [Directory, SysErrorMessage(GetLastOSError())]);
  try
    if not IsAppend and ReplaceByRename(Target, Content, {FlushesToDisk=}true) then
      Result := Length(Content)
    else Result := WriteInPlace(Target, Content, IsAppend);
  except
    on E: EInOutError do
      raise EInOutError.CreateFmt('%s cannot be written: %s', [Target, E.Message]);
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
