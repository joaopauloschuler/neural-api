unit ncmessages;

(*
ncmessages: messages between agents as files in a shared folder. The files are
those of bp_messages.py of beyond-python-smolagents (bpsa), so agents of both
programs can share a folder: every name, lock and byte here follows bpsa.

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
  SysUtils, fpjson;

const
  csAgentNameVariable = 'NEURALCODER_AGENT_NAME'; // unset: messages are off
  csMessageFoldersVariable = 'NEURALCODER_MESSAGE_FOLDERS'; // one folder per line
  csMessagePollVariable = 'NEURALCODER_MESSAGE_POLL_SECONDS'; // of a listener
  csMaxGroupMembersVariable = 'NEURALCODER_MAX_GROUP_MEMBERS'; // 0: starts no agents
  csDefaultMessagePollSeconds = 60;
  csDefaultMaxGroupMembers = 9;
  csMessageToolName = 'ncmsg';
  csEveryAgent = 'all';
  csMaxMessageCharacters = 100000; // a longer text is not sent
  csMaxMessageFileBytes = 6 * csMaxMessageCharacters; // a larger file is not read

type
  // A message, a folder or a setting that cannot be used; one line of text.
  // Coded by Claude (AI).
  ENCMessageError = class(Exception);

  // A message or, when IsReset, the request that Target clears its conversation.
  TNCAgentMessage = record
    Sender, Target: string; // Target may be csEveryAgent
    Id: Int64;              // counts what Sender wrote in the folder
    IsReset: boolean;
    FileName: string;       // without the folder
    Text: string;           // '' until ReadNewMessages reads it
  end;
  TNCAgentMessages = array of TNCAgentMessage;

  // The highest id that a reader has taken from Sender.
  TNCReadId = record
    Sender: string;
    Id: Int64;
  end;
  TNCReadIds = array of TNCReadId; // sorted by sender

  TNCMessageFolder = record
    FolderLabel: string; // last component of Path
    Path: string;        // absolute, without a delimiter at its end
  end;
  TNCMessageFolders = array of TNCMessageFolder;

  TNCMessageSettings = record
    AgentName: string; // '': messages are off
    Folders: TNCMessageFolders;
    PollSeconds: double;
    MaxGroupMembers: integer; // the agents it may have running at one time
    IsListener: boolean;      // messages reach the model by themselves
    LedFolders: TNCMessageFolders; // where this process stops its agents at its end
  end;

  TNCFileRead = (nfrRead, nfrMissing,
    nfrRefused, // not a regular file, or too large
    nfrFailed);

function IsValidAgentName(const Name: string): boolean;
// These two raise ENCMessageError with the rule for names.
procedure CheckAgentName(const Name: string);
procedure CheckMessageTarget(const Target: string);

// sender_target_id.txt, or .reset for a reset request.
function MessageFileName(const Sender, Target: string; Id: Int64;
  IsReset: boolean): string;
// False unless FileName is exactly what MessageFileName builds.
function ParseMessageFileName(const FileName: string;
  out Message: TNCAgentMessage): boolean;

// Write the next message or reset request of Sender and return its file name.
// They raise an exception when nothing was sent.
function SendMessage(const Folder, Sender, Target, Text: string): string;
function SendReset(const Folder, Sender, Target: string): string;

// The ids in .reader.read.json. Warning tells that the file is ignored; an
// exception that it cannot be read.
function LoadReadIds(const Folder, Reader: string; out Warning: string): TNCReadIds;
procedure SaveReadIds(const Folder, Reader: string; const ReadIds: TNCReadIds);
// The id of Sender, 0 when it has none.
function ReadIdOf(const ReadIds: TNCReadIds; const Sender: string): Int64;
procedure SetReadId(var ReadIds: TNCReadIds; const Sender: string; Id: Int64);
// Gives each sender the higher of its two ids; no other array changes.
procedure RaiseReadIds(var ReadIds: TNCReadIds; const Others: TNCReadIds);
// What other senders wrote to Reader or to all above ReadIds, by sender and id.
// Raises ReadIds to what it saw; true when that changed them.
function ReadNewMessages(const Folder, Reader: string; var ReadIds: TNCReadIds;
  out Messages, Resets: TNCAgentMessages): boolean;
// Keeps the first Messages whose MessagesText has at most MaxBytes; the text of
// one that is longer alone becomes a line that names its file. Lowers ReadIds, so
// that the others stay unread, and returns their number.
function KeepFirstMessages(const Folder: string; MaxBytes: integer;
  var Messages: TNCAgentMessages; var ReadIds: TNCReadIds): integer;
// The messages and reset requests in Folder and in Known by sender and id,
// without their texts. Of two with one sender and id, the one in Known or else
// the one listed last stays, as in bpsa.
function ListMessages(const Folder: string;
  const Known: TNCAgentMessages): TNCAgentMessages;
// Messages for a person or a model: each text line follows a |, so that no text
// can pass for a header. FolderLabel, when not '', goes into the headers.
function MessagesText(const Messages: TNCAgentMessages;
  const FolderLabel: string = ''): string;

// The lines of csMessageFoldersVariable.
function MessageFolderPaths(): TStringArray;
// Raises ENCMessageError for a path that is no folder and for two equal labels.
function MessageFoldersOfPaths(const Paths: array of string): TNCMessageFolders;
// The values of csMessagePollVariable and csMaxGroupMembersVariable or their
// defaults; they raise ENCMessageError for invalid ones.
function MessagePollSeconds(): double;
function MaxGroupMembers(): integer;
// The settings of the environment; raises ENCMessageError for invalid ones.
function LoadMessageSettings(): TNCMessageSettings;

function PathInFolder(const Folder, FileName: string): string;
// Opens the file .LockName.lock in Folder and waits for its lock, which ends when
// the file is closed.
function OpenLockInFolder(const Folder, LockName: string): THandle;
// What the open lock file holds, '' when that is more than MaxBytes.
function LockFileText(Lock: THandle; MaxBytes: integer): string;
function SetLockFileText(Lock: THandle; const Text: string): boolean;
// Raises EJSON or EParserError for what is no JSON or is nested too deeply.
function ParseJson(const Content: string): TJSONData;
// The names in Folder in no order; raises an exception when it cannot be listed.
function FileNamesInFolder(const Folder: string): TStringArray;
// Reads a file without following a link and without waiting for a pipe. Problem
// says why Content is empty unless the result is nfrRead.
function ReadRegularFile(const Path: string; MaxBytes: integer;
  out Content, Problem: string): TNCFileRead;
// Puts Text in the place of the file by a rename where that has the same effect
// as writing it; first removes a link, pipe or device at Path.
procedure ReplaceHiddenFile(const Path, Text: string);

implementation

uses
  {$IFDEF UNIX}BaseUnix, Unix,{$ENDIF}
  {$IFDEF WINDOWS}Windows,{$ENDIF}
  Classes, StrUtils, Math, jsonparser, jsonscanner, ncfiles, nctext;

const
  csAgentNameRule = '1 to 64 characters, lowercase ASCII letters, digits or' +
    ' ''-'', not starting with ''-'', and not ''all''';
  csMaxAgentNameLength = 64;
  csMessageSuffix = '.txt';
  csResetSuffix = '.reset';
  csMinIdDigits = 6;
  csMaxIdDigits = 18; // what an Int64 holds for sure
  csMaxLockFileBytes = 20;
  csMaxReadIdsFileBytes = 1000000;
  csNotRegularFile = 'not a regular file';

type
  TFileKind = (fkMissing, fkRegular, fkFolder, fkOther);

procedure RaiseFileError(ErrorCode: integer; const Path: string);
begin
  raise ENCMessageError.CreateFmt('%s: %s', [SysErrorMessage(ErrorCode),
    QuotedStr(Path)]);
end;

function PathInFolder(const Folder, FileName: string): string;
begin
  Result := IncludeTrailingPathDelimiter(Folder) + FileName;
end;

{ What the operating systems do differently }

{$IFDEF UNIX}
function KindOfMode(Mode: TMode): TFileKind;
begin
  if FpS_ISREG(Mode) then Result := fkRegular
  else if FpS_ISDIR(Mode) then Result := fkFolder
  else Result := fkOther;
end;

// A link counts as fkOther.
function KindOfPath(const Path: string): TFileKind;
var
  Info: TStat;
begin
  if FpLstat(Path, Info) <> 0 then Result := fkMissing
  else Result := KindOfMode(Info.st_mode);
end;

function KindOfOpenFile(Handle: THandle; out Size: Int64): TFileKind;
var
  Info: TStat;
begin
  Size := 0;
  if FpFStat(Handle, Info) <> 0 then exit(fkOther);
  Size := Info.st_size;
  Result := KindOfMode(Info.st_mode);
end;

function OpenForReading(const Path: string): THandle;
begin
  Result := FpOpen(Path, O_RDONLY or O_NOFOLLOW or O_NONBLOCK);
end;

function OpenOrCreateLockFile(const Path: string): THandle;
begin
  Result := FpOpen(Path, O_RDWR or O_CREAT or O_NOFOLLOW or O_NONBLOCK, &666);
end;

function CreateNewFile(const Path: string): THandle;
begin
  Result := FpOpen(Path, O_WRONLY or O_CREAT or O_EXCL, &666);
end;

// Waits for the exclusive lock, which ends when the file is closed.
function LockFile(Handle: THandle): boolean;
begin
  repeat
    Result := FpFlock(Handle, LOCK_EX) = 0;
  until Result or (FpGetErrno() <> ESysEINTR);
end;

function MakeHardLink(const ExistingPath, NewPath: string): boolean;
begin
  Result := FpLink(ExistingPath, NewPath) = 0;
end;

function IsFileExistsError(ErrorCode: integer): boolean;
begin
  Result := ErrorCode = ESysEEXIST;
end;

function RandomHexDigits(): string;
var
  Source: THandle;
  Value: QWord;
begin
  Value := GetTickCount64();
  Source := FpOpen('/dev/urandom', O_RDONLY);
  if Source >= 0 then
  begin
    FpRead(Source, Value, SizeOf(Value));
    FpClose(Source);
  end;
  Result := LowerCase(HexStr(Value, 16));
end;

function FileNamesInFolder(const Folder: string): TStringArray;
var
  Listing: PDir;
  Entry: PDirent;
  Count: integer;
begin
  Result := nil;
  Listing := FpOpenDir(Folder);
  if Listing = nil then RaiseFileError(GetLastOSError(), Folder);
  Count := 0;
  repeat
    Entry := FpReadDir(Listing^);
    if Entry = nil then break;
    if Count = Length(Result) then SetLength(Result, 2 * Count + 64);
    Result[Count] := PChar(@Entry^.d_name[0]);
    Inc(Count);
  until false;
  FpCloseDir(Listing^);
  SetLength(Result, Count);
end;
{$ELSE}
function CreateHardLinkW(NewPath, ExistingPath: PWideChar; Security: pointer): LongBool;
  stdcall; external 'kernel32.dll' name 'CreateHardLinkW';

function KindOfPath(const Path: string): TFileKind;
var
  Attributes: longint;
begin
  Attributes := FileGetAttr(Path);
  if Attributes = -1 then Result := fkMissing
  else if Attributes and faSymLink <> 0 then Result := fkOther
  else if Attributes and faDirectory <> 0 then Result := fkFolder
  else Result := fkRegular;
end;

function KindOfOpenFile(Handle: THandle; out Size: Int64): TFileKind;
begin
  Size := FileSeek(Handle, Int64(0), fsFromEnd);
  FileSeek(Handle, Int64(0), fsFromBeginning);
  Result := fkRegular;
end;

function OpenForReading(const Path: string): THandle;
begin
  Result := FileOpen(Path, fmOpenRead or fmShareDenyNone);
end;

function OpenOrCreateLockFile(const Path: string): THandle;
begin
  if FileExists(Path) then Result := FileOpen(Path, fmOpenReadWrite or fmShareDenyNone)
  else Result := FileCreate(Path, fmShareDenyNone, 0);
end;

function CreateNewFile(const Path: string): THandle;
begin
  Result := FileCreate(Path);
end;

// bpsa has no lock on Windows either: one process per agent name is safe.
function LockFile(Handle: THandle): boolean;
begin
  Result := true;
end;

function MakeHardLink(const ExistingPath, NewPath: string): boolean;
begin
  Result := CreateHardLinkW(PWideChar(UnicodeString(NewPath)),
    PWideChar(UnicodeString(ExistingPath)), nil);
end;

function IsFileExistsError(ErrorCode: integer): boolean;
begin
  Result := (ErrorCode = ERROR_FILE_EXISTS) or (ErrorCode = ERROR_ALREADY_EXISTS);
end;

function RandomHexDigits(): string;
var
  Id: TGuid;
begin
  CreateGUID(Id);
  Result := LowerCase(HexStr(PQWord(@Id)^, 16));
end;

function FileNamesInFolder(const Folder: string): TStringArray;
var
  Entry: TSearchRec;
begin
  Result := nil;
  if not DirectoryExists(Folder) then RaiseFileError(ERROR_PATH_NOT_FOUND, Folder);
  if FindFirst(PathInFolder(Folder, '*'), faAnyFile, Entry) = 0 then
  repeat
    Insert(Entry.Name, Result, Length(Result));
  until FindNext(Entry) <> 0;
  SysUtils.FindClose(Entry);
end;
{$ENDIF}

{ Files }

procedure WriteAll(Handle: THandle; const Text: string);
var
  Target: THandleStream;
begin
  Target := THandleStream.Create(Handle);
  try
    if Text <> '' then Target.WriteBuffer(Text[1], Length(Text));
  finally
    Target.Free;
  end;
end;

// Reads up to ByteCount bytes from where the file stands.
function ReadUpTo(Handle: THandle; ByteCount: integer): string;
var
  ReadCount, ChunkBytes: integer;
begin
  SetLength(Result, ByteCount);
  ReadCount := 0;
  while ReadCount < ByteCount do
  begin
    ChunkBytes := FileRead(Handle, Result[ReadCount + 1], ByteCount - ReadCount);
    if ChunkBytes <= 0 then break;
    Inc(ReadCount, ChunkBytes);
  end;
  SetLength(Result, ReadCount);
end;

function ReadRegularFile(const Path: string; MaxBytes: integer;
  out Content, Problem: string): TNCFileRead;
var
  Handle: THandle;
  Size: Int64;
begin
  Content := '';
  Problem := '';
  Handle := OpenForReading(Path);
  if Handle = feInvalidHandle then
  begin
    Problem := SysErrorMessage(GetLastOSError());
    case KindOfPath(Path) of
      fkMissing: exit(nfrMissing);
      fkRegular, fkFolder: exit(nfrFailed);
    end;
    Problem := csNotRegularFile;
    exit(nfrRefused);
  end;
  try
    Result := nfrRefused;
    case KindOfOpenFile(Handle, Size) of
      fkFolder:
      begin
        Problem := 'Is a directory';
        exit(nfrFailed);
      end;
      fkOther: Problem := csNotRegularFile;
    else
      if Size > MaxBytes then
        Problem := Format('too large (%.0n bytes, limit %.0n)', [Size * 1.0,
          MaxBytes * 1.0])
      else
      begin
        Content := ReadUpTo(Handle, MaxBytes + 1);
        if Length(Content) <= MaxBytes then exit(nfrRead);
        Content := '';
        Problem := Format('too large (above %.0n bytes while read, limit %.0n)',
          [MaxBytes * 1.0, MaxBytes * 1.0]);
      end;
    end;
  finally
    FileClose(Handle);
  end;
end;

{$IFDEF UNIX}
const
  // The name bpsa gives the new file; both programs lock it.
  csNewFileSuffix = '.bpsa-save.tmp';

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
begin
  repeat
    Result := CreateNewFile(NewPath);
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

// False when Target has to be written in place.
function ReplaceByRename(const Target, Text: string): boolean;
var
  Handle: THandle;
  IsCreated: boolean;
begin
  if not IsReplaceableByRename(Target) then exit(false);
  Handle := OpenNewFile(Target + csNewFileSuffix, Target, IsCreated);
  if Handle = feInvalidHandle then exit(false);
  try
    try
      FpFtruncate(Handle, 0);
      WriteAll(Handle, Text);
      if FpRename(Target + csNewFileSuffix, Target) <> 0 then
        RaiseFileError(GetLastOSError(), Target);
    except
      if IsCreated then FpUnlink(Target + csNewFileSuffix);
      raise;
    end;
  finally
    FpClose(Handle);
  end;
  Result := true;
end;
{$ENDIF}

procedure ReplaceHiddenFile(const Path, Text: string);
begin
  if (KindOfPath(Path) = fkOther) and not SysUtils.DeleteFile(Path) then
    RaiseFileError(GetLastOSError(), Path);
  {$IFDEF UNIX}
  if ReplaceByRename(ResolveWriteTarget(Path, GetCurrentDir()), Text) then exit;
  {$ENDIF}
  WriteTextFile(Path, Text, false);
end;

function ParseJson(const Content: string): TJSONData;
const
  csMaxDepth = 1000; // the parser recurses: far more would overflow the stack
var
  Parser: TJSONParser;
  CharPos, Depth: integer;
begin
  Depth := 0;
  for CharPos := 1 to Length(Content) do
  begin
    if Content[CharPos] in ['[', '{'] then Inc(Depth)
    else if Content[CharPos] in [']', '}'] then Dec(Depth);
    if Depth > csMaxDepth then raise EJSON.Create('nested too deeply');
  end;
  Parser := TJSONParser.Create(Content, [joUTF8, joStrict]);
  try
    Result := Parser.Parse();
  finally
    Parser.Free;
  end;
end;

{ Names }

function IsValidAgentName(const Name: string): boolean;
var
  CharPos: integer;
begin
  Result := (Name <> '') and (Length(Name) <= csMaxAgentNameLength) and
    (Name[1] <> '-') and (Name <> csEveryAgent);
  for CharPos := 1 to Length(Name) do
    if not (Name[CharPos] in ['a'..'z', '0'..'9', '-']) then exit(false);
end;

procedure CheckAgentName(const Name: string);
begin
  if not IsValidAgentName(Name) then
    raise ENCMessageError.CreateFmt('Invalid agent name %s: use %s.',
      [QuotedAscii(Name), csAgentNameRule]);
end;

procedure CheckMessageTarget(const Target: string);
begin
  if (Target <> csEveryAgent) and not IsValidAgentName(Target) then
    raise ENCMessageError.CreateFmt('Invalid message target %s: use ''all'' or an' +
      ' agent name of %s.', [QuotedAscii(Target), csAgentNameRule]);
end;

function MessageFileName(const Sender, Target: string; Id: Int64;
  IsReset: boolean): string;
begin
  Result := Sender + '_' + Target + '_' + AddChar('0', IntToStr(Id), csMinIdDigits) +
    IfThen(IsReset, csResetSuffix, csMessageSuffix);
end;

// The number that Digits spells, 0 when it is none or has too many digits.
function NumberFromDigits(const Digits: string): Int64;
var
  CharPos: integer;
begin
  Result := 0;
  if Length(Digits) > csMaxIdDigits then exit;
  for CharPos := 1 to Length(Digits) do
  begin
    if not (Digits[CharPos] in ['0'..'9']) then exit(0);
    Result := Result * 10 + Ord(Digits[CharPos]) - Ord('0');
  end;
end;

function ParseMessageFileName(const FileName: string;
  out Message: TNCAgentMessage): boolean;
var
  BaseName: string;
  Parts: TStringArray;
begin
  Message := Default(TNCAgentMessage);
  BaseName := ChangeFileExt(FileName, '');
  Parts := BaseName.Split(['_']);
  if Length(Parts) <> 3 then exit(false);
  Message.Sender := Parts[0];
  Message.Target := Parts[1];
  Message.Id := NumberFromDigits(Parts[2]);
  Message.IsReset := AnsiEndsStr(csResetSuffix, FileName);
  Message.FileName := FileName;
  Result := IsValidAgentName(Message.Sender) and ((Message.Target = csEveryAgent) or
    IsValidAgentName(Message.Target)) and (Message.Id >= 1) and
    (MessageFileName(Message.Sender, Message.Target, Message.Id, Message.IsReset) =
    FileName);
end;

{ Listing }

function ListMessages(const Folder: string;
  const Known: TNCAgentMessages): TNCAgentMessages;
var
  Keys: TStringList;
  Found: TNCAgentMessages;
  Listed: TNCAgentMessage;
  FileName: string;
  FoundCount, KeyPos: integer;

  procedure Take(const Message: TNCAgentMessage);
  var
    Key: string;
  begin
    if FoundCount = Length(Found) then SetLength(Found, 2 * FoundCount + 16);
    Found[FoundCount] := Message;
    // #1 sorts before every character of a name.
    Key := Message.Sender + #1 + Format('%.18d', [Message.Id]);
    if Keys.Find(Key, KeyPos) then Keys.Objects[KeyPos] := TObject(PtrInt(FoundCount))
    else Keys.AddObject(Key, TObject(PtrInt(FoundCount)));
    Inc(FoundCount);
  end;

begin
  Found := nil;
  FoundCount := 0;
  Keys := TStringList.Create();
  try
    Keys.CaseSensitive := true;
    Keys.UseLocale := false;
    Keys.Sorted := true;
    for FileName in FileNamesInFolder(Folder) do
      if ParseMessageFileName(FileName, Listed) then Take(Listed);
    for Listed in Known do Take(Listed);
    SetLength(Result, Keys.Count);
    for KeyPos := 0 to Keys.Count - 1 do
      Result[KeyPos] := Found[PtrInt(Keys.Objects[KeyPos])];
  finally
    Keys.Free;
  end;
end;

{ Lock files }

function OpenLockInFolder(const Folder, LockName: string): THandle;
var
  Path: string;
  ErrorCode: integer;
  Size: Int64;

  procedure RaiseNotRegular();
  begin
    raise ENCMessageError.CreateFmt('the lock file %s is a symlink, FIFO, directory' +
      ' or other non-regular file; remove it', [Path]);
  end;

begin
  Path := PathInFolder(Folder, '.' + LockName + '.lock');
  Result := OpenOrCreateLockFile(Path);
  if Result = feInvalidHandle then
  begin
    ErrorCode := GetLastOSError();
    if KindOfPath(Path) in [fkFolder, fkOther] then RaiseNotRegular();
    RaiseFileError(ErrorCode, Path);
  end;
  try
    if KindOfOpenFile(Result, Size) <> fkRegular then RaiseNotRegular();
    if not LockFile(Result) then RaiseFileError(GetLastOSError(), Path);
  except
    FileClose(Result);
    raise;
  end;
end;

function LockFileText(Lock: THandle; MaxBytes: integer): string;
begin
  FileSeek(Lock, 0, fsFromBeginning);
  Result := ReadUpTo(Lock, MaxBytes + 1);
  if Length(Result) > MaxBytes then Result := '';
end;

function SetLockFileText(Lock: THandle; const Text: string): boolean;
begin
  FileSeek(Lock, 0, fsFromBeginning);
  Result := (FileWrite(Lock, PChar(Text)^, Length(Text)) = Length(Text)) and
    FileTruncate(Lock, Length(Text));
end;

{ Sending }

// The highest id of a sender is in its lock file; 0 when that holds none.
function StoredMessageId(Lock: THandle): Int64;
begin
  Result := NumberFromDigits(TrimSet(LockFileText(Lock, csMaxLockFileBytes),
    [' ', #9..#13]));
end;

// The caller holds the lock of Sender.
function NextMessageId(const Folder, Sender: string; Lock: THandle): Int64;
var
  Listed: TNCAgentMessage;
begin
  Result := StoredMessageId(Lock);
  for Listed in ListMessages(Folder, nil) do
    if (Listed.Sender = Sender) and (Listed.Id > Result) then Result := Listed.Id;
  Inc(Result);
end;

// Text with each byte that is not UTF-8 as bpsa writes it: as the escape of the
// surrogate csLoneByteSurrogate plus the byte.
function WithEscapedBytes(const Text: string): string;
var
  Position, PieceStart, ByteCount: integer;
begin
  Result := '';
  PieceStart := 1;
  Position := 1;
  while Position <= Length(Text) do
  begin
    ByteCount := ValidCharacterLength(Text, Position);
    if ByteCount = 0 then
    begin
      Result := Result + Copy(Text, PieceStart, Position - PieceStart) + '\u' +
        LowerCase(IntToHex(csLoneByteSurrogate + Ord(Text[Position]), 4));
      ByteCount := 1;
      PieceStart := Position + 1;
    end;
    Inc(Position, ByteCount);
  end;
  Result := Result + Copy(Text, PieceStart, MaxInt);
end;

// Writes a temporary file, then links it to the final name under the lock: the
// message appears complete, and an existing file is never replaced.
function SendFile(const Folder, Sender, Target, Text: string;
  IsReset: boolean): string;
var
  TemporaryPath, AttemptedName: string;
  Handle, Lock: THandle;
  Id: Int64;
  ErrorCode: integer;
begin
  CheckAgentName(Sender);
  CheckMessageTarget(Target);
  if CharacterCount(Text) > csMaxMessageCharacters then
    raise ENCMessageError.CreateFmt('The text has %.0n characters, above the limit' +
      ' of %.0n characters per message.', [CharacterCount(Text) * 1.0,
      csMaxMessageCharacters * 1.0]);
  TemporaryPath := PathInFolder(Folder, Format('.%s-%d-%s.tmp', [Sender,
    GetProcessID(), RandomHexDigits()]));
  Handle := CreateNewFile(TemporaryPath);
  if Handle = feInvalidHandle then RaiseFileError(GetLastOSError(), TemporaryPath);
  try
    try
      WriteAll(Handle, WithEscapedBytes(Text));
    finally
      FileClose(Handle);
    end;
    Lock := OpenLockInFolder(Folder, Sender);
    try
      AttemptedName := '';
      repeat
        Id := NextMessageId(Folder, Sender, Lock);
        Result := MessageFileName(Sender, Target, Id, IsReset);
        if MakeHardLink(TemporaryPath, PathInFolder(Folder, Result)) then
        begin
          // The message is sent already: a failure leaves the id to the listing.
          SetLockFileText(Lock, IntToStr(Id) + #10);
          exit;
        end;
        ErrorCode := GetLastOSError();
        // A second time: the name exists, but the listing does not know it.
        if not IsFileExistsError(ErrorCode) or (Result = AttemptedName) then
          RaiseFileError(ErrorCode, PathInFolder(Folder, Result));
        AttemptedName := Result;
      until false;
    finally
      FileClose(Lock);
    end;
  finally
    SysUtils.DeleteFile(TemporaryPath);
  end;
end;

function SendMessage(const Folder, Sender, Target, Text: string): string;
begin
  Result := SendFile(Folder, Sender, Target, Text, false);
end;

function SendReset(const Folder, Sender, Target: string): string;
begin
  if Target = Sender then
    raise ENCMessageError.CreateFmt('%s is your own agent name; you cannot reset' +
      ' yourself.', [Sender]);
  Result := SendFile(Folder, Sender, Target, '', true);
end;

{ Reading }

function ReadIdOf(const ReadIds: TNCReadIds; const Sender: string): Int64;
var
  ReadId: TNCReadId;
begin
  for ReadId in ReadIds do
    if ReadId.Sender = Sender then exit(ReadId.Id);
  Result := 0;
end;

// Keeps ReadIds sorted by sender.
procedure SetReadId(var ReadIds: TNCReadIds; const Sender: string; Id: Int64);
var
  IdPos: integer;
  ReadId: TNCReadId;
begin
  IdPos := 0;
  while (IdPos < Length(ReadIds)) and (CompareStr(ReadIds[IdPos].Sender, Sender) < 0) do
    Inc(IdPos);
  ReadId.Sender := Sender;
  ReadId.Id := Id;
  if (IdPos < Length(ReadIds)) and (ReadIds[IdPos].Sender = Sender) then
    ReadIds[IdPos] := ReadId
  else Insert(ReadId, ReadIds, IdPos);
end;

procedure RaiseReadIds(var ReadIds: TNCReadIds; const Others: TNCReadIds);
var
  Other: TNCReadId;
begin
  ReadIds := Copy(ReadIds);
  for Other in Others do
    if Other.Id > ReadIdOf(ReadIds, Other.Sender) then
      SetReadId(ReadIds, Other.Sender, Other.Id);
end;

function ReadIdsPath(const Folder, Reader: string): string;
begin
  CheckAgentName(Reader);
  Result := PathInFolder(Folder, '.' + Reader + '.read.json');
end;

// False unless Content is a JSON object of agent names to ids.
function ParseReadIds(const Content: string; out ReadIds: TNCReadIds): boolean;
var
  Data, Item: TJSONData;
  ItemPos: integer;
  Sender: string;
begin
  ReadIds := nil;
  Data := nil;
  Result := false;
  try
    try
      Data := ParseJson(Content);
      if not (Data is TJSONObject) then exit;
      for ItemPos := 0 to Data.Count - 1 do
      begin
        Item := Data.Items[ItemPos];
        Sender := TJSONObject(Data).Names[ItemPos];
        if not (Item is TJSONIntegerNumber) and not (Item is TJSONInt64Number) then exit;
        if (Item.AsInt64 < 0) or not IsValidAgentName(Sender) then exit;
        SetReadId(ReadIds, Sender, Item.AsInt64);
      end;
      Result := true;
    except
      on E: EJSON do ;
      on E: EParserError do ;
    end;
  finally
    Data.Free;
    if not Result then ReadIds := nil;
  end;
end;

function LoadReadIds(const Folder, Reader: string; out Warning: string): TNCReadIds;
var
  Path, Content, Problem: string;
begin
  Result := nil;
  Warning := '';
  Path := ReadIdsPath(Folder, Reader);
  case ReadRegularFile(Path, csMaxReadIdsFileBytes, Content, Problem) of
    nfrMissing: exit;
    nfrFailed: raise ENCMessageError.CreateFmt('%s: %s', [Problem, QuotedStr(Path)]);
    nfrRefused: Problem := Problem + ', the next save replaces it';
    nfrRead:
    begin
      if ParseReadIds(Content, Result) then exit;
      Problem := 'not a JSON object of agent names to message ids';
    end;
  end;
  Warning := Format('Ignoring %s: %s; every message in the folder counts as unread.',
    [VisibleLine(Path), Problem]);
end;

procedure SaveReadIds(const Folder, Reader: string; const ReadIds: TNCReadIds);
var
  ReadId: TNCReadId;
  Content: string;
begin
  Content := '';
  for ReadId in ReadIds do
    Content := Content + IfThen(Content <> '', ', ') + '"' + ReadId.Sender + '": ' +
      IntToStr(ReadId.Id);
  ReplaceHiddenFile(ReadIdsPath(Folder, Reader), '{' + Content + '}'#10);
end;

// The text of a message file, or a line in brackets that says why there is none.
function MessageFileText(const Folder, FileName: string): string;
var
  Problem: string;
  Position, ByteCount: integer;
begin
  if ReadRegularFile(PathInFolder(Folder, FileName), csMaxMessageFileBytes, Result,
    Problem) <> nfrRead then
    exit(Format('[message file %s could not be read: %s]', [FileName, Problem]));
  Position := 1;
  while Position <= Length(Result) do
  begin
    ByteCount := ValidCharacterLength(Result, Position);
    if ByteCount = 0 then
      exit(Format('[message file %s is not valid UTF-8 at byte %d]', [FileName,
        Position - 1]));
    Inc(Position, ByteCount);
  end;
end;

function ReadNewMessages(const Folder, Reader: string; var ReadIds: TNCReadIds;
  out Messages, Resets: TNCAgentMessages): boolean;
var
  Listed: TNCAgentMessages;
  Message: TNCAgentMessage;
  HighestIds: TNCReadIds;
  HighestId: TNCReadId;
  MissingCount: Int64;
  MessagePos: integer;

  function IsNew(const Candidate: TNCAgentMessage): boolean;
  begin
    Result := (Candidate.Sender <> Reader) and
      (Candidate.Id > ReadIdOf(ReadIds, Candidate.Sender));
  end;

begin
  CheckAgentName(Reader);
  Messages := nil;
  Resets := nil;
  HighestIds := nil;
  MissingCount := 0;
  Listed := ListMessages(Folder, nil);
  for Message in Listed do
    if IsNew(Message) then
    begin
      Dec(MissingCount);
      SetReadId(HighestIds, Message.Sender, Message.Id); // the ids of a sender rise
    end;
  Result := Length(HighestIds) > 0;
  if not Result then exit;
  for HighestId in HighestIds do
    Inc(MissingCount, HighestId.Id - ReadIdOf(ReadIds, HighestId.Sender));
  // A listing taken during a write may miss an id below a listed one; a second
  // listing then holds it. Ids above those of the first one stay unread.
  if MissingCount > 0 then Listed := ListMessages(Folder, Listed);
  for Message in Listed do
    if IsNew(Message) and (Message.Id <= ReadIdOf(HighestIds, Message.Sender)) and
      ((Message.Target = Reader) or (Message.Target = csEveryAgent)) then
      if Message.IsReset then Insert(Message, Resets, Length(Resets))
      else Insert(Message, Messages, Length(Messages));
  for MessagePos := 0 to High(Messages) do
    Messages[MessagePos].Text := MessageFileText(Folder, Messages[MessagePos].FileName);
  for HighestId in HighestIds do SetReadId(ReadIds, HighestId.Sender, HighestId.Id);
end;

function MessagesText(const Messages: TNCAgentMessages;
  const FolderLabel: string): string;
var
  Message: TNCAgentMessage;
  FolderPart, Line: string;
begin
  Result := '';
  FolderPart := '';
  if FolderLabel <> '' then FolderPart := ' in folder ' + VisibleLine(FolderLabel);
  for Message in Messages do
  begin
    Result := Result + Format('=== message %d from %s to %s%s ==='#10, [Message.Id,
      Message.Sender, Message.Target, FolderPart]);
    // The '.' keeps Split from dropping an empty last line; it goes again below.
    for Line in (VisibleText(Message.Text) + #10'.').Split([#10]) do
      Result := Result + '|' + IfThen(Line <> '', ' ' + Line) + #10;
    SetLength(Result, Length(Result) - Length('| .'#10));
    Result := Result + Format('=== end of message %d from %s ==='#10, [Message.Id,
      Message.Sender]);
  end;
end;

function KeepFirstMessages(const Folder: string; MaxBytes: integer;
  var Messages: TNCAgentMessages; var ReadIds: TNCReadIds): integer;
var
  KeptCount, MessagePos: integer;
  FreeBytes: Int64;

  function PrintedBytes(): integer;
  begin
    Result := Length(MessagesText(TNCAgentMessages.Create(Messages[KeptCount])));
  end;

begin
  KeptCount := 0;
  FreeBytes := MaxBytes;
  while KeptCount < Length(Messages) do
  begin
    if PrintedBytes() > MaxBytes then
      Messages[KeptCount].Text := Format('[the text has %.0n characters; read it in' +
        ' parts from %s]', [CharacterCount(Messages[KeptCount].Text) * 1.0,
        ExpandFileName(PathInFolder(Folder, Messages[KeptCount].FileName))]);
    Dec(FreeBytes, PrintedBytes());
    // The first one always stays: a caller that repeats the call must advance.
    if (FreeBytes < 0) and (KeptCount > 0) then break;
    Inc(KeptCount);
  end;
  Result := Length(Messages) - KeptCount;
  // Backwards: the lowest id left out of each sender decides.
  for MessagePos := High(Messages) downto KeptCount do
    SetReadId(ReadIds, Messages[MessagePos].Sender, Messages[MessagePos].Id - 1);
  SetLength(Messages, KeptCount);
end;

{ Settings }

function MessageFolderPaths(): TStringArray;
var
  Line: string;
begin
  Result := nil;
  for Line in GetEnvironmentVariable(csMessageFoldersVariable).Split([#10, #13]) do
    if Trim(Line) <> '' then Insert(Trim(Line), Result, Length(Result));
end;

function MessageFoldersOfPaths(const Paths: array of string): TNCMessageFolders;
var
  Path: string;
  Folder, Other: TNCMessageFolder;
begin
  Result := nil;
  for Path in Paths do
  begin
    if not DirectoryExists(Path) then
      raise ENCMessageError.CreateFmt('the folder %s does not exist or is not a' +
        ' folder.', [Path]);
    Folder.Path := ExcludeTrailingPathDelimiter(ExpandFileName(Path));
    Folder.FolderLabel := ExtractFileName(Folder.Path);
    if Folder.FolderLabel = '' then
      raise ENCMessageError.CreateFmt('the folder %s has no last path component to' +
        ' use as its label.', [Path]);
    for Other in Result do
      if Other.FolderLabel = Folder.FolderLabel then
        raise ENCMessageError.CreateFmt('the folders %s and %s have the same label' +
          ' %s (the last path component); rename one.', [Other.Path, Folder.Path,
          QuotedAscii(Folder.FolderLabel)]);
    Insert(Folder, Result, Length(Result));
  end;
end;

function MessagePollSeconds(): double;
var
  Setting: string;
  ErrorPos: integer;
begin
  Setting := Trim(GetEnvironmentVariable(csMessagePollVariable));
  if Setting = '' then exit(csDefaultMessagePollSeconds);
  Val(Setting, Result, ErrorPos);
  if (ErrorPos <> 0) or IsNan(Result) or IsInfinite(Result) or (Result <= 0) then
    raise ENCMessageError.CreateFmt('%s is %s: use a number of seconds above 0,' +
      ' such as 60 or 2.5.', [csMessagePollVariable, QuotedAscii(Setting)]);
end;

function MaxGroupMembers(): integer;
var
  Setting: string;
  CharPos: integer;
  IsNumber: boolean;
begin
  Setting := Trim(GetEnvironmentVariable(csMaxGroupMembersVariable));
  if Setting = '' then exit(csDefaultMaxGroupMembers);
  IsNumber := TryStrToInt(Setting, Result);
  for CharPos := 1 to Length(Setting) do
    if not (Setting[CharPos] in ['0'..'9']) then IsNumber := false;
  if not IsNumber then
    raise ENCMessageError.CreateFmt('%s is %s: use a whole number, 0 or more, such' +
      ' as 9 (0 = this agent cannot start agents).', [csMaxGroupMembersVariable,
      QuotedAscii(Setting)]);
end;

function LoadMessageSettings(): TNCMessageSettings;
var
  Paths: TStringArray;
  SettingName: string;
begin
  Result := Default(TNCMessageSettings);
  Result.AgentName := GetEnvironmentVariable(csAgentNameVariable);
  if Result.AgentName = '' then exit;
  SettingName := csAgentNameVariable;
  try
    CheckAgentName(Result.AgentName);
    SettingName := csMessageFoldersVariable;
    Paths := MessageFolderPaths();
    if Length(Paths) = 0 then
      raise ENCMessageError.CreateFmt('it names no folder (one folder path per' +
        ' line), but %s is set.', [csAgentNameVariable]);
    Result.Folders := MessageFoldersOfPaths(Paths);
  except
    on E: ENCMessageError do
      raise ENCMessageError.Create(SettingName + ': ' + E.Message);
  end;
  Result.PollSeconds := MessagePollSeconds();
  Result.MaxGroupMembers := MaxGroupMembers();
end;

end.
