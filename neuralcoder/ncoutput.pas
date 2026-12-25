unit ncoutput;

(*
ncoutput: cuts the long output of commands so that its failures stay visible, and
keeps the whole output in private files while this program runs.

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
  // Of one agent. Above the first number, or above csMaxOutputFolderBytes, the oldest
  // files go until half of it is left: several at once, so that the prompt cache is
  // lost once when the conversation stops naming them.
  csMaxOutputFiles = 20;
  csMaxOutputFolderBytes = 128 * 1024 * 1024;
  csMaxOutputFileBytes = 32 * 1024 * 1024; // of a longer output, its start
  // Lines of the left-out part that are shown.
  csMaxFailureLines = 20;
  csMaxFailureLineBytes = 200;
  // They are searched for in the first bytes of the left-out part only, so that a command
  // that prints without end is not slowed down to its time limit.
  csMaxSearchedBytes = 32 * 1024 * 1024;

type
  // The whole outputs, in a folder that only this user can enter. Free removes it; so
  // do the end of this program and RemoveOutputFoldersNow.
  // Coded by Claude (AI).
  TNCOutputFiles = class(TObject)
  private
    FFolderPos: integer; // in Folders, -1 for none yet
    FSizes: array of Int64; // of the files, the oldest first
    FHandle: THandle;
    FIsWhole: boolean;
    function FileName(Number: integer): string;
    procedure RemoveFile(Number: integer);
    function PrepareFolder(): boolean;
    procedure RemoveOldest();
    procedure RemoveNewest();
  public
    MaxFolderBytes, MaxFileBytes: Int64; // the constants; the selftest sets less
    constructor Create();
    destructor Destroy(); override;
    // One file at a time: StartFile, WriteText for each piece, EndFile. Without a
    // place for the file they do nothing, and EndFile returns ''.
    procedure StartFile();
    procedure WriteText(const S: string);
    function EndFile(out IsWhole: boolean): string;
    // Removes all files.
    procedure Clear();
    function FileCount(): integer;
  end;

  // Collects the output of commands. Above MaxBytes the text is its head and its tail,
  // of whole lines where they are not too long, with a line between them on what was
  // left out, and the lines of the left-out part that look like failures.
  // Coded by Claude (AI).
  TNCCommandOutput = class(TObject)
  private
    FMaxBytes, FHalfLimit: integer;
    FFiles: TNCOutputFiles; // not owned, may be nil
    FHead, FTail: string;
    FIsCut: boolean;
    // Of the left-out part.
    FOmittedBytes, FFirstLine: Int64;
    FEndsWithLine: boolean;
    FLine: Int64;        // the number of the line being read
    FLineStart: string;  // its first bytes
    FFailures: string;
    FFailureCount: Int64;
    FShownCount: integer;
    FIsFull: boolean;    // no further line of FFailures fits
    FLastSearched: Int64; // the last line that was searched, 0 for all
    procedure StartCut();
    procedure DropTailStart(ByteCount: integer);
    procedure EndLine();
    procedure AlignTail();
    function CutNote(): string;
    function FailureNote(): string;
  public
    MaxSearchedBytes: Int64; // the constant; the selftest sets less
    constructor Create(MaxBytes: integer; Files: TNCOutputFiles = nil);
    procedure Add(const Chunk: string);
    // To be called once, at the end.
    function Text(): string;
  end;

// Where Line says that something failed, 0 when it does not look so:
// - a word such as error, failed, fatal, exception, panic or traceback in any case, also
//   at the end of a name before a colon (TypeError:), but not a part of a file name, an
//   option or a call, and not with a count of zero (0 errors, failed: 0);
// - "not ok", a cross or the "E   " of pytest at the start, or one of csPhrases, such as
//   a segmentation fault, "command not found" or the "***" of make;
// - a message at a place in a file, FILE.EXT:LINE:COLUMN: or FILE.EXT(LINE):, that is no
//   warning, note or hint.
// A line of a passed test ("ok 1 - ...", "... ok", a check mark) does not count.
function FailurePos(const Line: string): integer;
// Finds the next part of a cut line that names a file with the whole output that this
// program wrote, also when the file is gone. Other text that looks like one is skipped:
// it came from a command or a user.
function FindOutputFileNote(const Text: string; FromPos: integer;
  out NotePos, NoteLength: integer; out FileName: string): boolean;
// Whether FileName is a file with a whole output that this program wrote and still has.
function HasOutputFile(const FileName: string): boolean;
// Whether this program has output files.
function HasOutputFolders(): boolean;
{$IFDEF UNIX}
// For a signal handler that ends this program: system calls only.
procedure RemoveOutputFoldersNow();
{$ENDIF}

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  SysUtils, StrUtils, nccommand, ncfiles, nctext;

const
  csFolderPrefix = 'ncoutput';
  csFileExtension = '.txt';
  csNoteStart = '; whole output in ';
  csMaxFolderPathBytes = 1000;

type
  // Plain memory: a signal handler reads it.
  TOutputFolder = record
    IsTaken: longint;
    FirstNumber, LastNumber: integer; // the files are 1.txt, 2.txt, ...
    {$IFDEF UNIX}
    Device: dev_t;
    Inode: ino_t;
    {$ENDIF}
    Path: array[0..csMaxFolderPathBytes] of char; // no path delimiter at its end; '' for none
  end;

var
  Folders: array[0..63] of TOutputFolder; // one per agent

function HasOutputFolders(): boolean;
var
  FolderPos: integer;
begin
  Result := false;
  for FolderPos := 0 to High(Folders) do
    Result := Result or (Folders[FolderPos].Path[0] <> #0);
end;

function FolderPath(const Folder: TOutputFolder): string;
begin
  Result := string(PChar(@Folder.Path[0]));
end;

// Whether Path is still the folder that this program created. A command may have put
// another folder or a link in its place: nothing there is deleted or written. System
// calls only.
function IsOwnFolder(const Folder: TOutputFolder): boolean;
{$IFDEF UNIX}
var
  Info: Stat;
begin
  Result := (Folder.Path[0] <> #0) and (FpLstat(PChar(@Folder.Path[0]), Info) = 0) and
    FpS_ISDIR(Info.st_mode) and (Info.st_dev = Folder.Device) and
    (Info.st_ino = Folder.Inode) and (Info.st_uid = FpGetEUid());
end;
{$ELSE}
begin
  Result := (Folder.Path[0] <> #0) and DirectoryExists(FolderPath(Folder));
end;
{$ENDIF}

procedure TakeIdentity(var Folder: TOutputFolder);
{$IFDEF UNIX}
var
  Info: Stat;
begin
  if FpLstat(PChar(@Folder.Path[0]), Info) <> 0 then exit;
  Folder.Device := Info.st_dev;
  Folder.Inode := Info.st_ino;
end;
{$ELSE}
begin
end;
{$ENDIF}

{$IFDEF UNIX}
procedure RemoveOutputFoldersNow();
var
  Path: array[0..csMaxFolderPathBytes + 32] of char;
  FolderPos, Number, Rest, PathEnd, FolderEnd, DigitPos: integer;
begin
  for FolderPos := 0 to High(Folders) do
  begin
    if not IsOwnFolder(Folders[FolderPos]) then continue;
    FolderEnd := 0;
    while Folders[FolderPos].Path[FolderEnd] <> #0 do
    begin
      Path[FolderEnd] := Folders[FolderPos].Path[FolderEnd];
      Inc(FolderEnd);
    end;
    Path[FolderEnd] := PathDelim;
    Inc(FolderEnd);
    for Number := Folders[FolderPos].FirstNumber to Folders[FolderPos].LastNumber do
    begin
      PathEnd := FolderEnd;
      Rest := Number;
      while Rest > 0 do
      begin
        Inc(PathEnd);
        Rest := Rest div 10;
      end;
      Rest := Number;
      for DigitPos := PathEnd - 1 downto FolderEnd do
      begin
        Path[DigitPos] := Chr(Ord('0') + Rest mod 10);
        Rest := Rest div 10;
      end;
      for DigitPos := 1 to Length(csFileExtension) do
        Path[PathEnd + DigitPos - 1] := csFileExtension[DigitPos];
      Path[PathEnd + Length(csFileExtension)] := #0;
      FpUnlink(PChar(@Path[0]));
    end;
    Path[FolderEnd - 1] := #0;
    FpRmdir(PChar(@Path[0]));
  end;
end;
{$ENDIF}

{ TNCOutputFiles }

constructor TNCOutputFiles.Create();
begin
  inherited Create();
  FFolderPos := -1;
  FHandle := feInvalidHandle;
  MaxFolderBytes := csMaxOutputFolderBytes;
  MaxFileBytes := csMaxOutputFileBytes;
end;

destructor TNCOutputFiles.Destroy();
begin
  Clear();
  inherited Destroy();
end;

function TNCOutputFiles.FileName(Number: integer): string;
begin
  Result := FolderPath(Folders[FFolderPos]) + PathDelim + IntToStr(Number) +
    csFileExtension;
end;

procedure TNCOutputFiles.RemoveFile(Number: integer);
begin
  if IsOwnFolder(Folders[FFolderPos]) then DeleteFile(FileName(Number));
end;

function TNCOutputFiles.FileCount(): integer;
begin
  Result := Length(FSizes);
end;

procedure TNCOutputFiles.RemoveOldest();
begin
  RemoveFile(Folders[FFolderPos].FirstNumber);
  Inc(Folders[FFolderPos].FirstNumber);
  Delete(FSizes, 0, 1);
end;

procedure TNCOutputFiles.RemoveNewest();
begin
  FileClose(FHandle);
  FHandle := feInvalidHandle;
  // Its number stays taken: an earlier text may name it.
  RemoveFile(Folders[FFolderPos].LastNumber);
  FSizes[High(FSizes)] := 0;
end;

procedure TNCOutputFiles.Clear();
begin
  if FHandle <> feInvalidHandle then FileClose(FHandle);
  FHandle := feInvalidHandle;
  FSizes := nil;
  if FFolderPos < 0 then exit;
  // Until the folder is gone a signal removes it too.
  if IsOwnFolder(Folders[FFolderPos]) then
    DeleteFolder(FolderPath(Folders[FFolderPos]) + PathDelim);
  Folders[FFolderPos].Path[0] := #0;
  InterlockedExchange(Folders[FFolderPos].IsTaken, 0);
  FFolderPos := -1;
  {$IFDEF UNIX}
  ReleaseCommandSignals();
  {$ENDIF}
end;

// False when there is no place for a file.
function TNCOutputFiles.PrepareFolder(): boolean;
var
  Path: string;
  FolderPos: integer;
begin
  if FFolderPos >= 0 then
  begin
    if IsOwnFolder(Folders[FFolderPos]) then exit(true);
    // A command deleted the folder. The new one has the same name and goes on with the
    // numbers, so that the names of the lost files stay known as such.
    Path := FolderPath(Folders[FFolderPos]);
    {$IFDEF UNIX}
    if FpMkdir(Path, &700) <> 0 then exit(false);
    {$ELSE}
    if not CreateDir(Path) then exit(false);
    {$ENDIF}
    FSizes := nil;
    Folders[FFolderPos].FirstNumber := Folders[FFolderPos].LastNumber + 1;
    TakeIdentity(Folders[FFolderPos]);
    exit(true);
  end;
  Path := ExcludeTrailingPathDelimiter(CreatePrivateFolder(csFolderPrefix));
  if Path = '' then exit(false);
  FolderPos := 0;
  while (FolderPos <= High(Folders)) and
    (InterlockedExchange(Folders[FolderPos].IsTaken, 1) <> 0) do Inc(FolderPos);
  if (FolderPos > High(Folders)) or (Length(Path) > csMaxFolderPathBytes) then
  begin
    if FolderPos <= High(Folders) then Folders[FolderPos].IsTaken := 0;
    RemoveDir(Path);
    exit(false);
  end;
  Folders[FolderPos].FirstNumber := 1;
  Folders[FolderPos].LastNumber := 0;
  StrPCopy(@Folders[FolderPos].Path[0], Path);
  TakeIdentity(Folders[FolderPos]);
  FFolderPos := FolderPos;
  Result := true;
end;

procedure TNCOutputFiles.StartFile();
begin
  if not PrepareFolder() then exit;
  Inc(Folders[FFolderPos].LastNumber);
  SetLength(FSizes, Length(FSizes) + 1);
  FSizes[High(FSizes)] := 0;
  FIsWhole := true;
  {$IFDEF UNIX}
  // Never into a file or through a link that a command put there.
  FHandle := FpOpen(FileName(Folders[FFolderPos].LastNumber),
    O_WRONLY or O_CREAT or O_EXCL, &600);
  {$ELSE}
  FHandle := FileCreate(FileName(Folders[FFolderPos].LastNumber), fmShareDenyNone, &600);
  {$ENDIF}
end;

procedure TNCOutputFiles.WriteText(const S: string);
var
  ByteCount, Position, Written: Int64;
begin
  if FHandle = feInvalidHandle then exit;
  ByteCount := MaxFileBytes - FSizes[High(FSizes)];
  if ByteCount < Length(S) then FIsWhole := false
  else ByteCount := Length(S);
  Position := 1;
  while Position <= ByteCount do
  begin
    Written := FileWrite(FHandle, S[Position], ByteCount - Position + 1);
    if Written <= 0 then
    begin
      RemoveNewest(); // the disk is full
      exit;
    end;
    Inc(Position, Written);
  end;
  Inc(FSizes[High(FSizes)], ByteCount);
end;

function TNCOutputFiles.EndFile(out IsWhole: boolean): string;
var
  Size, FolderBytes: Int64;
begin
  Result := '';
  IsWhole := FIsWhole;
  if FHandle = feInvalidHandle then exit;
  FileClose(FHandle);
  FHandle := feInvalidHandle;
  Result := FileName(Folders[FFolderPos].LastNumber);
  // The commands may have deleted it.
  if not HasOutputFile(Result) then Result := '';
  FolderBytes := 0;
  for Size in FSizes do Inc(FolderBytes, Size);
  if (FileCount() <= csMaxOutputFiles) and (FolderBytes <= MaxFolderBytes) then exit;
  while (FileCount() > 1) and ((FileCount() > csMaxOutputFiles div 2) or
    (FolderBytes > MaxFolderBytes div 2)) do
  begin
    Dec(FolderBytes, FSizes[0]);
    RemoveOldest();
  end;
end;

{ FailurePos }

function IsWordAt(const S, Word: string; Position: integer): boolean;
begin
  Result := (Position >= 1) and (Position + Length(Word) - 1 <= Length(S)) and
    (CompareByte(S[Position], Word[1], Length(Word)) = 0);
end;

// Whether the word from WordStart to WordEnd of Line (in lower case) counts nothing.
function HasZeroCount(const Line: string; WordStart, WordEnd: integer): boolean;
const
  csNothingBefore: array[0..3] of string = ('0', 'no', 'zero', 'without');
  csNothingAfter: array[0..4] of string = ('0', 'none', 'null', 'false', '[]');
var
  Position, TokenEnd: integer;
  Nothing: string;
begin
  TokenEnd := WordStart - 1;
  while (TokenEnd > 0) and (Line[TokenEnd] = ' ') do Dec(TokenEnd);
  Position := TokenEnd;
  while (Position > 0) and (Line[Position] in ['a'..'z', '0'..'9', '.']) do
    Dec(Position);
  if AnsiMatchStr(Copy(Line, Position + 1, TokenEnd - Position), csNothingBefore) then
    exit(true);
  Result := false;
  Position := WordEnd + 1;
  if IsWordAt(Line, '(s)', Position) then Inc(Position, 3);
  while (Position <= Length(Line)) and (Line[Position] in [' ', '"', '''']) do
    Inc(Position);
  if (Position = Length(Line)) and (Line[Position] = '0') then exit(true); // fail 0
  if (Position > Length(Line)) or not (Line[Position] in [':', '=']) then exit;
  repeat
    Inc(Position);
  until (Position > Length(Line)) or not (Line[Position] in [' ', '"', '''']);
  for Nothing in csNothingAfter do
    if IsWordAt(Line, Nothing, Position) then
    begin
      Inc(Position, Length(Nothing));
      // Not 0.5 or 0x80070005, and not "error: null pointer".
      exit((Position > Length(Line)) or (Line[Position] in [',', ';', '"', '''', '}',
        ')', ']']) or ((Nothing = '0') and (Line[Position] = ' ')));
    end;
end;

function FailureWordPos(const Line, LowerLine: string): integer;
const
  csWords: array[0..14] of string = ('error', 'errors', 'fail', 'fails', 'failed',
    'failing', 'failure', 'failures', 'fatal', 'exception', 'exceptions', 'panic',
    'panicked', 'traceback', 'aborted');
  csLetters = ['a'..'z'];
  csNameCharacters = ['a'..'z', '0'..'9', '_'];
var
  RunStart, RunEnd, WordStart: integer; // RunStart to RunEnd: letters only
  Word: string;

  function IsAt(Position: integer; const Characters: TSysCharSet): boolean;
  begin
    Result := (Position >= 1) and (Position <= Length(LowerLine)) and
      (LowerLine[Position] in Characters);
  end;

  function IsFailureWord(): boolean;
  begin
    if IsAt(RunEnd + 1, ['_', '0'..'9', '-', '/', '\']) or
      (IsAt(RunEnd + 1, ['.']) and IsAt(RunEnd + 2, csNameCharacters)) or
      (IsAt(RunEnd + 1, ['(']) and not IsWordAt(LowerLine, '(s)', RunEnd + 1)) then
      exit(false);
    // The end of a name: TypeError:, java.lang.NullPointerException or AssertionError alone.
    if WordStart > RunStart then
      exit((Line[WordStart] in ['A'..'Z']) and (Line[WordStart + 1] in ['a'..'z']) and
        (IsAt(RunEnd + 1, [':']) or
        ((RunEnd = Length(LowerLine)) and ((RunStart = 1) or IsAt(RunStart - 1, ['.'])))));
    Result := not IsAt(RunStart - 1, ['_', '0'..'9', '-', '/', '\']) and
      (not IsAt(RunStart - 1, ['.']) or (Line[RunStart] in ['A'..'Z'])) and
      not HasZeroCount(LowerLine, RunStart, RunEnd);
  end;

begin
  RunEnd := 0;
  while RunEnd < Length(LowerLine) do
  begin
    RunStart := RunEnd + 1;
    RunEnd := RunStart;
    if not (LowerLine[RunStart] in csLetters) then continue;
    while IsAt(RunEnd + 1, csLetters) do Inc(RunEnd);
    for Word in csWords do
    begin
      WordStart := RunEnd - Length(Word) + 1;
      // The first test only saves time.
      if (Word[Length(Word)] = LowerLine[RunEnd]) and (WordStart >= RunStart) and
        IsWordAt(LowerLine, Word, WordStart) and
        IsFailureWord() then exit(WordStart);
    end;
  end;
  Result := 0;
end;

// The place of a message FILE.EXT:LINE:COLUMN: or FILE.EXT(LINE): or FILE.EXT(LINE,COLUMN):
function FilePlacePos(const LowerLine: string): integer;
const
  csMilderKinds: array[0..5] of string = ('warning', 'note', 'hint', 'info', 'remark',
    'debug');
var
  Position: integer;
  Kind: string;

  function Skip(const Characters: TSysCharSet): boolean;
  var
    From: integer;
  begin
    From := Position;
    while (Position <= Length(LowerLine)) and (LowerLine[Position] in Characters) do
      Inc(Position);
    Result := Position > From;
  end;

  function SkipOne(C: char): boolean;
  begin
    Result := (Position <= Length(LowerLine)) and (LowerLine[Position] = C);
    if Result then Inc(Position);
  end;

  function IsPlace(): boolean;
  const
    csDigits = ['0'..'9'];
  begin
    if (Position > Length(LowerLine)) or not (LowerLine[Position] in ['a'..'z']) then
      exit(false);
    Skip(['a'..'z', '0'..'9']);
    if SkipOne(':') then
      exit(Skip(csDigits) and SkipOne(':') and Skip(csDigits) and SkipOne(':') and
        Skip([' ']));
    if not (SkipOne('(') and Skip(csDigits)) then exit(false);
    if SkipOne(',') and not Skip(csDigits) then exit(false);
    if not SkipOne(')') then exit(false);
    Skip([' ']);
    Result := SkipOne(':');
  end;

begin
  Result := Pos('.', LowerLine);
  while Result > 0 do
  begin
    Position := Result + 1;
    if (Result > 1) and (LowerLine[Result - 1] in ['a'..'z', '0'..'9', '_', '-']) and
      IsPlace() then
    begin
      Skip([' ']);
      for Kind in csMilderKinds do
        if IsWordAt(LowerLine, Kind, Position) then exit(0);
      exit;
    end;
    Result := PosEx('.', LowerLine, Result + 1);
  end;
end;

function FailurePos(const Line: string): integer;
const
  csPhrases: array[0..6] of string = ('segmentation fault', 'undefined reference to',
    'no such file or directory', 'permission denied', 'command not found',
    ': *** ', 'npm err!');
var
  LowerLine, Phrase: string;
  First: integer;
begin
  LowerLine := LowerCase(Line);
  First := 1;
  while (First <= Length(Line)) and (Line[First] in [' ', #9]) do Inc(First);
  // The crosses U+2715 to U+2718.
  if IsWordAt(LowerLine, 'not ok', First) or ((First + 2 <= Length(Line)) and
    (Line[First] = #$E2) and (Line[First + 1] = #$9C) and
    (Line[First + 2] in [#$95..#$98])) then exit(First);
  // The check marks U+2713 and U+2714.
  if IsWordAt(LowerLine, 'ok ', First) or IsWordAt(LowerLine, 'pass: ', First) or
    IsWordAt(Line, #$E2#$9C#$93, First) or IsWordAt(Line, #$E2#$9C#$94, First) or
    AnsiEndsStr('... ok', LowerLine) then exit(0);
  // The message of pytest: E   assert 1 == 2.
  if IsWordAt(Line, 'E   ', 1) then exit(1);
  Result := FailureWordPos(Line, LowerLine);
  for Phrase in csPhrases do
    if Result = 0 then Result := Pos(Phrase, LowerLine);
  if Result = 0 then Result := FilePlacePos(LowerLine);
end;

{ TNCCommandOutput }

// Line without its escape sequences, such as colors, and without what a carriage return
// writes over.
function PlainLine(const Line: string): string;
var
  EscapePos, EndPos: integer;
begin
  Result := TrimRightSet(Line, [#13]);
  Delete(Result, 1, RPos(#13, Result));
  EscapePos := Pos(#27'[', Result);
  while EscapePos > 0 do
  begin
    EndPos := EscapePos + 2;
    while (EndPos <= Length(Result)) and not (Result[EndPos] in ['@'..'~']) do
      Inc(EndPos);
    Delete(Result, EscapePos, EndPos - EscapePos + 1);
    EscapePos := PosEx(#27'[', Result, EscapePos);
  end;
end;

function IsBinary(const Line: string): boolean;
var
  C: char;
begin
  for C in Line do
    if C in [#0..#7, #14..#26, #28..#31] then exit(true);
  Result := false;
end;

constructor TNCCommandOutput.Create(MaxBytes: integer; Files: TNCOutputFiles);
begin
  inherited Create();
  FMaxBytes := MaxBytes;
  // The lines that look like failures get an eighth.
  FHalfLimit := (MaxBytes - MaxBytes div 8) div 2;
  if FHalfLimit < 1 then FHalfLimit := 1;
  FFiles := Files;
  MaxSearchedBytes := csMaxSearchedBytes;
end;

procedure TNCCommandOutput.StartCut();
var
  HeadBytes, CharPos: integer;
begin
  FIsCut := true;
  if Assigned(FFiles) then
  begin
    FFiles.StartFile();
    FFiles.WriteText(FHead);
    FFiles.WriteText(FTail);
  end;
  // The head ends with a line, or else with a whole UTF-8 character.
  HeadBytes := RPos(#10, FHead);
  if HeadBytes < FHalfLimit div 2 then
  begin
    HeadBytes := Length(FHead);
    if IsUtf8Continuation(FTail[1]) then
      while (HeadBytes > 0) and (Length(FHead) - HeadBytes < 3) do
      begin
        Dec(HeadBytes);
        if not IsUtf8Continuation(FHead[HeadBytes + 1]) then break;
      end;
  end;
  FTail := Copy(FHead, HeadBytes + 1, MaxInt) + FTail;
  SetLength(FHead, HeadBytes);
  FLine := 1;
  for CharPos := 1 to HeadBytes do
    if FHead[CharPos] = #10 then Inc(FLine);
  FFirstLine := FLine;
end;

procedure TNCCommandOutput.EndLine();
const
  csMinFailureBytes = 4;
var
  Line: string;
  Position: integer;
begin
  if Length(FLineStart) < csMinFailureBytes then
  begin
    FLineStart := ''; // only saves time
    exit;
  end;
  Line := PlainLine(FLineStart);
  FLineStart := '';
  Position := FailurePos(Line);
  if (Position = 0) or IsBinary(Line) then exit;
  Inc(FFailureCount);
  if FIsFull then exit;
  if Position > csMaxFailureLineBytes div 2 then
  begin
    // The failure stands far behind the start of the line.
    Dec(Position, csMaxFailureLineBytes div 4);
    while IsUtf8Continuation(Line[Position]) do Inc(Position);
    Line := '...' + Copy(Line, Position, MaxInt);
  end;
  Line := IntToStr(FLine) + ': ' + CutLine(Line, csMaxFailureLineBytes) + LineEnding;
  FIsFull := Length(FFailures) + Length(Line) > FMaxBytes div 8;
  if FIsFull then exit;
  FFailures := FFailures + Line;
  Inc(FShownCount);
  FIsFull := FShownCount = csMaxFailureLines;
end;

procedure TNCCommandOutput.DropTailStart(ByteCount: integer);
const
  csMaxReadBytes = 4096; // of a line
var
  LineStart, BreakPos, PieceBytes, CharPos: integer;
  Dropped: string;
begin
  if ByteCount <= 0 then exit;
  Dropped := Copy(FTail, 1, ByteCount);
  Delete(FTail, 1, ByteCount);
  Inc(FOmittedBytes, ByteCount);
  FEndsWithLine := Dropped[ByteCount] = #10;
  if FOmittedBytes > MaxSearchedBytes then
  begin
    if FLastSearched = 0 then FLastSearched := FLine - 1;
    FLineStart := '';
    for CharPos := 1 to ByteCount do
      if Dropped[CharPos] = #10 then Inc(FLine);
    exit;
  end;
  LineStart := 1;
  repeat
    BreakPos := PosEx(#10, Dropped, LineStart);
    PieceBytes := csMaxReadBytes - Length(FLineStart);
    if BreakPos = 0 then
    begin
      FLineStart := FLineStart + Copy(Dropped, LineStart, PieceBytes);
      exit;
    end;
    if PieceBytes > BreakPos - LineStart then PieceBytes := BreakPos - LineStart;
    FLineStart := FLineStart + Copy(Dropped, LineStart, PieceBytes);
    EndLine();
    Inc(FLine);
    LineStart := BreakPos + 1;
  until LineStart > ByteCount;
end;

procedure TNCCommandOutput.Add(const Chunk: string);
var
  HeadBytes: integer;
begin
  if FIsCut then
  begin
    if Assigned(FFiles) then FFiles.WriteText(Chunk);
    FTail := FTail + Chunk;
  end
  else
  begin
    // Not Min(): fpc 3.2.2 -O2 loses its result here (HeadBytes stays unset).
    HeadBytes := FHalfLimit - Length(FHead);
    if HeadBytes > Length(Chunk) then HeadBytes := Length(Chunk);
    FHead := FHead + Copy(Chunk, 1, HeadBytes);
    FTail := FTail + Copy(Chunk, HeadBytes + 1, MaxInt);
  end;
  // Trimmed at twice its size, so that short chunks do not move it each time.
  if Length(FTail) <= 2 * FHalfLimit then exit;
  if not FIsCut then StartCut();
  DropTailStart(Length(FTail) - FHalfLimit);
end;

// The tail starts with a line, or else with a whole UTF-8 character.
procedure TNCCommandOutput.AlignTail();
var
  ByteCount: integer;
begin
  if FEndsWithLine then exit;
  ByteCount := Pos(#10, FTail);
  if (ByteCount = 0) or (ByteCount > Length(FTail) div 2) then
  begin
    ByteCount := 0;
    while (ByteCount < 3) and (ByteCount < Length(FTail)) and
      IsUtf8Continuation(FTail[ByteCount + 1]) do Inc(ByteCount);
  end;
  DropTailStart(ByteCount);
end;

function TNCCommandOutput.CutNote(): string;
const
  csHintLines = 50;
var
  LastLine, LineCount, HintEnd: Int64;
  CharPos: integer;
  OutputFile: string;
  IsWhole: boolean;
begin
  LastLine := FLine - Ord(FEndsWithLine);
  LineCount := FLine;
  for CharPos := 1 to Length(FTail) do
    if FTail[CharPos] = #10 then Inc(LineCount);
  if AnsiEndsStr(#10, FTail) or ((FTail = '') and FEndsWithLine) then Dec(LineCount);
  if LastLine > FFirstLine then
    Result := Format('lines %d-%d', [FFirstLine, LastLine])
  else
  begin
    Result := 'line ' + IntToStr(FFirstLine);
    if not FEndsWithLine or ((FHead <> '') and not AnsiEndsStr(#10, FHead)) then
      Result := 'a part of ' + Result;
  end;
  Result := Format('... [%s of %d left out, %d bytes', [Result, LineCount,
    FOmittedBytes]);
  OutputFile := '';
  if Assigned(FFiles) then OutputFile := FFiles.EndFile(IsWhole);
  if OutputFile <> '' then
  begin
    Result := Result + csNoteStart + OutputFile;
    if not IsWhole then
      Result := Result + Format(' (its first %d MB)', [FFiles.MaxFileBytes shr 20]);
    {$IFDEF UNIX}
    HintEnd := FFirstLine + csHintLines - 1;
    if HintEnd > LastLine then HintEnd := LastLine;
    if LastLine > FFirstLine then
      Result := Result + Format(': grep -n PATTERN, or sed -n ''%d,%dp''', [FFirstLine,
        HintEnd]);
    {$ENDIF}
  end;
  Result := Result + '] ...' + LineEnding;
end;

function TNCCommandOutput.FailureNote(): string;
var
  Searched: string;
begin
  Searched := '';
  if FLastSearched > 0 then
    Searched := Format('; only searched up to line %d', [FLastSearched]);
  if FShownCount = 0 then
  begin
    if Searched <> '' then
      Searched := '[no line that looks like a failure' + Searched + ']' + LineEnding;
    exit(Searched);
  end;
  if FFailureCount = 1 then Result := '[1 of these lines looks like a failure'
  else Result := Format('[%d of these lines look like failures', [FFailureCount]);
  Result := Result + Searched + IfThen(FFailureCount > FShownCount,
    Format('; the first %d', [FShownCount])) + ':]' + LineEnding + FFailures + '...' + LineEnding;
end;

function TNCCommandOutput.Text(): string;
begin
  if not FIsCut then
  begin
    if Length(FHead) + Length(FTail) <= FMaxBytes then exit(FHead + FTail);
    StartCut();
  end;
  DropTailStart(Length(FTail) - FHalfLimit);
  AlignTail();
  if not FEndsWithLine then EndLine();
  Result := FHead;
  if (Result <> '') and not AnsiEndsStr(#10, Result) then Result := Result + LineEnding;
  Result := Result + CutNote() + FailureNote() + FTail;
end;

// The folder and the number of the output file whose name starts at Position of Text,
// and the position behind the name; false for any other name.
function FindOutputFile(const Text: string; Position: integer;
  out FolderPos, Number, NameEnd: integer): boolean;
const
  csMaxDigits = 9;
var
  Path: string;
  TriedPos, DigitCount: integer;
begin
  for TriedPos := 0 to High(Folders) do
  begin
    if Folders[TriedPos].Path[0] = #0 then continue;
    FolderPos := TriedPos;
    Path := FolderPath(Folders[FolderPos]) + PathDelim;
    if not IsWordAt(Text, Path, Position) then continue;
    NameEnd := Position + Length(Path);
    Number := 0;
    DigitCount := 0;
    while (NameEnd <= Length(Text)) and (Text[NameEnd] in ['0'..'9']) and
      (DigitCount < csMaxDigits) do
    begin
      Number := 10 * Number + Ord(Text[NameEnd]) - Ord('0');
      Inc(NameEnd);
      Inc(DigitCount);
    end;
    if (Number > 0) and (Number <= Folders[FolderPos].LastNumber) and
      IsWordAt(Text, csFileExtension, NameEnd) then
    begin
      Inc(NameEnd, Length(csFileExtension));
      exit(true);
    end;
  end;
  Result := false;
end;

function HasOutputFile(const FileName: string): boolean;
var
  FolderPos, Number, NameEnd: integer;
begin
  Result := FindOutputFile(FileName, 1, FolderPos, Number, NameEnd) and
    (NameEnd > Length(FileName)) and IsOwnFolder(Folders[FolderPos]) and
    FileExists(FileName);
end;

function FindOutputFileNote(const Text: string; FromPos: integer;
  out NotePos, NoteLength: integer; out FileName: string): boolean;
var
  NameStart, NameEnd, NoteEnd, FolderPos, Number: integer;
begin
  Result := false;
  NoteLength := 0;
  FileName := '';
  NotePos := PosEx(csNoteStart, Text, FromPos);
  while NotePos > 0 do
  begin
    NameStart := NotePos + Length(csNoteStart);
    if FindOutputFile(Text, NameStart, FolderPos, Number, NameEnd) then
    begin
      NoteEnd := PosEx('] ...', Text, NameEnd);
      if (NoteEnd > 0) and (Pos(#10, Copy(Text, NotePos, NoteEnd - NotePos)) = 0) then
      begin
        FileName := Copy(Text, NameStart, NameEnd - NameStart);
        NoteLength := NoteEnd - NotePos;
        exit(true);
      end;
    end;
    NotePos := PosEx(csNoteStart, Text, NameStart);
  end;
end;

// For an end by Halt, which frees no object.
procedure RemoveOutputFolders();
var
  FolderPos: integer;
begin
  for FolderPos := 0 to High(Folders) do
    if IsOwnFolder(Folders[FolderPos]) then
      DeleteFolder(FolderPath(Folders[FolderPos]) + PathDelim);
end;

finalization
  RemoveOutputFolders();
end.
