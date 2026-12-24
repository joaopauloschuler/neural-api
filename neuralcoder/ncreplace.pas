unit ncreplace;

(*
ncreplace: replaces one exact text of a file by another one, for the
<replaceinfile> tag and for ncedit.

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
  SysUtils;

type
  EEditError = class(Exception);

  TNCReplaceRequest = record
    OldText, NewText: string;
    ReplacesAll: boolean;        // else the old text has to occur exactly once
    // Lines from 1, 0 for none: the first line of the old text is at StartLine, and
    // its last line not behind EndLine. Other matches do not count.
    StartLine, EndLine: integer;
    // The old text matches only from the start of a line.
    StartsLine: boolean;
    // The last line break of the old text also matches the end of a file without one,
    // and a change that would join two lines is refused.
    KeepsLines: boolean;
    Advice: string;              // ends the message about several matches
  end;

  // A change of a file that is not written yet.
  TNCReplacement = record
    OldContent, NewContent: string; // of the whole file
    Places: string;                 // 'line 3' or 'lines 3, 8, ...'
    // The lines that the first match touches, and how many lines take their place.
    FirstLine, LastLine, NewLines: integer;
  end;

// The content of a file to edit; raises an exception when there is none.
function ReadEditedFile(const FileName: string;
  MaxBytes: longint = High(longint) - 1): string;
// Raises an EEditError with the reason when the replacement cannot be done. In a
// Content with CRLF line breaks, those of both texts are taken as CRLF.
function PlanReplacement(const Content: string;
  const Request: TNCReplaceRequest): TNCReplacement;
// The request of a <replaceinfile>: without the line breaks that only put its tags on
// lines of their own.
function TagReplaceRequest(const OldText, NewText: string): TNCReplaceRequest;
// Writes a new file beside Target, gives it the owner and permissions of Target and
// renames it to Target. Where that cannot be, or Target has other hard links, Target
// itself is written. It keeps its content when a step fails.
procedure ReplaceFile(const Target, Content: string);
// The changed lines with one character before each: '-' removed, '+' added, ' ' for
// up to two lines before and behind them. A line with '\' is a note.
function ReplacementDiff(const Replacement: TNCReplacement): string;
// The line that asks for the change, and the one that reports it.
function ReplacementQuestionText(const Replacement: TNCReplacement): string;
function ReplacementOutcomeText(const Replacement: TNCReplacement;
  const FileName: string): string;

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  {$IFDEF WINDOWS}Windows,{$ENDIF}
  Classes, Math, StrUtils, ncfiles, nctext;

const
  csMaxNamedLines = 20; // line numbers in a message
  csLineBreaks = [#13, #10];

type
  TIntegers = array of integer;

function ReadEditedFile(const FileName: string; MaxBytes: longint): string;
{$IFDEF UNIX}
var
  Info: TStat;
{$ENDIF}
begin
  {$IFDEF UNIX}
  // Reading a pipe or a device might not end, and the rename would replace it.
  if (FpStat(FileName, Info) = 0) and not FpS_ISREG(Info.st_mode) then
    raise EEditError.CreateFmt('%s is not a regular file', [FileName]);
  {$ENDIF}
  if not FileExists(FileName) then
    raise EEditError.CreateFmt('there is no file %s', [FileName]);
  Result := ReadTextFile(FileName, MaxBytes);
end;

function LineBreakCount(const S: string): integer;
var
  CharPos: integer;
begin
  Result := 0;
  for CharPos := 1 to Length(S) do
    if S[CharPos] = #10 then Inc(Result);
end;

// Where OldText starts in Content; matches may overlap when AllowsOverlap.
function FindMatches(const OldText, Content: string; AllowsOverlap: boolean): TIntegers;
var
  Position, MatchCount: integer;
begin
  Result := nil;
  MatchCount := 0;
  Position := Pos(OldText, Content);
  while Position > 0 do
  begin
    if MatchCount = Length(Result) then SetLength(Result, 2 * MatchCount + 8);
    Result[MatchCount] := Position;
    Inc(MatchCount);
    if not AllowsOverlap then Inc(Position, Length(OldText) - 1);
    Position := PosEx(OldText, Content, Position + 1);
  end;
  SetLength(Result, MatchCount);
end;

// How many line breaks OldText starts with; 0 when it has nothing else.
function LeadingBreakBytes(const OldText: string): integer;
begin
  Result := 0;
  while (Result < Length(OldText)) and (OldText[Result + 1] in csLineBreaks) do
    Inc(Result);
  if Result = Length(OldText) then Result := 0;
end;

// The line of the character FirstOffset bytes behind each of Matches.
function MatchLines(const Matches: TIntegers; FirstOffset: integer;
  const Content: string): TIntegers;
var
  MatchPos, CharPos, Line: integer;
begin
  SetLength(Result, Length(Matches));
  Line := 1;
  CharPos := 1;
  for MatchPos := 0 to High(Matches) do
  begin
    while CharPos < Matches[MatchPos] + FirstOffset do
    begin
      if Content[CharPos] = #10 then Inc(Line);
      Inc(CharPos);
    end;
    Result[MatchPos] := Line;
  end;
end;

// 'line 3' or 'lines 3, 8, ...'.
function LinesText(const Lines: TIntegers): string;
var
  LinePos: integer;
begin
  Result := IfThen(Length(Lines) = 1, 'line ', 'lines ');
  for LinePos := 0 to High(Lines) do
  begin
    if LinePos > 0 then Result := Result + ', ';
    if LinePos = csMaxNamedLines then exit(Result + '...');
    Result := Result + IntToStr(Lines[LinePos]);
  end;
end;

// Content with NewText in place of the OldLength bytes at each of Matches.
function Replaced(const Content, NewText: string; const Matches: TIntegers;
  OldLength: integer): string;
var
  MatchPos, SourcePos, TargetPos: integer;

  procedure Append(const S: string; Start, ByteCount: integer);
  begin
    if ByteCount > 0 then Move(S[Start], Result[TargetPos], ByteCount);
    Inc(TargetPos, ByteCount);
  end;

begin
  SetLength(Result, Length(Content) + Length(Matches) * (Length(NewText) - OldLength));
  SourcePos := 1;
  TargetPos := 1;
  for MatchPos := 0 to High(Matches) do
  begin
    Append(Content, SourcePos, Matches[MatchPos] - SourcePos);
    Append(NewText, 1, Length(NewText));
    SourcePos := Matches[MatchPos] + OldLength;
  end;
  Append(Content, SourcePos, Length(Content) - SourcePos + 1);
end;

// Every line break of a file with CRLF is a CRLF.
function UsesCRLF(const Content: string): boolean;
var
  Position: integer;
begin
  Position := Pos(#10, Content);
  Result := Position > 0;
  while Result and (Position > 0) do
  begin
    Result := (Position > 1) and (Content[Position - 1] = #13);
    Position := PosEx(#10, Content, Position + 1);
  end;
end;

function WithLF(const S: string): string;
begin
  Result := StringReplace(S, #13#10, #10, [rfReplaceAll]);
end;

function CommonPrefixLength(const First, Second: string): integer;
begin
  Result := 0;
  while (Result < Length(First)) and (Result < Length(Second)) and
    (First[Result + 1] = Second[Result + 1]) do Inc(Result);
end;

// At most MaxLength.
function CommonSuffixLength(const First, Second: string; MaxLength: integer): integer;
begin
  Result := 0;
  while (Result < MaxLength) and
    (First[Length(First) - Result] = Second[Length(Second) - Result]) do Inc(Result);
end;

// Line in quotes with its tabs and hidden characters as escapes; of a long one the
// part around the byte DifferencePos.
function QuotedLine(const Line: string; DifferencePos: integer): string;
const
  csMaxBytes = 120;
  csBytesBefore = 40;
var
  Start, ByteCount: integer;
begin
  Start := 1;
  if (Length(Line) > csMaxBytes) and (DifferencePos > csBytesBefore) then
    Start := DifferencePos - csBytesBefore;
  while (Start > 1) and IsUtf8Continuation(Line[Start]) do Dec(Start);
  ByteCount := Min(csMaxBytes, Length(Line) - Start + 1);
  while (ByteCount > 0) and (Start + ByteCount <= Length(Line)) and
    IsUtf8Continuation(Line[Start + ByteCount]) do Dec(ByteCount);
  Result := VisibleLine(Copy(Line, Start, ByteCount), {MarksUnclear=}true);
  Result := StringReplace(Result, #9, '\t', [rfReplaceAll]);
  Result := '''' + IfThen(Start > 1, '...') + Result +
    IfThen(Start + ByteCount <= Length(Line), '...') + '''';
end;

// Without blanks.
function Squeezed(const Line: string): string;
begin
  Result := StringReplace(Line, #$C2#$A0, '', [rfReplaceAll]);
  Result := DelChars(DelChars(DelChars(Result, ' '), #9), #13);
end;

// Where Content is most like OldText, which does not occur in it, and the first line
// that differs there; '' when nothing is like it. StartLine wins a draw.
function ClosestPlaceText(const Content, OldText: string; StartLine: integer): string;
const
  csMaxSearchedBytes = 16 * 1024 * 1024;
  csMinSimilarity = 50; // percent
var
  FileLines, OldLines, SqueezedFile, SqueezedOld: TStringArray;
  Start, OldPos, Score, BestScore, Best, DifferencePos: integer;
  IsAll, DiffersInBlanks: boolean;

  // The old text may start and end inside a line.
  function IsSameLine(const FileLine, OldLine: string): boolean;
  begin
    if High(OldLines) = 0 then Result := Pos(OldLine, FileLine) > 0
    else if OldPos = 0 then Result := (OldLine = '') or AnsiEndsStr(OldLine, FileLine)
    else if OldPos = High(OldLines) then
      Result := (OldLine = '') or AnsiStartsStr(OldLine, FileLine)
    else Result := FileLine = OldLine;
  end;

  // Finds the line that is most like the first old line with text, OldPos.
  procedure FindSimilarLine();
  var
    LinePos, Prefix, Longest, Shortest, Similarity: integer;
  begin
    OldPos := 0;
    while (OldPos < High(OldLines)) and (SqueezedOld[OldPos] = '') do Inc(OldPos);
    for LinePos := 0 to High(FileLines) do
    begin
      Longest := Max(Length(SqueezedFile[LinePos]), Length(SqueezedOld[OldPos]));
      Shortest := Min(Length(SqueezedFile[LinePos]), Length(SqueezedOld[OldPos]));
      Prefix := CommonPrefixLength(SqueezedFile[LinePos], SqueezedOld[OldPos]);
      Similarity := (Prefix + CommonSuffixLength(SqueezedFile[LinePos],
        SqueezedOld[OldPos], Shortest - Prefix)) * 100 div Longest;
      if (Similarity < csMinSimilarity) or (Similarity < BestScore) or
        ((Similarity = BestScore) and (LinePos + 1 <> StartLine)) then continue;
      BestScore := Similarity;
      Best := LinePos - OldPos;
    end;
  end;

begin
  Result := '';
  if (Length(Content) > csMaxSearchedBytes) or (Squeezed(WithLF(OldText)) = '') then exit;
  FileLines := Content.Split([#10]);
  OldLines := OldText.Split([#10]);
  SetLength(SqueezedFile, Length(FileLines));
  for Start := 0 to High(FileLines) do SqueezedFile[Start] := Squeezed(FileLines[Start]);
  SetLength(SqueezedOld, Length(OldLines));
  for OldPos := 0 to High(OldLines) do SqueezedOld[OldPos] := Squeezed(OldLines[OldPos]);
  Best := 0;
  BestScore := 0;
  DiffersInBlanks := false;
  for Start := 0 to High(FileLines) do
  begin
    Score := 0;
    OldPos := 0;
    while (OldPos <= High(OldLines)) and (Start + OldPos <= High(FileLines)) and
      IsSameLine(SqueezedFile[Start + OldPos], SqueezedOld[OldPos]) do
    begin
      if SqueezedOld[OldPos] <> '' then Inc(Score);
      Inc(OldPos);
    end;
    IsAll := OldPos > High(OldLines);
    if (Score = 0) or (DiffersInBlanks and not IsAll) then continue;
    if (Score > BestScore) or (IsAll and not DiffersInBlanks) or
      ((Score = BestScore) and (Start + 1 = StartLine)) then
    begin
      Best := Start;
      BestScore := Score;
      DiffersInBlanks := IsAll;
    end;
  end;
  if BestScore = 0 then
  begin
    FindSimilarLine();
    if BestScore = 0 then exit;
  end
  else
  begin
    OldPos := 0;
    while (OldPos < High(OldLines)) and (Best + OldPos <= High(FileLines)) and
      IsSameLine(FileLines[Best + OldPos], OldLines[OldPos]) do Inc(OldPos);
  end;
  if Best + OldPos > High(FileLines) then
    exit(Format('. The closest place is at line %d, but the file ends before the old' +
      ' text does', [Best + 1]));
  DifferencePos := CommonPrefixLength(FileLines[Best + OldPos], OldLines[OldPos]) + 1;
  Result := Format('. %s: line %d of the file is %s, line %d of the old text is %s',
    [IfThen(DiffersInBlanks, 'Only blanks differ', 'The closest place'),
    Best + OldPos + 1, QuotedLine(FileLines[Best + OldPos], DifferencePos), OldPos + 1,
    QuotedLine(OldLines[OldPos], DifferencePos)]);
end;

function TagReplaceRequest(const OldText, NewText: string): TNCReplaceRequest;
var
  IsNewOnOwnLines, OldEndsLine, NewEndsLine: boolean;

  // Takes one line break from the start of Text.
  function TakeFirstBreak(var Text: string): boolean;
  begin
    Result := AnsiStartsStr(#10, Text) or AnsiStartsStr(#13#10, Text);
    if Result then Delete(Text, 1, Pos(#10, Text));
  end;

begin
  Result := Default(TNCReplaceRequest);
  Result.OldText := OldText;
  Result.NewText := NewText;
  Result.KeepsLines := true;
  Result.StartsLine := TakeFirstBreak(Result.OldText);
  IsNewOnOwnLines := TakeFirstBreak(Result.NewText);
  OldEndsLine := AnsiEndsStr(#10, Result.OldText);
  NewEndsLine := AnsiEndsStr(#10, Result.NewText);
  // Only one of the texts has its closing tag on a line of its own.
  if Result.StartsLine and OldEndsLine and not NewEndsLine and (Result.NewText <> '') then
    Result.NewText := Result.NewText + #10
  else if IsNewOnOwnLines and NewEndsLine and not OldEndsLine then
    SetLength(Result.NewText, Length(Result.NewText) - 1 -
      Ord(AnsiEndsStr(#13#10, Result.NewText)));
end;

// Whether a line of Content starts at Position; a byte order mark is not part of it.
function IsLineStart(const Content: string; Position: integer): boolean;
const
  csByteOrderMark = #$EF#$BB#$BF;
begin
  Result := (Position = 1) or (Content[Position - 1] = #10) or
    ((Position = 4) and AnsiStartsStr(csByteOrderMark, Content));
end;

function PlanReplacement(const Content: string;
  const Request: TNCReplaceRequest): TNCReplacement;
var
  OldText, NewText, InnerText, Hint: string;
  Searched, AddedBreak: string; // Content, with AddedBreak at its end
  Matches, Lines: TIntegers;
  MatchPos, MatchCount, InnerBreaks, FirstOffset: integer;

  function WithCRLF(const S: string): string;
  begin
    Result := StringReplace(WithLF(S), #10, #13#10, [rfReplaceAll]);
  end;

begin
  OldText := Request.OldText;
  NewText := Request.NewText;
  if OldText = '' then raise EEditError.Create('the old text is empty');
  if UsesCRLF(Content) then
  begin
    OldText := WithCRLF(OldText);
    NewText := WithCRLF(NewText);
  end;
  if OldText = NewText then
    raise EEditError.Create('the old text and the new text are the same');
  AddedBreak := '';
  if Request.KeepsLines and AnsiEndsStr(#10, OldText) then
  begin
    if (NewText <> '') and not AnsiEndsStr(#10, NewText) then
      raise EEditError.Create('the old text ends with a line break and the new text does' +
        ' not, which would join two lines. End both with a line break or neither');
    if (Content <> '') and not AnsiEndsStr(#10, Content) then
      AddedBreak := IfThen(UsesCRLF(Content), #13#10, #10);
  end;
  Searched := Content + AddedBreak;
  InnerText := TrimSet(OldText, csLineBreaks);
  // Without StartsLine, line breaks at the start of the old text end the line before.
  FirstOffset := 0;
  if not Request.StartsLine then FirstOffset := LeadingBreakBytes(OldText);
  Matches := FindMatches(OldText, Searched, not Request.ReplacesAll);
  Hint := '';
  if Request.StartsLine and (Length(Matches) > 0) then
  begin
    MatchCount := 0;
    for MatchPos := 0 to High(Matches) do
      if IsLineStart(Searched, Matches[MatchPos]) then
      begin
        Matches[MatchCount] := Matches[MatchPos];
        Inc(MatchCount);
      end;
    if MatchCount = 0 then Hint := '. It occurs at ' + LinesText(MatchLines(Matches,
      FirstOffset, Searched)) + ', but not from the start of the line: give the whole' +
      ' line with its indentation';
    SetLength(Matches, MatchCount);
  end;
  if Length(Matches) = 0 then
  begin
    if (Hint = '') and (InnerText <> '') and (InnerText <> OldText) then
    begin
      Matches := FindMatches(InnerText, Content, true);
      if Length(Matches) > 0 then
        Hint := '. Without the line breaks at its start and end it occurs at ' +
          LinesText(MatchLines(Matches, 0, Content));
    end;
    if Hint = '' then Hint := ClosestPlaceText(Content, OldText, Request.StartLine);
    raise EEditError.Create('the old text occurs 0 times; the file is unchanged' + Hint);
  end;
  Lines := MatchLines(Matches, FirstOffset, Searched);
  InnerBreaks := Max(0, LineBreakCount(Copy(OldText, FirstOffset + 1, MaxInt)) -
    Ord(AnsiEndsStr(#10, OldText)));
  Hint := Format('the old text starts at %s, not at startline %d', [LinesText(Lines),
    Request.StartLine]);
  MatchCount := 0;
  for MatchPos := 0 to High(Matches) do
  begin
    if (Request.StartLine > 0) and (Lines[MatchPos] <> Request.StartLine) then continue;
    if (Request.EndLine > 0) and (Lines[MatchPos] + InnerBreaks > Request.EndLine) then
    begin
      Hint := Format('the old text at line %d ends at line %d, behind endline %d',
        [Lines[MatchPos], Lines[MatchPos] + InnerBreaks, Request.EndLine]);
      continue;
    end;
    Matches[MatchCount] := Matches[MatchPos];
    Lines[MatchCount] := Lines[MatchPos];
    Inc(MatchCount);
  end;
  if MatchCount = 0 then raise EEditError.Create(Hint + '; the file is unchanged');
  SetLength(Matches, MatchCount);
  SetLength(Lines, MatchCount);
  if (MatchCount > 1) and not Request.ReplacesAll then
    raise EEditError.CreateFmt('the old text occurs %d times, at %s; the file is' +
      ' unchanged. Give a longer old text%s', [MatchCount, LinesText(Lines),
      Request.Advice]);
  if Request.KeepsLines and (NewText = '') and AnsiEndsStr(#10, OldText) and
    not IsLineStart(Searched, Matches[0]) then
    raise EEditError.CreateFmt('the old text starts inside line %d and ends with a line' +
      ' break: without it two lines would be joined. Give the whole line, or leave the' +
      ' line break out', [Lines[0]]);
  if Length(Content) + Int64(MatchCount) * (Length(NewText) - Length(OldText)) >=
    High(longint) then raise EEditError.Create('the new content is too large (2 GB or more)');
  Result.OldContent := Content;
  Result.NewContent := Replaced(Searched, NewText, Matches, Length(OldText));
  if (AddedBreak <> '') and AnsiEndsStr(AddedBreak, Result.NewContent) then
    SetLength(Result.NewContent, Length(Result.NewContent) - Length(AddedBreak));
  Result.Places := LinesText(Lines);
  Result.FirstLine := Lines[0];
  Result.LastLine := Lines[0] + InnerBreaks;
  Result.NewLines := Max(0, InnerBreaks + 1 + LineCount(Result.NewContent) -
    LineCount(Content));
end;

{$IFDEF UNIX}
// Writes Content into the file itself, so that its links and owner stay. When that
// fails, such as on a full disk, the file gets its old content back.
procedure RewriteFile(const Target, Content: string);
var
  OldContent: string;
  Stream: TFileStream;

  procedure WriteWhole(const S: string);
  begin
    Stream.Position := 0;
    if S <> '' then Stream.WriteBuffer(S[1], Length(S));
    Stream.Size := Length(S);
  end;

begin
  OldContent := ReadTextFile(Target);
  Stream := TFileStream.Create(Target, fmOpenWrite or fmShareDenyNone);
  try
    try
      WriteWhole(Content);
    except
      // This writes only where the file had its bytes, which needs no space.
      WriteWhole(OldContent);
      raise;
    end;
  finally
    Stream.Free;
  end;
end;
{$ENDIF}

procedure ReplaceFile(const Target, Content: string);
var
  Temporary: string;
  Handle: THandle;
  Stream: THandleStream;
  IsReplaced: boolean;
  {$IFDEF UNIX}
  Info: TStat;
  {$ENDIF}

  procedure FailWith(const Action, FileName: string);
  begin
    raise EEditError.CreateFmt('cannot %s %s: %s', [Action, FileName,
      SysErrorMessage(GetLastOSError())]);
  end;

begin
  Temporary := ExtractFilePath(Target) + '.ncedit' + IntToStr(GetProcessID());
  {$IFDEF UNIX}
  if FpStat(Target, Info) <> 0 then FailWith('read', Target);
  // A rename would also replace a file that must not be written.
  if FpAccess(Target, W_OK) <> 0 then FailWith('write', Target);
  Handle := feInvalidHandle;
  if Info.st_nlink = 1 then
    Handle := FpOpen(Temporary, O_WRONLY or O_CREAT or O_EXCL, &600);
  if Handle = feInvalidHandle then
  begin
    RewriteFile(Target, Content);
    exit;
  end;
  {$ELSE}
  if FileIsReadOnly(Target) then
    raise EEditError.CreateFmt('cannot write %s: it is read-only', [Target]);
  Handle := FileCreate(Temporary);
  if Handle = feInvalidHandle then FailWith('create', Temporary);
  {$ENDIF}
  IsReplaced := false;
  try
    Stream := THandleStream.Create(Handle);
    try
      if Content <> '' then Stream.WriteBuffer(Content[1], Length(Content));
    finally
      Stream.Free;
      FileClose(Handle);
    end;
    {$IFDEF UNIX}
    // The mode comes last, as chown clears bits.
    IsReplaced := (FpChown(Temporary, Info.st_uid, Info.st_gid) = 0) and
      (FpChmod(Temporary, Info.st_mode and &7777) = 0) and
      (FpRename(Temporary, Target) = 0);
    {$ELSE}
    IsReplaced := MoveFileExW(PWideChar(UnicodeString(Temporary)),
      PWideChar(UnicodeString(Target)), MOVEFILE_REPLACE_EXISTING);
    if not IsReplaced then FailWith('replace', Target);
    {$ENDIF}
  finally
    if not IsReplaced then SysUtils.DeleteFile(Temporary);
  end;
  {$IFDEF UNIX}
  // Only root may give a file away, and a mount point cannot be renamed over.
  if not IsReplaced then RewriteFile(Target, Content);
  {$ENDIF}
end;

// A note with the first line that differs when Removed and Added have the same lines but
// for blanks and hidden characters; else ''.
function BlankDifferenceNote(const Removed, Added: string): string;
const
  csMaxBytes = 100 * 1024;
var
  OldLines, NewLines: TStringArray;
  LinePos, DifferencePos: integer;

  function WithoutBlanks(const S: string): string;
  var
    Position, CharStart: integer;
  begin
    Result := '';
    Position := 1;
    while Position <= Length(S) do
    begin
      CharStart := Position;
      if (NextDisplayEscape(S, Position, {MarksUnclear=}true) = '') and
        not (S[CharStart] in [' ', #9]) then
        Result := Result + Copy(S, CharStart, Position - CharStart);
    end;
  end;

begin
  Result := '';
  if (Length(Removed) > csMaxBytes) or (Length(Added) > csMaxBytes) or
    (WithoutBlanks(Removed) <> WithoutBlanks(Added)) then exit;
  OldLines := Removed.Split([#10]);
  NewLines := Added.Split([#10]);
  for LinePos := 0 to Min(High(OldLines), High(NewLines)) do
  begin
    if OldLines[LinePos] = NewLines[LinePos] then continue;
    DifferencePos := CommonPrefixLength(OldLines[LinePos], NewLines[LinePos]) + 1;
    exit(Format('\ only blanks or hidden characters differ, first %s and %s'#10,
      [QuotedLine(OldLines[LinePos], DifferencePos),
      QuotedLine(NewLines[LinePos], DifferencePos)]));
  end;
end;

// Made of the two contents, so it shows what is written whatever the request was.
function ReplacementDiff(const Replacement: TNCReplacement): string;
const
  csContextLines = 2;
var
  OldContent, NewContent: string;
  ChangeStart, OldEnd, NewEnd, Suffix, Start, LineCnt: integer;
  HasOpenEndChanged: boolean;

  procedure AddLines(const Mark: char; const Text: string);
  var
    LineStart, LineEnd: integer;
  begin
    LineStart := 1;
    while LineStart <= Length(Text) do
    begin
      LineEnd := PosEx(#10, Text, LineStart);
      if LineEnd = 0 then LineEnd := Length(Text) + 1;
      Result := Result + Mark + Copy(Text, LineStart, LineEnd - LineStart) + #10;
      LineStart := LineEnd + 1;
    end;
    if HasOpenEndChanged and (Mark <> ' ') and (Text <> '') and
      not AnsiEndsStr(#10, Text) then
      Result := Result + '\ no line break at the end of the file'#10;
  end;

begin
  Result := '';
  OldContent := Replacement.OldContent;
  NewContent := Replacement.NewContent;
  if UsesCRLF(OldContent) then
  begin
    OldContent := WithLF(OldContent);
    NewContent := WithLF(NewContent);
  end;
  HasOpenEndChanged := AnsiEndsStr(#10, OldContent) <> AnsiEndsStr(#10, NewContent);
  // The whole lines that both contents start with, and those that both end with.
  ChangeStart := CommonPrefixLength(OldContent, NewContent);
  while (ChangeStart > 0) and (OldContent[ChangeStart] <> #10) do Dec(ChangeStart);
  Suffix := CommonSuffixLength(OldContent, NewContent,
    Min(Length(OldContent), Length(NewContent)) - ChangeStart);
  OldEnd := Length(OldContent) - Suffix;
  NewEnd := Length(NewContent) - Suffix;
  if ((OldEnd > 0) and (OldContent[OldEnd] <> #10)) or
    ((NewEnd > 0) and (NewContent[NewEnd] <> #10)) then
  begin
    Start := PosEx(#10, OldContent, OldEnd + 1);
    if Start = 0 then Start := Length(OldContent);
    Inc(NewEnd, Start - OldEnd);
    OldEnd := Start;
  end;
  Start := ChangeStart;
  for LineCnt := 1 to csContextLines do
  begin
    if Start > 0 then Dec(Start);
    while (Start > 0) and (OldContent[Start] <> #10) do Dec(Start);
  end;
  AddLines(' ', Copy(OldContent, Start + 1, ChangeStart - Start));
  AddLines('-', Copy(OldContent, ChangeStart + 1, OldEnd - ChangeStart));
  AddLines('+', Copy(NewContent, ChangeStart + 1, NewEnd - ChangeStart));
  Result := Result + BlankDifferenceNote(Copy(OldContent, ChangeStart + 1,
    OldEnd - ChangeStart), Copy(NewContent, ChangeStart + 1, NewEnd - ChangeStart));
  Start := OldEnd;
  for LineCnt := 1 to csContextLines do
    if Start < Length(OldContent) then
    begin
      Start := PosEx(#10, OldContent, Start + 1);
      if Start = 0 then Start := Length(OldContent);
    end;
  AddLines(' ', Copy(OldContent, OldEnd + 1, Start - OldEnd));
  SetLength(Result, Length(Result) - 1);
end;

function LineRangeText(const Replacement: TNCReplacement): string;
begin
  with Replacement do
    if FirstLine = LastLine then Result := 'line ' + IntToStr(FirstLine)
    else Result := Format('lines %d-%d', [FirstLine, LastLine]);
end;

function ReplacementQuestionText(const Replacement: TNCReplacement): string;
begin
  with Replacement do
  begin
    if NewLines = 0 then Result := 'Deletes ' + LineRangeText(Replacement)
    else Result := 'Replaces ' + LineRangeText(Replacement) + ' with ' +
      LineCountText(NewLines);
    Result := Result + Format(': the file has %s and will have %d',
      [LineCountText(LineCount(OldContent)), LineCount(NewContent)]);
    if UsesCRLF(OldContent) then Result := Result + ', with CRLF line breaks';
  end;
end;

function ReplacementOutcomeText(const Replacement: TNCReplacement;
  const FileName: string): string;
begin
  with Replacement do
  begin
    Result := IfThen(NewLines = 0, 'Deleted ', 'Replaced ') +
      LineRangeText(Replacement) + ' of ''' + FileName + '''';
    if NewLines > 0 then Result := Result + ' with ' + LineCountText(NewLines);
    Result := Result + Format(': it had %s and has %d now.',
      [LineCountText(LineCount(OldContent)), LineCount(NewContent)]);
  end;
end;

end.
