program ncedit;
(*
ncedit: replaces one exact string in a file. A tool program of NeuralCoder.

  ncedit unit1.pas --old-file old.txt --new-file new.txt
  ncedit unit1.pas --old-text "Count: integer" --new-text "Count: Int64"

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

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}
  Classes, SysUtils, StrUtils, ncfiles, ncreplace, nctext, nctesting;

const
  csDescription = 'ncedit: replace a text in a file, for scripts or at every place:' +
    ' ncedit notes.txt --old-text "morning" --new-text "evening" --all';
  csUsage = 'ncedit FILE --old-text TEXT --new-text TEXT [--all]';
  csOptions: array[0..4] of string = ('--old-text', '--new-text', '--old-file',
    '--new-file', '--all');

// Replaces OldText in the file and returns the line that reports it. Raises an
// exception, the file untouched, when it cannot be done.
function EditFile(const FileName, OldText, NewText: string;
  ReplacesAll: boolean): string;
var
  Request: TNCReplaceRequest;
  Replacement: TNCReplacement;
  Content: string;
begin
  Request := Default(TNCReplaceRequest);
  Request.OldText := OldText;
  Request.NewText := NewText;
  Request.ReplacesAll := ReplacesAll;
  Request.Advice := ', or --all';
  Content := ReadEditedFile(FileName);
  try
    Replacement := PlanReplacement(Content, Request);
  except
    on E: EEditError do raise EEditError.Create(FileName + ': ' + E.Message);
  end;
  ReplaceFile(ResolveWriteTarget(FileName, GetCurrentDir()), Replacement.NewContent);
  Result := Format('%s: replaced at %s; the file had %d lines and has %d now',
    [FileName, Replacement.Places, LineCount(Replacement.OldContent),
    LineCount(Replacement.NewContent)]);
end;

procedure PrintUsage();
begin
  WriteLn('Usage: ', csUsage);
  WriteLn('       ncedit FILE --old-file OLDFILE --new-file NEWFILE [--all]');
  WriteLn('Replaces the old text in FILE by the new text. Both are exact: blanks and line');
  WriteLn('breaks count, and nothing in them is special.');
  WriteLn;
  WriteLn('  --old-text TEXT     the old text, for a short one');
  WriteLn('  --new-text TEXT     the new text; "" deletes the old text');
  WriteLn('  --old-file OLDFILE  the old text is the whole content of OLDFILE');
  WriteLn('  --new-file NEWFILE  the new text is the whole content of NEWFILE');
  WriteLn('  --all               replaces every occurrence');
  WriteLn('  --describe          one line about this program');
  WriteLn('  --help              this text');
  WriteLn('  --selftest          checks this program in a temporary folder');
  WriteLn;
  WriteLn('Without --all the old text has to occur exactly once; otherwise FILE stays as');
  WriteLn('it is and the exit code is 1. In a FILE with CRLF line breaks, the line breaks');
  WriteLn('of both texts are taken as CRLF.');
end;

// Does what the command line says; returns the line that reports it.
function EditByArguments(const Arguments: TStringArray): string;
var
  ArgPos: integer;
  Flag, FileName, OldText, NewText: string;
  HasFile, HasOld, HasNew, ReplacesAll: boolean;

  procedure TakeText(var Text: string; var HasText: boolean; IsFile: boolean);
  begin
    if ArgPos >= High(Arguments) then raise EEditError.Create(Flag +
      ' needs a value. Usage: ' + csUsage);
    if HasText then raise EEditError.Create(Flag + ': this text was already given');
    Inc(ArgPos);
    if IsFile then Text := ReadTextFile(Arguments[ArgPos])
    else Text := Arguments[ArgPos];
    HasText := true;
  end;

begin
  FileName := '';
  OldText := '';
  NewText := '';
  HasFile := false;
  HasOld := false;
  HasNew := false;
  ReplacesAll := false;
  ArgPos := 0;
  while ArgPos <= High(Arguments) do
  begin
    Flag := Arguments[ArgPos];
    if (Flag = '--old-file') or (Flag = '--old-text') then
      TakeText(OldText, HasOld, Flag = '--old-file')
    else if (Flag = '--new-file') or (Flag = '--new-text') then
      TakeText(NewText, HasNew, Flag = '--new-file')
    else if Flag = '--all' then ReplacesAll := true
    else if AnsiStartsStr('-', Flag) then
      raise EEditError.Create(UnknownOptionText(Flag, csOptions, csUsage))
    else if HasFile then
      raise EEditError.Create('more than one file: ' + Flag + '. Usage: ' + csUsage)
    else
    begin
      FileName := Flag;
      HasFile := true;
    end;
    Inc(ArgPos);
  end;
  if not (HasFile and HasOld and HasNew) then
    raise EEditError.Create('needs a file, an old text and a new text. Usage: ' +
      csUsage);
  Result := EditFile(FileName, OldText, NewText, ReplacesAll);
end;

procedure TestEdits(const Folder: string);
var
  FileName: string;

  // The report of an edit of Content, or the message of its failure.
  function Edited(const Content, OldText, NewText: string;
    ReplacesAll: boolean = false): string;
  begin
    WriteTextFile(FileName, Content, false);
    try
      Result := EditFile(FileName, OldText, NewText, ReplacesAll);
    except
      on E: Exception do Result := 'Failed: ' + E.Message;
    end;
  end;

  procedure CheckEdit(const Content, OldText, NewText, Expected, Name: string;
    ReplacesAll: boolean = false);
  var
    Report: string;
  begin
    Report := Edited(Content, OldText, NewText, ReplacesAll);
    Check((Pos('Failed', Report) = 0) and (FileText(FileName) = Expected),
      Name + ': ' + Report);
  end;

  procedure CheckFailure(const Content, OldText, NewText, Reason: string);
  var
    Report: string;
  begin
    Report := Edited(Content, OldText, NewText);
    Check((Pos('Failed', Report) = 1) and (Pos(Reason, Report) > 0) and
      (FileText(FileName) = Content), 'failure: ' + Reason + ': ' + Report);
  end;

  // The report of a command line, or the message of its failure.
  function Answer(const Arguments: array of string): string;
  var
    ArgumentList: TStringArray;
    ArgPos: integer;
  begin
    SetLength(ArgumentList, Length(Arguments));
    for ArgPos := 0 to High(Arguments) do ArgumentList[ArgPos] := Arguments[ArgPos];
    try
      Result := EditByArguments(ArgumentList);
    except
      on E: Exception do Result := E.Message;
    end;
  end;

var
  Entry: TSearchRec;
  {$IFDEF UNIX}
  Info: TStat;
  Pipe: TFilDes;
  Report: string;
  Large: TFileStream;
  {$ENDIF}
begin
  FileName := Folder + 'a.txt';
  Check(Edited('a'#10'b'#10'c'#10, 'b'#10, 'x'#10'y'#10) = FileName +
    ': replaced at line 2; the file had 3 lines and has 4 now', 'report');
  Check(FileText(FileName) = 'a'#10'x'#10'y'#10'c'#10, 'several lines');
  CheckEdit('a$1\'#0#255'b', '$1\'#0, '%s&', 'a%s&'#255'b', 'any bytes');
  CheckEdit('abc', 'b', '', 'ac', 'deletion');
  CheckEdit('b a b', 'b', 'bb', 'bb a bb', 'all', true);
  CheckEdit('aaaaa', 'aa', 'b', 'bba', 'all, overlapping', true);
  CheckEdit('a'#13#10'b'#13#10, 'a'#10'b', 'x'#10'y'#13#10'z',
    'x'#13#10'y'#13#10'z'#13#10, 'CRLF is kept');
  CheckEdit('a'#13#10'b'#10'c'#10, 'b'#10, 'x'#10, 'a'#13#10'x'#10'c'#10,
    'mixed line breaks');
  CheckFailure('abc', 'x', 'y', 'occurs 0 times');
  CheckFailure('a b'#10'c', 'b'#10#10, 'y', 'Without the line breaks');
  CheckFailure('a b'#10'c', #10'a b'#10, 'y', 'Without the line breaks');
  CheckFailure('b'#10'a'#10'b b', 'b', 'y', FileName + ': the old text occurs 3 times,' +
    ' at lines 1, 3, 3; the file is unchanged. Give a longer old text, or --all');
  CheckFailure('x'#10#9'begin'#10'  a := 1;'#10, '  begin'#10'  a := 1;', 'y',
    'Only blanks differ: line 2 of the file is ''\tbegin'', line 1 of the old text is' +
    ' ''  begin''');
  CheckFailure('begin'#10'  a := 1;'#10'  b := 2;'#10'end'#10, 'begin'#10'  a := 1;'#10 +
    '  b := 3;'#10, 'y', 'The closest place: line 3 of the file is ''  b := 2;'',' +
    ' line 3 of the old text is ''  b := 3;''');
  CheckFailure('one'#10'  Count: integer;'#10, 'Count: Integer;', 'y',
    'line 2 of the file is ''  Count: integer;''');
  CheckFailure('a'#10'b'#10, 'b'#10'c'#10'd', 'y', 'line 3 of the file is ''''');
  CheckFailure('a'#10'b', 'a'#10'b'#10'c', 'y', 'closest place is at line 1, but the file' +
    ' ends');
  CheckFailure('a'#13#10'b'#10, 'a'#10'b', 'y', 'line 1 of the file is ''a\x0d''');
  CheckFailure('abc', 'xyz', 'y', 'occurs 0 times; the file is unchanged');
  CheckFailure('aaa', 'aa', 'b', 'occurs 2 times');
  CheckFailure('abc', '', 'y', 'is empty');
  CheckFailure('abc', 'b', 'b', 'are the same');
  WriteTextFile(FileName, 'good morning', false);
  Check(Answer([FileName, '--old', 'morning', '--new', 'evening']) = 'unknown option' +
    ' --old; did you mean --old-text or --old-file? Usage: ' + csUsage,
    '--old is refused with a hint: ' + Answer([FileName, '--old', 'morning']));
  Check(Pos('did you mean --new-text?', Answer([FileName, '--new-txet', 'x'])) > 0,
    'a typing error in an option');
  Check(Pos('--old-text with its value as the next argument', Answer([FileName,
    '--old-text=morning'])) > 0, 'a value behind =');
  Check(Answer([FileName, '-x']) = 'unknown option -x. Usage: ' + csUsage,
    'an option like no other');
  Check(FileText(FileName) = 'good morning', 'a refused command line changes nothing');
  Check(Pos('replaced at line 1', Answer([FileName, '--old-text', 'morning',
    '--new-text', 'evening'])) > 0, 'the texts as arguments');
  WriteTextFile(Folder + 'old', 'evening', false);
  WriteTextFile(Folder + 'new', 'night', false);
  Answer([FileName, '--old-file', Folder + 'old', '--new-file', Folder + 'new']);
  Check(FileText(FileName) = 'good night', 'the texts as files');
  {$IFDEF UNIX}
  WriteTextFile(FileName, 'abc', false);
  FpChmod(FileName, &751);
  FpSymlink('a.txt', PChar(Folder + 'link'));
  EditFile(Folder + 'link', 'b', 'x', false);
  Check((FpStat(FileName, Info) = 0) and (Info.st_mode and &7777 = &751) and
    (FileText(FileName) = 'axc') and (FpReadLink(Folder + 'link') = 'a.txt'),
    'permissions and a symbolic link are kept');
  FpMkfifo(PChar(Folder + 'pipe'), &600);
  try
    Report := EditFile(Folder + 'pipe', 'b', 'x', false);
  except
    on E: Exception do Report := E.Message;
  end;
  Check(Pos('not a regular file', Report) > 0, 'a pipe is not edited: ' + Report);
  // A text of a here-document may arrive through a pipe.
  if FpPipe(Pipe) = 0 then
  begin
    FpWrite(Pipe[1], 'new'#10, 4);
    FpClose(Pipe[1]);
    Report := ReadTextFile('/dev/fd/' + IntToStr(Pipe[0]));
    FpClose(Pipe[0]);
  end;
  Check(Report = 'new'#10, 'a text from a pipe: ' + Report);
  Large := TFileStream.Create(FileName, fmOpenWrite);
  Large.Size := Int64(5) shl 30; // sparse
  Large.Free;
  try
    Report := EditFile(FileName, 'b', 'x', false);
  except
    on E: Exception do Report := E.Message;
  end;
  Check(Pos('too large', Report) > 0, 'a file beyond the size limit: ' + Report);
  {$ENDIF}
  SysUtils.DeleteFile(FileName);
  SysUtils.DeleteFile(Folder + 'link');
  Check(FindFirst(Folder + '.ncedit*', faAnyFile, Entry) <> 0, 'no temporary file is left');
  SysUtils.FindClose(Entry);
end;

var
  Arguments: TStringArray;
  ArgPos: integer;
begin
  SetLength(Arguments, ParamCount);
  for ArgPos := 1 to ParamCount do Arguments[ArgPos - 1] := ParamStr(ArgPos);
  if ParamStr(1) = '--describe' then WriteLn(csDescription)
  else if (ParamStr(1) = '--help') or (ParamStr(1) = '-h') then PrintUsage()
  else if ParamStr(1) = '--selftest' then
  begin
    TestInTemporaryFolder(@TestEdits);
    if not ChecksPassed() then Halt(1);
  end
  else
  try
    WriteLn(EditByArguments(Arguments));
  except
    on E: Exception do
    begin
      WriteLn(StdErr, 'ncedit: ', E.Message);
      Halt(1);
    end;
  end;
end.
