unit nctags;

(*
nctags: reads the <runcode> and <final_answer> tags of a model reply.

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
  csRunCodeOpen = '<runcode>';
  csRunCodeClose = '</runcode>';
  csFinalAnswerOpen = '<final_answer>';
  csFinalAnswerClose = '</final_answer>';
  csReasoningOpen = '<think>';
  csReasoningClose = '</think>';

type
  TNCReplyKind = (
    nrkNoTag,       // no opening tag, or an empty <runcode>
    nrkRunCode,     // Body holds the shell commands
    nrkCutRunCode,  // <runcode> whose commands are incomplete: not to be run
    nrkFinalAnswer  // Body holds the answer
  );

  TNCParsedReply = record
    Kind: TNCReplyKind;
    Body: string;
    HasClosingTag: boolean;
  end;

// Where the text after a leading <think> section starts: 1 without such a
// section, 0 while the section is still open.
function AnswerStart(const Reply: string): integer;
// The first opening tag of the reply decides its kind. A missing </runcode> is
// accepted (backends may drop the stop string) unless CutAtTokenLimit.
function ParseReply(const Reply: string; CutAtTokenLimit: boolean): TNCParsedReply;

implementation

uses
  SysUtils, StrUtils;

function AnswerStart(const Reply: string): integer;
begin
  if not AnsiStartsStr(csReasoningOpen, TrimLeft(Reply)) then exit(1);
  Result := Pos(csReasoningClose, Reply);
  if Result > 0 then Inc(Result, Length(csReasoningClose));
end;

// The first Tag at or after FromPos that is not quoted in backticks, else 0.
function FindOpeningTag(const Tag, Reply: string; FromPos: integer): integer;
begin
  Result := PosEx(Tag, Reply, FromPos);
  while (Result > 1) and (Reply[Result - 1] = '`') and
    (Copy(Reply, Result + Length(Tag), 1) = '`') do
    Result := PosEx(Tag, Reply, Result + Length(Tag));
end;

function ParseReply(const Reply: string; CutAtTokenLimit: boolean): TNCParsedReply;
var
  SearchFrom, RunCodePos, FinalAnswerPos, BodyStart, ClosePos: integer;

  procedure TakeBody(TagPos: integer; const OpenTag, CloseTag: string);
  begin
    BodyStart := TagPos + Length(OpenTag);
    ClosePos := PosEx(CloseTag, Reply, BodyStart);
    Result.HasClosingTag := ClosePos > 0;
    if ClosePos = 0 then ClosePos := Length(Reply) + 1;
    Result.Body := Trim(Copy(Reply, BodyStart, ClosePos - BodyStart));
  end;

begin
  Result.Kind := nrkNoTag;
  Result.Body := '';
  Result.HasClosingTag := false;
  SearchFrom := AnswerStart(Reply);
  if SearchFrom = 0 then exit;
  RunCodePos := FindOpeningTag(csRunCodeOpen, Reply, SearchFrom);
  FinalAnswerPos := FindOpeningTag(csFinalAnswerOpen, Reply, SearchFrom);
  if (FinalAnswerPos > 0) and
    ((RunCodePos = 0) or (FinalAnswerPos < RunCodePos)) then
  begin
    TakeBody(FinalAnswerPos, csFinalAnswerOpen, csFinalAnswerClose);
    Result.Kind := nrkFinalAnswer;
  end
  else if RunCodePos > 0 then
  begin
    TakeBody(RunCodePos, csRunCodeOpen, csRunCodeClose);
    // A </final_answer> inside the commands also stops the generation.
    if not Result.HasClosingTag and (CutAtTokenLimit or
      AnsiEndsStr(csFinalAnswerClose, Result.Body)) then
      Result.Kind := nrkCutRunCode
    else if Result.Body <> '' then Result.Kind := nrkRunCode;
  end;
end;

end.
