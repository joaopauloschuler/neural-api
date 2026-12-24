unit nctags;

(*
nctags: reads the tags of a model reply: <runcode>, <final_answer>,
<savetofile>, <appendtofile> and <replaceinfile>.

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
  TNCTagKind = (ntkRunCode, ntkFinalAnswer, ntkSaveToFile, ntkAppendToFile,
    ntkReplaceInFile);
  TNCFileTagKind = ntkSaveToFile..ntkReplaceInFile;

const
  csTagNames: array[TNCTagKind] of string =
    ('runcode', 'final_answer', 'savetofile', 'appendtofile', 'replaceinfile');

type
  TNCOpeningTagState = (
    otsNone,
    otsWhole,
    otsCut    // the text ends where an opening tag may still continue
  );

  TNCOpeningTag = record
    Kind: TNCTagKind;
    TagStart, BodyStart: integer;
    FileName: string;  // '' when a file tag has no filename or another wrong attribute
    StartLine, EndLine: integer; // of <replaceinfile>, 0 when not given
    MayBeMention: boolean; // a file tag without attributes, inside a line
  end;

  // Why the content of a file tag may go on behind its first closing tag, which then was
  // a part of the content.
  TNCFileDoubt = (
    nfdNone,
    nfdTexts,           // a <replaceinfile> does not hold just its two texts
    nfdClosingTag,      // a closing tag of a file tag is left over
    nfdTextBehindBlock, // the reply goes on behind its block
    nfdCut              // the rest of the reply is missing
  );

  TNCFileTag = record
    Kind: TNCFileTagKind;
    FileName: string;  // as in TNCOpeningTag, like the next two
    StartLine, EndLine: integer;
    Content: string;   // exactly the text between the tags
    HasClosingTag: boolean;
    Doubt: TNCFileDoubt; // the same in all file tags of a reply
  end;
  TNCFileTags = array of TNCFileTag;

  TNCReplyKind = (
    nrkNoTag,       // neither commands nor an answer, or an empty <runcode>
    nrkRunCode,     // Body holds the shell commands
    nrkCutRunCode,  // <runcode> whose commands are incomplete: not to be run
    nrkFinalAnswer  // Body holds the answer
  );

  TNCParsedReply = record
    Kind: TNCReplyKind;
    Body: string;
    HasClosingTag: boolean;
    Files: TNCFileTags;  // the file tags before the block, in reply order
    Prose: string;       // the text before the block, without reasoning and file tags
  end;

// Where the text after a leading <think> section starts: 1 without such a
// section, 0 while the section is still open.
function AnswerStart(const Reply: string): integer;
// The first opening tag at or after FromPos that is not quoted in backticks.
// otsCut is only returned when MayContinue: more text may follow Reply.
function NextOpeningTag(const Reply: string; FromPos: integer;
  MayContinue: boolean; out Tag: TNCOpeningTag): TNCOpeningTagState;
function ClosingTag(Kind: TNCTagKind): string;
// 0 when there is none. The names of the file tags match in any case.
function FindClosingTag(Kind: TNCTagKind; const Reply: string;
  FromPos: integer): integer;
// The two texts in the Content of a <replaceinfile>, exactly as between their tags.
// Each ends at its first closing tag. False when anything but blanks is beside them.
function ReadReplacedTexts(const Content: string; out OldText, NewText: string): boolean;
// The first <runcode> or <final_answer> outside the file tags decides the kind.
// Text inside a tag, or after an unclosed file tag, is never read as tags.
// A model that means a closing tag as text of a file still writes the real one behind it.
// So whatever shows that the first one may not be the end puts a Doubt on all Files, and
// there is no block: nothing of such a reply may be written or run.
function ParseReply(const Reply: string; CutAtTokenLimit: boolean): TNCParsedReply;
// The next <Name> or <Name Arguments> at the start of a line of Prose, from FromPos
// on, which moves behind it. False when there is none.
function NextOtherTag(const Prose: string; var FromPos: integer;
  out Name, Arguments: string): boolean;

implementation

uses
  SysUtils, StrUtils;

const
  csBlanks = [' ', #9, #10, #13];

function AnswerStart(const Reply: string): integer;
begin
  if not AnsiStartsStr(csReasoningOpen, TrimLeft(Reply)) then exit(1);
  Result := Pos(csReasoningClose, Reply);
  if Result > 0 then Inc(Result, Length(csReasoningClose));
end;

// Whether only blanks separate Position from the start of its line or from the
// > of another tag.
function StartsLine(const Reply: string; Position: integer): boolean;
begin
  Dec(Position);
  while (Position > 0) and (Reply[Position] in [' ', #9]) do Dec(Position);
  Result := (Position <= 0) or (Reply[Position] in [#10, #13, '>']);
end;

// Reads what follows the name of a file tag, from Position on.
function ReadFileAttributes(const Reply: string; Position: integer;
  MayContinue: boolean; var Tag: TNCOpeningTag): TNCOpeningTagState;
var
  AttributesEnd: integer; // behind the last valid attribute
  Value: string;
  IsCut: boolean;         // the text ends inside a value

  procedure SkipBlanks();
  begin
    while (Position <= Length(Reply)) and (Reply[Position] in csBlanks) do
      Inc(Position);
  end;

  function Take(const Expected: string): boolean;
  begin
    Result := SameText(Copy(Reply, Position, Length(Expected)), Expected);
    if Result then Inc(Position, Length(Expected));
  end;

  // Takes Name="..." with either quote, on one line, into Value.
  function TakeAttribute(const Name: string): boolean;
  var
    ValueStart: integer;
    Quote: char;
  begin
    Result := false;
    if not Take(Name) then exit;
    SkipBlanks();
    if not Take('=') then exit;
    SkipBlanks();
    if (Position > Length(Reply)) or not (Reply[Position] in ['"', '''']) then exit;
    Quote := Reply[Position];
    Inc(Position);
    ValueStart := Position;
    while (Position <= Length(Reply)) and (Reply[Position] <> Quote) and
      (Reply[Position] >= ' ') do Inc(Position);
    IsCut := Position > Length(Reply);
    Value := Copy(Reply, ValueStart, Position - ValueStart);
    Result := Take(Quote);
  end;

  function TakeLineNumber(const Name: string; var Line: integer): boolean;
  begin
    Result := (Tag.Kind = ntkReplaceInFile) and TakeAttribute(Name) and
      TryStrToInt(Value, Line) and (Line > 0);
  end;

begin
  if Take('>') then
  begin
    // At the start of a line it is a file without its filename: were it taken
    // as a mention, a <runcode> in the text of that file would run.
    Tag.MayBeMention := not StartsLine(Reply, Tag.TagStart);
    Tag.BodyStart := Position;
    exit(otsWhole);
  end;
  if not (Reply[Position] in csBlanks) then exit(otsNone);
  IsCut := false;
  repeat
    SkipBlanks();
    AttributesEnd := Position;
    if (Tag.FileName <> '') and Take('>') then
    begin
      Tag.BodyStart := Position;
      exit(otsWhole);
    end;
    if TakeAttribute('filename') then Tag.FileName := Value
    else if not TakeLineNumber('startline', Tag.StartLine) and
      not TakeLineNumber('endline', Tag.EndLine) then break;
  until false;
  if IsCut and MayContinue then exit(otsCut);
  // Not a valid attribute; it is still an opening tag when a > ends it.
  Tag.FileName := '';
  Position := AttributesEnd;
  while (Position <= Length(Reply)) and not (Reply[Position] in ['<', '>']) do
    Inc(Position);
  Tag.BodyStart := Position + 1;
  if Position > Length(Reply) then Result := otsCut
  else if Reply[Position] = '>' then Result := otsWhole
  else Result := otsNone;
end;

// Reads the opening tag whose < is at TagStart.
function ReadOpeningTag(const Reply: string; TagStart: integer;
  MayContinue: boolean; out Tag: TNCOpeningTag): TNCOpeningTagState;
var
  Kind: TNCTagKind;
  WholeTag, Candidate: string;
begin
  Result := otsNone;
  Tag.TagStart := TagStart;
  Tag.FileName := '';
  Tag.StartLine := 0;
  Tag.EndLine := 0;
  Tag.MayBeMention := false;
  for Kind := Low(TNCTagKind) to High(TNCTagKind) do
  begin
    Tag.Kind := Kind;
    WholeTag := '<' + csTagNames[Kind] + '>';
    Candidate := Copy(Reply, TagStart, Length(WholeTag));
    if Kind in [Low(TNCFileTagKind)..High(TNCFileTagKind)] then
      Candidate := LowerCase(Candidate);
    Tag.BodyStart := TagStart + Length(WholeTag);
    if (Length(Candidate) < Length(WholeTag)) and
      AnsiStartsStr(Candidate, WholeTag) then exit(otsCut);
    if Kind in [Low(TNCFileTagKind)..High(TNCFileTagKind)] then
    begin
      if AnsiStartsStr('<' + csTagNames[Kind], Candidate) then
        exit(ReadFileAttributes(Reply, Tag.BodyStart - 1, MayContinue, Tag));
    end
    else if Candidate = WholeTag then exit(otsWhole);
  end;
end;

function NextOpeningTag(const Reply: string; FromPos: integer;
  MayContinue: boolean; out Tag: TNCOpeningTag): TNCOpeningTagState;
var
  TagStart: integer;
begin
  TagStart := PosEx('<', Reply, FromPos);
  while TagStart > 0 do
  begin
    Result := ReadOpeningTag(Reply, TagStart, MayContinue, Tag);
    if (Result = otsWhole) and (TagStart > 1) and (Reply[TagStart - 1] = '`') then
    begin
      if Copy(Reply, Tag.BodyStart, 1) = '`' then Result := otsNone
      else if MayContinue and (Tag.BodyStart > Length(Reply)) then Result := otsCut;
    end;
    if (Result = otsWhole) or ((Result = otsCut) and MayContinue) then exit;
    TagStart := PosEx('<', Reply, TagStart + 1);
  end;
  Result := otsNone;
end;

function ClosingTag(Kind: TNCTagKind): string;
begin
  Result := '</' + csTagNames[Kind] + '>';
end;

function FindClosingTag(Kind: TNCTagKind; const Reply: string;
  FromPos: integer): integer;
var
  CloseTag: string;
begin
  CloseTag := ClosingTag(Kind);
  if not (Kind in [Low(TNCFileTagKind)..High(TNCFileTagKind)]) then
    exit(PosEx(CloseTag, Reply, FromPos));
  Result := PosEx('</', Reply, FromPos);
  while (Result > 0) and
    not SameText(Copy(Reply, Result, Length(CloseTag)), CloseTag) do
    Result := PosEx('</', Reply, Result + 1);
end;

function ReadReplacedTexts(const Content: string; out OldText, NewText: string): boolean;
var
  Position: integer;

  // Takes the text between the tags of Name, at Position but for blanks.
  function TakeText(const Name: string; out Text: string): boolean;
  var
    OpenTag, CloseTag: string;
    ClosePos: integer;
  begin
    OpenTag := '<' + Name + '>';
    CloseTag := '</' + Name + '>';
    Text := '';
    while (Position <= Length(Content)) and (Content[Position] in csBlanks) do
      Inc(Position);
    if Copy(Content, Position, Length(OpenTag)) <> OpenTag then exit(false);
    Inc(Position, Length(OpenTag));
    ClosePos := PosEx(CloseTag, Content, Position);
    if ClosePos = 0 then exit(false);
    Text := Copy(Content, Position, ClosePos - Position);
    Position := ClosePos + Length(CloseTag);
    Result := true;
  end;

begin
  Position := 1;
  NewText := '';
  Result := TakeText('old', OldText) and TakeText('new', NewText) and
    (Trim(Copy(Content, Position, MaxInt)) = '');
end;

// Whether Text holds CloseTag, in any case, other than as `CloseTag`. A backtick on one
// side is not enough: it may be the last character of the file.
function HoldsClosingTag(const Text, CloseTag: string): boolean;
var
  LowerText: string;
  ClosePos: integer;
begin
  LowerText := LowerCase(Text);
  ClosePos := Pos(CloseTag, LowerText);
  while ClosePos > 0 do
  begin
    if (ClosePos = 1) or (Text[ClosePos - 1] <> '`') or
      (Copy(Text, ClosePos + Length(CloseTag), 1) <> '`') then exit(true);
    ClosePos := PosEx(CloseTag, LowerText, ClosePos + 1);
  end;
  Result := false;
end;

function ParseReply(const Reply: string; CutAtTokenLimit: boolean): TNCParsedReply;
var
  Position, ClosePos: integer;
  Tag, Mention: TNCOpeningTag;
  TagBody, Prose: string;
  IsClosed, HasMention: boolean;
  SeenKinds: set of TNCTagKind; // of the file tags so far

  // <savetofile> and <savetofile></savetofile> name the tag in a sentence.
  function IsMention(): boolean;
  begin
    Result := Tag.MayBeMention and (not IsClosed or (Trim(TagBody) = '') or
      (Pos('<' + csTagNames[Tag.Kind], LowerCase(TagBody)) > 0));
  end;

  procedure AddFile();
  begin
    SetLength(Result.Files, Length(Result.Files) + 1);
    with Result.Files[High(Result.Files)] do
    begin
      Kind := Tag.Kind;
      FileName := Tag.FileName;
      StartLine := Tag.StartLine;
      EndLine := Tag.EndLine;
      Content := TagBody;
      HasClosingTag := IsClosed;
      Doubt := nfdNone;
    end;
  end;

  // Whether the end of a file tag before Text is left over in Text.
  function HoldsFileEnd(const Text: string; IsFileContent: boolean): boolean;
  var
    Kind: TNCTagKind;
  begin
    for Kind in SeenKinds do
      if HoldsClosingTag(Text, ClosingTag(Kind)) then exit(true);
    // Another <replaceinfile> has its own texts.
    Result := not IsFileContent and (ntkReplaceInFile in SeenKinds) and
      (HoldsClosingTag(Text, '</old>') or HoldsClosingTag(Text, '</new>'));
  end;

  // Whether the <replaceinfile> in TagBody holds anything but two texts without its
  // own tags. Without any text it only fails: there is none that could hold tags.
  function HasUnclearTexts(): boolean;
  var
    OldText, NewText: string;
  begin
    Result := (Trim(TagBody) <> '') and
      (not ReadReplacedTexts(TagBody, OldText, NewText) or (Pos('</old>', NewText) > 0)
      or (Pos('<' + csTagNames[ntkReplaceInFile], LowerCase(TagBody)) > 0));
  end;

  procedure SetDoubt(Doubt: TNCFileDoubt);
  var
    FilePos: integer;
  begin
    if Result.Files = nil then
    begin
      // The mention was a file without its filename.
      Tag := Mention;
      TagBody := '';
      AddFile();
    end;
    for FilePos := 0 to High(Result.Files) do Result.Files[FilePos].Doubt := Doubt;
    Result.Kind := nrkNoTag;
    Result.Body := '';
  end;

  procedure TakeBlock();
  begin
    Result.Body := Trim(TagBody);
    Result.HasClosingTag := IsClosed;
    if Tag.Kind = ntkFinalAnswer then Result.Kind := nrkFinalAnswer
    // Backends may drop the stop string, so a missing </runcode> is accepted;
    // a </final_answer> inside the commands also stops the generation.
    else if not IsClosed and (CutAtTokenLimit or
      (Pos(csFinalAnswerClose, Result.Body) > 0)) then
      Result.Kind := nrkCutRunCode
    else if Result.Body <> '' then Result.Kind := nrkRunCode;
    if (SeenKinds = []) and not HasMention then exit;
    // Only the ``` of a Markdown fence may follow the block.
    if HoldsFileEnd(TagBody, {IsFileContent=}false) then SetDoubt(nfdClosingTag)
    else if TrimSet(Copy(Reply, ClosePos + Length(ClosingTag(Tag.Kind)), MaxInt),
      csBlanks + ['`']) <> '' then SetDoubt(nfdTextBehindBlock)
    else if CutAtTokenLimit and (SeenKinds <> []) then SetDoubt(nfdCut);
  end;

begin
  Result.Kind := nrkNoTag;
  Result.Body := '';
  Result.HasClosingTag := false;
  Result.Files := nil;
  Result.Prose := '';
  SeenKinds := [];
  HasMention := false;
  Position := AnswerStart(Reply);
  if Position = 0 then exit;
  while NextOpeningTag(Reply, Position, {MayContinue=}false, Tag) = otsWhole do
  begin
    ClosePos := FindClosingTag(Tag.Kind, Reply, Tag.BodyStart);
    IsClosed := ClosePos > 0;
    if not IsClosed then ClosePos := Length(Reply) + 1;
    TagBody := Copy(Reply, Tag.BodyStart, ClosePos - Tag.BodyStart);
    Prose := Copy(Reply, Position, Tag.TagStart - Position);
    Result.Prose := Result.Prose + Prose;
    if HoldsFileEnd(Prose, {IsFileContent=}false) then
    begin
      SetDoubt(nfdClosingTag);
      exit;
    end;
    if Tag.Kind in [ntkRunCode, ntkFinalAnswer] then
    begin
      TakeBlock();
      exit;
    end;
    if IsMention() then
    begin
      HasMention := true;
      Mention := Tag;
      Position := Tag.BodyStart;
      continue;
    end;
    AddFile();
    if HoldsFileEnd(TagBody, {IsFileContent=}true) then SetDoubt(nfdClosingTag)
    else if IsClosed and (Tag.Kind = ntkReplaceInFile) and HasUnclearTexts() then
      SetDoubt(nfdTexts);
    if not IsClosed or (Result.Files[0].Doubt <> nfdNone) then exit;
    Include(SeenKinds, Tag.Kind);
    Position := ClosePos + Length(ClosingTag(Tag.Kind));
  end;
  Prose := Copy(Reply, Position, MaxInt);
  Result.Prose := Result.Prose + Prose;
  if HoldsFileEnd(Prose, {IsFileContent=}false) then SetDoubt(nfdClosingTag)
  else if CutAtTokenLimit and (SeenKinds <> []) and (Trim(Prose) <> '') then
    SetDoubt(nfdCut);
end;

function NextOtherTag(const Prose: string; var FromPos: integer;
  out Name, Arguments: string): boolean;
const
  csNameCharacters = ['A'..'Z', 'a'..'z', '0'..'9', '_', '-', '.', '+'];
var
  TagStart, NameEnd, TagEnd: integer;
begin
  Result := false;
  repeat
    TagStart := PosEx('<', Prose, FromPos);
    if TagStart = 0 then exit;
    FromPos := TagStart + 1;
    if not StartsLine(Prose, TagStart) then continue;
    NameEnd := FromPos;
    while (NameEnd <= Length(Prose)) and (Prose[NameEnd] in csNameCharacters) do
      Inc(NameEnd);
    TagEnd := PosEx('>', Prose, NameEnd);
    if (NameEnd = FromPos) or (TagEnd = 0) or
      not (Prose[NameEnd] in csBlanks + ['>']) then continue;
    Name := Copy(Prose, FromPos, NameEnd - FromPos);
    Arguments := Trim(Copy(Prose, NameEnd, TagEnd - NameEnd));
    FromPos := TagEnd + 1;
    exit(true);
  until false;
end;

end.
