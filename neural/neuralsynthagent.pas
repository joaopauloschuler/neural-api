(*
neuralsynthagent
Copyright (C) 2026 Joao Paulo Schwarz Schuler

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*)

// "Ask an agent" of the Synth studio, the part without a model provider
// (studio_app/agent.py): the hand-off of a version (its score, the open listening
// notes placed in it, its kept check, the change from its parent, the instruction
// and the reply format) and the prompt to copy; an assistant's reply read as data
// (the score or a list of edit operations from its code block, one line per note,
// a summary) and turned into the text of a proposal, or refused with the original's
// sentences. Nothing here starts a program or opens a connection: the web UI server
// and `Synth propose` share it. The unified diff is Python's difflib, ported.
// Ported from the MIT-licensed schu-video-generator by the same authors.
// Coded by Claude (AI).
unit neuralsynthagent;

{$include neuralnetwork.inc}

interface

uses
  Classes, SysUtils, Math, fpjson;

const
  // request.json / proposals.json / inbox files' "format" (agent.py AGENT_FORMAT).
  csSynthAgentFormat = 1;
  // The longest score text a proposal may carry, in characters (agent.py MAX_SCORE_CHARS).
  csSynthAgentMaxScoreChars = 200000;
  // The longest explanation of one note and summary, in characters (agent.py).
  csSynthAgentMaxExplanationChars = 600;
  csSynthAgentMaxSummaryChars = 80;
  // The most characters of the agent's name kept (agent.py: [:40]).
  csSynthAgentMaxAgentChars = 40;
  // Lines of the parent -> base diff put in a hand-off (agent.py MAX_DIFF_LINES).
  csSynthAgentMaxDiffLines = 80;
  // Lines before times lines after above which no diff is made (this port's: the matcher is quadratic).
  csSynthAgentMaxDiffCells = 4000000;
  // The most notes one reply may answer (the web UI's note limit, csSynthStudioMaxNotes).
  csSynthAgentMaxNoteIds = 1000;
  csSynthAgentScoreInstructions = 'Use the Synth JSON score format in `examples/Synth/SCORE-FORMAT.md`. ' +
    'See `Synth instruments` and `Synth effects` for available sounds and settings.';
  csSynthAgentComposeInstruction = 'Compose an original, playable piece of music. ' +
    'The starting score is silent. You can replace its key, tempo, progression and sections, ' +
    'and add or replace tracks. Write audible notes and rhythms. For example, a track in `tracks` ' +
    'can be `"lead": {"instrument": "piano", "steps": "1..3 5... 8..5 3..."}`. ' +
    'Digits 1 to 9 follow the chord, `x` hits a drum and `.` rests. Separate bars with `|`. ' +
    'Patterns repeat from the start of each section. ';
  csSynthAgentInstruction = 'Address each open note at the section, bar and beat it names. ' +
    'Make one focused change per note where possible. Keep the rest of the music intact. ';
  csSynthAgentChangeInstruction = 'Give the requested change priority. Keep everything else as it is. ';
  csSynthAgentNarrationInstruction = 'Make the music suitable for background use under narration. ' +
    'Leave space for clear speech with a steady level and restrained midrange. ';
  csSynthAgentReplyFormat = 'Reply with: a first line `summary: <a few words naming the change>`; the full ' +
    'score in one ```json code block (or, instead, a list of edit operations in that block, as `Synth edit ' +
    '--ops` takes them: [{"op": "set", "path": "tempo", "value": 100}]); then one line per note, `n1: what ' +
    'you changed and why`.';

type
  // A reply that cannot become a proposal: Code (the web UI's error code), the sentence,
  // and the score's Problems [{place, sentence}] when it does not read (owned, else nil).
  // Coded by Claude (AI).
  ESynthAgentRefused = class(Exception)
  public
    Code: string;
    Problems: TJSONArray;
    constructor CreateCode(const ACode, AText: string; AProblems: TJSONArray = nil);
    destructor Destroy; override;
  end;

  { agent.parse_reply: the code block chosen (or the whole text when it is a score), the
    "n1: ..." lines in the order first seen (the first line of a note wins) and the summary. }
  // Coded by Claude (AI).
  TSynthAgentReply = record
    HasBlock: boolean;
    Block: string;
    NoteIds, Lines: TStringArray;
    HasSummary: boolean;
    Summary: string;
  end;

// agent.parse_reply on Text: the ```json block, else the largest code block, else the whole
// text when it is a JSON object with "tracks"; the n1: lines and summary: line outside it.
function SynthParseAgentReply(const Text: string): TSynthAgentReply;
// agent.clean_explanations of Ids -> Lines as {id: line}, folded and cut; raises ESynthAgentRefused.
function SynthAgentExplanationsJSON(const Ids, Lines: TStringArray): TJSONObject;
// agent.clean_summary: the summary folded and cut; false when there is none (or it is empty).
function SynthCleanAgentSummary(const Summary: string; HasSummary: boolean; out Cleaned: string): boolean;
// agent.py's " ".join(str(agent).split())[:40]: the agent's name as kept.
function SynthCleanAgentName(const Name: string): string;
{ The score text Block stands for, made from BaseText (version Base): a score, or a list of edit
  operations applied to BaseText; raises ESynthAgentRefused when there is none, it is too long,
  an operation is refused, it has problems or it is the same JSON as BaseText. }
function SynthAgentProposalText(const BaseText: string; Base: integer; HasBlock: boolean;
  const Block: string): string;

// difflib.unified_diff(Before lines, After lines, FromName, ToName, n=Context, lineterm="").
function SynthUnifiedDiff(const BeforeText, AfterText, FromName, ToName: string;
  Context: integer): TStringArray;
// agent.diff_summary: {parent, version, label, changed_lines, diff} of the change Parent -> Version.
function SynthAgentDiffJSON(const ParentText, Text: string; Parent, Version: integer;
  const VersionLabel: string): TJSONObject;
// checks.headline of a kept check (its JSON): [{name, value, level, title}].
function SynthCheckHeadlineJSON(Doc: TJSONObject; MeasuredOnly: boolean = false): TJSONArray;
// Full report for narration, musical diagnostics otherwise. JSON null without useful information.
function SynthAgentCheckSummaryJSON(Doc: TJSONObject; ForNarration: boolean = false): TJSONData;
// agent.note_for_agent: a shown note (with "at") as an agent reads it.
function SynthAgentNoteJSON(Note: TJSONObject): TJSONObject;
{ agent.handoff: the request of version Base with its open notes (ShownNotes: every note with
  "at"), its kept check (CheckDoc, nil: none) and Diff (owned; nil for the first version). }
function SynthAgentHandoffJSON(const RequestId, Created, SessionId, Title: string; Base: integer;
  const ScoreText: string; ShownNotes: TJSONArray; CheckDoc: TJSONObject; Diff: TJSONObject;
  const Change: string = ''; IsBlankScore: boolean = false; ForNarration: boolean = false): TJSONObject;
// Build the prompt and update the instructions and check of pre-option requests in memory.
function SynthAgentPromptText(Request: TJSONObject): string;
// An inbox file's name (agent.py INBOX_NAME): yyyymmdd-hhnnss-xxxxxx.json.
function SynthIsAgentInboxName(const Name: string): boolean;

implementation

uses
  StrUtils, neuralsynththeory, neuralsynthscore, neuralsynthcatalogue, neuralsynthedit;

{ ESynthAgentRefused }

constructor ESynthAgentRefused.CreateCode(const ACode, AText: string; AProblems: TJSONArray);
begin
  inherited Create(AText);
  Code := ACode;
  Problems := AProblems;
end;

destructor ESynthAgentRefused.Destroy;
begin
  Problems.Free;
  inherited Destroy;
end;

{ helpers }

// The characters (code points) of UTF-8 Text, as Python's len.
function CharCount(const Text: string): integer;
var
  BytePos: integer;
begin
  Result := 0;
  for BytePos := 1 to Length(Text) do
    if (Ord(Text[BytePos]) and $C0) <> $80 then Inc(Result);
end;

// Python's " ".join(Text.split()).
function FoldedText(const Text: string): string;
begin
  Result := string.Join(' ', SynthSplitWords(Text));
end;

// Text cut to Limit characters with "…" as the last one when it is longer (agent.py).
function CutText(const Text: string; Limit: integer): string;
begin
  if CharCount(Text) <= Limit then Result := Text
  else Result := SynthFirstChars(Text, Limit - 1) + #$E2#$80#$A6;
end;

// Text without the characters of Chars at both ends (Python's str.strip(chars), ASCII Chars).
function StrippedOf(const Text, Chars: string): string;
var
  First, Last: integer;
begin
  First := 1;
  Last := Length(Text);
  while (First <= Last) and (Pos(Text[First], Chars) > 0) do Inc(First);
  while (Last >= First) and (Pos(Text[Last], Chars) > 0) do Dec(Last);
  Result := Copy(Text, First, Last - First + 1);
end;

function IsBlank(Ch: char): boolean; inline;
begin
  Result := (Ch = ' ') or (Ch = #9);
end;

function StartsAt(const Text, Part: string; At: integer): boolean;
begin
  Result := (Part <> '') and (Copy(Text, At, Length(Part)) = Part);
end;

function SkipBlanks(const Line: string; At: integer): integer;
begin
  Result := At;
  while (Result <= Length(Line)) and IsBlank(Line[Result]) do Inc(Result);
end;

// "[ \t]*(.+?)[ \t]*$" from At: the group (at least one character), false when the line ends at At.
function TailGroup(const Line: string; At: integer; out Group: string): boolean;
var
  First, Last: integer;
begin
  Result := At <= Length(Line);
  if not Result then Exit;
  First := SkipBlanks(Line, At);
  // Only blanks: the greedy blanks give one back to the group.
  if First > Length(Line) then First := Length(Line);
  Last := Length(Line);
  while (Last > First) and IsBlank(Line[Last]) do Dec(Last);
  Group := Copy(Line, First, Last - First + 1);
end;

// agent._EXPLAIN on one line: the note id and the words after its separator.
function MatchExplanation(const Line: string; out NoteId, Words: string): boolean;
const
  csOpen: array[0..2] of string = ('**', '`', '');
  csSeparators: array[0..5] of string = (':', '.', ')', '-', #$E2#$80#$93, #$E2#$80#$94);
var
  Start, BulletPos, OpenPos, ClosePos, SeparatorPos, StarPos, At, DigitEnd, IdStart,
    AfterClose, AfterStar: integer;
begin
  Result := false;
  Start := SkipBlanks(Line, 1);
  for BulletPos := 0 to 1 do
  begin
    At := Start;
    if BulletPos = 0 then
    begin
      if StartsAt(Line, '-', At) or StartsAt(Line, '*', At) then Inc(At)
      else if StartsAt(Line, #$E2#$80#$A2, At) then Inc(At, 3)
      else continue;
      At := SkipBlanks(Line, At);
    end;
    for OpenPos := 0 to High(csOpen) do
    begin
      if (csOpen[OpenPos] <> '') and not StartsAt(Line, csOpen[OpenPos], At) then continue;
      IdStart := At + Length(csOpen[OpenPos]);
      if not StartsAt(Line, 'n', IdStart) then continue;
      DigitEnd := IdStart + 1;
      while (DigitEnd <= Length(Line)) and (Line[DigitEnd] in ['0'..'9']) do Inc(DigitEnd);
      // \d{1,5}: a longer run leaves a digit where nothing after the id can match.
      if (DigitEnd - IdStart - 1 < 1) or (DigitEnd - IdStart - 1 > 5) then continue;
      NoteId := Copy(Line, IdStart, DigitEnd - IdStart);
      for ClosePos := 0 to High(csOpen) do
      begin
        if (csOpen[ClosePos] <> '') and not StartsAt(Line, csOpen[ClosePos], DigitEnd) then continue;
        AfterClose := SkipBlanks(Line, DigitEnd + Length(csOpen[ClosePos]));
        for StarPos := 0 to 1 do
        begin
          AfterStar := AfterClose;
          if StarPos = 0 then
          begin
            if not StartsAt(Line, '**', AfterStar) then continue;
            Inc(AfterStar, 2);
          end;
          AfterStar := SkipBlanks(Line, AfterStar);
          for SeparatorPos := 0 to High(csSeparators) do
            if StartsAt(Line, csSeparators[SeparatorPos], AfterStar) and
              TailGroup(Line, AfterStar + Length(csSeparators[SeparatorPos]), Words) then
              Exit(true);
        end;
      end;
    end;
  end;
end;

// agent._SUMMARY on one line (summary in any case): the words after "summary:".
function MatchSummary(const Line: string; out Words: string): boolean;
var
  At, OpenPos, ClosePos, AfterOpen, AfterWord: integer;
begin
  Result := false;
  At := SkipBlanks(Line, 1);
  for OpenPos := 0 to 1 do
  begin
    AfterOpen := At;
    if OpenPos = 0 then
    begin
      if not StartsAt(Line, '**', At) then continue;
      Inc(AfterOpen, 2);
    end;
    if LowerCase(Copy(Line, AfterOpen, 7)) <> 'summary' then continue;
    for ClosePos := 0 to 1 do
    begin
      AfterWord := AfterOpen + 7;
      if ClosePos = 0 then
      begin
        if not StartsAt(Line, '**', AfterWord) then continue;
        Inc(AfterWord, 2);
      end;
      AfterWord := SkipBlanks(Line, AfterWord);
      if StartsAt(Line, ':', AfterWord) and TailGroup(Line, AfterWord + 1, Words) then Exit(true);
    end;
  end;
end;

procedure TooManyNotes;
begin
  raise ESynthAgentRefused.CreateCode('explanations_invalid', Format('Explanations: at most %d notes.',
    [csSynthAgentMaxNoteIds]));
end;

function SynthParseAgentReply(const Text: string): TSynthAgentReply;
var
  BlockLangs, BlockTexts: TStringArray;
  BlockStarts, BlockEnds: array of integer;
  At, Scan, NewLine, Close, LangStart, BlockPos, Chosen: integer;
  Rest, Line, NoteId, Words: string;
  Data: TJSONData;
  Lines: TStringArray;
  LinePos, SeenPos: integer;
  IsSeen: boolean;
begin
  Result := Default(TSynthAgentReply);
  BlockLangs := nil;
  BlockTexts := nil;
  BlockStarts := nil;
  BlockEnds := nil;
  // _FENCE: ```[ \t]*(lang)[^\n]*\n(.*?)``` (re.S), found left to right without overlap.
  At := 1;
  while At + 2 <= Length(Text) do
  begin
    if Copy(Text, At, 3) <> '```' then
    begin
      Inc(At);
      continue;
    end;
    Scan := SkipBlanks(Text, At + 3);
    LangStart := Scan;
    while (Scan <= Length(Text)) and (Text[Scan] in ['A'..'Z', 'a'..'z', '0'..'9', '_', '+', '-']) do Inc(Scan);
    NewLine := Pos(#10, Text, Scan);
    // No line end, or no fence after it: no later fence can match either.
    if NewLine = 0 then break;
    Close := Pos('```', Text, NewLine + 1);
    if Close = 0 then break;
    BlockPos := Length(BlockTexts);
    SetLength(BlockLangs, BlockPos + 1);
    SetLength(BlockTexts, BlockPos + 1);
    SetLength(BlockStarts, BlockPos + 1);
    SetLength(BlockEnds, BlockPos + 1);
    BlockLangs[BlockPos] := LowerCase(Copy(Text, LangStart, Scan - LangStart));
    BlockTexts[BlockPos] := Copy(Text, NewLine + 1, Close - NewLine - 1);
    BlockStarts[BlockPos] := At;
    BlockEnds[BlockPos] := Close + 3;
    At := Close + 3;
  end;
  // The ```json block (the original: ```yaml), else the largest (the first of equal ones).
  Chosen := -1;
  for BlockPos := 0 to High(BlockTexts) do
    if BlockLangs[BlockPos] = 'json' then
    begin
      Chosen := BlockPos;
      break;
    end;
  if Chosen < 0 then
    for BlockPos := 0 to High(BlockTexts) do
      if (Chosen < 0) or (CharCount(BlockTexts[BlockPos]) > CharCount(BlockTexts[Chosen])) then Chosen := BlockPos;
  if Chosen >= 0 then
  begin
    Result.HasBlock := true;
    Result.Block := BlockTexts[Chosen];
    Rest := Copy(Text, 1, BlockStarts[Chosen] - 1) + #10 + Copy(Text, BlockEnds[Chosen], MaxInt);
  end
  else
  begin
    Rest := Text;
    Data := nil;
    try
      try
        Data := SynthParseScoreJSON(Text, 'reply');
      except
        Data := nil;
      end;
      if (Data is TJSONObject) and (TJSONObject(Data).Find('tracks') <> nil) then
      begin
        Result.HasBlock := true;
        Result.Block := Text;
        Rest := '';
      end;
    finally
      Data.Free;
    end;
  end;
  Lines := Rest.Split([#10]);
  for LinePos := 0 to High(Lines) do
  begin
    Line := Lines[LinePos];
    if MatchExplanation(Line, NoteId, Words) then
    begin
      IsSeen := false;
      for SeenPos := 0 to High(Result.NoteIds) do
        if Result.NoteIds[SeenPos] = NoteId then IsSeen := true;
      if not IsSeen then
      begin
        if Length(Result.NoteIds) >= csSynthAgentMaxNoteIds then TooManyNotes;
        Result.NoteIds := Concat(Result.NoteIds, [NoteId]);
        Result.Lines := Concat(Result.Lines, [SynthStrip(StrippedOf(SynthStrip(Words), '*'))]);
      end;
    end;
    if not Result.HasSummary and MatchSummary(Line, Words) then
    begin
      Result.HasSummary := true;
      Result.Summary := StrippedOf(Words, '*` ');
    end;
  end;
end;

// notes.NOTE_ID: n1 ... n99999.
function IsNoteId(const Id: string): boolean;
var
  CharPos: integer;
begin
  Result := (Length(Id) >= 2) and (Length(Id) <= 6) and (Id[1] = 'n') and (Id[2] in ['1'..'9']);
  for CharPos := 3 to Length(Id) do
    if not (Id[CharPos] in ['0'..'9']) then Exit(false);
end;

function SynthAgentExplanationsJSON(const Ids, Lines: TStringArray): TJSONObject;
var
  IdPos: integer;
  Line: string;
begin
  if Length(Ids) > csSynthAgentMaxNoteIds then TooManyNotes;
  Result := TJSONObject.Create;
  try
    for IdPos := 0 to High(Ids) do
    begin
      if not IsNoteId(Ids[IdPos]) then
        raise ESynthAgentRefused.CreateCode('explanations_invalid', Format('Explanations: %s is not a' +
          ' note id (n1, n2...).', [SynthTextRepr(Ids[IdPos])]));
      if SynthStrip(Lines[IdPos]) = '' then
        raise ESynthAgentRefused.CreateCode('explanations_invalid', Format('Explanations.%s: one line' +
          ' of text.', [Ids[IdPos]]));
      Line := CutText(FoldedText(Lines[IdPos]), csSynthAgentMaxExplanationChars);
      Result.Delete(Ids[IdPos]);
      Result.Add(Ids[IdPos], Line);
    end;
  except
    Result.Free;
    raise;
  end;
end;

function SynthCleanAgentSummary(const Summary: string; HasSummary: boolean; out Cleaned: string): boolean;
begin
  Cleaned := '';
  if HasSummary then Cleaned := CutText(FoldedText(Summary), csSynthAgentMaxSummaryChars);
  Result := Cleaned <> '';
end;

function SynthCleanAgentName(const Name: string): string;
begin
  Result := SynthFirstChars(FoldedText(Name), csSynthAgentMaxAgentChars);
end;

function SynthAgentProposalText(const BaseText: string; Base: integer; HasBlock: boolean;
  const Block: string): string;
var
  Data: TJSONData;
  Ops: TJSONArray;
  Edited: TSynthEditResult;
  Score: TSynthScore;
  Problems: TJSONArray;
begin
  if not HasBlock or (SynthStrip(Block) = '') then
    raise ESynthAgentRefused.CreateCode('reply_no_score', 'The answer holds no score (a ```json block' +
      ' with the whole score, or a list of edits).');
  Result := Block;
  // A list of edit operations (or one) in the block: applied to the base version.
  Data := nil;
  try
    Data := SynthParseScoreJSON(Block, 'reply');
  except
    Data := nil;
  end;
  try
    if (Data is TJSONArray) or ((Data is TJSONObject) and (TJSONObject(Data).Find('op') <> nil) and
      (TJSONObject(Data).Find('tracks') = nil)) then
    begin
      if Data is TJSONObject then
      begin
        Ops := TJSONArray.Create([Data]);
        Data := Ops;
      end
      else Ops := TJSONArray(Data);
      if Ops.Count = 0 then
        raise ESynthAgentRefused.CreateCode('reply_no_score', 'The answer holds an empty list of edits;' +
          ' give at least one, or the whole score.');
      if Ops.Count > csSynthMaxEditOps then
        raise ESynthAgentRefused.CreateCode('reply_too_large', Format('Give at most %d edits in one' +
          ' reply (got %d).', [csSynthMaxEditOps, Ops.Count]));
      try
        Edited := SynthApplyEdits(BaseText, Ops);
      except
        on E: ESynthEditRefused do
          raise ESynthAgentRefused.CreateCode('edit_refused', UpCase(E.Message[1]) +
            Copy(E.Message, 2, MaxInt) + '.');
      end;
      Result := Edited.Text;
    end;
  finally
    Data.Free;
  end;
  if CharCount(Result) > csSynthAgentMaxScoreChars then
    raise ESynthAgentRefused.CreateCode('reply_too_large', Format('The score is longer than %d characters.',
      [csSynthAgentMaxScoreChars]));
  Result := StringReplace(StringReplace(Result, #13#10, #10, [rfReplaceAll]), #13, #10, [rfReplaceAll]);
  Problems := SynthScoreTextProblems(Result, Score);
  if Problems <> nil then
    raise ESynthAgentRefused.CreateCode('score_problems', 'The score has problems; nothing was proposed.',
      Problems);
  if SynthSameScoreJSON(Result, BaseText) then
    raise ESynthAgentRefused.CreateCode('score_unchanged', Format('The score is the same as v%d: nothing' +
      ' changed.', [Base]));
end;

{ difflib }

type
  TDiffBlock = record
    A, B, Size: integer;
  end;
  TDiffBlocks = array of TDiffBlock;

  { difflib.SequenceMatcher(None, A, B) on lines given as numbers (equal lines, equal numbers). }
  // Coded by Claude (AI).
  TLineMatcher = object
    A, B: array of integer;
    IsPopular: array of boolean;  // b's lines found more than 1% + 1 times (autojunk, len(b) >= 200)
    PrevLength, CurLength: array of integer;
    Blocks: TDiffBlocks;
    procedure Prepare;
    procedure LongestMatch(ALow, AHigh, BLow, BHigh: integer; out BestA, BestB, BestSize: integer);
    procedure MatchBetween(ALow, AHigh, BLow, BHigh: integer);
    function MatchingBlocks: TDiffBlocks;
  end;

procedure TLineMatcher.Prepare;
var
  LinePos, Limit, Highest: integer;
  Counts: array of integer;
begin
  SetLength(IsPopular, Length(B));
  SetLength(PrevLength, Length(B) + 1);
  SetLength(CurLength, Length(B) + 1);
  if Length(B) < 200 then Exit;
  Limit := Length(B) div 100 + 1;
  // The line numbers are 0 .. the count of different lines - 1.
  Highest := 0;
  for LinePos := 0 to High(B) do Highest := Max(Highest, B[LinePos]);
  Counts := nil;
  SetLength(Counts, Highest + 1);
  for LinePos := 0 to High(B) do Inc(Counts[B[LinePos]]);
  for LinePos := 0 to High(B) do IsPopular[LinePos] := Counts[B[LinePos]] > Limit;
end;

procedure TLineMatcher.LongestMatch(ALow, AHigh, BLow, BHigh: integer; out BestA, BestB, BestSize: integer);
var
  APos, BPos, RunLength: integer;
begin
  BestA := ALow;
  BestB := BLow;
  BestSize := 0;
  // j2len of the row before (index j + 1; 0 for j - 1 < BLow).
  // Only BLow .. BHigh are read and written.
  FillChar(PrevLength[BLow], (BHigh - BLow + 1) * SizeOf(integer), 0);
  for APos := ALow to AHigh - 1 do
  begin
    FillChar(CurLength[BLow], (BHigh - BLow + 1) * SizeOf(integer), 0);
    for BPos := BLow to BHigh - 1 do
      if (B[BPos] = A[APos]) and not IsPopular[BPos] then
      begin
        RunLength := PrevLength[BPos] + 1;
        CurLength[BPos + 1] := RunLength;
        if RunLength > BestSize then
        begin
          BestA := APos - RunLength + 1;
          BestB := BPos - RunLength + 1;
          BestSize := RunLength;
        end;
      end;
    Move(CurLength[BLow], PrevLength[BLow], (BHigh - BLow + 1) * SizeOf(integer));
  end;
  // Popular lines are not junk: the match grows over them on both sides.
  while (BestA > ALow) and (BestB > BLow) and (A[BestA - 1] = B[BestB - 1]) do
  begin
    Dec(BestA);
    Dec(BestB);
    Inc(BestSize);
  end;
  while (BestA + BestSize < AHigh) and (BestB + BestSize < BHigh) and
    (A[BestA + BestSize] = B[BestB + BestSize]) do Inc(BestSize);
end;

procedure TLineMatcher.MatchBetween(ALow, AHigh, BLow, BHigh: integer);
var
  BestA, BestB, BestSize: integer;
begin
  if (ALow >= AHigh) or (BLow >= BHigh) then Exit;
  LongestMatch(ALow, AHigh, BLow, BHigh, BestA, BestB, BestSize);
  if BestSize = 0 then Exit;
  // Left, the match, right: the blocks come out sorted.
  if (ALow < BestA) and (BLow < BestB) then MatchBetween(ALow, BestA, BLow, BestB);
  SetLength(Blocks, Length(Blocks) + 1);
  Blocks[High(Blocks)].A := BestA;
  Blocks[High(Blocks)].B := BestB;
  Blocks[High(Blocks)].Size := BestSize;
  if (BestA + BestSize < AHigh) and (BestB + BestSize < BHigh) then
    MatchBetween(BestA + BestSize, AHigh, BestB + BestSize, BHigh);
end;

function TLineMatcher.MatchingBlocks: TDiffBlocks;
var
  BlockPos: integer;
  Joined: TDiffBlock;
begin
  Prepare;
  Blocks := nil;
  MatchBetween(0, Length(A), 0, Length(B));
  Result := nil;
  Joined := Default(TDiffBlock);
  for BlockPos := 0 to High(Blocks) do
    if (Joined.A + Joined.Size = Blocks[BlockPos].A) and (Joined.B + Joined.Size = Blocks[BlockPos].B) then
      Inc(Joined.Size, Blocks[BlockPos].Size)
    else
    begin
      if Joined.Size > 0 then Result := Concat(Result, [Joined]);
      Joined := Blocks[BlockPos];
    end;
  if Joined.Size > 0 then Result := Concat(Result, [Joined]);
  Joined.A := Length(A);
  Joined.B := Length(B);
  Joined.Size := 0;
  Result := Concat(Result, [Joined]);
end;

type
  TDiffCode = record
    Tag: char;  // e equal, r replace, d delete, i insert
    A1, A2, B1, B2: integer;
  end;
  TDiffCodes = array of TDiffCode;

function DiffCode(Tag: char; A1, A2, B1, B2: integer): TDiffCode;
begin
  Result.Tag := Tag;
  Result.A1 := A1;
  Result.A2 := A2;
  Result.B1 := B1;
  Result.B2 := B2;
end;

// Python's str.splitlines() of a text with "\n" line ends.
function TextLines(const Text: string): TStringArray;
begin
  Result := Text.Split([#10]);
  if (Length(Result) > 0) and (Result[High(Result)] = '') then SetLength(Result, Length(Result) - 1);
end;

// difflib._format_range_unified.
function UnifiedRange(Start, Stop: integer): string;
var
  First, Count: integer;
begin
  First := Start + 1;
  Count := Stop - Start;
  if Count = 1 then Exit(IntToStr(First));
  if Count = 0 then Dec(First);
  Result := Format('%d,%d', [First, Count]);
end;

function SynthUnifiedDiff(const BeforeText, AfterText, FromName, ToName: string;
  Context: integer): TStringArray;
var
  BeforeLines, AfterLines: TStringArray;
  Known: TStringList;
  Matcher: TLineMatcher;
  Blocks: TDiffBlocks;
  Codes, Group: TDiffCodes;
  LinePos, BlockPos, CodePos, AtA, AtB: integer;
  Tag: char;
  Code: TDiffCode;
  IsStarted: boolean;

  procedure Emit(const Line: string);
  begin
    Result := Concat(Result, [Line]);
  end;

  procedure EmitGroup;
  var
    GroupPos, LineNo: integer;
  begin
    if not IsStarted then
    begin
      IsStarted := true;
      Emit('--- ' + FromName);
      Emit('+++ ' + ToName);
    end;
    Emit(Format('@@ -%s +%s @@', [UnifiedRange(Group[0].A1, Group[High(Group)].A2),
      UnifiedRange(Group[0].B1, Group[High(Group)].B2)]));
    for GroupPos := 0 to High(Group) do
      with Group[GroupPos] do
      begin
        if Tag = 'e' then
        begin
          for LineNo := A1 to A2 - 1 do Emit(' ' + BeforeLines[LineNo]);
          continue;
        end;
        if Tag in ['r', 'd'] then
          for LineNo := A1 to A2 - 1 do Emit('-' + BeforeLines[LineNo]);
        if Tag in ['r', 'i'] then
          for LineNo := B1 to B2 - 1 do Emit('+' + AfterLines[LineNo]);
      end;
  end;

begin
  Result := nil;
  BeforeLines := TextLines(BeforeText);
  AfterLines := TextLines(AfterText);
  Known := TStringList.Create;
  try
    Known.CaseSensitive := true;
    Known.Sorted := true;
    Known.Duplicates := dupError;
    Matcher := Default(TLineMatcher);
    SetLength(Matcher.A, Length(BeforeLines));
    SetLength(Matcher.B, Length(AfterLines));
    // A line's number is kept in Objects: its place in the sorted list moves as lines are added.
    for LinePos := 0 to High(BeforeLines) do
    begin
      if Known.IndexOf(BeforeLines[LinePos]) < 0 then
        Known.AddObject(BeforeLines[LinePos], TObject(PtrInt(Known.Count)));
      Matcher.A[LinePos] := PtrInt(Known.Objects[Known.IndexOf(BeforeLines[LinePos])]);
    end;
    for LinePos := 0 to High(AfterLines) do
    begin
      if Known.IndexOf(AfterLines[LinePos]) < 0 then
        Known.AddObject(AfterLines[LinePos], TObject(PtrInt(Known.Count)));
      Matcher.B[LinePos] := PtrInt(Known.Objects[Known.IndexOf(AfterLines[LinePos])]);
    end;
  finally
    Known.Free;
  end;
  Blocks := Matcher.MatchingBlocks;
  // get_opcodes
  Codes := nil;
  AtA := 0;
  AtB := 0;
  for BlockPos := 0 to High(Blocks) do
  begin
    Tag := ' ';
    if (AtA < Blocks[BlockPos].A) and (AtB < Blocks[BlockPos].B) then Tag := 'r'
    else if AtA < Blocks[BlockPos].A then Tag := 'd'
    else if AtB < Blocks[BlockPos].B then Tag := 'i';
    if Tag <> ' ' then Codes := Concat(Codes, [DiffCode(Tag, AtA, Blocks[BlockPos].A, AtB, Blocks[BlockPos].B)]);
    AtA := Blocks[BlockPos].A + Blocks[BlockPos].Size;
    AtB := Blocks[BlockPos].B + Blocks[BlockPos].Size;
    if Blocks[BlockPos].Size > 0 then
      Codes := Concat(Codes, [DiffCode('e', Blocks[BlockPos].A, AtA, Blocks[BlockPos].B, AtB)]);
  end;
  // get_grouped_opcodes(Context)
  if Length(Codes) = 0 then Codes := [DiffCode('e', 0, 1, 0, 1)];
  with Codes[0] do
    if Tag = 'e' then
    begin
      A1 := Max(A1, A2 - Context);
      B1 := Max(B1, B2 - Context);
    end;
  with Codes[High(Codes)] do
    if Tag = 'e' then
    begin
      A2 := Min(A2, A1 + Context);
      B2 := Min(B2, B1 + Context);
    end;
  IsStarted := false;
  Group := nil;
  for CodePos := 0 to High(Codes) do
  begin
    Code := Codes[CodePos];
    if (Code.Tag = 'e') and (Code.A2 - Code.A1 > 2 * Context) then
    begin
      Group := Concat(Group, [DiffCode('e', Code.A1, Min(Code.A2, Code.A1 + Context), Code.B1,
        Min(Code.B2, Code.B1 + Context))]);
      EmitGroup;
      Group := nil;
      Code.A1 := Max(Code.A1, Code.A2 - Context);
      Code.B1 := Max(Code.B1, Code.B2 - Context);
    end;
    Group := Concat(Group, [Code]);
  end;
  if (Length(Group) > 0) and not ((Length(Group) = 1) and (Group[0].Tag = 'e')) then EmitGroup;
end;

function SynthAgentDiffJSON(const ParentText, Text: string; Parent, Version: integer;
  const VersionLabel: string): TJSONObject;
var
  Lines: TStringArray;
  LinePos, ChangedCount: integer;
  DiffText: string;
  BeforeCount, AfterCount: int64;
begin
  BeforeCount := Length(TextLines(ParentText));
  AfterCount := Length(TextLines(Text));
  if BeforeCount * AfterCount > csSynthAgentMaxDiffCells then
    Exit(TJSONObject.Create(['parent', Parent, 'version', Version, 'label', VersionLabel,
      'changed_lines', TJSONNull.Create, 'diff', Format('(the diff is too large to show: %d lines before,' +
      ' %d after)', [BeforeCount, AfterCount])]));
  Lines := SynthUnifiedDiff(ParentText, Text, 'v' + IntToStr(Parent), 'v' + IntToStr(Version), 1);
  ChangedCount := 0;
  for LinePos := 0 to High(Lines) do
    if (Copy(Lines[LinePos], 1, 1) = '+') or (Copy(Lines[LinePos], 1, 1) = '-') then
      if (Copy(Lines[LinePos], 1, 3) <> '+++') and (Copy(Lines[LinePos], 1, 3) <> '---') then Inc(ChangedCount);
  DiffText := string.Join(#10, Lines, 0, Min(Length(Lines), csSynthAgentMaxDiffLines));
  if Length(Lines) > csSynthAgentMaxDiffLines then DiffText := DiffText + #10'... (cut)';
  Result := TJSONObject.Create(['parent', Parent, 'version', Version, 'label', VersionLabel,
    'changed_lines', ChangedCount, 'diff', DiffText]);
end;

{ the check }

function NumberOf(Item: TJSONObject; const Name: string): Double;
begin
  Result := 0;
  if (Item <> nil) and (Item.Find(Name) is TJSONNumber) then Result := Item.Find(Name).AsFloat;
end;

// f"{Value:+.1f}".
function SignedText(Value: Double): string;
begin
  Result := SynthFixedText(Value, 1);
  if not SynthIsNegative(Value) then Result := '+' + Result;
end;

function SynthCheckHeadlineJSON(Doc: TJSONObject; MeasuredOnly: boolean): TJSONArray;
var
  Facts, Row, Finding: TJSONObject;
  Findings, Sections: TJSONArray;
  Levels: TStringList;
  ItemPos, FactPos, FindingPos: integer;
  Worst, Words, RowName: string;
  Texts: TStringArray;
const
  csFacts: array[0..1] of string = ('lift_db', 'build_db');
  csNames: array[0..1] of string = ('lift', 'build');

  function ShowFact(const Name: string): boolean;
  begin
    Result := not MeasuredOnly or ((Facts <> nil) and (Facts.Find(Name) is TJSONNumber));
  end;

  function LevelOf(const Topic: string): string;
  begin
    if Levels.IndexOfName(Topic) >= 0 then Result := Levels.Values[Topic] else Result := 'ok';
  end;

  procedure AddItem(const Name, Value, Level, Title: string);
  begin
    Result.Add(TJSONObject.Create(['name', Name, 'value', Value, 'level', Level, 'title', Title]));
  end;

begin
  Result := TJSONArray.Create;
  Levels := TStringList.Create;
  try
    Facts := nil;
    if Doc.Find('facts') is TJSONObject then Facts := Doc.Objects['facts'];
    Findings := nil;
    if Doc.Find('findings') is TJSONArray then Findings := Doc.Arrays['findings'];
    Sections := nil;
    if Doc.Find('sections') is TJSONArray then Sections := Doc.Arrays['sections'];
    if Findings <> nil then
      for FindingPos := 0 to Findings.Count - 1 do
        if Findings[FindingPos] is TJSONObject then
        begin
          Finding := TJSONObject(Findings[FindingPos]);
          if Finding.Get('topic', '') <> 'sections' then
            Levels.Values[Finding.Get('topic', '')] := Finding.Get('level', '');
        end;
    if ShowFact('voice_share') then
      AddItem('voice', SynthFixedText(100 * NumberOf(Facts, 'voice_share'), 0) + ' %', LevelOf('voice range'),
        'share of the sound in the voice''s range (300 Hz-3 kHz); the loudest bar there must stay under the limit');
    if ShowFact('bass_share') then
      AddItem('bass', SynthFixedText(100 * NumberOf(Facts, 'bass_share'), 0) + ' %', LevelOf('bass'),
        'share of the power under 150 Hz');
    if ShowFact('highs_db') then
      AddItem('highs', SynthFixedText(NumberOf(Facts, 'highs_db'), 0) + ' dB', LevelOf('highs'),
        'level above 5 kHz against the whole');
    if Sections <> nil then
      for ItemPos := 0 to Sections.Count - 1 do
      begin
        if not (Sections[ItemPos] is TJSONObject) then continue;
        Row := TJSONObject(Sections[ItemPos]);
        RowName := Row.Get('name', '');
        for FactPos := 0 to High(csFacts) do
        begin
          if (Row.Find(csFacts[FactPos]) = nil) or
            (MeasuredOnly and not (Row.Find(csFacts[FactPos]) is TJSONNumber)) then continue;
          Worst := 'ok';
          Texts := nil;
          if Findings <> nil then
            for FindingPos := 0 to Findings.Count - 1 do
              if Findings[FindingPos] is TJSONObject then
              begin
                Finding := TJSONObject(Findings[FindingPos]);
                Words := Finding.Get('text', '');
                if (Finding.Get('topic', '') <> 'sections') or
                  (Copy(Words, 1, Length(RowName) + 5) <> 'the ' + RowName + ' ') then continue;
                Texts := Concat(Texts, [Words]);
                if Finding.Get('level', '') = 'fix' then Worst := 'fix'
                else if (Finding.Get('level', '') = 'note') and (Worst = 'ok') then Worst := 'note';
              end;
          AddItem(csNames[FactPos], SignedText(NumberOf(Row, csFacts[FactPos])) + ' dB', Worst,
            'the ' + RowName + ': ' + string.Join('; ', Texts));
        end;
      end;
    if ShowFact('lufs') then
      AddItem('loudness', SynthFixedText(NumberOf(Facts, 'lufs'), 1) + ' LUFS', 'ok',
        'integrated, as a video plays it; true peak ' + SynthFixedText(NumberOf(Facts, 'true_peak'), 1) + ' dBTP');
  except
    Result.Free;
    Levels.Free;
    raise;
  end;
  Levels.Free;
end;

// Item's field Name as it is, JSON null when absent (Python's dict.get).
function FieldOrNull(Item: TJSONObject; const Name: string): TJSONData;
begin
  if Item.Find(Name) <> nil then Result := Item.Find(Name).Clone else Result := TJSONNull.Create;
end;

function SynthAgentCheckSummaryJSON(Doc: TJSONObject; ForNarration: boolean): TJSONData;
var
  Headline, Findings: TJSONArray;
  Item, Summary: TJSONObject;
  ItemPos: integer;
  ReportText, Topic, Words: string;
  Lines: TStringArray;
begin
  if Doc = nil then Exit(TJSONNull.Create);
  // A saved request has a headline instead of the original facts.
  if Doc.Find('headline') is TJSONArray then Headline := TJSONArray(Doc.Arrays['headline'].Clone)
  else Headline := SynthCheckHeadlineJSON(Doc, true);
  Findings := TJSONArray.Create;
  Summary := TJSONObject.Create(['headline', Headline, 'findings', Findings]);
  try
    Lines := nil;
    for ItemPos := Headline.Count - 1 downto 0 do
    begin
      Item := Headline.Objects[ItemPos];
      if not ForNarration and (Item.Get('name', '') = 'voice') then Headline.Delete(ItemPos)
      else
      begin
        Item.Delete('title');
        if not ForNarration then Item.Delete('level');
      end;
    end;
    for ItemPos := 0 to Headline.Count - 1 do
    begin
      Item := Headline.Objects[ItemPos];
      Lines := Concat(Lines, [Item.Get('name', '') + ' ' + Item.Get('value', '')]);
    end;
    if Doc.Find('findings') is TJSONArray then
      for ItemPos := 0 to Doc.Arrays['findings'].Count - 1 do
        if Doc.Arrays['findings'][ItemPos] is TJSONObject then
        begin
          Item := Doc.Arrays['findings'].Objects[ItemPos];
          Topic := Item.Get('topic', '');
          Words := SynthStrip(Item.Get('text', ''));
          // Other topics (even highs and steadiness) can give advice specifically for speech.
          if not ForNarration and not MatchStr(Topic, ['key', 'range', 'sections', 'loop seam',
            'clipping', 'silence']) then continue;
          if Words = '' then continue;
          // Silence is the only finding in a silent check. Older requests showed missing measurements as zeros.
          if Topic = 'silence' then
          begin
            Headline.Clear;
            Lines := nil;
          end;
          Findings.Add(TJSONObject.Create(['topic', Topic, 'level', FieldOrNull(Item, 'level'),
            'text', Words, 'fixes', FieldOrNull(Item, 'fixes')]));
          Lines := Concat(Lines, [Topic + ' (' + Item.Get('level', 'note') + ') ' + Words]);
        end;
    ReportText := '';
    if ForNarration then
    begin
      Summary.Add('verdict', FieldOrNull(Doc, 'verdict'));
      Summary.Add('level', FieldOrNull(Doc, 'level'));
      if Doc.Find('text') is TJSONString then ReportText := SynthStrip(Doc.Get('text', ''));
    end;
    if ReportText = '' then ReportText := string.Join(#10, Lines);
    if ReportText = '' then Exit(TJSONNull.Create);
    Summary.Add('text', ReportText);
    Result := Summary;
    Summary := nil;
  finally
    Summary.Free;
  end;
end;

function SynthAgentNoteJSON(Note: TJSONObject): TJSONObject;
var
  At: TJSONObject;
  Moved: TJSONData;
begin
  At := Note.Objects['at'];
  Result := TJSONObject.Create(['id', FieldOrNull(Note, 'id'), 'text', FieldOrNull(Note, 'text'),
    'bar', FieldOrNull(At, 'bar'), 'beat', FieldOrNull(At, 'beat'), 'section', FieldOrNull(At, 'section'),
    'seconds', FieldOrNull(At, 'seconds'), 'made_on', 'v' + IntToStr(Note.Get('version', 0))]);
  Moved := At.Find('moved');
  if (Moved is TJSONString) and (Moved.AsString <> '') then Result.Add('moved', Moved.AsString);
end;

procedure SetAgentInstructions(Request, CheckDoc: TJSONObject; ForNarration: boolean);
var
  Instruction: string;
  HasNotes, HasChange: boolean;
begin
  HasNotes := Request.Arrays['notes'].Count > 0;
  HasChange := Request.Get('change', '') <> '';
  if Request.Get('blank', false) then
  begin
    CheckDoc := nil;
    Instruction := csSynthAgentComposeInstruction;
    if HasChange then Instruction := Instruction + 'Follow the music description first. ';
    if HasNotes then Instruction := Instruction + 'Use the open notes as additional guidance. ';
  end
  else if HasChange then
  begin
    Instruction := csSynthAgentChangeInstruction;
    if HasNotes then Instruction := Instruction + 'Address open notes at their bars and beats where this fits the request. ';
  end
  else if HasNotes then Instruction := csSynthAgentInstruction
  else Instruction := 'Make one focused musical improvement. Keep the rest of the piece intact. ';
  if ForNarration then Instruction := Instruction + csSynthAgentNarrationInstruction;
  Instruction := Instruction + csSynthAgentScoreInstructions;
  Request.Strings['instruction'] := Instruction;
  Request.Booleans['for_narration'] := ForNarration;
  Request.Elements['check'] := SynthAgentCheckSummaryJSON(CheckDoc, ForNarration);
end;

function SynthAgentHandoffJSON(const RequestId, Created, SessionId, Title: string; Base: integer;
  const ScoreText: string; ShownNotes: TJSONArray; CheckDoc: TJSONObject; Diff: TJSONObject;
  const Change: string; IsBlankScore, ForNarration: boolean): TJSONObject;
var
  Notes: TJSONArray;
  NotePos: integer;
  RequestedChange: string;
begin
  Notes := TJSONArray.Create;
  for NotePos := 0 to ShownNotes.Count - 1 do
    if (ShownNotes[NotePos] is TJSONObject) and (ShownNotes.Objects[NotePos].Get('status', '') = 'open') and
      (ShownNotes.Objects[NotePos].Find('at') is TJSONObject) then
      Notes.Add(SynthAgentNoteJSON(ShownNotes.Objects[NotePos]));
  Result := TJSONObject.Create(['format', csSynthAgentFormat, 'session', SessionId, 'title', Title,
    'base', Base, 'score', ScoreText, 'blank', IsBlankScore, 'notes', Notes]);
  if RequestId <> '' then
  begin
    Result.Add('id', RequestId);
    Result.Add('created', Created);
  end;
  if Diff <> nil then Result.Add('diff', Diff) else Result.Add('diff', TJSONNull.Create);
  RequestedChange := SynthStrip(Change);
  if RequestedChange <> '' then Result.Add('change', RequestedChange);
  SetAgentInstructions(Result, CheckDoc, ForNarration);
  Result.Add('reply_format', csSynthAgentReplyFormat);
end;

// Text without its "\n" at the end (Python's rstrip("\n")).
function WithoutEndNewLines(const Text: string): string;
begin
  Result := Text;
  while (Result <> '') and (Result[Length(Result)] = #10) do SetLength(Result, Length(Result) - 1);
end;

function SynthAgentPromptText(Request: TJSONObject): string;
var
  Lines: TStringArray;
  Notes: TJSONArray;
  Note, Check, Diff: TJSONObject;
  NotePos: integer;
  Title, Moved, Change, CheckText: string;

  procedure Add(const Items: array of string);
  var
    ItemPos: integer;
  begin
    for ItemPos := 0 to High(Items) do Lines := Concat(Lines, [Items[ItemPos]]);
  end;

begin
  Lines := nil;
  Title := '';
  if Request.Find('title') is TJSONString then Title := Request.Get('title', '');
  if Title = '' then Title := 'a piece';
  Change := SynthStrip(Request.Get('change', ''));
  if Request.Get('blank', false) then
  begin
    Add([Format('# Music to compose: %s (version v%d)', [Title, Request.Get('base', 0)]), '']);
    if Change <> '' then Add(['## Music description', '', Change, '']);
  end
  else
  begin
    Add([Format('# Music to change: %s (version v%d)', [Title, Request.Get('base', 0)]), '']);
    if Change <> '' then Add(['## Requested change', '', Change, '']);
  end;
  Notes := Request.Arrays['notes'];
  if Request.Find('for_narration') = nil then
  begin
    // Older requests always assumed narration. Keep the saved score, notes and diff.
    Check := nil;
    if Request.Find('check') is TJSONObject then Check := Request.Objects['check'];
    SetAgentInstructions(Request, Check, false);
  end;
  Add([Request.Get('instruction', ''), '', Request.Get('reply_format', '')]);
  if Notes.Count > 0 then
  begin
    Add(['', '## Notes']);
    for NotePos := 0 to Notes.Count - 1 do
    begin
      Note := Notes.Objects[NotePos];
      Moved := '';
      if Note.Get('moved', '') <> '' then Moved := ' (' + Note.Get('moved', '') + ')';
      Add([Format('- %s: bar %d, beat %d, in the %s (%s s)%s: "%s"', [Note.Get('id', ''), Note.Get('bar', 0),
        Note.Get('beat', 0), Note.Get('section', ''), SynthFixedText(Note.Elements['seconds'].AsFloat, 1), Moved,
        Note.Get('text', '')])]);
    end;
  end;
  Add(['', '## The score', '', '```json', WithoutEndNewLines(Request.Get('score', '')), '```', '']);
  if Request.Find('check') is TJSONObject then
  begin
    Check := Request.Objects['check'];
    CheckText := SynthStrip(Check.Get('text', ''));
    if CheckText <> '' then Add(['## The check report', '', '```text', CheckText, '```', '']);
  end;
  if Request.Find('diff') is TJSONObject then
  begin
    Diff := Request.Objects['diff'];
    Add([Format('## What changed from v%d to v%d (%s)', [Diff.Get('parent', 0), Diff.Get('version', 0),
      Diff.Get('label', '')]), '', '```diff', Diff.Get('diff', ''), '```', '']);
  end;
  Result := string.Join(#10, Lines);
end;

function SynthIsAgentInboxName(const Name: string): boolean;
const
  csShape = '99999999-999999-xxxxxx.json';
var
  CharPos: integer;
begin
  Result := Length(Name) = Length(csShape);
  if not Result then Exit;
  for CharPos := 1 to Length(csShape) do
    case csShape[CharPos] of
      '9': if not (Name[CharPos] in ['0'..'9']) then Exit(false);
      'x': if not (Name[CharPos] in ['0'..'9', 'a'..'f']) then Exit(false);
    else
      if Name[CharPos] <> csShape[CharPos] then Exit(false);
    end;
end;

end.
