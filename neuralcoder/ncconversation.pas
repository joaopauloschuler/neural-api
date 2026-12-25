unit ncconversation;

(*
ncconversation: the conversation of the agent loop with its steps, and the two
ways to shorten its old steps: cutting long texts, and a summary in their place.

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
  ncbackend;

const
  // The values of beyond-python-smolagents (bpsa); its name of each is given.
  csContextFraction = 0.75;      // COMPRESSION_CONTEXT_FRACTION
  csContextWarnPercent = 70;     // CONTEXT_USE_WARN_PERCENT
  csContextAlertPercent = 90;    // CONTEXT_USE_ALERT_PERCENT
  csMaxKeptSteps = 40;           // keep_recent_steps
  csStepsBetweenReductions = 10; // max_uncompressed_steps - keep_recent_steps
  csMinReducedBytes = 4096;      // min_compression_chars; see csMinReducedFraction
  csShortenedBytes = 500;        // what its summary prompt shows of a long reply

  // Shares of the context length without a counterpart in bpsa. The kept steps get
  // half of csContextFraction; the system prompt, the tasks, the summary and new
  // steps share the other half.
  csKeptFraction = 0.375;
  csReducedFraction = 0.6;       // a reduction that ends above it is not enough
  // A summary, with the kept steps and the system prompt, has to end below it.
  csSummaryFraction = 0.125;
  // csMinReducedBytes is more than a short context can save: this share limits it.
  csMinReducedFraction = 0.04;

  // Bytes of one command output: a share of the context length, between a floor that
  // still shows something and a ceiling, because each request sends it again.
  csOutputFraction = 0.1;
  csMinOutputBytes = 4000;
  csMaxOutputBytes = 40000;
  csDefaultOutputBytes = 20000;  // with an unknown context length

  // Each request sends all pictures again. Above csMaxPictures the oldest ones go,
  // several at once so that the prompt cache is lost once, and those of one whole
  // command block (csMaxBlockPictures) stay.
  csMaxPictures = 8;
  csKeptPictures = 4;

  csSummaryOpen = '[COMPRESSED HISTORY - earlier steps summarized]';
  csSummaryClose = '[END COMPRESSED HISTORY]';
  // Stands for steps that neither fit nor could be summarised.
  csLeftOutNote = '[Steps are left out here: they did not fit the context length.' +
    ' What they changed on disk is still there.]';

type
  // The conversation before a step (a task, a reply or a summary) was added to it.
  TNCStepMark = record
    MessageCount: integer;
    LastLength: integer;   // of the last message, which a task may have joined
    PictureCount: integer; // of the last message
    PendingReport: string;
  end;
  TNCStepMarks = array of TNCStepMark;

  // What RestoreConversation needs to continue a conversation.
  TNCConversation = record
    Messages: TNCMessages; // the first one is the system prompt
    Steps: TNCStepMarks;
    PendingReport: string;
  end;

// The first of the last steps that stay: at most csMaxKeptSteps that fit in KeptBytes,
// but always the last reply and what follows it. 1 or less: there is no old step.
function FirstKeptStep(const Conversation: TNCConversation; KeptBytes: Int64): integer;

// "Old" steps are the ones between the first task and FirstKept.

// Cuts long outputs and file bodies: of the old steps, which lose their pictures too,
// and of the last reply when it exceeds KeptBytes. Returns the steps changed, 0 when
// it saves less than MinSavedBytes.
function ShortenSteps(var Conversation: TNCConversation; FirstKept: integer;
  KeptBytes: Int64; MinSavedBytes: integer = csMinReducedBytes): integer;
// The old steps as text for the model that summarises them. StepCount leaves out
// what stays or was a summary before; 0 when there is nothing to summarise.
function OldStepsText(const Conversation: TNCConversation; FirstKept: integer;
  out StepCount: integer): string;
// Puts Summary in the place of the old steps, as one step that joins the first
// task. The latest task stays too. OldStepsText has to give a StepCount above 0.
procedure ReplaceOldSteps(var Conversation: TNCConversation; FirstKept: integer;
  const Summary: string);
// Puts csLeftOutNote in the place of the old steps, behind an earlier summary among
// them when KeepsSummary. FirstKept has to be above 1.
procedure LeaveOutOldSteps(var Conversation: TNCConversation; FirstKept: integer;
  KeepsSummary: boolean);
// Takes out the oldest pictures but KeptCount and names them in the text. Returns how
// many; the arrays of other copies of Conversation stay as they are.
function DropPictures(var Conversation: TNCConversation; KeptCount: integer): integer;
// Where the text names an output file that is gone, or any without OnlyRemoved, it says
// so instead; other copies of Conversation stay as they are. The names are those that
// this program wrote, not text of a command or a user that looks like them.
procedure ForgetOutputFiles(var Conversation: TNCConversation; OnlyRemoved: boolean);
// The bytes to which a command output is cut. ContextLength is 0 when unknown.
function OutputLimit(ContextLength: integer): integer;
// Tokens as a percentage of ContextLength, which is above 0.
function ContextPercent(Tokens, ContextLength: integer): integer;
// The task that starts the conversation; needs a second step.
function FirstTask(const Conversation: TNCConversation): string;
// Whether the text of a step is a summary made by ReplaceOldSteps.
function IsSummary(const StepText: string): boolean;

implementation

uses
  SysUtils, StrUtils, Math, nctags, nccommand, ncoutput;

const
  csSeparator = LineEnding + LineEnding; // as TNCAgentLoop.AddMessage

function ContextPercent(Tokens, ContextLength: integer): integer;
begin
  Result := Round(100 * Tokens / ContextLength);
end;

function OutputLimit(ContextLength: integer): integer;
begin
  if ContextLength <= 0 then exit(csDefaultOutputBytes);
  Result := EnsureRange(Round(ContextLength * csOutputFraction * csBytesPerToken),
    csMinOutputBytes, csMaxOutputBytes);
end;

type
  TStepKind = (
    skReply,
    skNewTask,    // a user message of its own
    skJoinedTask  // joined the user message before it; also a summary
  );

function StepKind(const Conversation: TNCConversation; StepPos: integer): TStepKind;
var
  MessagePos: integer;
begin
  MessagePos := Conversation.Steps[StepPos].MessageCount;
  if MessagePos > High(Conversation.Messages) then exit(skJoinedTask);
  if Conversation.Messages[MessagePos].Role = nrUser then exit(skNewTask);
  if (StepPos < High(Conversation.Steps)) and
    (Conversation.Steps[StepPos + 1].MessageCount = MessagePos) then
    exit(skJoinedTask);
  Result := skReply;
end;

// Where the text that the message MessagePos got before the step after StepPos ends.
function TextEnd(const Conversation: TNCConversation;
  StepPos, MessagePos: integer): integer;
begin
  if (StepPos < High(Conversation.Steps)) and
    (Conversation.Steps[StepPos + 1].MessageCount = MessagePos + 1) then
    Result := Conversation.Steps[StepPos + 1].LastLength
  else Result := Length(Conversation.Messages[MessagePos].Content);
end;

function TaskText(const Conversation: TNCConversation; StepPos: integer): string;
var
  MessagePos, TextStart: integer;
begin
  MessagePos := Conversation.Steps[StepPos].MessageCount;
  TextStart := 0;
  if StepKind(Conversation, StepPos) = skJoinedTask then
  begin
    Dec(MessagePos);
    TextStart := Conversation.Steps[StepPos].LastLength + Length(csSeparator);
  end;
  Result := Copy(Conversation.Messages[MessagePos].Content, TextStart + 1,
    TextEnd(Conversation, StepPos, MessagePos) - TextStart);
end;

// What the reply of StepPos led to, without a task that joined it; '' when the
// turn ended with the reply.
function ReportText(const Conversation: TNCConversation; StepPos: integer): string;
var
  MessagePos: integer;
begin
  MessagePos := Conversation.Steps[StepPos].MessageCount + 1;
  if (MessagePos > High(Conversation.Messages)) or
    ((StepPos < High(Conversation.Steps)) and
    (Conversation.Steps[StepPos + 1].MessageCount = MessagePos)) then exit('');
  Result := Copy(Conversation.Messages[MessagePos].Content, 1,
    TextEnd(Conversation, StepPos, MessagePos));
end;

// 0 when there is no reply.
function LastReplyStep(const Conversation: TNCConversation): integer;
begin
  Result := High(Conversation.Steps);
  while (Result > 0) and (StepKind(Conversation, Result) <> skReply) do Dec(Result);
  if Result < 0 then Result := 0;
end;

// The pictures that came with the task StepPos, or with the report on the reply
// StepPos: Count of the message MessagePos, from FirstPos on.
procedure FindStepPictures(const Conversation: TNCConversation; StepPos: integer;
  out MessagePos, FirstPos, Count: integer);
begin
  MessagePos := Conversation.Steps[StepPos].MessageCount;
  FirstPos := 0;
  Count := 0;
  case StepKind(Conversation, StepPos) of
    skReply: Inc(MessagePos);
    skJoinedTask:
    begin
      Dec(MessagePos);
      FirstPos := Conversation.Steps[StepPos].PictureCount;
    end;
  end;
  if MessagePos > High(Conversation.Messages) then exit;
  Count := Length(Conversation.Messages[MessagePos].Pictures) - FirstPos;
  if StepPos = High(Conversation.Steps) then exit;
  // The next step is a task in a message of its own: the reply has no report.
  if Conversation.Steps[StepPos + 1].MessageCount = MessagePos then Count := 0
  else if Conversation.Steps[StepPos + 1].MessageCount = MessagePos + 1 then
    Count := Conversation.Steps[StepPos + 1].PictureCount - FirstPos;
end;

function StepPictures(const Conversation: TNCConversation;
  StepPos: integer): TNCPictures;
var
  MessagePos, FirstPos, Count: integer;
begin
  FindStepPictures(Conversation, StepPos, MessagePos, FirstPos, Count);
  if Count = 0 then exit(nil);
  Result := Copy(Conversation.Messages[MessagePos].Pictures, FirstPos, Count);
end;

function StepBytes(const Conversation: TNCConversation; StepPos: integer): integer;
begin
  Result := PictureBytes(StepPictures(Conversation, StepPos));
  if StepKind(Conversation, StepPos) <> skReply then
    exit(Result + Length(TaskText(Conversation, StepPos)));
  Inc(Result, Length(ReportText(Conversation, StepPos)) + Length(
    Conversation.Messages[Conversation.Steps[StepPos].MessageCount].Content));
end;

// Takes the first MaxCount pictures of a step out and lowers MaxCount by their
// number; a line at the end of the text names them. Returns the bytes saved.
function TakeOutPictures(var Conversation: TNCConversation; StepPos: integer;
  var MaxCount: integer): integer;
const
  csMaxNamesBytes = 150; // the note survives where a text is shortened
var
  MessagePos, FirstPos, Count, PicturePos, MarkPos: integer;
  Pictures: TNCPictures;
  Names, Note: string;
begin
  FindStepPictures(Conversation, StepPos, MessagePos, FirstPos, Count);
  if Count > MaxCount then Count := MaxCount;
  if Count = 0 then exit(0);
  Dec(MaxCount, Count);
  Pictures := Copy(Conversation.Messages[MessagePos].Pictures, FirstPos, Count);
  Names := Pictures[0].Name;
  for PicturePos := 1 to High(Pictures) do
    Names := Names + ', ' + Pictures[PicturePos].Name;
  Note := LineEnding + '[No longer attached: ' + CutLine(Names, csMaxNamesBytes) +
    '. ncshow FILE shows a picture again.]';
  Result := PictureBytes(Pictures) - Length(Note);
  Insert(Note, Conversation.Messages[MessagePos].Content,
    TextEnd(Conversation, StepPos, MessagePos) + 1);
  Pictures := Copy(Conversation.Messages[MessagePos].Pictures);
  Delete(Pictures, FirstPos, Count);
  Conversation.Messages[MessagePos].Pictures := Pictures;
  for MarkPos := StepPos + 1 to High(Conversation.Steps) do
    with Conversation.Steps[MarkPos] do
    begin
      if MessageCount > MessagePos + 1 then break;
      if MessageCount < MessagePos + 1 then continue;
      Inc(LastLength, Length(Note));
      Dec(PictureCount, Count);
    end;
end;

function DropPictures(var Conversation: TNCConversation; KeptCount: integer): integer;
var
  StepPos, LeftCount: integer;
begin
  LeftCount := PictureCount(Conversation.Messages) - KeptCount;
  if LeftCount <= 0 then exit(0);
  Result := LeftCount;
  Conversation.Messages := Copy(Conversation.Messages);
  Conversation.Steps := Copy(Conversation.Steps);
  for StepPos := 0 to High(Conversation.Steps) do
    if LeftCount > 0 then TakeOutPictures(Conversation, StepPos, LeftCount);
  Dec(Result, LeftCount);
end;

function FirstKeptStep(const Conversation: TNCConversation; KeptBytes: Int64): integer;
var
  LastReply: integer;
begin
  Result := Length(Conversation.Steps);
  // A session file may hold a conversation without the steps of its start.
  if (Result < 2) or (Conversation.Steps[0].MessageCount <> 1) or
    (Conversation.Steps[1].MessageCount <> 2) then exit(0);
  LastReply := LastReplyStep(Conversation);
  while (Result > 1) and (Length(Conversation.Steps) - Result < csMaxKeptSteps) do
  begin
    Dec(KeptBytes, StepBytes(Conversation, Result - 1));
    if (KeptBytes < 0) and (Result <= LastReply) then exit;
    Dec(Result);
  end;
end;

function FirstTask(const Conversation: TNCConversation): string;
begin
  Result := Copy(Conversation.Messages[1].Content, 1, Conversation.Steps[1].LastLength);
end;

function IsSummary(const StepText: string): boolean;
begin
  Result := AnsiStartsStr(csSummaryOpen, TrimLeft(StepText));
end;

// A text that was shortened to MaxBytes before stays as it is. The name of an output
// file moves to the new cut: the old one may lie in what is left out.
function Shortened(const S, What: string; MaxBytes: integer): string;
var
  NotePos, NoteLength: integer;
  FileName, Text, Note: string;
begin
  if Length(S) <= MaxBytes + csShortenedBytes then exit(S);
  Text := S;
  Note := '';
  if FindOutputFileNote(S, 1, NotePos, NoteLength, FileName) then
  begin
    if HasOutputFile(FileName) then Note := Copy(S, NotePos, NoteLength);
    Delete(Text, NotePos, NoteLength);
  end;
  Result := CutHeadAndTail(Text, MaxBytes, What, Note);
end;

// S with csRemovedNote for each output file that is gone, or for all of them.
function WithoutOutputFiles(const S: string; OnlyRemoved: boolean): string;
const
  csRemovedNote = '; the file of the whole output is removed';
var
  NotePos, NoteLength: integer;
  FileName: string;
begin
  Result := S;
  NotePos := 1;
  while FindOutputFileNote(Result, NotePos, NotePos, NoteLength, FileName) do
    if OnlyRemoved and HasOutputFile(FileName) then Inc(NotePos, NoteLength)
    else Result := StuffString(Result, NotePos, NoteLength, csRemovedNote);
end;

procedure ForgetOutputFiles(var Conversation: TNCConversation; OnlyRemoved: boolean);
var
  MessagePos, StepPos: integer;
  Text, NewText, Start: string;
begin
  Conversation.PendingReport := WithoutOutputFiles(Conversation.PendingReport,
    OnlyRemoved);
  Conversation.Messages := Copy(Conversation.Messages);
  Conversation.Steps := Copy(Conversation.Steps);
  for MessagePos := 1 to High(Conversation.Messages) do
  begin
    if Conversation.Messages[MessagePos].Role <> nrUser then continue;
    Text := Conversation.Messages[MessagePos].Content;
    NewText := WithoutOutputFiles(Text, OnlyRemoved);
    if NewText = Text then continue;
    Conversation.Messages[MessagePos].Content := NewText;
    for StepPos := 0 to High(Conversation.Steps) do
      with Conversation.Steps[StepPos] do
        if MessageCount = MessagePos + 1 then
        begin
          Start := Copy(Text, 1, LastLength);
          LastLength := Length(WithoutOutputFiles(Start, OnlyRemoved));
        end;
  end;
  for StepPos := 0 to High(Conversation.Steps) do
    with Conversation.Steps[StepPos] do
      PendingReport := WithoutOutputFiles(PendingReport, OnlyRemoved);
end;

// The Content of FileTag; of a <replaceinfile> each text is shortened by itself, so
// that the model does not see the tag in a wrong form.
function ShortenedContent(const FileTag: TNCFileTag): string;
var
  OldText, NewText, ShortOld, ShortNew: string;
begin
  if (FileTag.Kind <> ntkReplaceInFile) or
    not ReadReplacedTexts(FileTag.Content, OldText, NewText) then
    exit(Shortened(FileTag.Content, 'the file', csShortenedBytes));
  ShortOld := Shortened(OldText, 'the old text', csShortenedBytes);
  ShortNew := Shortened(NewText, 'the new text', csShortenedBytes);
  if (ShortOld = OldText) and (ShortNew = NewText) then exit(FileTag.Content);
  Result := '<old>' + ShortOld + '</old><new>' + ShortNew + '</new>';
end;

function ShortenFiles(const Reply: string): string;
var
  FileTag: TNCFileTag;
  SearchFrom, BodyStart: integer;
  ShortBody: string;
begin
  Result := Reply;
  SearchFrom := AnswerStart(Reply);
  for FileTag in ParseReply(Reply, {CutAtTokenLimit=}false).Files do
  begin
    ShortBody := ShortenedContent(FileTag);
    if ShortBody = FileTag.Content then continue;
    BodyStart := PosEx(FileTag.Content, Result, SearchFrom);
    Result := Copy(Result, 1, BodyStart - 1) + ShortBody +
      Copy(Result, BodyStart + Length(FileTag.Content), MaxInt);
    SearchFrom := BodyStart + Length(ShortBody);
  end;
end;

function ShortenSteps(var Conversation: TNCConversation; FirstKept: integer;
  KeptBytes: Int64; MinSavedBytes: integer): integer;
var
  Shorter: TNCConversation;
  StepPos, LastReply, SavedBytes, ChangedCount, PicturesLeft: integer;
  IsChanged: boolean;

  // The first OldLength bytes of a message become NewText.
  procedure Change(MessagePos, OldLength: integer; const NewText: string);
  var
    MarkPos: integer;
  begin
    if OldLength = Length(NewText) then exit;
    with Shorter.Messages[MessagePos] do
      Content := NewText + Copy(Content, OldLength + 1, MaxInt);
    for MarkPos := StepPos + 1 to High(Shorter.Steps) do
    begin
      if Shorter.Steps[MarkPos].MessageCount > MessagePos + 1 then break;
      if Shorter.Steps[MarkPos].MessageCount = MessagePos + 1 then
        Dec(Shorter.Steps[MarkPos].LastLength, OldLength - Length(NewText));
    end;
    Inc(SavedBytes, OldLength - Length(NewText));
    IsChanged := true;
  end;

  // The reply StepPos: its files, and its report to what they leave of MaxBytes.
  procedure ShortenReply(MaxBytes: Int64);
  var
    ReplyPos: integer;
    Report: string;
  begin
    ReplyPos := Shorter.Steps[StepPos].MessageCount;
    Change(ReplyPos, Length(Shorter.Messages[ReplyPos].Content),
      ShortenFiles(Shorter.Messages[ReplyPos].Content));
    Dec(MaxBytes, Length(Shorter.Messages[ReplyPos].Content) +
      PictureBytes(StepPictures(Shorter, StepPos)));
    if MaxBytes < csShortenedBytes then MaxBytes := csShortenedBytes;
    Report := ReportText(Shorter, StepPos);
    if Length(Report) > MaxBytes then
      Change(ReplyPos + 1, Length(Report), Shortened(Report, 'output', MaxBytes));
  end;

begin
  SavedBytes := 0;
  ChangedCount := 0;
  Shorter := Conversation;
  Shorter.Messages := Copy(Conversation.Messages);
  Shorter.Steps := Copy(Conversation.Steps);
  StepPos := 1;
  while StepPos < FirstKept do
  begin
    PicturesLeft := MaxInt;
    Inc(SavedBytes, TakeOutPictures(Shorter, StepPos, PicturesLeft));
    IsChanged := PicturesLeft < MaxInt;
    if StepKind(Shorter, StepPos) = skReply then ShortenReply(0);
    if IsChanged then Inc(ChangedCount);
    Inc(StepPos);
  end;
  LastReply := LastReplyStep(Shorter);
  if (LastReply > 0) and (LastReply >= FirstKept) then
  begin
    StepPos := LastReply;
    IsChanged := false;
    if StepBytes(Shorter, StepPos) > KeptBytes then ShortenReply(KeptBytes);
    if IsChanged then Inc(ChangedCount);
  end;
  if SavedBytes < MinSavedBytes then exit(0);
  Conversation := Shorter;
  Result := ChangedCount;
end;

// The latest task when it is an old step other than a summary, else 0.
function OldLatestTask(const Conversation: TNCConversation;
  FirstKept: integer): integer;
begin
  Result := High(Conversation.Steps);
  while (Result > 0) and (StepKind(Conversation, Result) = skReply) do Dec(Result);
  if (Result >= FirstKept) or
    ((Result > 0) and IsSummary(TaskText(Conversation, Result))) then Result := 0;
end;

function OldStepsText(const Conversation: TNCConversation; FirstKept: integer;
  out StepCount: integer): string;
var
  StepPos, LatestTask, ReplyPos: integer;
  Text, Report: string;

  procedure Add(const TagName, Content: string);
  begin
    Result := Result + '<' + TagName + '>' + Content + '</' + TagName + '>' +
      LineEnding;
  end;

begin
  Result := '';
  StepCount := 0;
  LatestTask := OldLatestTask(Conversation, FirstKept);
  for StepPos := 1 to FirstKept - 1 do
  begin
    Result := Result + '<step>' + LineEnding;
    if StepKind(Conversation, StepPos) = skReply then
    begin
      ReplyPos := Conversation.Steps[StepPos].MessageCount;
      Text := Conversation.Messages[ReplyPos].Content;
      // Without the reasoning, which is all of it when AnswerStart is 0.
      if AnswerStart(Text) = 0 then Text := ''
      else Text := Trim(Copy(Text, AnswerStart(Text), MaxInt));
      Add('model_output', Text);
      Report := ReportText(Conversation, StepPos);
      // The files do not last as long as the summary.
      if Report <> '' then Add('result', WithoutOutputFiles(Report, {OnlyRemoved=}false));
      Inc(StepCount);
    end
    else
    begin
      Text := TaskText(Conversation, StepPos);
      if IsSummary(Text) then Add('compressed_history', Text)
      else
      begin
        Add('user_message', Text);
        if StepPos <> LatestTask then Inc(StepCount);
      end;
    end;
    Result := Result + '</step>' + LineEnding;
  end;
end;

procedure ReplaceOldSteps(var Conversation: TNCConversation; FirstKept: integer;
  const Summary: string);
var
  Old, New: TNCConversation;
  LatestTask, StepPos, MarkCount: integer;
  JoinedPos: integer;  // the message whose end goes into the first user message
  Joined: string;      // what the kept steps have of it
  JoinedPictures: TNCPictures; // and what they have of its pictures
  FirstMessage: string;
  FirstPictures: TNCPictures;

  procedure AddMark(MessageCount, LastLength, PictureCount: integer;
    const PendingReport: string);
  begin
    New.Steps[MarkCount].MessageCount := MessageCount;
    New.Steps[MarkCount].LastLength := LastLength;
    New.Steps[MarkCount].PictureCount := PictureCount;
    New.Steps[MarkCount].PendingReport := PendingReport;
    Inc(MarkCount);
  end;

begin
  Old := Conversation;
  New := Default(TNCConversation);
  LatestTask := OldLatestTask(Old, FirstKept);
  JoinedPos := Old.Steps[FirstKept].MessageCount - 1;
  JoinedPictures := nil;
  case StepKind(Old, FirstKept) of
    skNewTask:
    begin
      Inc(JoinedPos);
      Joined := csSeparator + Old.Messages[JoinedPos].Content;
      JoinedPictures := Old.Messages[JoinedPos].Pictures;
    end;
    skJoinedTask:
    begin
      Joined := Copy(Old.Messages[JoinedPos].Content,
        Old.Steps[FirstKept].LastLength + 1, MaxInt);
      JoinedPictures := Copy(Old.Messages[JoinedPos].Pictures,
        Old.Steps[FirstKept].PictureCount, MaxInt);
    end;
    skReply: Joined := '';
  end;

  New.PendingReport := Old.PendingReport;
  SetLength(New.Steps, 2 + Ord(LatestTask > 0) + Length(Old.Steps) - FirstKept);
  New.Steps[0] := Old.Steps[0];
  MarkCount := 1;
  FirstMessage := FirstTask(Old);
  FirstPictures := StepPictures(Old, 0);
  AddMark(2, Length(FirstMessage), Length(FirstPictures), '');
  FirstMessage := FirstMessage + csSeparator + csSummaryOpen + LineEnding +
    Summary + LineEnding + csSummaryClose;
  if LatestTask > 0 then
  begin
    AddMark(2, Length(FirstMessage), Length(FirstPictures), '');
    FirstMessage := FirstMessage + csSeparator + TaskText(Old, LatestTask);
    AddPictures(FirstPictures, StepPictures(Old, LatestTask));
  end;
  FirstMessage := FirstMessage + Joined;
  AddPictures(FirstPictures, JoinedPictures);

  for StepPos := FirstKept to High(Old.Steps) do
    with Old.Steps[StepPos] do
      if MessageCount = JoinedPos then
        AddMark(2, Length(FirstMessage) - Length(Joined),
          Length(FirstPictures) - Length(JoinedPictures), PendingReport)
      else if MessageCount = JoinedPos + 1 then
        AddMark(2, Length(FirstMessage) - Length(Old.Messages[JoinedPos].Content) +
          LastLength, Length(FirstPictures) -
          Length(Old.Messages[JoinedPos].Pictures) + PictureCount, PendingReport)
      else AddMark(MessageCount - JoinedPos + 1, LastLength, PictureCount,
        PendingReport);

  New.Messages := Copy(Old.Messages, JoinedPos - 1, MaxInt);
  New.Messages[0] := Old.Messages[0];
  New.Messages[1] := NCMessage(nrUser, FirstMessage);
  New.Messages[1].Pictures := FirstPictures;
  Conversation := New;
end;

procedure LeaveOutOldSteps(var Conversation: TNCConversation; FirstKept: integer;
  KeepsSummary: boolean);
var
  StepPos: integer;
  Summary, Text: string;
begin
  Summary := '';
  if KeepsSummary then
    for StepPos := 1 to FirstKept - 1 do
    begin
      if StepKind(Conversation, StepPos) = skReply then continue;
      Text := TrimLeft(TaskText(Conversation, StepPos));
      if not IsSummary(Text) then continue;
      Delete(Text, 1, Length(csSummaryOpen));
      Summary := Trim(Copy(Text, 1, Pos(csSummaryClose, Text) - 1));
    end;
  if not AnsiEndsStr(csLeftOutNote, Summary) then
    Summary := Trim(Summary + LineEnding + csLeftOutNote);
  ReplaceOldSteps(Conversation, FirstKept, Summary);
end;

end.
