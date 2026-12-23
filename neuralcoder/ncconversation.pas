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
  csMinReducedBytes = 4096;      // min_compression_chars
  csShortenedBytes = 500;        // what its summary prompt shows of a long reply

  // Shares of the context length without a counterpart in bpsa. The kept steps get
  // half of csContextFraction; the system prompt, the tasks, the summary and new
  // steps share the other half.
  csKeptFraction = 0.375;
  csReducedFraction = 0.6;       // a reduction that ends above it is not enough

  csSummaryOpen = '[COMPRESSED HISTORY - earlier steps summarized]';
  csSummaryClose = '[END COMPRESSED HISTORY]';

type
  // The conversation before a step (a task, a reply or a summary) was added to it.
  TNCStepMark = record
    MessageCount: integer;
    LastLength: integer;   // of the last message, which a task may have joined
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

// Cuts long outputs and file bodies: of the old steps, and of the last reply when it
// exceeds KeptBytes. Returns the steps changed, 0 when it saves too little.
function ShortenSteps(var Conversation: TNCConversation; FirstKept: integer;
  KeptBytes: Int64): integer;
// The old steps as text for the model that summarises them. StepCount leaves out
// what stays or was a summary before; 0 when there is nothing to summarise.
function OldStepsText(const Conversation: TNCConversation; FirstKept: integer;
  out StepCount: integer): string;
// Puts Summary in the place of the old steps, as one step that joins the first
// task. The latest task stays too. OldStepsText has to give a StepCount above 0.
procedure ReplaceOldSteps(var Conversation: TNCConversation; FirstKept: integer;
  const Summary: string);
// Tokens as a percentage of ContextLength, which is above 0.
function ContextPercent(Tokens, ContextLength: integer): integer;
// The task that starts the conversation; needs a second step.
function FirstTask(const Conversation: TNCConversation): string;
// Whether the text of a step is a summary made by ReplaceOldSteps.
function IsSummary(const StepText: string): boolean;

implementation

uses
  SysUtils, StrUtils, nctags, nccommand;

const
  csSeparator = LineEnding + LineEnding; // as TNCAgentLoop.AddMessage

function ContextPercent(Tokens, ContextLength: integer): integer;
begin
  Result := Round(100 * Tokens / ContextLength);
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

function StepBytes(const Conversation: TNCConversation; StepPos: integer): integer;
begin
  if StepKind(Conversation, StepPos) <> skReply then
    exit(Length(TaskText(Conversation, StepPos)));
  Result := Length(ReportText(Conversation, StepPos)) + Length(
    Conversation.Messages[Conversation.Steps[StepPos].MessageCount].Content);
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

// A text that was shortened to MaxBytes before stays as it is.
function Shortened(const S, What: string; MaxBytes: integer): string;
begin
  if Length(S) <= MaxBytes + csShortenedBytes then Result := S
  else Result := CutHeadAndTail(S, MaxBytes, What);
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
    ShortBody := Shortened(FileTag.Content, 'the file', csShortenedBytes);
    if ShortBody = FileTag.Content then continue;
    BodyStart := PosEx(FileTag.Content, Result, SearchFrom);
    Result := Copy(Result, 1, BodyStart - 1) + ShortBody +
      Copy(Result, BodyStart + Length(FileTag.Content), MaxInt);
    SearchFrom := BodyStart + Length(ShortBody);
  end;
end;

function ShortenSteps(var Conversation: TNCConversation; FirstKept: integer;
  KeptBytes: Int64): integer;
var
  Shorter: TNCConversation;
  StepPos, LastReply, SavedBytes, ChangedCount: integer;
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
    IsChanged := false;
    ReplyPos := Shorter.Steps[StepPos].MessageCount;
    Change(ReplyPos, Length(Shorter.Messages[ReplyPos].Content),
      ShortenFiles(Shorter.Messages[ReplyPos].Content));
    Dec(MaxBytes, Length(Shorter.Messages[ReplyPos].Content));
    if MaxBytes < csShortenedBytes then MaxBytes := csShortenedBytes;
    Report := ReportText(Shorter, StepPos);
    if Length(Report) > MaxBytes then
      Change(ReplyPos + 1, Length(Report), Shortened(Report, 'output', MaxBytes));
    if IsChanged then Inc(ChangedCount);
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
    if StepKind(Shorter, StepPos) = skReply then ShortenReply(0);
    Inc(StepPos);
  end;
  LastReply := LastReplyStep(Shorter);
  if (LastReply > 0) and (LastReply >= FirstKept) then
  begin
    StepPos := LastReply;
    if StepBytes(Shorter, StepPos) > KeptBytes then ShortenReply(KeptBytes);
  end;
  if SavedBytes < csMinReducedBytes then exit(0);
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
      if Report <> '' then Add('result', Report);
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
  FirstMessage: string;

  procedure AddMark(MessageCount, LastLength: integer; const PendingReport: string);
  begin
    New.Steps[MarkCount].MessageCount := MessageCount;
    New.Steps[MarkCount].LastLength := LastLength;
    New.Steps[MarkCount].PendingReport := PendingReport;
    Inc(MarkCount);
  end;

begin
  Old := Conversation;
  New := Default(TNCConversation);
  LatestTask := OldLatestTask(Old, FirstKept);
  JoinedPos := Old.Steps[FirstKept].MessageCount - 1;
  case StepKind(Old, FirstKept) of
    skNewTask:
    begin
      Inc(JoinedPos);
      Joined := csSeparator + Old.Messages[JoinedPos].Content;
    end;
    skJoinedTask: Joined := Copy(Old.Messages[JoinedPos].Content,
      Old.Steps[FirstKept].LastLength + 1, MaxInt);
    skReply: Joined := '';
  end;

  New.PendingReport := Old.PendingReport;
  SetLength(New.Steps, 2 + Ord(LatestTask > 0) + Length(Old.Steps) - FirstKept);
  New.Steps[0] := Old.Steps[0];
  MarkCount := 1;
  FirstMessage := FirstTask(Old);
  AddMark(2, Length(FirstMessage), '');
  FirstMessage := FirstMessage + csSeparator + csSummaryOpen + LineEnding +
    Summary + LineEnding + csSummaryClose;
  if LatestTask > 0 then
  begin
    AddMark(2, Length(FirstMessage), '');
    FirstMessage := FirstMessage + csSeparator + TaskText(Old, LatestTask);
  end;
  FirstMessage := FirstMessage + Joined;

  for StepPos := FirstKept to High(Old.Steps) do
    with Old.Steps[StepPos] do
      if MessageCount = JoinedPos then
        AddMark(2, Length(FirstMessage) - Length(Joined), PendingReport)
      else if MessageCount = JoinedPos + 1 then
        AddMark(2, Length(FirstMessage) - Length(Old.Messages[JoinedPos].Content) +
          LastLength, PendingReport)
      else AddMark(MessageCount - JoinedPos + 1, LastLength, PendingReport);

  New.Messages := Copy(Old.Messages, JoinedPos - 1, MaxInt);
  New.Messages[0] := Old.Messages[0];
  New.Messages[1] := NCMessage(nrUser, FirstMessage);
  Conversation := New;
end;

end.
