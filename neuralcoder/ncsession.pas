unit ncsession;

(*
ncsession: saves the conversation of an agent loop to a JSON file and loads it.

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
  SysUtils, ncagent;

type
  ENCSessionError = class(Exception);

  TNCSessionStats = record
    Turns: integer;
    Seconds: double;
    InputTokens, OutputTokens: Int64;
    CachedTokens, CacheWriteTokens: Int64; // parts of InputTokens
  end;

// Writes the conversation, without the system prompt and with the names of its pictures
// only. Provider and Model are for
// the reader of the file only.
procedure SaveSession(const FileName: string; AgentLoop: TNCAgentLoop;
  const Stats: TNCSessionStats; const Provider, Model: string);
// Replaces the conversation of AgentLoop; when it raises an exception, nothing
// changed. SavedDirectory is the working directory the session was saved in.
procedure LoadSession(const FileName: string; AgentLoop: TNCAgentLoop;
  out Stats: TNCSessionStats; out SavedDirectory: string);

implementation

uses
  fpjson, jsonparser, DateUtils, ncbackend, ncconversation, nchttpbackend, ncfiles;

const
  csSessionVersion = 1;

// JSONString without NUL, which the JSON scanner of fpc 3.2.2 drops.
function SessionString(const S: string): TJSONStringType;
begin
  // The byte is not UTF-8, so JSONString writes U+FFFD for it.
  Result := JSONString(StringReplace(S, #0, #$FF, [rfReplaceAll]));
end;

procedure SaveSession(const FileName: string; AgentLoop: TNCAgentLoop;
  const Stats: TNCSessionStats; const Provider, Model: string);
var
  Root, StepObject: TJSONObject;
  MessageArray, StepArray: TJSONArray;
  Conversation: TNCConversation;
  Position: integer;
  Text: RawByteString;
begin
  Conversation := AgentLoop.Conversation();
  DropPictures(Conversation, {KeptCount=}0);
  // The files end with the conversation of this program.
  ForgetOutputFiles(Conversation, {OnlyRemoved=}false);
  Root := TJSONObject.Create();
  try
    Root.Add('version', csSessionVersion);
    Root.Add('saved_at', DateToISO8601(LocalTimeToUniversal(Now())));
    Root.Add('provider', Provider);
    Root.Add('model', JSONString(Model));
    Root.Add('working_directory', JSONString(AgentLoop.WorkingDirectory));
    Root.Add('stats', TJSONObject.Create(['turns', Stats.Turns, 'seconds',
      Stats.Seconds, 'input_tokens', Stats.InputTokens, 'output_tokens',
      Stats.OutputTokens, 'cached_tokens', Stats.CachedTokens, 'cache_write_tokens',
      Stats.CacheWriteTokens]));
    Root.Add('pending_report', SessionString(Conversation.PendingReport));
    MessageArray := TJSONArray.Create();
    Root.Add('messages', MessageArray);
    for Position := 1 to High(Conversation.Messages) do
      MessageArray.Add(MessageObject(Conversation.Messages[Position].Role,
        SessionString(Conversation.Messages[Position].Content)));
    StepArray := TJSONArray.Create();
    Root.Add('steps', StepArray);
    for Position := 0 to High(Conversation.Steps) do
      with Conversation.Steps[Position] do
      begin
        StepObject := TJSONObject.Create();
        StepArray.Add(StepObject);
        StepObject.Add('messages_before', MessageCount - 1);
        // SessionString may lengthen the text, so its length is taken after it.
        StepObject.Add('last_length', Length(SessionString(Copy(
          Conversation.Messages[MessageCount - 1].Content, 1, LastLength))));
        StepObject.Add('pending_report', SessionString(PendingReport));
      end;
    Text := Root.FormatJSON();
  finally
    Root.Free;
  end;
  SetCodePage(Text, DefaultSystemCodePage, false);
  WriteTextFile(FileName, Text, {IsAppend=}false);
end;

// The array Name of Root with objects only.
function ObjectArray(Root: TJSONData; const Name: string): TJSONArray;
var
  Found: TJSONData;
  Position: integer;
begin
  Found := Root.FindPath(Name);
  if not (Found is TJSONArray) then
    raise ENCSessionError.Create('the session has no list of ' + Name);
  Result := TJSONArray(Found);
  for Position := 0 to Result.Count - 1 do
    if Result.Types[Position] <> jtObject then
      raise ENCSessionError.Create('the session has an invalid entry in ' + Name);
end;

// The conversation in Root, with an empty system prompt.
function ReadConversation(Root: TJSONData): TNCConversation;
var
  Entries: TJSONArray;
  Position, PreviousCount, PreviousLength: integer;
  Role: TNCRole;
begin
  Result := Default(TNCConversation);
  Result.PendingReport := JSONText(Root, 'pending_report');
  Entries := ObjectArray(Root, 'messages');
  SetLength(Result.Messages, Entries.Count + 1);
  Result.Messages[0] := NCMessage(nrSystem, '');
  for Position := 1 to Entries.Count do
  begin
    if Odd(Position) then Role := nrUser else Role := nrAssistant;
    if JSONText(Entries[Position - 1], 'role') <> csRoleNames[Role] then
      raise ENCSessionError.Create('the messages of the session do not' +
        ' alternate between user and assistant');
    if TJSONObject(Entries[Position - 1]).Find('content', jtString) = nil then
      raise ENCSessionError.Create('the session has a message without text');
    Result.Messages[Position] := NCMessage(Role,
      JSONText(Entries[Position - 1], 'content'));
  end;
  Entries := ObjectArray(Root, 'steps');
  SetLength(Result.Steps, Entries.Count);
  PreviousCount := 1;
  PreviousLength := 0;
  for Position := 0 to Entries.Count - 1 do
    with Result.Steps[Position] do
    begin
      MessageCount := JSONCount(Entries[Position], 'messages_before', -1) + 1;
      LastLength := JSONCount(Entries[Position], 'last_length', -1);
      // Steps on the same message only lengthen it: /undo-steps cuts it back.
      if MessageCount > PreviousCount then PreviousLength := 0;
      if (MessageCount < PreviousCount) or (LastLength < PreviousLength) or
        (MessageCount > Length(Result.Messages)) or (LastLength < 0) or
        ((MessageCount > 1) and
        (LastLength > Length(Result.Messages[MessageCount - 1].Content))) then
        raise ENCSessionError.Create('the session has an invalid step');
      PreviousCount := MessageCount;
      PreviousLength := LastLength;
      PendingReport := JSONText(Entries[Position], 'pending_report');
    end;
end;

procedure LoadSession(const FileName: string; AgentLoop: TNCAgentLoop;
  out Stats: TNCSessionStats; out SavedDirectory: string);
var
  Text: RawByteString;
  Root: TJSONData;
  StatsObject: TJSONData;
  Conversation: TNCConversation;
begin
  Stats := Default(TNCSessionStats);
  Text := ReadTextFile(FileName);
  SetCodePage(Text, CP_UTF8, false);
  Root := GetJSON(Text);
  try
    if not (Root is TJSONObject) then
      raise ENCSessionError.Create('the file holds no session');
    if JSONCount(Root, 'version', 0) <> csSessionVersion then
      raise ENCSessionError.CreateFmt('the file is no session of version %d',
        [csSessionVersion]);
    Conversation := ReadConversation(Root);
    SavedDirectory := JSONText(Root, 'working_directory');
    StatsObject := Root.FindPath('stats');
    if StatsObject is TJSONObject then
      with TJSONObject(StatsObject) do
      begin
        Stats.Turns := Get('turns', 0);
        Stats.Seconds := Get('seconds', 0.0);
        Stats.InputTokens := Get('input_tokens', Int64(0));
        Stats.OutputTokens := Get('output_tokens', Int64(0));
        Stats.CachedTokens := Get('cached_tokens', Int64(0));
        Stats.CacheWriteTokens := Get('cache_write_tokens', Int64(0));
      end;
  finally
    Root.Free;
  end;
  AgentLoop.RestoreConversation(Conversation);
end;

end.
