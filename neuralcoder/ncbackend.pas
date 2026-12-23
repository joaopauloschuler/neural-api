unit ncbackend;

(*
ncbackend: what the agent loop needs from a language model, local or remote.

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
  SysUtils, nctags;

type
  ENCBackendError = class(Exception);

  TNCRole = (nrSystem, nrUser, nrAssistant);

  TNCMessage = record
    Role: TNCRole;
    Content: string;
  end;
  TNCMessages = array of TNCMessage;

  TNCStopReason = (
    nsrEndOfReply,   // the model ended its reply (also: a stop string the
                     // backend cannot tell from an ordinary end)
    nsrStopString,   // the reply reached one of the stop strings
    nsrTokenLimit,   // the reply was cut at the output token limit
    nsrContextFull,  // the conversation does not fit the context length
    nsrStopped       // StopCheck ended the reply; Text is what came before
  );

  TNCReply = record
    Text: string;    // ends with the stop string when the backend knows it
    StopReason: TNCStopReason;
  end;

  TNCTextEvent = procedure(const S: string) of object;

  // True when the work in progress has to end; may be called from any thread.
  TNCStopCheck = function(): boolean of object;

  // A language model that answers a conversation.
  // Coded by Claude (AI).
  TNCBackend = class(TObject)
  private
    FStopCheck: TNCStopCheck;
  protected
    FInputTokens, FOutputTokens: integer;
  public
    // For Generate, which asks it often and ends the reply early once true.
    function StopRequested(): boolean;
    // One assistant reply. OnText (may be nil) receives the text as it is
    // generated; raises ENCBackendError when no reply can be produced.
    function Generate(const Messages: TNCMessages;
      const StopStrings: array of string;
      OnText: TNCTextEvent): TNCReply; virtual; abstract;
    // Tokens the model can hold, the conversation and its reply; 0 when unknown.
    function ContextLength(): integer; virtual;
    // Tokens of Messages; this one estimates them from the bytes.
    function CountTokens(const Messages: TNCMessages): integer; virtual;
    // The agent loop sets it for each Generate call; nil never stops.
    property StopCheck: TNCStopCheck read FStopCheck write FStopCheck;
    // Tokens of the last reply, 0 when the backend does not report them.
    property InputTokens: integer read FInputTokens;
    property OutputTokens: integer read FOutputTokens;
  end;

  // Forwards streamed text up to and including the first stop string that
  // follows the reasoning section of the reply and is not inside a file tag.
  // Coded by Claude (AI).
  TNCStopScanner = class(TObject)
  private
    FStopStrings: array of string;
    FMaxStopLength: integer;
    FOnText: TNCTextEvent;
    FText: string;
    FStopped: boolean;
    FScanFrom: integer;           // everything before it is settled
    FIsInFile, FIsInBlock: boolean; // FScanFrom is inside a file tag / a block
    FFileTagKind: TNCFileTagKind;
    // Where the first stop string ends, 0 when there is none yet.
    function FindStopEnd(): integer;
  public
    constructor Create(const StopStrings: array of string; OnText: TNCTextEvent);
    // Takes the next piece of the reply; ignored once Stopped.
    procedure Add(const Chunk: string);
    property Text: string read FText;
    property Stopped: boolean read FStopped;
  end;

const
  csBytesPerToken = 3; // of the estimate; CHARS_PER_TOKEN of bpsa
  csRoleNames: array[TNCRole] of string = ('system', 'user', 'assistant');
  // Environment variables of the API keys; the commands of the model do not get them.
  csOpenAIKeyVariable = 'OPENAI_API_KEY';
  csAnthropicKeyVariable = 'ANTHROPIC_API_KEY';

function NCMessage(Role: TNCRole; const Content: string): TNCMessage;
// Bytes of all contents.
function MessageBytes(const Messages: TNCMessages): Int64;

implementation

uses
  StrUtils;

function NCMessage(Role: TNCRole; const Content: string): TNCMessage;
begin
  Result.Role := Role;
  Result.Content := Content;
end;

function MessageBytes(const Messages: TNCMessages): Int64;
var
  Message: TNCMessage;
begin
  Result := 0;
  for Message in Messages do Inc(Result, Length(Message.Content));
end;

{ TNCBackend }

function TNCBackend.ContextLength(): integer;
begin
  Result := 0;
end;

function TNCBackend.CountTokens(const Messages: TNCMessages): integer;
begin
  Result := MessageBytes(Messages) div csBytesPerToken;
end;

function TNCBackend.StopRequested(): boolean;
begin
  Result := Assigned(FStopCheck) and FStopCheck();
end;

{ TNCStopScanner }

constructor TNCStopScanner.Create(const StopStrings: array of string;
  OnText: TNCTextEvent);
var
  StopPos: integer;
begin
  inherited Create();
  FOnText := OnText;
  SetLength(FStopStrings, Length(StopStrings));
  for StopPos := 0 to High(StopStrings) do
  begin
    FStopStrings[StopPos] := StopStrings[StopPos];
    if FMaxStopLength < Length(StopStrings[StopPos]) then
      FMaxStopLength := Length(StopStrings[StopPos]);
  end;
end;

function TNCStopScanner.FindStopEnd(): integer;
var
  Tag: TNCOpeningTag;
  TagState: TNCOpeningTagState;
  StopPos, FoundPos, HoldFrom: integer;

  // The text from HoldFrom on may be the start of a tag: it is read again.
  procedure Settle();
  begin
    if FScanFrom < HoldFrom then FScanFrom := HoldFrom;
  end;

begin
  repeat
    Result := 0;
    if FIsInFile then
    begin
      FoundPos := FindClosingTag(FFileTagKind, FText, FScanFrom);
      if FoundPos = 0 then
      begin
        HoldFrom := Length(FText) - Length(ClosingTag(FFileTagKind)) + 2;
        Settle();
        exit;
      end;
      FScanFrom := FoundPos + Length(ClosingTag(FFileTagKind));
      FIsInFile := false;
    end;
    for StopPos := 0 to High(FStopStrings) do
    begin
      FoundPos := PosEx(FStopStrings[StopPos], FText, FScanFrom);
      if FoundPos = 0 then continue;
      Inc(FoundPos, Length(FStopStrings[StopPos]) - 1);
      if (Result = 0) or (FoundPos < Result) then Result := FoundPos;
    end;
    // Inside a block, a file tag is text of the block.
    TagState := otsNone;
    if not FIsInBlock then
      TagState := NextOpeningTag(FText, FScanFrom, {MayContinue=}true, Tag);
    if (TagState <> otsWhole) or ((Result > 0) and (Result < Tag.TagStart)) then
    begin
      HoldFrom := Length(FText) - FMaxStopLength + 2;
      if (TagState = otsCut) and (Tag.TagStart < HoldFrom) then
        HoldFrom := Tag.TagStart;
      Settle();
      exit;
    end;
    FScanFrom := Tag.BodyStart;
    if Tag.Kind in [ntkRunCode, ntkFinalAnswer] then FIsInBlock := true
    else if not Tag.MayBeMention then
    begin
      FIsInFile := true;
      FFileTagKind := Tag.Kind;
    end;
  until false;
end;

procedure TNCStopScanner.Add(const Chunk: string);
var
  PreviousLength, SearchFrom, StopEnd: integer;
begin
  if FStopped or (Chunk = '') then exit;
  PreviousLength := Length(FText);
  FText := FText + Chunk;
  SearchFrom := AnswerStart(FText);
  if SearchFrom > 0 then
  begin
    if FScanFrom < SearchFrom then FScanFrom := SearchFrom;
    StopEnd := FindStopEnd();
    if StopEnd > 0 then
    begin
      FStopped := true;
      SetLength(FText, StopEnd);
    end;
  end;
  if Assigned(FOnText) then
    FOnText(Copy(FText, PreviousLength + 1, MaxInt));
end;

end.
