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

  // A picture as the model gets it.
  TNCPicture = record
    PNG: string;            // the bytes of the file; '' in an event
    Width, Height: integer; // of PNG
    Name: string;           // of the file it was made from
    OriginalWidth, OriginalHeight: integer; // of that file, 0 when unknown
  end;
  TNCPictures = array of TNCPicture;

  TNCMessage = record
    Role: TNCRole;
    Content: string;
    Pictures: TNCPictures;  // of a user message; they come before Content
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
    FMaxReplyTokens: integer;
    FAvoidsReasoning, FIsSingleRequest: boolean;
  protected
    FInputTokens, FOutputTokens: integer;
    FCachedTokens, FCacheWriteTokens: integer;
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
    // Whether Generate gives the model the pictures of Messages; false here.
    function TakesPictures(): boolean; virtual;
    // The agent loop sets it for each Generate call; nil never stops.
    property StopCheck: TNCStopCheck read FStopCheck write FStopCheck;
    // The agent loop sets both for a request that needs only a short text.
    // MaxReplyTokens limits the reply besides the limit of the backend; 0 for none.
    property MaxReplyTokens: integer read FMaxReplyTokens write FMaxReplyTokens;
    // Asks for no reasoning, or for little of it where it cannot be turned off.
    property AvoidsReasoning: boolean read FAvoidsReasoning write FAvoidsReasoning;
    // The agent loop sets it for a request that no later one continues, so that
    // nobody pays for a place in the prompt cache of the provider.
    property IsSingleRequest: boolean read FIsSingleRequest write FIsSingleRequest;
    // Tokens of the last reply, 0 when the backend does not report them.
    // InputTokens is the whole input, with the two parts below.
    property InputTokens: integer read FInputTokens;
    // Read from the prompt cache of the provider, and written to it.
    property CachedTokens: integer read FCachedTokens;
    property CacheWriteTokens: integer read FCacheWriteTokens;
    property OutputTokens: integer read FOutputTokens;
  end;

  // Forwards streamed text up to and including the first stop string that
  // follows the reasoning section of the reply and is not inside a file tag.
  // Behind a file tag it goes on to the first visible character behind the block, so that
  // ParseReply can tell a block of the model from one that the file quotes.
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
    FHasFile: boolean;            // a file tag, or a mention of one, came before
    FBlockKind: TNCTagKind;       // of the block that FIsInBlock stands for
    FBlockEnd: integer;           // no visible character between the block and here
    // Whether FStopStrings[StopPos] is only text at FScanFrom: behind a file tag, the
    // closing tag of a block that is not the open one.
    function IsStopText(StopPos: integer): boolean;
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
// Bytes of all contents; a picture counts as text with as many tokens.
function MessageBytes(const Messages: TNCMessages): Int64;
// The text bytes that Pictures count as.
function PictureBytes(const Pictures: TNCPictures): Int64;
function PictureCount(const Messages: TNCMessages): integer;
procedure AddPictures(var Target: TNCPictures; const Added: TNCPictures);

implementation

uses
  StrUtils;

function NCMessage(Role: TNCRole; const Content: string): TNCMessage;
begin
  Result.Role := Role;
  Result.Content := Content;
  Result.Pictures := nil;
end;

// The visual tokens of an Anthropic model: one per started patch of 28x28 pixels.
// The service scales a larger picture down to the maximum. Source: "Resolution and
// token cost" in platform.claude.com/docs/en/build-with-claude/vision
function PictureTokens(Width, Height: integer): integer;
const
  csPatchSide = 28;
  csMaxPictureTokens = 4784;
begin
  Result := ((Width + csPatchSide - 1) div csPatchSide) *
    ((Height + csPatchSide - 1) div csPatchSide);
  if Result > csMaxPictureTokens then Result := csMaxPictureTokens;
end;

function PictureBytes(const Pictures: TNCPictures): Int64;
var
  Picture: TNCPicture;
begin
  Result := 0;
  for Picture in Pictures do
    Inc(Result, PictureTokens(Picture.Width, Picture.Height) * csBytesPerToken);
end;

function PictureCount(const Messages: TNCMessages): integer;
var
  Message: TNCMessage;
begin
  Result := 0;
  for Message in Messages do Inc(Result, Length(Message.Pictures));
end;

procedure AddPictures(var Target: TNCPictures; const Added: TNCPictures);
var
  Picture: TNCPicture;
begin
  for Picture in Added do Insert(Picture, Target, Length(Target));
end;

function MessageBytes(const Messages: TNCMessages): Int64;
var
  Message: TNCMessage;
begin
  Result := 0;
  for Message in Messages do
    Inc(Result, Length(Message.Content) + PictureBytes(Message.Pictures));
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

function TNCBackend.TakesPictures(): boolean;
begin
  Result := false;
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

function TNCStopScanner.IsStopText(StopPos: integer): boolean;
begin
  Result := FHasFile and ((FStopStrings[StopPos] = csRunCodeClose) or
    (FStopStrings[StopPos] = csFinalAnswerClose)) and
    not (FIsInBlock and (FStopStrings[StopPos] = ClosingTag(FBlockKind)));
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
      if IsStopText(StopPos) then continue;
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
    if Tag.Kind in [ntkRunCode, ntkFinalAnswer] then
    begin
      FIsInBlock := true;
      FBlockKind := Tag.Kind;
      continue;
    end;
    FHasFile := true;
    if Tag.MayBeMention then continue;
    FIsInFile := true;
    FFileTagKind := Tag.Kind;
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
    StopEnd := 0;
    if FBlockEnd = 0 then
    begin
      StopEnd := FindStopEnd();
      if (StopEnd > 0) and FHasFile and FIsInBlock and
        AnsiEndsStr(ClosingTag(FBlockKind), Copy(FText, 1, StopEnd)) then
      begin
        FBlockEnd := StopEnd;
        StopEnd := 0;
      end;
    end;
    // An ASCII character, so that no other one is cut.
    while (FBlockEnd > 0) and (StopEnd = 0) and (FBlockEnd < Length(FText)) do
    begin
      Inc(FBlockEnd);
      if FText[FBlockEnd] in ['!'..'~'] - ['`'] then StopEnd := FBlockEnd;
    end;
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
