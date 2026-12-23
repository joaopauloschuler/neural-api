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
  SysUtils;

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
    nsrContextFull   // the conversation does not fit the context length
  );

  TNCReply = record
    Text: string;    // ends with the stop string when the backend knows it
    StopReason: TNCStopReason;
  end;

  TNCTextEvent = procedure(const S: string) of object;

  // A language model that answers a conversation.
  // Coded by Claude (AI).
  TNCBackend = class(TObject)
  public
    // One assistant reply. OnText (may be nil) receives the text as it is
    // generated; raises ENCBackendError when no reply can be produced.
    function Generate(const Messages: TNCMessages;
      const StopStrings: array of string;
      OnText: TNCTextEvent): TNCReply; virtual; abstract;
  end;

  // Forwards streamed text up to and including the first stop string that
  // follows the reasoning section of the reply.
  // Coded by Claude (AI).
  TNCStopScanner = class(TObject)
  private
    FStopStrings: array of string;
    FMaxStopLength: integer;
    FOnText: TNCTextEvent;
    FText: string;
    FStopped: boolean;
  public
    constructor Create(const StopStrings: array of string; OnText: TNCTextEvent);
    // Takes the next piece of the reply; ignored once Stopped.
    procedure Add(const Chunk: string);
    property Text: string read FText;
    property Stopped: boolean read FStopped;
  end;

function NCMessage(Role: TNCRole; const Content: string): TNCMessage;

implementation

uses
  StrUtils, nctags;

function NCMessage(Role: TNCRole; const Content: string): TNCMessage;
begin
  Result.Role := Role;
  Result.Content := Content;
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

procedure TNCStopScanner.Add(const Chunk: string);
var
  PreviousLength, SearchFrom, StopPos, FoundPos, StopEnd: integer;
begin
  if FStopped or (Chunk = '') then exit;
  PreviousLength := Length(FText);
  FText := FText + Chunk;
  SearchFrom := AnswerStart(FText);
  if SearchFrom > 0 then
  begin
    // A stop string may have started in the earlier chunks.
    if SearchFrom < PreviousLength - FMaxStopLength + 2 then
      SearchFrom := PreviousLength - FMaxStopLength + 2;
    StopEnd := 0;
    for StopPos := 0 to High(FStopStrings) do
    begin
      FoundPos := PosEx(FStopStrings[StopPos], FText, SearchFrom);
      if FoundPos = 0 then continue;
      Inc(FoundPos, Length(FStopStrings[StopPos]) - 1);
      if (StopEnd = 0) or (FoundPos < StopEnd) then StopEnd := FoundPos;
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
