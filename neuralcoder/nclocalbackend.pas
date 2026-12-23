unit nclocalbackend;

(*
nclocalbackend: a checkpoint loaded into this process through TChatEngine. The
only NeuralCoder unit that uses the units of neural/.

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
  ncbackend, neuralchat, neuralchatengine;

type
  // Coded by Claude (AI).
  TNCLocalBackend = class(TNCBackend)
  private
    FEngine: TChatEngine;
    FScanner: TNCStopScanner; // of the Generate call in progress
    procedure TakeToken(const S: string);
    // True when the chat template already opened the <think> section, so that
    // the reply starts inside it.
    function PromptOpensReasoning(const ChatMessages: TChatMessages): boolean;
  public
    // Loads the checkpoint Options names; raises ENCBackendError when it
    // cannot. OnNotice receives the progress lines of the engine.
    constructor Create(const Options: TChatOptions; OnNotice: TNCTextEvent);
    destructor Destroy(); override;
    function Generate(const Messages: TNCMessages;
      const StopStrings: array of string;
      OnText: TNCTextEvent): TNCReply; override;
  end;

implementation

uses
  SysUtils, StrUtils, nctags;

const
  csRoleNames: array[TNCRole] of string = ('system', 'user', 'assistant');

constructor TNCLocalBackend.Create(const Options: TChatOptions;
  OnNotice: TNCTextEvent);
var
  ErrorMsg: string;
begin
  inherited Create();
  if LowerCase(Options.FormatName) = 'raw' then
    raise ENCBackendError.Create('--format raw has no chat roles;' +
      ' NeuralCoder needs a chat format');
  FEngine := TChatEngine.Create();
  FEngine.OnToken := @TakeToken;
  FEngine.OnNotice := OnNotice;
  if not FEngine.LoadModel(Options, ErrorMsg) then
    raise ENCBackendError.Create(ErrorMsg);
end;

destructor TNCLocalBackend.Destroy();
begin
  FEngine.Free;
  inherited Destroy();
end;

procedure TNCLocalBackend.TakeToken(const S: string);
begin
  FScanner.Add(S);
  // The engine has no stop strings. Its decode loop ends normally once the
  // conversation is as long as SeqLen; raising from here would end it too, but
  // drop the KV cache, and every step would prefill the whole conversation.
  if FScanner.Stopped then FEngine.SeqLen := 0;
end;

function TNCLocalBackend.PromptOpensReasoning(
  const ChatMessages: TChatMessages): boolean;
begin
  Result := AnsiEndsStr(csReasoningOpen, TrimRight(ApplyChatTemplate(
    FEngine.ChatFormat, ChatMessages, ChatTemplateOptions(
    {AddGenerationPrompt=}true, {ContinueFinalMessage=}false,
    FEngine.Opt.ReasoningEffort))));
end;

function TNCLocalBackend.Generate(const Messages: TNCMessages;
  const StopStrings: array of string; OnText: TNCTextEvent): TNCReply;
var
  ChatMessages: TChatMessages;
  MessagePos, ContextLength: integer;
begin
  SetLength(ChatMessages, Length(Messages));
  for MessagePos := 0 to High(Messages) do
    ChatMessages[MessagePos] := ChatMessage(
      csRoleNames[Messages[MessagePos].Role], Messages[MessagePos].Content);
  ContextLength := FEngine.SeqLen;
  FScanner := TNCStopScanner.Create(StopStrings, OnText);
  try
    if PromptOpensReasoning(ChatMessages) then
      FScanner.Add(csReasoningOpen + LineEnding);
    FEngine.ChatReply(ChatMessages, FEngine.Opt);
    Result.Text := FScanner.Text;
    if FEngine.ContextFull then Result.StopReason := nsrContextFull
    else if FScanner.Stopped then Result.StopReason := nsrStopString
    else if FEngine.LastFinishReason = 'stop' then
      Result.StopReason := nsrEndOfReply
    else Result.StopReason := nsrTokenLimit;
  finally
    FEngine.SeqLen := ContextLength;
    FreeAndNil(FScanner);
  end;
end;

end.
