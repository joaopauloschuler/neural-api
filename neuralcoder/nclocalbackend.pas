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

// Messages as the chat template of ChatFormat takes them: the system prompt
// opens the first user message where the template has no system role.
function MessagesForTemplate(ChatFormat: TNeuralChatFormat;
  const Messages: TNCMessages): TChatMessages;

implementation

uses
  SysUtils, StrUtils, nctags;

const
  csRoleNames: array[TNCRole] of string = ('system', 'user', 'assistant');

function MessagesForTemplate(ChatFormat: TNeuralChatFormat;
  const Messages: TNCMessages): TChatMessages;
var
  MessagePos, SystemCount, TextStart: integer;
  Content: string;
begin
  SystemCount := 0;
  if (ChatFormat in [cfGemma, cfMistral]) and (Length(Messages) > 1) and
    (Messages[0].Role = nrSystem) then SystemCount := 1;
  SetLength(Result, Length(Messages) - SystemCount);
  for MessagePos := SystemCount to High(Messages) do
  begin
    Content := Messages[MessagePos].Content;
    if (SystemCount = 1) and (MessagePos = 1) then
      Content := Messages[0].Content + LineEnding + LineEnding + Content;
    // These templates frame the reasoning themselves: a <think> left in the
    // content would be a second one, or one without an end.
    if (Messages[MessagePos].Role = nrAssistant) and
      (ChatFormat in [cfQwen3_5, cfQwen3_8]) then
    begin
      TextStart := AnswerStart(Content);
      if TextStart = 0 then Content := ''
      else Content := Copy(Content, TextStart, MaxInt);
    end;
    Result[MessagePos - SystemCount] := ChatMessage(
      csRoleNames[Messages[MessagePos].Role], Content);
  end;
end;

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
  ContextLength: integer;
begin
  ChatMessages := MessagesForTemplate(FEngine.ChatFormat, Messages);
  ContextLength := FEngine.SeqLen;
  FScanner := TNCStopScanner.Create(StopStrings, OnText);
  try
    try
      if PromptOpensReasoning(ChatMessages) then
        FScanner.Add(csReasoningOpen + LineEnding);
      FEngine.ChatReply(ChatMessages, FEngine.Opt);
    except
      on E: ENeuralChatError do raise ENCBackendError.Create(E.Message);
    end;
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
