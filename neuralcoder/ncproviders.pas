unit ncproviders;

(*
ncproviders: the OpenAI (chat completions) and Anthropic (messages) providers, and
the options that select one.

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
  Classes, fpjson, ncbackend, nchttpbackend;

const
  csOpenAIEndpoint = 'https://api.openai.com/v1';
  csAnthropicEndpoint = 'https://api.anthropic.com';
  csAnthropicVersion = '2026-10-21';
  csAnthropicModel = 'claude-opus-5-6';
  csAnthropicEffort = 'medium';
  // The API requires a limit, which also covers the reasoning of the model. This
  // is the maximum of the default model, as its documentation advises for coding.
  csAnthropicMaxTokens = 128000;
  csEffortNames: array[0..4] of string = ('low', 'medium', 'high', 'xhigh', 'max');
  csContextLengthFlag = '--context-length';
  csContextLengthVariable = 'NEURALCODER_CONTEXT_LENGTH';
  csOmittedEffort = 'omit'; // sends no effort: some models refuse the field
  csKeyVariables: array[TNCProvider] of string = ('', csOpenAIKeyVariable,
    csAnthropicKeyVariable);

type
  // POST {endpoint}/chat/completions, also served by ChatServer.
  // Coded by Claude (AI).
  TNCOpenAIBackend = class(TNCHttpBackend)
  protected
    function RequestURL(): string; override;
    procedure AddProviderHeaders(Headers: TStrings); override;
    function BuildRequest(const Messages: TNCMessages): TJSONObject; override;
    procedure DecodeEvent(Event: TJSONObject); override;
  end;

  // POST {endpoint}/v1/messages.
  // Coded by Claude (AI).
  TNCAnthropicBackend = class(TNCHttpBackend)
  protected
    function RequestURL(): string; override;
    procedure AddProviderHeaders(Headers: TStrings); override;
    function BuildRequest(const Messages: TNCMessages): TJSONObject; override;
    procedure DecodeEvent(Event: TJSONObject); override;
  end;

function NCProviderFromName(const Name: string; out Provider: TNCProvider): boolean;
// Fills the defaults of the provider; returns what is wrong, '' when nothing.
function CompleteProviderOptions(var Options: TNCProviderOptions): string;
// Sets the context length of a provider: the one of the command line, already in
// Options, else EnvironmentValue. Warning tells of a value that is ignored.
procedure ResolveContextLength(var Options: TNCProviderOptions;
  const EnvironmentValue: string; out Warning: string);
// A backend for a provider other than npLocal.
function CreateProviderBackend(const Options: TNCProviderOptions;
  Transport: TNCHttpTransport = nil): TNCHttpBackend;

implementation

uses
  SysUtils, StrUtils, base64, ncapproval;

type
  TPictureObject = function(const Picture: TNCPicture): TJSONObject;

// MessageObject; with Pictures, its content is a list: the pictures, then the text.
function PictureMessageObject(Role: TNCRole; const Content: string;
  const Pictures: TNCPictures; PictureObject: TPictureObject): TJSONObject;
var
  Parts: TJSONArray;
  Picture: TNCPicture;
begin
  if Length(Pictures) = 0 then exit(MessageObject(Role, Content));
  Parts := TJSONArray.Create();
  for Picture in Pictures do Parts.Add(PictureObject(Picture));
  Parts.Add(TJSONObject.Create(['type', 'text', 'text', JSONString(Content)]));
  Result := TJSONObject.Create(['role', csRoleNames[Role], 'content', Parts]);
end;

function OpenAIPicture(const Picture: TNCPicture): TJSONObject;
begin
  Result := TJSONObject.Create(['type', 'image_url', 'image_url',
    TJSONObject.Create(['url', 'data:image/png;base64,' +
    EncodeStringBase64(Picture.PNG)])]);
end;

function AnthropicPicture(const Picture: TNCPicture): TJSONObject;
begin
  Result := TJSONObject.Create(['type', 'image', 'source', TJSONObject.Create([
    'type', 'base64', 'media_type', 'image/png', 'data',
    EncodeStringBase64(Picture.PNG)])]);
end;

function NCProviderFromName(const Name: string; out Provider: TNCProvider): boolean;
var
  NamePos: integer;
begin
  NamePos := AnsiIndexText(Name, csProviderNames);
  Result := NamePos >= 0;
  if Result then Provider := TNCProvider(NamePos)
  else Provider := npLocal;
end;

function CompleteProviderOptions(var Options: TNCProviderOptions): string;
var
  HasOwnEndpoint: boolean;
begin
  if Options.Provider = npLocal then
  begin
    if Options.Effort <> '' then
      exit('--effort needs --provider openai or anthropic (a local model takes' +
        ' --reasoning-effort)');
    if (Options.Model <> '') or (Options.Endpoint <> '') then
      exit('--model and --endpoint need --provider openai or anthropic');
    if Options.ContextLength > 0 then
      exit(csContextLengthFlag + ' needs --provider openai or anthropic (--ctx' +
        ' sets the one of a local model)');
    if Options.Pictures = nswOn then
      exit('--pictures on needs --provider openai or anthropic');
    exit('');
  end;
  if (Options.Effort <> '') and (Options.Effort <> csOmittedEffort) and
    not AnsiMatchStr(Options.Effort, csEffortNames) then
    exit('--effort takes low, medium, high, xhigh, max or ' + csOmittedEffort);
  HasOwnEndpoint := Options.Endpoint <> '';
  if Options.Provider = npOpenAI then
  begin
    if not HasOwnEndpoint then Options.Endpoint := csOpenAIEndpoint;
    if Options.Model = '' then exit('--provider openai needs --model NAME');
  end
  else
  begin
    if not HasOwnEndpoint then Options.Endpoint := csAnthropicEndpoint;
    if Options.Model = '' then Options.Model := csAnthropicModel;
    if Options.Effort = '' then Options.Effort := csAnthropicEffort;
    if Options.HasTemperature then
      exit('the Anthropic API has no temperature: --temperature cannot be used');
  end;
  if Options.Effort = csOmittedEffort then Options.Effort := '';
  if not AnsiStartsText('http://', Options.Endpoint) and
    not AnsiStartsText('https://', Options.Endpoint) then
    exit('--endpoint has to start with http:// or https://');
  while AnsiEndsStr('/', Options.Endpoint) do
    SetLength(Options.Endpoint, Length(Options.Endpoint) - 1);
  if (Options.Key = '') and
    not ((Options.Provider = npOpenAI) and HasOwnEndpoint) then
    exit('--provider ' + csProviderNames[Options.Provider] +
      ' needs the environment variable ' + csKeyVariables[Options.Provider]);
  Result := '';
end;

procedure ResolveContextLength(var Options: TNCProviderOptions;
  const EnvironmentValue: string; out Warning: string);
begin
  Warning := '';
  if Options.Provider = npLocal then exit;
  Options.ContextLengthSource := csContextLengthFlag;
  if (Options.ContextLength > 0) or (EnvironmentValue = '') then exit;
  Options.ContextLengthSource := csContextLengthVariable;
  if TryStrToInt(Trim(EnvironmentValue), Options.ContextLength) and
    (Options.ContextLength > 0) then exit;
  Options.ContextLength := 0;
  Warning := csContextLengthVariable + ' is ignored: it is no whole number above 0';
end;

function CreateProviderBackend(const Options: TNCProviderOptions;
  Transport: TNCHttpTransport): TNCHttpBackend;
begin
  if Options.Provider = npAnthropic then
    Result := TNCAnthropicBackend.Create(Options, Transport)
  else Result := TNCOpenAIBackend.Create(Options, Transport);
end;

{ TNCOpenAIBackend }

function TNCOpenAIBackend.RequestURL(): string;
begin
  Result := FOptions.Endpoint + '/chat/completions';
end;

procedure TNCOpenAIBackend.AddProviderHeaders(Headers: TStrings);
begin
  if FOptions.Key <> '' then
    Headers.Add('Authorization: Bearer ' + FOptions.Key);
end;

function TNCOpenAIBackend.BuildRequest(const Messages: TNCMessages): TJSONObject;
var
  MessageArray: TJSONArray;
  MessagePos: integer;
begin
  Result := TJSONObject.Create();
  Result.Add('model', JSONString(FOptions.Model));
  Result.Add('stream', true);
  // Servers behind --endpoint may refuse fields they do not know.
  if FOptions.Endpoint = csOpenAIEndpoint then
    Result.Add('stream_options', TJSONObject.Create(['include_usage', true]));
  if FOptions.HasTemperature then Result.Add('temperature', FOptions.Temperature);
  if FOptions.MaxTokens > 0 then
  begin
    // Newer OpenAI models refuse max_tokens; other servers may know only that.
    if FOptions.Endpoint = csOpenAIEndpoint then
      Result.Add('max_completion_tokens', FOptions.MaxTokens)
    else Result.Add('max_tokens', FOptions.MaxTokens);
  end;
  if FOptions.Effort <> '' then Result.Add('reasoning_effort', FOptions.Effort);
  MessageArray := TJSONArray.Create();
  Result.Add('messages', MessageArray);
  for MessagePos := 0 to High(Messages) do
    with Messages[MessagePos] do
      MessageArray.Add(PictureMessageObject(Role, Content, Pictures, @OpenAIPicture));
end;

procedure TNCOpenAIBackend.DecodeEvent(Event: TJSONObject);
var
  FinishReason: string;
begin
  FInputTokens := JSONCount(Event, 'usage.prompt_tokens', FInputTokens);
  FOutputTokens := JSONCount(Event, 'usage.completion_tokens', FOutputTokens);
  TakeText(JSONText(Event, 'choices[0].delta.content'));
  FinishReason := JSONText(Event, 'choices[0].finish_reason');
  if FinishReason = 'length' then FStopReason := nsrTokenLimit
  else if FinishReason = 'content_filter' then
    raise ENCBackendError.Create('the content filter of the server stopped the' +
      ' reply');
end;

{ TNCAnthropicBackend }

function TNCAnthropicBackend.RequestURL(): string;
begin
  Result := FOptions.Endpoint + '/v1/messages';
end;

procedure TNCAnthropicBackend.AddProviderHeaders(Headers: TStrings);
begin
  Headers.Add('x-api-key: ' + FOptions.Key);
  Headers.Add('anthropic-version: ' + csAnthropicVersion);
end;

function TNCAnthropicBackend.BuildRequest(
  const Messages: TNCMessages): TJSONObject;
var
  MessageArray: TJSONArray;
  MessagePos: integer;
  SystemText, Content: string;
  Pictures: TNCPictures;
  Role: TNCRole;

  procedure AddMerged();
  begin
    if Content <> '' then MessageArray.Add(PictureMessageObject(Role, Content, Pictures,
      @AnthropicPicture));
    Pictures := nil;
    Content := '';
  end;

  procedure Join(var Text: string; const Next: string);
  begin
    if Text <> '' then Text := Text + LineEnding + LineEnding;
    Text := Text + Next;
  end;

begin
  Result := TJSONObject.Create();
  Result.Add('model', JSONString(FOptions.Model));
  Result.Add('stream', true);
  if FOptions.MaxTokens > 0 then Result.Add('max_tokens', FOptions.MaxTokens)
  else Result.Add('max_tokens', csAnthropicMaxTokens);
  if FOptions.Effort <> '' then
    Result.Add('output_config', TJSONObject.Create(['effort', FOptions.Effort]));
  MessageArray := TJSONArray.Create();
  Result.Add('messages', MessageArray);
  SystemText := '';
  Content := '';
  Pictures := nil;
  Role := nrUser;
  for MessagePos := 0 to High(Messages) do
  begin
    // The API refuses a message without text, such as a reply that reached the
    // token limit while the model was reasoning.
    if Trim(Messages[MessagePos].Content) = '' then continue;
    if Messages[MessagePos].Role = nrSystem then
    begin
      Join(SystemText, Messages[MessagePos].Content);
      continue;
    end;
    if Messages[MessagePos].Role <> Role then AddMerged();
    Role := Messages[MessagePos].Role;
    Join(Content, Messages[MessagePos].Content);
    AddPictures(Pictures, Messages[MessagePos].Pictures);
  end;
  AddMerged();
  if SystemText <> '' then Result.Add('system', JSONString(SystemText));
end;

procedure TNCAnthropicBackend.DecodeEvent(Event: TJSONObject);
var
  EventType, StopReason, Category: string;
begin
  EventType := JSONText(Event, 'type');
  if EventType = 'message_start' then
    FInputTokens := JSONCount(Event, 'message.usage.input_tokens', 0)
  else if EventType = 'content_block_delta' then
  begin
    if JSONText(Event, 'delta.type') = 'text_delta' then
      TakeText(JSONText(Event, 'delta.text'));
  end
  else if EventType = 'message_delta' then
  begin
    FInputTokens := JSONCount(Event, 'usage.input_tokens', FInputTokens);
    FOutputTokens := JSONCount(Event, 'usage.output_tokens', FOutputTokens);
    StopReason := JSONText(Event, 'delta.stop_reason');
    if StopReason = 'max_tokens' then FStopReason := nsrTokenLimit
    else if StopReason = 'model_context_window_exceeded' then
      FStopReason := nsrContextFull
    else if StopReason = 'refusal' then
    begin
      Category := JSONText(Event, 'delta.stop_details.category');
      if Category <> '' then Category := ' (' + Category + ')';
      raise ENCBackendError.Create('the model declined to answer' + Category);
    end;
  end
  else if EventType = 'message_stop' then EndReply();
end;

end.
