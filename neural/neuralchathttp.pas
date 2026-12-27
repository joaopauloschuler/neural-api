unit neuralchathttp;

(*
neuralchathttp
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

// neuralchathttp -- the OpenAI-style chat endpoints over a TChatEngine, for
// the HTTP frontends (examples/ChatTerminal/ChatServer, the web UI server).
//
// TChatHTTPHandler answers POST /v1/chat/completions, POST /v1/completions
// and GET /v1/models: JSON replies, OpenAI error envelopes and SSE streaming
// ("stream":true). Its HandleRequest fits TFPHTTPServer.OnRequest directly;
// a program with more endpoints overrides RouteRequest, AddModelEntries and
// EndpointListText. The handler serves one request at a time: it keeps the
// state of the running SSE stream and drives the single KV-cache session of
// its Engine, so a threaded server must serialize every call into the
// inherited RouteRequest with one lock. Only this unit of neural/ uses
// fphttpserver.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, DateUtils, fpjson, jsonparser, fphttpserver, base64,
  neuralvolume, neuralchat, neuralchatengine;

type
  // A picture or clip of a request, still encoded: Ext is the file type the
  // loader needs ('.png', '.jpg', '.bmp', '.wav'), Data64 the base64 bytes.
  TRequestAttachment = record
    Kind: TChatAttachmentKind;
    Ext: string;
    Data64: string;
  end;
  TRequestAttachments = array of TRequestAttachment;

  // TFPHTTPServer keeps the listen Address protected; republish it so a
  // server can honor --host.
  TChatHTTPServer = class(TFPHTTPServer)
  public
    property Address;
  end;

  // TFPHTTPConnectionResponse keeps Connection protected. Streaming needs the
  // raw socket (one write per token, after SendHeaders), so the same
  // republishing trick as Address: a cast to this same-unit subclass makes
  // Connection.Socket reachable. The socket writes unbuffered and fcl-web
  // already sets MSG_NOSIGNAL, so a vanished client raises a stream error
  // instead of killing the process with SIGPIPE.
  TStreamableResponse = class(TFPHTTPConnectionResponse)
  public
    property Connection;
  end;

  // The chat endpoints over Engine (not owned). Serves one request at a time;
  // HandleRequest is an OnRequest handler, RouteRequest the override point.
  TChatHTTPHandler = class(TObject)
  public
    Engine: TChatEngine;
    ModelName: string;          // reported in responses
    RequestCount: integer;      // completion ids + console log lines
    procedure HandleRequest(Sender: TObject;
      var ARequest: TFPHTTPConnectionRequest;
      var AResponse: TFPHTTPConnectionResponse);
    // Answers the request when it is one of this handler's endpoints; false =
    // not handled (HandleRequest then answers 404). Exceptions reach the caller.
    function RouteRequest(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse): boolean; virtual;
    procedure HandleChatCompletions(Req: TJSONObject;
      AResponse: TFPHTTPConnectionResponse);
    // The chat request once its messages and attachments are decoded.
    procedure HandleChatWithAttachments(Req: TJSONObject;
      const Msgs: TChatMessages; const Atts: TChatAttachments;
      AResponse: TFPHTTPConnectionResponse);
    procedure HandleCompletions(Req: TJSONObject;
      AResponse: TFPHTTPConnectionResponse);
    procedure HandleModels(AResponse: TFPHTTPConnectionResponse);
  protected
    // Fills the /v1/models "data" array; the default lists ModelName.
    procedure AddModelEntries(Models: TJSONArray); virtual;
    // The endpoints a 404 reply names.
    function EndpointListText(): string; virtual;
    // The message of the error frame of a stream that failed after its start.
    function FailureText(E: Exception): string; virtual;
    function UsageObject(): TJSONObject;
  private
    // Live only while a streaming request is being served.
    SSEResp: TFPHTTPConnectionResponse;
    SSEHeadersSent: boolean;
    SSEChat: boolean;           // chat.completion.chunk vs text_completion
    SSEIncludeUsage: boolean;
    SSEId: string;
    SSECreated: int64;
    function StreamChunkFrame(const ContentDelta: string; WithRole: boolean;
      const FinishReason: string): string;
    procedure StreamWrite(const S: string);
    procedure StreamEnsureHeaders();
    procedure StreamTokenOut(const S: string);
    procedure StreamFinish();
    procedure RunStreaming(ChatMode: boolean; const Msgs: TChatMessages;
      const Atts: TChatAttachments;
      const PromptIds: TNeuralIntegerArray; const GenOpt: TChatOptions;
      IncludeUsage: boolean; AResponse: TFPHTTPConnectionResponse);
  end;

// Flattens a message "content" node (a string or an array of text, image_url
// and input_audio parts, text parts joined by PartSeparator) to text, each
// attachment its marker, appended to Atts.
function ContentNodeToText(ContentNode: TJSONData; MsgIdx: integer;
  out Text: string; var Atts: TRequestAttachments;
  out ErrMsg: string; const PartSeparator: string = LineEnding): boolean;
// Reads the "messages" array of a chat completions request into TChatMessages
// and its attachments (prompt order); false + ErrMsg when malformed or, unless
// ImagesInSystemOK, when a system message holds an image.
function ParseRequestMessages(Req: TJSONObject; out Msgs: TChatMessages;
  out Atts: TRequestAttachments; out ErrMsg: string;
  const PartSeparator: string = LineEnding;
  ImagesInSystemOK: boolean = true): boolean; overload;
// The same without the attachment list: their markers stay in the text.
function ParseRequestMessages(Req: TJSONObject; out Msgs: TChatMessages;
  out ErrMsg: string): boolean; overload;
// Overlays the request's sampling fields on Base (absent fields keep it) and
// reads stream / stream_options / n / stop; false + ErrMsg on a bad field.
function OverlayRequestOptions(const Base: TChatOptions; Req: TJSONObject;
  out GenOpt: TChatOptions; out ErrMsg: string; out IgnoredStop: boolean;
  out Stream: boolean; out IncludeUsage: boolean): boolean;
// Parses a request body that must be one JSON object; false + ErrMsg
// ("invalid JSON: ..." or "request body must be a JSON object") otherwise.
function ParseJSONObjectBody(const Body: string; out RequestObject: TJSONObject;
  out ErrMsg: string): boolean;
// Serializes Obj into the response as application/json and frees it.
procedure SendJSON(AResponse: TFPHTTPConnectionResponse; Code: integer;
  Obj: TJSONObject);
// Sends the OpenAI error envelope {"error":{"message","type"}} and logs it;
// a non-empty ErrorCode adds the machine-readable "code" field.
procedure SendError(AResponse: TFPHTTPConnectionResponse; Code: integer;
  const Msg: string; const ErrorCode: string = '');
// One /v1/models "data" entry naming Id.
function ModelListEntry(const Id: string): TJSONObject;

const
  // The "code" of the error a prompt longer than the context window gets.
  csContextLengthExceeded = 'context_length_exceeded';

implementation

uses
  neuralhftokenizer;

// An "image_url" part: {"url":"data:image/png;base64,..."} (or the bare
// string). Only data: URIs - the server never fetches a URL or reads a path.
function ParseImagePart(Part: TJSONObject; const Where: string;
  out Att: TRequestAttachment; out ErrMsg: string): boolean;
var
  Node: TJSONData;
  Url, Mime: string;
  Comma: integer;
begin
  Result := false;
  Node := Part.Find('image_url');
  if Assigned(Node) and (Node.JSONType = jtObject) then
    Node := TJSONObject(Node).Find('url');
  if not (Assigned(Node) and (Node.JSONType = jtString)) then
  begin
    ErrMsg := Where + '.image_url.url must be a string';
    exit;
  end;
  Url := Node.AsString;
  Comma := Pos(',', Url);
  if (Copy(Url, 1, 11) <> 'data:image/') or (Comma = 0) or
    (Copy(Url, Comma - 7, 7) <> ';base64') then
  begin
    ErrMsg := Where + '.image_url.url must be a data:image/...;base64, URI' +
      ' (the server fetches nothing)';
    exit;
  end;
  Mime := LowerCase(Copy(Url, 6, Comma - 7 - 6));
  if Mime = 'image/png' then Att.Ext := '.png'
  else if (Mime = 'image/jpeg') or (Mime = 'image/jpg') then Att.Ext := '.jpg'
  else if Mime = 'image/bmp' then Att.Ext := '.bmp'
  else
  begin
    ErrMsg := Where + ': image type "' + Mime + '" is not supported (png,' +
      ' jpeg, bmp)';
    exit;
  end;
  Att.Kind := cakImage;
  Att.Data64 := Copy(Url, Comma + 1, MaxInt);
  Result := true;
end;

// An "input_audio" part: {"input_audio":{"data":"<base64>","format":"wav"}}.
function ParseAudioPart(Part: TJSONObject; const Where: string;
  out Att: TRequestAttachment; out ErrMsg: string): boolean;
var
  Node, DataNode, FormatNode: TJSONData;
begin
  Result := false;
  Node := Part.Find('input_audio');
  DataNode := nil;
  FormatNode := nil;
  if Assigned(Node) and (Node.JSONType = jtObject) then
  begin
    DataNode := TJSONObject(Node).Find('data');
    FormatNode := TJSONObject(Node).Find('format');
  end;
  if not (Assigned(DataNode) and (DataNode.JSONType = jtString)) then
  begin
    ErrMsg := Where + '.input_audio.data must be a base64 string';
    exit;
  end;
  if not (Assigned(FormatNode) and (FormatNode.JSONType = jtString) and
    (LowerCase(FormatNode.AsString) = 'wav')) then
  begin
    ErrMsg := Where + '.input_audio.format must be "wav"';
    exit;
  end;
  Att.Kind := cakAudio;
  Att.Ext := '.wav';
  Att.Data64 := DataNode.AsString;
  Result := true;
end;

// False + ErrMsg when Text spells an attachment marker: in the prompt it
// would count as one more attachment than the request carries.
function TextFreeOfMarkers(const Text, Where: string;
  out ErrMsg: string): boolean;
var
  Kind: TChatAttachmentKind;
begin
  Result := true;
  for Kind := Low(TChatAttachmentKind) to High(TChatAttachmentKind) do
    if Pos(ChatAttachmentMarker(Kind), Text) > 0 then
    begin
      ErrMsg := Format('%s contains the reserved marker %s: send images and' +
        ' audio as image_url / input_audio parts', [Where,
        ChatAttachmentMarker(Kind)]);
      exit(false);
    end;
end;

function ContentNodeToText(ContentNode: TJSONData; MsgIdx: integer;
  out Text: string; var Atts: TRequestAttachments;
  out ErrMsg: string; const PartSeparator: string): boolean;
var
  Parts: TJSONArray;
  Part: TJSONObject;
  TypeNode, TextNode: TJSONData;
  PartIdx: integer;
  PrevText: boolean;
  Att: TRequestAttachment;
  Where: string;
begin
  Result := false;
  Text := '';
  ErrMsg := '';
  if not Assigned(ContentNode) then
  begin
    ErrMsg := Format('messages[%d].content is missing', [MsgIdx]);
    exit;
  end;
  if ContentNode.JSONType = jtString then
  begin
    Text := ContentNode.AsString;
    Result := TextFreeOfMarkers(Text, Format('messages[%d].content',
      [MsgIdx]), ErrMsg);
    exit;
  end;
  if ContentNode.JSONType <> jtArray then
  begin
    ErrMsg := Format('messages[%d].content must be a string or an array of ' +
      '{"type":"text","text":...} parts', [MsgIdx]);
    exit;
  end;
  // The OpenAI content-parts form current SDKs send by default; consecutive
  // text parts are joined with PartSeparator, any other part type is rejected.
  Parts := TJSONArray(ContentNode);
  PrevText := false;
  for PartIdx := 0 to Parts.Count - 1 do
  begin
    if Parts.Items[PartIdx].JSONType <> jtObject then
    begin
      ErrMsg := Format('messages[%d].content[%d] is not an object',
        [MsgIdx, PartIdx]);
      exit;
    end;
    Part := TJSONObject(Parts.Items[PartIdx]);
    TypeNode := Part.Find('type');
    if not (Assigned(TypeNode) and (TypeNode.JSONType = jtString)) then
    begin
      ErrMsg := Format('messages[%d].content[%d].type must be a string',
        [MsgIdx, PartIdx]);
      exit;
    end;
    Where := Format('messages[%d].content[%d]', [MsgIdx, PartIdx]);
    if (TypeNode.AsString = 'image_url') or
      (TypeNode.AsString = 'input_audio') then
    begin
      if TypeNode.AsString = 'image_url' then
      begin
        if not ParseImagePart(Part, Where, Att, ErrMsg) then exit;
      end
      else if not ParseAudioPart(Part, Where, Att, ErrMsg) then exit;
      SetLength(Atts, Length(Atts) + 1);
      Atts[High(Atts)] := Att;
      Text := Text + ChatAttachmentMarker(Att.Kind);
      PrevText := false;
      continue;
    end;
    if TypeNode.AsString <> 'text' then
    begin
      ErrMsg := Format('%s.type "%s" is not supported (text, image_url,' +
        ' input_audio)', [Where, TypeNode.AsString]);
      exit;
    end;
    TextNode := Part.Find('text');
    if not (Assigned(TextNode) and (TextNode.JSONType = jtString)) then
    begin
      ErrMsg := Format('messages[%d].content[%d].text must be a string',
        [MsgIdx, PartIdx]);
      exit;
    end;
    if not TextFreeOfMarkers(TextNode.AsString, Where + '.text', ErrMsg) then
      exit;
    if PrevText then Text := Text + PartSeparator;
    Text := Text + TextNode.AsString;
    PrevText := true;
  end;
  Result := true;
end;

function ParseRequestMessages(Req: TJSONObject; out Msgs: TChatMessages;
  out Atts: TRequestAttachments; out ErrMsg: string;
  const PartSeparator: string; ImagesInSystemOK: boolean): boolean;
var
  Node: TJSONData;
  Arr: TJSONArray;
  Item: TJSONObject;
  RoleNode: TJSONData;
  Content: string;
  MessageIdx, AttCount, AttIdx: integer;
begin
  Result := false;
  ErrMsg := '';
  SetLength(Msgs, 0);
  SetLength(Atts, 0);
  Node := Req.Find('messages');
  if not (Assigned(Node) and (Node.JSONType = jtArray)) then
  begin
    ErrMsg := '"messages" must be an array';
    exit;
  end;
  Arr := TJSONArray(Node);
  if Arr.Count = 0 then
  begin
    ErrMsg := '"messages" is empty';
    exit;
  end;
  SetLength(Msgs, Arr.Count);
  for MessageIdx := 0 to Arr.Count - 1 do
  begin
    if Arr.Items[MessageIdx].JSONType <> jtObject then
    begin
      ErrMsg := Format('messages[%d] is not an object', [MessageIdx]);
      exit;
    end;
    Item := TJSONObject(Arr.Items[MessageIdx]);
    RoleNode := Item.Find('role');
    if not (Assigned(RoleNode) and (RoleNode.JSONType = jtString) and
      (RoleNode.AsString <> '')) then
    begin
      ErrMsg := Format('messages[%d].role must be a non-empty string', [MessageIdx]);
      exit;
    end;
    AttCount := Length(Atts);
    if not ContentNodeToText(Item.Find('content'), MessageIdx, Content, Atts,
      ErrMsg, PartSeparator) then exit;
    if not ImagesInSystemOK and (RoleNode.AsString = 'system') then
      for AttIdx := AttCount to High(Atts) do
        if Atts[AttIdx].Kind = cakImage then
        begin
          ErrMsg := Format('messages[%d]: this model''s chat template takes' +
            ' no image in a system message - put it in a user message',
            [MessageIdx]);
          exit;
        end;
    Msgs[MessageIdx] := ChatMessage(RoleNode.AsString, Content);
  end;
  Result := true;
end;

function ParseRequestMessages(Req: TJSONObject; out Msgs: TChatMessages;
  out ErrMsg: string): boolean;
var
  Atts: TRequestAttachments;
begin
  Result := ParseRequestMessages(Req, Msgs, Atts, ErrMsg);
end;

// Decodes the request's attachments into volumes (through a temporary file
// of the right type, the loaders' input). The caller frees the volumes,
// also after a failure (Loaded holds what was decoded). False + ErrMsg when
// one does not decode.
function DecodeRequestAttachments(const Atts: TRequestAttachments;
  out Loaded: TChatAttachments; out ErrMsg: string): boolean;
var
  AttIdx: integer;
  TmpName: string;
  Bytes: TStringStream;
  Kind: TChatAttachmentKind;
  Guid: TGUID;
begin
  Result := false;
  ErrMsg := '';
  SetLength(Loaded, 0);
  for AttIdx := 0 to High(Atts) do
  begin
    // The loaders read files, so each attachment goes through one. Its name
    // carries a fresh GUID: another server process, or another user of a
    // shared temp folder, can neither collide with it nor plant a link there
    // in advance.
    CreateGUID(Guid);
    TmpName := IncludeTrailingPathDelimiter(GetTempDir(false)) + 'chatsrv-' +
      LowerCase(Copy(GUIDToString(Guid), 2, 36)) + Atts[AttIdx].Ext;
    try
      try
        Bytes := TStringStream.Create(DecodeStringBase64(Atts[AttIdx].Data64));
        try
          Bytes.SaveToFile(TmpName);
        finally
          Bytes.Free;
        end;
        SetLength(Loaded, Length(Loaded) + 1);
        Loaded[High(Loaded)] := ChatAttachment(Atts[AttIdx].Kind, nil);
        Loaded[High(Loaded)].Data := LoadChatAttachmentFile(TmpName, Kind);
      except
        on E: Exception do
        begin
          // A failed load leaves a nil volume: FreeAttachmentVolumes frees
          // the ones decoded before it.
          ErrMsg := Format('attachment %d: %s', [AttIdx, E.Message]);
          exit;
        end;
      end;
    finally
      if FileExists(TmpName) then DeleteFile(TmpName);
    end;
  end;
  Result := true;
end;

procedure FreeAttachmentVolumes(var Loaded: TChatAttachments);
var
  AttIdx: integer;
begin
  for AttIdx := 0 to High(Loaded) do Loaded[AttIdx].Data.Free;
  SetLength(Loaded, 0);
end;

// Absence is JSON-level, so an explicit 0.0 counts as set. Stream reports a
// literal "stream":true, IncludeUsage "stream_options":{"include_usage":true}.
function OverlayRequestOptions(const Base: TChatOptions; Req: TJSONObject;
  out GenOpt: TChatOptions; out ErrMsg: string; out IgnoredStop: boolean;
  out Stream: boolean; out IncludeUsage: boolean): boolean;
var
  Node, SubNode: TJSONData;
begin
  Result := false;
  ErrMsg := '';
  IgnoredStop := false;
  Stream := false;
  IncludeUsage := false;
  GenOpt := Base;
  // Only a literal JSON boolean is accepted (not a string "true", a 1, a
  // null...): a client that asked for SSE in a spelling we would silently
  // read as false must fail loudly, never sit waiting on a JSON body it
  // will mis-parse as an SSE stream (or the other way around).
  Node := Req.Find('stream');
  if Assigned(Node) then
  begin
    if Node.JSONType <> jtBoolean then
    begin
      ErrMsg := '"stream" must be a JSON boolean';
      exit;
    end;
    Stream := Node.AsBoolean;
  end;
  // stream_options is only meaningful on a streaming request (the OpenAI
  // API rejects it otherwise too); include_usage asks for the usage chunk
  // before [DONE].
  Node := Req.Find('stream_options');
  if Assigned(Node) then
  begin
    if Node.JSONType <> jtObject then
    begin
      ErrMsg := '"stream_options" must be an object';
      exit;
    end;
    if not Stream then
    begin
      ErrMsg := '"stream_options" requires "stream": true';
      exit;
    end;
    SubNode := TJSONObject(Node).Find('include_usage');
    if Assigned(SubNode) then
    begin
      if SubNode.JSONType <> jtBoolean then
      begin
        ErrMsg := '"stream_options.include_usage" must be a JSON boolean';
        exit;
      end;
      IncludeUsage := SubNode.AsBoolean;
    end;
  end;
  // AsFloat, not AsInteger: 1.0 must pass, 1.5 must not round to "close
  // enough", and a huge value must not overflow Round into a 500.
  Node := Req.Find('n');
  if Assigned(Node) and
    not ((Node.JSONType = jtNumber) and (Node.AsFloat = 1.0)) then
  begin
    ErrMsg := 'only "n": 1 is supported';
    exit;
  end;
  Node := Req.Find('temperature');
  if Assigned(Node) and (Node.JSONType = jtNumber) then
    GenOpt.Temperature := Node.AsFloat;
  Node := Req.Find('top_p');
  if Assigned(Node) and (Node.JSONType = jtNumber) then
    GenOpt.TopP := Node.AsFloat;
  // A request top_k maps to the HF-style WEIGHTED top-k (this library's plain
  // top-k draws uniformly - the same mapping generation_config top_k gets).
  // Range-checked through AsFloat first so an absurd value 400s instead of
  // overflowing Round into a 500.
  Node := Req.Find('top_k');
  if Assigned(Node) and (Node.JSONType = jtNumber) then
  begin
    if (Node.AsFloat < 0) or (Node.AsFloat > 1e9) then
    begin
      ErrMsg := 'top_k out of range';
      exit;
    end;
    GenOpt.TopK := Node.AsInteger;
    GenOpt.WeightedTopK := true;
  end;
  Node := Req.Find('min_p');
  if Assigned(Node) and (Node.JSONType = jtNumber) then
    GenOpt.MinP := Node.AsFloat;
  Node := Req.Find('repetition_penalty');
  if Assigned(Node) and (Node.JSONType = jtNumber) then
    GenOpt.RepetitionPenalty := Node.AsFloat;
  Node := Req.Find('frequency_penalty');
  if Assigned(Node) and (Node.JSONType = jtNumber) then
    GenOpt.FrequencyPenalty := Node.AsFloat;
  Node := Req.Find('presence_penalty');
  if Assigned(Node) and (Node.JSONType = jtNumber) then
    GenOpt.PresencePenalty := Node.AsFloat;
  // max_tokens is the classic name, max_completion_tokens the newer one;
  // when both are present the newer wins. Same range stance as top_k.
  Node := Req.Find('max_completion_tokens');
  if not (Assigned(Node) and (Node.JSONType = jtNumber)) then
    Node := Req.Find('max_tokens');
  if Assigned(Node) and (Node.JSONType = jtNumber) then
  begin
    if (Node.AsFloat < 1) or (Node.AsFloat > 1e9) then
    begin
      ErrMsg := 'max_tokens must be between 1 and 1e9';
      exit;
    end;
    GenOpt.MaxNewTokens := Node.AsInteger;
  end;
  IgnoredStop := Assigned(Req.Find('stop'));
  Result := true;
end;

function ParseJSONObjectBody(const Body: string; out RequestObject: TJSONObject;
  out ErrMsg: string): boolean;
var
  Parser: TJSONParser;
  Root: TJSONData;
begin
  Result := false;
  RequestObject := nil;
  ErrMsg := '';
  Root := nil;
  if not IsJSONNestingWithin(Body) then
  begin
    ErrMsg := Format(csJSONNestsTooDeepText, ['the request body', csMaxJSONDepth]);
    exit;
  end;
  try
    Parser := TJSONParser.Create(HFDecodeUnicodeEscapes(Body, true), []);
    try
      Root := Parser.Parse();
    finally
      Parser.Free;
    end;
  except
    on E: Exception do
    begin
      ErrMsg := 'invalid JSON: ' + E.Message;
      exit;
    end;
  end;
  if not (Assigned(Root) and (Root.JSONType = jtObject)) then
  begin
    Root.Free;
    ErrMsg := 'request body must be a JSON object';
    exit;
  end;
  RequestObject := TJSONObject(Root);
  Result := true;
end;

// fpjson's AsJSON does the string escaping, so reply text with
// quotes/newlines/UTF-8 is safe.
procedure SendJSON(AResponse: TFPHTTPConnectionResponse; Code: integer;
  Obj: TJSONObject);
begin
  try
    AResponse.Code := Code;
    AResponse.ContentType := 'application/json';
    AResponse.Content := Obj.AsJSON;
  finally
    Obj.Free;
  end;
end;

procedure SendError(AResponse: TFPHTTPConnectionResponse; Code: integer;
  const Msg: string; const ErrorCode: string);
var
  Root, Err: TJSONObject;
  Kind: string;
begin
  if Code >= 500 then Kind := 'server_error'
  else Kind := 'invalid_request_error';
  Err := TJSONObject.Create(['message', Msg, 'type', Kind]);
  if ErrorCode <> '' then Err.Add('code', ErrorCode);
  Root := TJSONObject.Create(['error', Err]);
  SendJSON(AResponse, Code, Root);
  WriteLn('[error ', Code, '] ', Msg);
end;

function ModelListEntry(const Id: string): TJSONObject;
begin
  Result := TJSONObject.Create([
    'id', Id,
    'object', 'model',
    'created', DateTimeToUnix(Now, false),
    'owned_by', 'neural-api']);
end;

{ TChatHTTPHandler }

// The OpenAI usage fields plus two of this server (null when unmeasured):
// time_to_first_token_ms and tokens_per_second (decode after the first token).
function TChatHTTPHandler.UsageObject(): TJSONObject;
begin
  Result := TJSONObject.Create([
    'prompt_tokens', Engine.LastPromptTokens,
    'completion_tokens', Engine.LastCompletionTokens,
    'total_tokens', Engine.LastPromptTokens + Engine.LastCompletionTokens]);
  if Engine.LastCompletionTokens > 0 then
    Result.Add('time_to_first_token_ms', TJSONInt64Number.Create(Engine.LastTTFTMs))
  else Result.Add('time_to_first_token_ms', TJSONNull.Create());
  if Engine.LastDecodeMs > 0 then
    Result.Add('tokens_per_second',
      Engine.LastDecodeTokens * 1000.0 / Engine.LastDecodeMs)
  else Result.Add('tokens_per_second', TJSONNull.Create());
end;

// ---------------------------------------------------------------------------
// Streaming (SSE): one "data: {chunk}" frame per decoded token, then a
// finish_reason frame, an optional usage frame, and "data: [DONE]".
// ---------------------------------------------------------------------------

// One SSE frame: a chat.completion.chunk with a delta (chat mode) or a
// text_completion chunk whose "text" is the delta.
function TChatHTTPHandler.StreamChunkFrame(const ContentDelta: string;
  WithRole: boolean; const FinishReason: string): string;
var
  Root, Choice, Delta: TJSONObject;
  ObjKind: string;
begin
  // Chat deltas: {"role":"assistant","content":""} on the first frame,
  // {"content": token} afterwards, {} with the finish_reason on the last.
  if SSEChat then
  begin
    Delta := TJSONObject.Create();
    if WithRole then
    begin
      Delta.Add('role', 'assistant');
      Delta.Add('content', '');
    end
    else if ContentDelta <> '' then
      Delta.Add('content', ContentDelta);
    Choice := TJSONObject.Create(['index', 0, 'delta', Delta]);
    ObjKind := 'chat.completion.chunk';
  end
  else
  begin
    Choice := TJSONObject.Create(['index', 0, 'text', ContentDelta]);
    ObjKind := 'text_completion';
  end;
  if FinishReason = '' then
    Choice.Add('finish_reason', TJSONNull.Create())
  else
    Choice.Add('finish_reason', FinishReason);
  Root := TJSONObject.Create([
    'id', SSEId,
    'object', ObjKind,
    'created', SSECreated,
    'model', ModelName,
    'choices', TJSONArray.Create([Choice])]);
  try
    Result := 'data: ' + Root.AsJSON + #10#10;
  finally
    Root.Free;
  end;
end;

// Unbuffered socket write: each frame is on the wire before the next token
// decodes. A disconnected client raises here, which aborts generation.
procedure TChatHTTPHandler.StreamWrite(const S: string);
begin
  // MSG_NOSIGNAL (set by fcl-web) turns a dead socket into an exception that
  // reaches the engine's exception path instead of a SIGPIPE.
  if (SSEResp = nil) or (S = '') then exit;
  try
    TStreamableResponse(SSEResp).Connection.Socket.WriteBuffer(S[1], Length(S));
  except
    // No further frame is tried: it could wait for a second send timeout.
    SSEResp := nil;
    raise;
  end;
end;

// Sends the SSE headers once, with the first token, so a failure before
// decoding starts can still be answered with an ordinary JSON 400.
procedure TChatHTTPHandler.StreamEnsureHeaders();
begin
  if SSEHeadersSent then exit;
  // No Content-Length is set, so none is emitted: the stream ends when the
  // connection closes after [DONE] (fcl-web 3.2.2 closes after every request).
  SSEResp.Code := 200;
  SSEResp.ContentType := 'text/event-stream';
  SSEResp.SetCustomHeader('Cache-Control', 'no-cache');
  SSEResp.SetCustomHeader('Connection', 'close');
  // Set first: a socket that fails these writes ends the reply like a client
  // that left mid-stream, not as an error answer to nobody.
  SSEHeadersSent := true;
  SSEResp.SendHeaders();
  // The first chat chunk carries the role so clients can build the
  // assistant message before any text arrives (api.openai.com does this).
  if SSEChat then StreamWrite(StreamChunkFrame('', true, ''));
end;

// The engine's OnToken sink while a streaming request is served.
procedure TChatHTTPHandler.StreamTokenOut(const S: string);
begin
  StreamEnsureHeaders();
  if S <> '' then StreamWrite(StreamChunkFrame(S, false, ''));
end;

// Trailer after a successful generation: the finish_reason frame, the usage
// frame when stream_options.include_usage asked for it, then [DONE].
procedure TChatHTTPHandler.StreamFinish();
var
  Root: TJSONObject;
begin
  // A zero-token reply arrives here without headers sent: role chunk plus
  // finish frame, no content frames.
  StreamEnsureHeaders();
  StreamWrite(StreamChunkFrame('', false, Engine.LastFinishReason));
  if SSEIncludeUsage then
  begin
    Root := TJSONObject.Create([
      'id', SSEId,
      'object', 'chat.completion.chunk',
      'created', SSECreated,
      'model', ModelName,
      'choices', TJSONArray.Create(),
      'usage', UsageObject()]);
    if not SSEChat then Root.Strings['object'] := 'text_completion';
    try
      StreamWrite('data: ' + Root.AsJSON + #10#10);
    finally
      Root.Free;
    end;
  end;
  StreamWrite('data: [DONE]'#10#10);
  SSEResp := nil;
end;

function TChatHTTPHandler.FailureText(E: Exception): string;
begin
  Result := E.ClassName + ': ' + E.Message;
end;

// Serves one streaming generation: ChatMode picks ChatReply(Msgs, Atts), else
// GenerateFromIds(PromptIds); the unused arguments are nil.
procedure TChatHTTPHandler.RunStreaming(ChatMode: boolean;
  const Msgs: TChatMessages; const Atts: TChatAttachments;
  const PromptIds: TNeuralIntegerArray;
  const GenOpt: TChatOptions; IncludeUsage: boolean;
  AResponse: TFPHTTPConnectionResponse);
var
  TStart: QWord;
  Err: TJSONObject;
  Kind, What: string;
begin
  Inc(RequestCount);
  if ChatMode then
  begin
    SSEId := 'chatcmpl-' + IntToStr(RequestCount);
    Kind := 'chat.completion';
    What := 'conversation';
  end
  else
  begin
    SSEId := 'cmpl-' + IntToStr(RequestCount);
    Kind := 'text_completion';
    What := 'prompt';
  end;
  SSEChat := ChatMode;
  SSECreated := DateTimeToUnix(Now, false);
  SSEIncludeUsage := IncludeUsage;
  SSEResp := AResponse;
  SSEHeadersSent := false;
  TStart := GetTickCount64();
  Engine.OnToken := @StreamTokenOut;
  try
    try
      if ChatMode and (Length(Atts) > 0) then
        Engine.ChatReply(Msgs, Atts, GenOpt)
      else if ChatMode then
        Engine.ChatReply(Msgs, GenOpt)
      else
        Engine.GenerateFromIds(PromptIds, GenOpt);
    finally
      Engine.OnToken := nil;
    end;
  except
    on E: ENeuralChatError do
    begin
      // Template rendering fails before any decode step, so nothing is on
      // the wire yet and a plain 400 is still possible.
      SSEResp := nil;
      SendError(AResponse, 400, 'chat template error: ' + E.Message);
      exit;
    end;
    on E: Exception do
    begin
      // After the status line is on the wire the failure can only be reported
      // in-band: a best-effort "data: {error}" frame, then the connection
      // closes. The engine has invalidated its KV cache on this path.
      if not SSEHeadersSent then
      begin
        SSEResp := nil;
        raise; // the HandleRequest catch-all turns it into a JSON 500
      end;
      Err := TJSONObject.Create(['error', TJSONObject.Create([
        'message', FailureText(E),
        'type', 'server_error'])]);
      try
        try
          StreamWrite('data: ' + Err.AsJSON + #10#10);
        except
          // the usual cause IS a dead client socket - nothing to tell it
        end;
      finally
        Err.Free;
      end;
      SSEResp := nil;
      WriteLn('[error mid-stream] ', E.ClassName, ': ', E.Message);
      exit;
    end;
  end;
  if Engine.ContextFull then
  begin
    // The engine bails out before the first decode step, so no frame has
    // been written and this is still a plain JSON 400.
    SSEResp := nil;
    SendError(AResponse, 400, Format('prompt is %d tokens but the context' +
      ' window is %d - shorten the %s or relaunch with a larger --ctx',
      [Engine.LastPromptTokens, Engine.SeqLen, What]),
      csContextLengthExceeded);
    exit;
  end;
  StreamFinish();
  WriteLn(Format('[%s %d streamed] %d prompt + %d completion tokens,' +
    ' %.1fs, finish %s', [Kind, RequestCount, Engine.LastPromptTokens,
    Engine.LastCompletionTokens, (GetTickCount64() - TStart) / 1000,
    Engine.LastFinishReason]));
end;

procedure TChatHTTPHandler.HandleChatCompletions(Req: TJSONObject;
  AResponse: TFPHTTPConnectionResponse);
var
  Msgs: TChatMessages;
  ReqAtts: TRequestAttachments;
  Atts: TChatAttachments;
  ErrMsg, PartSeparator: string;
  IsQwen3VL: boolean;
begin
  if Engine.RawMode then
  begin
    SendError(AResponse, 400, 'the server was launched with --format raw' +
      ' (no chat template) - use POST /v1/completions');
    exit;
  end;
  // The Qwen3.5 template joins text parts with nothing and refuses an image
  // in a system message.
  IsQwen3VL := Engine.MMConfig.Family = cafQwen3VL;
  if IsQwen3VL then PartSeparator := '' else PartSeparator := LineEnding;
  if not ParseRequestMessages(Req, Msgs, ReqAtts, ErrMsg, PartSeparator,
    not IsQwen3VL) then
  begin
    SendError(AResponse, 400, ErrMsg);
    exit;
  end;
  if (Length(ReqAtts) > 0) and not (Engine.HasMM and Engine.MMMarkersOK) then
  begin
    SendError(AResponse, 400, 'image_url / input_audio parts need a' +
      ' checkpoint with a vision or audio tower that is on');
    exit;
  end;
  if not DecodeRequestAttachments(ReqAtts, Atts, ErrMsg) then
  begin
    FreeAttachmentVolumes(Atts);
    SendError(AResponse, 400, ErrMsg);
    exit;
  end;
  try
    HandleChatWithAttachments(Req, Msgs, Atts, AResponse);
  finally
    FreeAttachmentVolumes(Atts);
  end;
end;

procedure TChatHTTPHandler.HandleChatWithAttachments(Req: TJSONObject;
  const Msgs: TChatMessages; const Atts: TChatAttachments;
  AResponse: TFPHTTPConnectionResponse);
var
  GenOpt: TChatOptions;
  Reply, ErrMsg: string;
  IgnoredStop, Stream, IncludeUsage: boolean;
  Root, Choice, Msg: TJSONObject;
  TStart: QWord;
begin
  if not OverlayRequestOptions(Engine.Opt, Req, GenOpt, ErrMsg,
    IgnoredStop, Stream, IncludeUsage) then
  begin
    SendError(AResponse, 400, ErrMsg);
    exit;
  end;
  if IgnoredStop then
    WriteLn('[request "stop" ignored - the engine stops on EOS and the chat',
      ' format''s end-of-turn marker]');
  if Stream then
  begin
    RunStreaming(true, Msgs, Atts, nil, GenOpt, IncludeUsage, AResponse);
    exit;
  end;
  TStart := GetTickCount64();
  try
    if Length(Atts) > 0 then Reply := Engine.ChatReply(Msgs, Atts, GenOpt)
    else Reply := Engine.ChatReply(Msgs, GenOpt);
  except
    on E: ENeuralChatError do
    begin
      // e.g. a system message on a chat format without a system role, or
      // attachments that do not pair up with their markers.
      SendError(AResponse, 400, 'chat template error: ' + E.Message);
      exit;
    end;
  end;
  if Engine.ContextFull then
  begin
    SendError(AResponse, 400, Format('prompt is %d tokens but the context' +
      ' window is %d - shorten the conversation or relaunch with a larger' +
      ' --ctx', [Engine.LastPromptTokens, Engine.SeqLen]),
      csContextLengthExceeded);
    exit;
  end;
  Inc(RequestCount);
  Msg := TJSONObject.Create(['role', 'assistant', 'content', Reply]);
  Choice := TJSONObject.Create(['index', 0, 'message', Msg,
    'finish_reason', Engine.LastFinishReason]);
  Root := TJSONObject.Create([
    'id', 'chatcmpl-' + IntToStr(RequestCount),
    'object', 'chat.completion',
    'created', DateTimeToUnix(Now, false),
    'model', ModelName,
    'choices', TJSONArray.Create([Choice]),
    'usage', UsageObject()]);
  SendJSON(AResponse, 200, Root);
  WriteLn(Format('[chat.completion %d] %d prompt + %d completion tokens,' +
    ' %.1fs, finish %s', [RequestCount, Engine.LastPromptTokens,
    Engine.LastCompletionTokens, (GetTickCount64() - TStart) / 1000,
    Engine.LastFinishReason]));
end;

procedure TChatHTTPHandler.HandleCompletions(Req: TJSONObject;
  AResponse: TFPHTTPConnectionResponse);
var
  Node: TJSONData;
  GenOpt: TChatOptions;
  PromptIds: TNeuralIntegerArray;
  Reply, ErrMsg: string;
  IgnoredStop, Stream, IncludeUsage: boolean;
  Root, Choice: TJSONObject;
  TStart: QWord;
begin
  Node := Req.Find('prompt');
  if not (Assigned(Node) and (Node.JSONType = jtString)) then
  begin
    SendError(AResponse, 400, '"prompt" must be a string');
    exit;
  end;
  if not OverlayRequestOptions(Engine.Opt, Req, GenOpt, ErrMsg,
    IgnoredStop, Stream, IncludeUsage) then
  begin
    SendError(AResponse, 400, ErrMsg);
    exit;
  end;
  if IgnoredStop then
    WriteLn('[request "stop" ignored - the engine stops on EOS]');
  TStart := GetTickCount64();
  // No chat template: the prompt is encoded verbatim and the model continues
  // it (the ChatTerminal --format raw path, available in every server mode).
  PromptIds := Engine.Tokenizer.Encode(Node.AsString);
  if Length(PromptIds) = 0 then
  begin
    // A BOS-less tokenizer encodes '' to zero ids; there is no last token
    // to feed the first decode step, so decoding cannot start.
    SendError(AResponse, 400, '"prompt" encodes to 0 tokens');
    exit;
  end;
  if Stream then
  begin
    RunStreaming(false, nil, nil, PromptIds, GenOpt, IncludeUsage, AResponse);
    exit;
  end;
  Reply := Engine.GenerateFromIds(PromptIds, GenOpt);
  if Engine.ContextFull then
  begin
    SendError(AResponse, 400, Format('prompt is %d tokens but the context' +
      ' window is %d - shorten the prompt or relaunch with a larger --ctx',
      [Engine.LastPromptTokens, Engine.SeqLen]),
      csContextLengthExceeded);
    exit;
  end;
  Inc(RequestCount);
  Choice := TJSONObject.Create(['index', 0, 'text', Reply,
    'finish_reason', Engine.LastFinishReason]);
  Root := TJSONObject.Create([
    'id', 'cmpl-' + IntToStr(RequestCount),
    'object', 'text_completion',
    'created', DateTimeToUnix(Now, false),
    'model', ModelName,
    'choices', TJSONArray.Create([Choice]),
    'usage', UsageObject()]);
  SendJSON(AResponse, 200, Root);
  WriteLn(Format('[text_completion %d] %d prompt + %d completion tokens,' +
    ' %.1fs, finish %s', [RequestCount, Engine.LastPromptTokens,
    Engine.LastCompletionTokens, (GetTickCount64() - TStart) / 1000,
    Engine.LastFinishReason]));
end;

procedure TChatHTTPHandler.AddModelEntries(Models: TJSONArray);
begin
  Models.Add(ModelListEntry(ModelName));
end;

procedure TChatHTTPHandler.HandleModels(AResponse: TFPHTTPConnectionResponse);
var
  Models: TJSONArray;
begin
  Models := TJSONArray.Create();
  AddModelEntries(Models);
  SendJSON(AResponse, 200, TJSONObject.Create(['object', 'list', 'data', Models]));
end;

function TChatHTTPHandler.EndpointListText(): string;
begin
  Result := 'POST /v1/chat/completions, POST /v1/completions, GET /v1/models';
end;

function TChatHTTPHandler.RouteRequest(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse): boolean;
var
  Path, ErrMsg: string;
  Root: TJSONObject;
begin
  Result := true;
  Path := ARequest.URI;
  if (ARequest.Method = 'GET') and (Path = '/v1/models') then
  begin
    HandleModels(AResponse);
    exit;
  end;
  if (ARequest.Method = 'POST') and
    ((Path = '/v1/chat/completions') or (Path = '/v1/completions')) then
  begin
    if not ParseJSONObjectBody(ARequest.Content, Root, ErrMsg) then
    begin
      SendError(AResponse, 400, ErrMsg);
      exit;
    end;
    try
      if Path = '/v1/chat/completions' then
        HandleChatCompletions(Root, AResponse)
      else
        HandleCompletions(Root, AResponse);
    finally
      Root.Free;
    end;
    exit;
  end;
  Result := false;
end;

procedure TChatHTTPHandler.HandleRequest(Sender: TObject;
  var ARequest: TFPHTTPConnectionRequest;
  var AResponse: TFPHTTPConnectionResponse);
begin
  try
    if not RouteRequest(ARequest, AResponse) then
      SendError(AResponse, 404, 'no such endpoint: ' + ARequest.Method + ' ' +
        ARequest.URI + ' (' + EndpointListText() + ')');
  except
    // Nothing may escape into the accept loop: any unexpected failure
    // becomes a 500 and the server keeps serving.
    on E: Exception do
      SendError(AResponse, 500, E.ClassName + ': ' + E.Message);
  end;
end;

end.
