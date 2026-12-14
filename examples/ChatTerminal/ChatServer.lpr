program ChatServer;
(*
ChatServer: a minimal OpenAI-style HTTP inference server over any checkpoint
the generic importer dispatch understands (neuralpretrained.pas
BuildFromPretrained: gpt2, llama, mistral, qwen2/3, gemma/2/3, phi/phi3,
gpt_neo(x), gptj, rwkv, mamba, bloom, deepseek_v2, ...), so neural-api
models can be called from any codebase that speaks the OpenAI REST shape.

It is the HTTP sibling of the ChatTerminal REPL: both are thin frontends
over the shared engine unit neural/neuralchatengine.pas (TChatEngine), and
both take the SAME command line (model directory + sampling/memory/GPU
flags). Server-specific flags: --host (default 127.0.0.1, loopback only)
and --port (default 8080).

  ChatServer /path/to/model --temperature 0.8 --top-p 0.9 --port 8080

Endpoints (all responses application/json):

  POST /v1/chat/completions   {"messages":[{"role":...,"content":...}], ...}
       The messages array is rendered through the model's chat template
       (autodetected exactly as in ChatTerminal; --format overrides) and
       one assistant reply is generated. "stream":true streams the reply
       as OpenAI-style SSE (see STREAMING below); any non-boolean stream
       spelling is rejected with a clear error (fail loudly, never hang
       an SSE client). "n" other than 1 is rejected. Unavailable in
       --format raw.
  POST /v1/completions        {"prompt":"...", ...}
       Plain text completion: the prompt is encoded WITHOUT any chat
       template and the model continues it (the --format raw path, but
       available in every mode). Also honors "stream":true.
  POST /v1/systemone          TypeSafe/Jev typed decision request (a state plus
       typed questions in, option probabilities out; no text generated).
       The server scores it with AnyJev L0 (neural/neuralanyjev.pas) on the
       loaded chat model; --decision-level/-prior/-max-rotations tune it.
       --decision-adapter DIR scores it instead with a Kev or Open-Jev
       checkpoint (neural/neuraldecisionheads.pas) whose LoRA is merged into
       the model directory (its base); the chat endpoints then answer 501.
       The request's "model" is optional and ignored: the response's
       "model" always names the scorer that answered.
       Errors use the FastAPI {"detail": ...} body: 422 on validation and on
       a request the scorer cannot answer (e.g. a label that is not one
       token), 501 when no decision scorer is active, 500 when it fails.
  GET  /v1/models             lists the loaded model (and the decision
       scorer's model when one is active).

STREAMING: with "stream":true the reply is sent as Server-Sent Events -
one "data: {chunk JSON}" frame per decoded token (chat.completion.chunk
objects with a delta, or text_completion chunks with a text delta), a
final frame carrying finish_reason, then "data: [DONE]". This is the wire
shape the OpenAI client libraries expect from stream=True. The connection
carries "Connection: close" (fcl-web 3.2.2 serves one request per
connection anyway) and the response has no Content-Length - the stream
ends when the connection closes after [DONE].
"stream_options":{"include_usage":true} appends the usage chunk before
[DONE], as api.openai.com does. Headers are only sent when the first
token is ready, so pre-generation failures (bad template, context full)
still produce ordinary JSON 400s. If generation dies MID-stream the
server emits a best-effort "data: {"error":...}" frame and closes; the
engine invalidates its KV cache on that path, so the next request is
clean. A client that disconnects mid-stream simply aborts generation via
the failed socket write (same cache-invalidation path).

PER-REQUEST SAMPLING: temperature, top_p, top_k, min_p, repetition_penalty,
frequency_penalty, presence_penalty and max_tokens (or the newer
max_completion_tokens) may be set per request; each ABSENT field falls back
to the value resolved at server launch (explicit CLI flag >
generation_config.json > built-in fallback - the ChatTerminal precedence).
Absence is tracked at the JSON level, so 0.0 in a request is an explicit
value, not "unset". A request "stop" field is IGNORED (the engine already
stops on EOS + the chat format's end-of-turn marker); ignoring is noted on
the console once per request.

CONCURRENCY: the engine is a single model + a single KV-cache session, so
the server runs the fcl-web HTTP server in its default non-threaded mode -
requests are handled strictly one at a time on the accept loop, which IS
the serialization. The KV-cache prefix reuse still pays off: consecutive
requests of a growing conversation share their prompt prefix, so only the
new tail is prefilled (TTFT stays roughly flat as the conversation grows).
A /v1/systemone request runs on the same loop, so it never interleaves with
a chat request; TChatEngine.PrefillDecisionPrefix saves the live
conversation (to a conversation slot) before it scores.

--selftest runs the offline request-parsing/overlay unit checks (no model
needed) and exits.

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

uses
  // cmem is skipped in the Debug build mode: it enables Valgrind (-gv), and
  // FPC then pulls in cmem itself, so naming it here is a duplicate.
  {$IFDEF UNIX}{$IFNDEF Debug}cmem,{$ENDIF} cthreads,{$ENDIF}
  Classes, SysUtils, DateUtils, Math, fpjson, jsonparser, fphttpserver, base64,
  neuralvolume, neuralchat, neuralchatengine, neuralpretrained, neuraldecision,
  neuralanyjev, neuraldecisionheads;

const
  // Conversation slots when --kv-slots is not given: alternating clients
  // resume their own conversation instead of re-prefilling it.
  csChatServerDefaultKVSlots = 4;

type
  // TFPHTTPServer keeps the listen Address protected; republish it so the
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

  // The --decision-* flags: which scorer answers /v1/systemone and how.
  TDecisionServerOptions = record
    Level: TAnyJevLevel;
    Prior: TAnyJevPrior;
    MaxRotations: integer;      // 0 = every cyclic shift of a choice
    AdapterDir: string;         // --decision-adapter; '' = AnyJev L0
    Temperature: double;        // --decision-temperature; 0 = the checkpoint's
  end;

procedure PrintUsage();
begin
  WriteLn('Usage: ChatServer <model-dir> [options]');
  WriteLn;
  WriteLn('<model-dir> holds config.json, model.safetensors (or a sharded');
  WriteLn('index / pytorch_model.bin), tokenizer.json and (for chat-format');
  WriteLn('autodetection) tokenizer_config.json.');
  WriteLn;
  WriteLn('An OpenAI-style HTTP server: POST /v1/chat/completions,');
  WriteLn('POST /v1/completions, GET /v1/models. Request fields temperature, top_p,');
  WriteLn('top_k, min_p, repetition_penalty, frequency_penalty, presence_penalty and');
  WriteLn('max_tokens override the launch defaults per request; absent fields fall');
  WriteLn('back to them. "stream":true streams SSE chunks (one per token) the way');
  WriteLn('the OpenAI client libraries expect; "n">1 is rejected.');
  WriteLn('POST /v1/systemone answers TypeSafe/Jev typed decision requests (no text');
  WriteLn('generated) with the AnyJev L0 readout on the loaded chat model, or with');
  WriteLn('a Kev / Open-Jev checkpoint given by --decision-adapter.');
  WriteLn;
  WriteLn('Server options:');
  WriteLn('  --host ADDR           listen address (default 127.0.0.1, loopback only)');
  WriteLn('  --port N              listen port (default 8080)');
  WriteLn('  --kv-slots N          conversation slots, see below (default ',
    csChatServerDefaultKVSlots, ' here;');
  WriteLn('                        --kv-slots 0 turns them off)');
  WriteLn('  --decision-level L    /v1/systemone readout: l0 (default; every option');
  WriteLn('                        rotation, prior-corrected) or raw (one prompt)');
  WriteLn('  --decision-prior P    l0 label prior: content_free (default) or none');
  WriteLn('  --decision-max-rotations N  cap on the cyclic shifts of a choice');
  WriteLn('                        question (default 0 = one per option)');
  WriteLn('  --decision-adapter DIR  score /v1/systemone with the Kev or Open-Jev');
  WriteLn('                        checkpoint in DIR (LoRA merged into <model-dir>,');
  WriteLn('                        the base it was trained on); the chat endpoints');
  WriteLn('                        then answer 501. Not with the three flags above.');
  WriteLn('  --decision-temperature T  override the checkpoint''s calibration');
  WriteLn('                        temperature (1 = raw head scores)');
  WriteLn;
  PrintChatOptionsHelp();
end;

// ---------------------------------------------------------------------------
// Request parsing (pure: JSON in, records out - exercised by --selftest).
// ---------------------------------------------------------------------------

type
  // A picture or clip of a request, still encoded: Ext is the file type the
  // loader needs ('.png', '.jpg', '.bmp', '.wav'), Data64 the base64 bytes.
  TRequestAttachment = record
    Kind: TChatAttachmentKind;
    Ext: string;
    Data64: string;
  end;
  TRequestAttachments = array of TRequestAttachment;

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

// Flattens a message "content" node to text. Accepts the legacy string form
// and the OpenAI content-parts array ([{"type":"text","text":...}, ...]) that
// current SDKs (openai-python, smolagents/bpsa, LangChain) send by default;
// consecutive text parts are joined with newlines. "image_url" (a data: URI)
// and "input_audio" (wav) parts become the attachment's marker in the text
// (ChatAttachmentMarker) and an entry of Atts, in order; any other part type
// is rejected. False + ErrMsg on any other shape.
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
  out ErrMsg: string): boolean;
var
  Parts: TJSONArray;
  Part: TJSONObject;
  TypeNode, TextNode: TJSONData;
  Cnt: integer;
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
  Parts := TJSONArray(ContentNode);
  PrevText := false;
  for Cnt := 0 to Parts.Count - 1 do
  begin
    if Parts.Items[Cnt].JSONType <> jtObject then
    begin
      ErrMsg := Format('messages[%d].content[%d] is not an object',
        [MsgIdx, Cnt]);
      exit;
    end;
    Part := TJSONObject(Parts.Items[Cnt]);
    TypeNode := Part.Find('type');
    if not (Assigned(TypeNode) and (TypeNode.JSONType = jtString)) then
    begin
      ErrMsg := Format('messages[%d].content[%d].type must be a string',
        [MsgIdx, Cnt]);
      exit;
    end;
    Where := Format('messages[%d].content[%d]', [MsgIdx, Cnt]);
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
        [MsgIdx, Cnt]);
      exit;
    end;
    if not TextFreeOfMarkers(TextNode.AsString, Where + '.text', ErrMsg) then
      exit;
    if PrevText then Text := Text + LineEnding;
    Text := Text + TextNode.AsString;
    PrevText := true;
  end;
  Result := true;
end;

// Reads the "messages" array of a chat completions request into TChatMessages
// and the attachments of its content parts (prompt order) into Atts.
// False + ErrMsg when the field is missing/malformed (role must be a
// non-empty string; content is a string or a content-parts array, see
// ContentNodeToText, and may be empty).
function ParseRequestMessages(Req: TJSONObject; out Msgs: TChatMessages;
  out Atts: TRequestAttachments; out ErrMsg: string): boolean; overload;
var
  Node: TJSONData;
  Arr: TJSONArray;
  Item: TJSONObject;
  RoleNode: TJSONData;
  Content: string;
  Cnt: integer;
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
  for Cnt := 0 to Arr.Count - 1 do
  begin
    if Arr.Items[Cnt].JSONType <> jtObject then
    begin
      ErrMsg := Format('messages[%d] is not an object', [Cnt]);
      exit;
    end;
    Item := TJSONObject(Arr.Items[Cnt]);
    RoleNode := Item.Find('role');
    if not (Assigned(RoleNode) and (RoleNode.JSONType = jtString) and
      (RoleNode.AsString <> '')) then
    begin
      ErrMsg := Format('messages[%d].role must be a non-empty string', [Cnt]);
      exit;
    end;
    if not ContentNodeToText(Item.Find('content'), Cnt, Content, Atts,
      ErrMsg) then exit;
    Msgs[Cnt] := ChatMessage(RoleNode.AsString, Content);
  end;
  Result := true;
end;

// The form without the attachment list (the selftest's): parts are checked
// as above, their markers stay in the text.
function ParseRequestMessages(Req: TJSONObject; out Msgs: TChatMessages;
  out ErrMsg: string): boolean; overload;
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
  i: integer;
  TmpName: string;
  Bytes: TStringStream;
  Kind: TChatAttachmentKind;
  Guid: TGUID;
begin
  Result := false;
  ErrMsg := '';
  SetLength(Loaded, 0);
  for i := 0 to High(Atts) do
  begin
    // The loaders read files, so each attachment goes through one. Its name
    // carries a fresh GUID: another server process, or another user of a
    // shared temp folder, can neither collide with it nor plant a link there
    // in advance.
    CreateGUID(Guid);
    TmpName := IncludeTrailingPathDelimiter(GetTempDir(false)) + 'chatsrv-' +
      LowerCase(Copy(GUIDToString(Guid), 2, 36)) + Atts[i].Ext;
    try
      try
        Bytes := TStringStream.Create(DecodeStringBase64(Atts[i].Data64));
        try
          Bytes.SaveToFile(TmpName);
        finally
          Bytes.Free;
        end;
        SetLength(Loaded, Length(Loaded) + 1);
        Loaded[High(Loaded)] := ChatAttachment(Atts[i].Kind, nil);
        Loaded[High(Loaded)].Data := LoadChatAttachmentFile(TmpName, Kind);
      except
        on E: Exception do
        begin
          // A failed load leaves a nil volume: FreeAttachmentVolumes frees
          // the ones decoded before it.
          ErrMsg := Format('attachment %d: %s', [i, E.Message]);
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
  i: integer;
begin
  for i := 0 to High(Loaded) do Loaded[i].Data.Free;
  SetLength(Loaded, 0);
end;

// Overlays the request's sampling fields on the launch defaults: each field
// PRESENT in the request replaces the launch value; absent fields keep it
// (absence is JSON-level, so an explicit 0.0 counts as set). Stream reports
// a literal "stream":true (any non-boolean spelling is rejected) and
// IncludeUsage a "stream_options":{"include_usage":true}. Rejects "n" <> 1.
// IgnoredStop reports a present "stop" field so the caller can log that it
// is ignored.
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

// ---------------------------------------------------------------------------
// The server: one engine, one accept loop (non-threaded = serialized).
// ---------------------------------------------------------------------------
type
  TServerApp = class(TObject)
  public
    Engine: TChatEngine;
    ModelName: string;          // reported in responses: the model dir's name
    RequestCount: integer;      // completion ids + console log lines
    DecisionScorer: TDecisionScorer;  // owned; nil = /v1/systemone answers 501
    // Non-empty = decision-only: the chat endpoints answer 501 with this reason.
    DecisionOnlyReason: string;
    procedure NoticeOut(const S: string);
    procedure HandleRequest(Sender: TObject;
      var ARequest: TFPHTTPConnectionRequest;
      var AResponse: TFPHTTPConnectionResponse);
  private
    // Live only while a streaming request is being served (the server is
    // non-threaded, so one at a time by construction).
    SSEResp: TFPHTTPConnectionResponse;
    SSEHeadersSent: boolean;
    SSEChat: boolean;           // chat.completion.chunk vs text_completion
    SSEIncludeUsage: boolean;
    SSEId: string;
    SSECreated: int64;
    procedure SendJSON(var AResponse: TFPHTTPConnectionResponse;
      Code: integer; Obj: TJSONObject);
    procedure SendError(var AResponse: TFPHTTPConnectionResponse;
      Code: integer; const Msg: string);
    // The request once its messages and attachments are decoded.
    procedure HandleChatWithAttachments(Req: TJSONObject;
      const Msgs: TChatMessages; const Atts: TChatAttachments;
      var AResponse: TFPHTTPConnectionResponse);
    procedure HandleChatCompletions(Req: TJSONObject;
      var AResponse: TFPHTTPConnectionResponse);
    procedure HandleCompletions(Req: TJSONObject;
      var AResponse: TFPHTTPConnectionResponse);
    procedure HandleModels(var AResponse: TFPHTTPConnectionResponse);
    function DecisionResponse(const Body: string; out Code: integer): string;
    procedure HandleDecision(const Body: string;
      var AResponse: TFPHTTPConnectionResponse);
    function UsageObject(): TJSONObject;
    function StreamChunkFrame(const ContentDelta: string; WithRole: boolean;
      const FinishReason: string): string;
    procedure StreamWrite(const S: string);
    procedure StreamEnsureHeaders();
    procedure StreamTokenOut(const S: string);
    procedure StreamFinish();
    procedure RunStreaming(ChatMode: boolean; const Msgs: TChatMessages;
      const Atts: TChatAttachments;
      const PromptIds: TNeuralIntegerArray; const GenOpt: TChatOptions;
      IncludeUsage: boolean; var AResponse: TFPHTTPConnectionResponse);
  end;

procedure TServerApp.NoticeOut(const S: string);
begin
  WriteLn(S);
end;

// Serializes Obj into the response and frees it. fpjson's AsJSON does the
// string escaping, so reply text with quotes/newlines/UTF-8 is safe.
procedure TServerApp.SendJSON(var AResponse: TFPHTTPConnectionResponse;
  Code: integer; Obj: TJSONObject);
begin
  try
    AResponse.Code := Code;
    AResponse.ContentType := 'application/json';
    AResponse.Content := Obj.AsJSON;
  finally
    Obj.Free;
  end;
end;

// The OpenAI error envelope: {"error":{"message":...,"type":...}}.
procedure TServerApp.SendError(var AResponse: TFPHTTPConnectionResponse;
  Code: integer; const Msg: string);
var
  Root, Err: TJSONObject;
  Kind: string;
begin
  if Code >= 500 then Kind := 'server_error'
  else Kind := 'invalid_request_error';
  Err := TJSONObject.Create(['message', Msg, 'type', Kind]);
  Root := TJSONObject.Create(['error', Err]);
  SendJSON(AResponse, Code, Root);
  WriteLn('[error ', Code, '] ', Msg);
end;

function TServerApp.UsageObject(): TJSONObject;
begin
  Result := TJSONObject.Create([
    'prompt_tokens', Engine.LastPromptTokens,
    'completion_tokens', Engine.LastCompletionTokens,
    'total_tokens', Engine.LastPromptTokens + Engine.LastCompletionTokens]);
end;

// ---------------------------------------------------------------------------
// Streaming (SSE): one "data: {chunk}" frame per decoded token, then a
// finish_reason frame, an optional usage frame, and "data: [DONE]".
// ---------------------------------------------------------------------------

// One SSE frame carrying an OpenAI streaming chunk. Chat mode emits
// chat.completion.chunk objects with a delta ({"role":"assistant",
// "content":""} on the first frame, {"content": token} afterwards, {} with
// the finish_reason on the last); completions mode emits text_completion
// chunks whose delta is the "text" field itself.
function TServerApp.StreamChunkFrame(const ContentDelta: string;
  WithRole: boolean; const FinishReason: string): string;
var
  Root, Choice, Delta: TJSONObject;
  ObjKind: string;
begin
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

// Raw socket write: TSocketStream is unbuffered, so every frame is on the
// wire before the next token decodes - that per-token flush IS the point of
// streaming. A disconnected client raises here (MSG_NOSIGNAL is set by
// fcl-web), which aborts generation through the engine's exception path.
procedure TServerApp.StreamWrite(const S: string);
begin
  if (SSEResp = nil) or (S = '') then exit;
  TStreamableResponse(SSEResp).Connection.Socket.WriteBuffer(S[1], Length(S));
end;

// Headers go out LAZILY, with the first token: anything that fails before
// decoding starts (template error, context full) can still be answered with
// an ordinary JSON 400, because nothing is on the wire yet. No
// Content-Length is ever set (so none is emitted - CollectHeaders skips
// unset headers): the stream ends when the connection closes after [DONE],
// which fcl-web 3.2.2 does after every request anyway.
procedure TServerApp.StreamEnsureHeaders();
begin
  if SSEHeadersSent then exit;
  SSEResp.Code := 200;
  SSEResp.ContentType := 'text/event-stream';
  SSEResp.SetCustomHeader('Cache-Control', 'no-cache');
  SSEResp.SetCustomHeader('Connection', 'close');
  SSEResp.SendHeaders();
  SSEHeadersSent := true;
  // The first chat chunk carries the role so clients can build the
  // assistant message before any text arrives (api.openai.com does this).
  if SSEChat then StreamWrite(StreamChunkFrame('', true, ''));
end;

// The engine's OnToken sink while a streaming request is served.
procedure TServerApp.StreamTokenOut(const S: string);
begin
  StreamEnsureHeaders();
  if S <> '' then StreamWrite(StreamChunkFrame(S, false, ''));
end;

// Trailer after a successful generation: the finish_reason frame, the usage
// frame when stream_options.include_usage asked for it, then [DONE]. A
// zero-token reply reaches this without headers sent - EnsureHeaders covers
// it (role chunk + finish frame, no content frames).
procedure TServerApp.StreamFinish();
var
  Root: TJSONObject;
begin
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

// Serves one streaming generation end to end (both endpoints: ChatMode
// picks ChatReply(Msgs) vs GenerateFromIds(PromptIds), the unused argument
// is nil). Pre-decode failures 400 as plain JSON; a failure AFTER the
// status line is on the wire can only be reported in-band, so it becomes a
// best-effort "data: {error}" frame and the connection closes. The engine
// invalidates its KV cache on any generation exception, so the next
// request decodes cleanly either way.
procedure TServerApp.RunStreaming(ChatMode: boolean;
  const Msgs: TChatMessages; const Atts: TChatAttachments;
  const PromptIds: TNeuralIntegerArray;
  const GenOpt: TChatOptions; IncludeUsage: boolean;
  var AResponse: TFPHTTPConnectionResponse);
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
      if not SSEHeadersSent then
      begin
        SSEResp := nil;
        raise; // the HandleRequest catch-all turns it into a JSON 500
      end;
      Err := TJSONObject.Create(['error', TJSONObject.Create([
        'message', E.ClassName + ': ' + E.Message,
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
      [Engine.LastPromptTokens, Engine.SeqLen, What]));
    exit;
  end;
  StreamFinish();
  WriteLn(Format('[%s %d streamed] %d prompt + %d completion tokens,' +
    ' %.1fs, finish %s', [Kind, RequestCount, Engine.LastPromptTokens,
    Engine.LastCompletionTokens, (GetTickCount64() - TStart) / 1000,
    Engine.LastFinishReason]));
end;

procedure TServerApp.HandleChatCompletions(Req: TJSONObject;
  var AResponse: TFPHTTPConnectionResponse);
var
  Msgs: TChatMessages;
  ReqAtts: TRequestAttachments;
  Atts: TChatAttachments;
  ErrMsg: string;
begin
  if Engine.RawMode then
  begin
    SendError(AResponse, 400, 'the server was launched with --format raw' +
      ' (no chat template) - use POST /v1/completions');
    exit;
  end;
  if not ParseRequestMessages(Req, Msgs, ReqAtts, ErrMsg) then
  begin
    SendError(AResponse, 400, ErrMsg);
    exit;
  end;
  if (Length(ReqAtts) > 0) and not (Engine.HasMM and Engine.MMMarkersOK) then
  begin
    SendError(AResponse, 400, 'image_url / input_audio parts need a Gemma 4' +
      ' checkpoint with a vision or audio tower');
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

procedure TServerApp.HandleChatWithAttachments(Req: TJSONObject;
  const Msgs: TChatMessages; const Atts: TChatAttachments;
  var AResponse: TFPHTTPConnectionResponse);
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
      ' --ctx', [Engine.LastPromptTokens, Engine.SeqLen]));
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

procedure TServerApp.HandleCompletions(Req: TJSONObject;
  var AResponse: TFPHTTPConnectionResponse);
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
      [Engine.LastPromptTokens, Engine.SeqLen]));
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

procedure TServerApp.HandleModels(var AResponse: TFPHTTPConnectionResponse);
var
  Models: TJSONArray;

  procedure AddModel(const Id: string);
  begin
    Models.Add(TJSONObject.Create([
      'id', Id,
      'object', 'model',
      'created', DateTimeToUnix(Now, false),
      'owned_by', 'neural-api']));
  end;

begin
  Models := TJSONArray.Create();
  if DecisionOnlyReason = '' then AddModel(ModelName);
  if Assigned(DecisionScorer) and
    ((DecisionOnlyReason <> '') or (DecisionScorer.ModelName <> ModelName)) then
    AddModel(DecisionScorer.ModelName);
  SendJSON(AResponse, 200, TJSONObject.Create(['object', 'list', 'data', Models]));
end;

// The /v1/systemone reply to a raw request body. The raw string goes to
// ParseDecisionRequest: only it sees option names over fpjson's 255-byte keys.
function TServerApp.DecisionResponse(const Body: string;
  out Code: integer): string;
var
  Request: TDecisionRequest;
  Errors: TDecisionErrorDetails;
  Answers: TDecisionAnswers;
  InputTokens, OutputTokens: integer;
begin
  if DecisionScorer = nil then
  begin
    Code := 501;
    Exit(DecisionErrorMessageToJSON('no decision scorer is active on this' +
      ' server, so POST /v1/systemone cannot answer'));
  end;
  if not ParseDecisionRequest(Body, Request, Errors) then
  begin
    Code := 422;
    Exit(DecisionErrorsToJSON(Errors));
  end;
  try
    DecisionScorer.Score(Request, Answers, InputTokens, OutputTokens);
    Result := DecisionResponseToJSON(Request, DecisionScorer.ModelName, Answers,
      InputTokens, OutputTokens);
    Code := 200;
  except
    on E: EDecisionUnsupported do
    begin
      Code := 422;
      Result := DecisionErrorMessageToJSON(E.Message);
    end;
    on E: Exception do
    begin
      Code := 500;
      Result := DecisionErrorMessageToJSON(E.Message);
      WriteLn('[systemone scorer failed] ', E.ClassName, ': ', E.Message);
    end;
  end;
end;

procedure TServerApp.HandleDecision(const Body: string;
  var AResponse: TFPHTTPConnectionResponse);
var
  Code: integer;
  TStart: QWord;
begin
  TStart := GetTickCount64();
  AResponse.Content := DecisionResponse(Body, Code);
  AResponse.Code := Code;
  AResponse.ContentType := 'application/json';
  if Code = 200 then
  begin
    Inc(RequestCount);
    WriteLn(Format('[systemone %d] %.1fs', [RequestCount,
      (GetTickCount64() - TStart) / 1000]));
  end
  else
    WriteLn('[error ', Code, '] ', AResponse.Content);
end;

procedure TServerApp.HandleRequest(Sender: TObject;
  var ARequest: TFPHTTPConnectionRequest;
  var AResponse: TFPHTTPConnectionResponse);
var
  Path: string;
  Parser: TJSONParser;
  Root: TJSONData;
begin
  Path := ARequest.URI;
  try
    if (ARequest.Method = 'GET') and (Path = '/v1/models') then
    begin
      HandleModels(AResponse);
      exit;
    end;
    if (ARequest.Method = 'POST') and (Path = '/v1/systemone') then
    begin
      HandleDecision(ARequest.Content, AResponse);
      exit;
    end;
    if (ARequest.Method = 'POST') and
      ((Path = '/v1/chat/completions') or (Path = '/v1/completions')) then
    begin
      if DecisionOnlyReason <> '' then
      begin
        SendError(AResponse, 501, DecisionOnlyReason +
          ', so this server only answers POST /v1/systemone');
        exit;
      end;
      Root := nil;
      try
        try
          Parser := TJSONParser.Create(ARequest.Content, []);
          try
            Root := Parser.Parse();
          finally
            Parser.Free;
          end;
        except
          on E: Exception do
          begin
            SendError(AResponse, 400, 'invalid JSON: ' + E.Message);
            exit;
          end;
        end;
        if not (Assigned(Root) and (Root.JSONType = jtObject)) then
        begin
          SendError(AResponse, 400, 'request body must be a JSON object');
          exit;
        end;
        if Path = '/v1/chat/completions' then
          HandleChatCompletions(TJSONObject(Root), AResponse)
        else
          HandleCompletions(TJSONObject(Root), AResponse);
      finally
        Root.Free;
      end;
      exit;
    end;
    SendError(AResponse, 404, 'no such endpoint: ' + ARequest.Method + ' ' +
      Path + ' (POST /v1/chat/completions, POST /v1/completions,' +
      ' POST /v1/systemone, GET /v1/models)');
  except
    // Nothing may escape into the accept loop: any unexpected failure
    // becomes a 500 and the server keeps serving.
    on E: Exception do
      SendError(AResponse, 500, E.ClassName + ': ' + E.Message);
  end;
end;

function DecisionLevelText(const DecisionOpt: TDecisionServerOptions): string;
begin
  if DecisionOpt.Level = ajlRaw then Exit('raw');
  Result := 'L0';
  if DecisionOpt.Prior = ajpContentFree then Result := Result + ', content-free prior'
  else Result := Result + ', no prior';
  if DecisionOpt.MaxRotations > 0 then
    Result := Result + Format(', at most %d rotations', [DecisionOpt.MaxRotations]);
end;

// Parses the command line and applies the server's own defaults; false +
// Opt.ErrorMsg on a bad argument. ParseArgs never sees the --decision-* flags.
function ParseServerArgs(Args: TStringList; var Opt: TChatOptions;
  out DecisionOpt: TDecisionServerOptions): boolean;
var
  ChatArgs: TStringList;
  ArgPos, ValueCode: integer;
  Arg, DecisionError, AnyJevFlag: string;

  // Applies one --decision-* flag; returns the error ('' = parsed).
  function ApplyDecisionFlag(const Flag, Value: string): string;
  begin
    Result := '';
    if Value = '' then Result := Flag + ' needs a value'
    else if Flag = '--decision-adapter' then DecisionOpt.AdapterDir := Value
    else if Flag = '--decision-temperature' then
    begin
      Val(Value, DecisionOpt.Temperature, ValueCode); // '.' decimal separator
      if (ValueCode <> 0) or not (DecisionOpt.Temperature > 0) or
        IsInfinite(DecisionOpt.Temperature) then
        Result := '--decision-temperature: not a positive number: ' + Value;
    end
    else if Flag = '--decision-level' then
    begin
      if Value = 'l0' then DecisionOpt.Level := ajlL0
      else if Value = 'raw' then DecisionOpt.Level := ajlRaw
      else Result := '--decision-level: l0 or raw, not ' + Value;
    end
    else if Flag = '--decision-prior' then
    begin
      if Value = 'content_free' then DecisionOpt.Prior := ajpContentFree
      else if Value = 'none' then DecisionOpt.Prior := ajpNone
      else Result := '--decision-prior: content_free or none, not ' + Value;
    end
    else if not (TryStrToInt(Value, DecisionOpt.MaxRotations) and
      (DecisionOpt.MaxRotations >= 0)) then
      Result := '--decision-max-rotations: not a count: ' + Value;
  end;

begin
  DecisionOpt.Level := ajlL0;
  DecisionOpt.Prior := ajpContentFree;
  DecisionOpt.MaxRotations := 0;
  DecisionOpt.AdapterDir := '';
  DecisionOpt.Temperature := 0;
  DecisionError := '';
  AnyJevFlag := '';
  ChatArgs := TStringList.Create();
  try
    ArgPos := 0;
    while ArgPos < Args.Count do
    begin
      Arg := Args[ArgPos];
      if (Arg = '--decision-level') or (Arg = '--decision-prior') or
        (Arg = '--decision-max-rotations') or (Arg = '--decision-adapter') or
        (Arg = '--decision-temperature') then
      begin
        if (AnyJevFlag = '') and (Arg <> '--decision-adapter') and
          (Arg <> '--decision-temperature') then
          AnyJevFlag := Arg;
        Inc(ArgPos);
        // The first bad flag is the one reported.
        if DecisionError = '' then
        begin
          if ArgPos < Args.Count then
            DecisionError := ApplyDecisionFlag(Arg, Args[ArgPos])
          else
            DecisionError := ApplyDecisionFlag(Arg, '');
        end;
      end
      else ChatArgs.Add(Arg);
      Inc(ArgPos);
    end;
    Result := ParseArgs(ChatArgs, Opt);
  finally
    ChatArgs.Free;
  end;
  Opt.DefaultKVSlots := csChatServerDefaultKVSlots;
  if DecisionError = '' then
  begin
    if (DecisionOpt.AdapterDir <> '') and (AnyJevFlag <> '') then
      DecisionError := AnyJevFlag + ' tunes the AnyJev L0 readout, which' +
        ' --decision-adapter replaces: drop one of the two'
    else if (DecisionOpt.AdapterDir = '') and (DecisionOpt.Temperature > 0) then
      DecisionError := '--decision-temperature needs --decision-adapter (the' +
        ' AnyJev L0 readout has no temperature)';
  end;
  if Result and (DecisionError <> '') then
  begin
    Opt.ErrorMsg := DecisionError;
    Result := false;
  end;
end;

// True when both name the same directory.
function SameDirectory(const DirA, DirB: string): boolean;
begin
  Result := ExcludeTrailingPathDelimiter(ExpandFileName(DirA)) =
    ExcludeTrailingPathDelimiter(ExpandFileName(DirB));
end;

// Detects the --decision-adapter layout, prints the base it records, checks the
// head against <model-dir>/config.json, sets Opt.LoRAAdapterDir and Opt.OmitLMHead.
function PrepareDecisionAdapter(var Opt: TChatOptions; const AdapterDir: string;
  out Info: TDecisionAdapterInfo; out ErrorMsg: string): boolean;
var
  BaseConfig: TLlamaConfig;
  BaseHiddenSize: integer;
  RecordedBase: string;
begin
  Result := false;
  ErrorMsg := '';
  // A full-weight checkpoint is its own model: nothing is merged into a base.
  if (DetectDecisionAdapterLayout(AdapterDir) = dalKevFullWeights) and
    not SameDirectory(Opt.ModelDir, AdapterDir) then
  begin
    ErrorMsg := AdapterDir + ' is a Kev full-weight checkpoint (its own' +
      ' config.json and model*.safetensors, as kev-27b): pass that directory' +
      ' as <model-dir> too, not ' + Opt.ModelDir;
    exit;
  end;
  try
    Info := ReadDecisionAdapterInfo(AdapterDir);
  except
    on E: Exception do
    begin
      ErrorMsg := E.Message;
      exit;
    end;
  end;
  RecordedBase := Info.BaseModelId;
  if RecordedBase = '' then RecordedBase := '(not recorded)';
  if Info.BaseRevision <> '' then
    RecordedBase := RecordedBase + ' at revision ' + Info.BaseRevision;
  if Info.Layout = dalKevFullWeights then
    WriteLn('[decision checkpoint ', AdapterDir, ': Kev full weights, fine-tuned' +
      ' from ', RecordedBase, '; nothing to merge]')
  else
    WriteLn('[decision adapter ', AdapterDir, ': trained on ', RecordedBase,
      '; <model-dir> ', Opt.ModelDir, ' must hold that checkpoint]');
  BaseHiddenSize := 0;
  try
    BaseConfig := ReadLlamaConfigFromJSONFile(IncludeTrailingPathDelimiter(
      Opt.ModelDir) + 'config.json');
    BaseHiddenSize := BaseConfig.HiddenSize;
  except
    // An unreadable config is reported by LoadModel; nothing to compare here.
  end;
  if (BaseHiddenSize > 0) and (Info.HeadInputSize > 0) and
    (BaseHiddenSize <> Info.HeadInputSize) then
  begin
    ErrorMsg := Format('the decision head in %s reads hidden states of size %d,' +
      ' but %s has hidden_size %d: <model-dir> is not the base the adapter was' +
      ' trained on (%s)', [Info.CheckpointDir, Info.HeadInputSize, Opt.ModelDir,
      BaseHiddenSize, RecordedBase]);
    exit;
  end;
  Opt.LoRAAdapterDir := Info.LoRAAdapterDir;
  // Both heads read the final hidden states, never the logits.
  Opt.OmitLMHead := true;
  Result := true;
end;

// The reason the chat endpoints give in decision-only mode.
function DecisionOnlyReasonText(const Info: TDecisionAdapterInfo;
  const AdapterDir: string): string;
begin
  Result := 'the server was launched with --decision-adapter ' + AdapterDir;
  if Info.LoRAAdapterDir <> '' then
    Result := Result + ': its LoRA adapter is merged into the base weights,' +
      ' which are tuned for decision scoring, not for text'
  else if Info.Layout = dalKevFullWeights then
    Result := Result + ': its full weights are fine-tuned for decision' +
      ' scoring, not for text';
  if Info.Layout = dalKevLoRA then
    Result := Result + ' (and Kev bases are pretrained -Base models with no' +
      ' chat tuning)';
  Result := Result + '; the model is loaded without its LM head';
end;

// ---------------------------------------------------------------------------
// --selftest: offline unit checks (no model files needed).
// ---------------------------------------------------------------------------
type
  // --selftest scorer: question k gets FixedProbabilities[k]; raises FailMessage
  // (UnsupportedMessage, LabelTokenMessage as their exception classes) when set.
  TFixedDecisionScorer = class(TDecisionScorer)
  public
    FixedProbabilities: array of TDecisionProbabilities;
    FailMessage, UnsupportedMessage, LabelTokenMessage: string;
    procedure Score(const Request: TDecisionRequest;
      out Answers: TDecisionAnswers;
      out InputTokens, OutputTokens: integer); override;
  end;

procedure TFixedDecisionScorer.Score(const Request: TDecisionRequest;
  out Answers: TDecisionAnswers; out InputTokens, OutputTokens: integer);
var
  QuestionPos, MaxQuestionPos: integer;
begin
  if FailMessage <> '' then raise Exception.Create(FailMessage);
  if UnsupportedMessage <> '' then
    raise EDecisionUnsupported.Create(UnsupportedMessage);
  if LabelTokenMessage <> '' then
    raise EAnyJevLabelTokenError.Create(LabelTokenMessage);
  Answers := nil;
  SetLength(Answers, Length(Request.Questions));
  MaxQuestionPos := High(Request.Questions);
  for QuestionPos := 0 to MaxQuestionPos do
    Answers[QuestionPos] := DecisionAnswerFromProbabilities(
      Request.Questions[QuestionPos].Kind, FixedProbabilities[QuestionPos]);
  InputTokens := 11;
  OutputTokens := 3;
end;

procedure SelfTest();
var
  Failures: integer;

  procedure Check(Condition: boolean; const What: string);
  begin
    if Condition then WriteLn('PASS: ', What)
    else
    begin
      WriteLn('FAIL: ', What);
      Inc(Failures);
    end;
  end;

  function ParseObj(const S: string): TJSONObject;
  var
    Parser: TJSONParser;
  begin
    Parser := TJSONParser.Create(S, []);
    try
      Result := TJSONObject(Parser.Parse());
    finally
      Parser.Free;
    end;
  end;

  // Runs one request through TServerApp.HandleRequest; returns the body.
  function Serve(App: TServerApp; const Method, URI, Body: string;
    out Code: integer): string;
  var
    Request: TFPHTTPConnectionRequest;
    Response: TFPHTTPConnectionResponse;
  begin
    Request := TFPHTTPConnectionRequest.Create();
    Response := TFPHTTPConnectionResponse.Create(Request);
    try
      Request.Method := Method;
      Request.URI := URI;
      Request.Content := Body;
      App.HandleRequest(nil, Request, Response);
      Code := Response.Code;
      Result := Trim(Response.Content);
    finally
      Response.Free;
      Request.Free;
    end;
  end;

var
  CreatedPaths: TStringList;   // files and directories, removed in reverse

  procedure EnsureDir(const Dir: string);
  begin
    if DirectoryExists(Dir) then exit;
    EnsureDir(ExtractFileDir(Dir));
    CreateDir(Dir);
    CreatedPaths.Add(Dir);
  end;

  // Creates the empty files Names (relative to Dir; '/' separates subdirectories).
  procedure CreateFiles(const Dir: string; const Names: array of string);
  var
    NamePos: integer;
    FileName: string;
    Handle: THandle;
  begin
    EnsureDir(Dir);
    for NamePos := 0 to High(Names) do
    begin
      FileName := IncludeTrailingPathDelimiter(Dir) +
        StringReplace(Names[NamePos], '/', DirectorySeparator, [rfReplaceAll]);
      EnsureDir(ExtractFileDir(FileName));
      Handle := FileCreate(FileName);
      FileClose(Handle);
      CreatedPaths.Add(FileName);
    end;
  end;

  procedure RemoveCreatedPaths();
  var
    PathPos: integer;
  begin
    for PathPos := CreatedPaths.Count - 1 downto 0 do
      if DirectoryExists(CreatedPaths[PathPos]) then RemoveDir(CreatedPaths[PathPos])
      else DeleteFile(CreatedPaths[PathPos]);
    CreatedPaths.Clear;
  end;

var
  Base, GenOpt, ServerOpt: TChatOptions;
  DecisionOpt: TDecisionServerOptions;
  AdapterInfo: TDecisionAdapterInfo;
  LayoutRoot: string;
  Req: TJSONObject;
  Msgs: TChatMessages;
  ReqAtts: TRequestAttachments;
  ErrMsg: string;
  IgnoredStop, Stream, IncludeUsage: boolean;
  ServerArgs: TStringList;
  App: TServerApp;
  Scorer: TFixedDecisionScorer;
  Code: integer;
  Reply, DecisionBody: string;
begin
  Failures := 0;
  // Conversation slots: on by default here, an explicit --kv-slots wins.
  ServerArgs := TStringList.Create();
  try
    ServerArgs.Add('model');
    Check(ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and
      (ServerOpt.KVSlots < 0) and
      (ServerOpt.DefaultKVSlots = csChatServerDefaultKVSlots),
      'no --kv-slots: the server default applies');
    Check((DecisionOpt.Level = ajlL0) and (DecisionOpt.Prior = ajpContentFree) and
      (DecisionOpt.MaxRotations = 0),
      'no --decision-* flags: AnyJev L0, content-free prior, every rotation');
    ServerArgs.Add('--kv-slots'); ServerArgs.Add('0');
    Check(ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and (ServerOpt.KVSlots = 0),
      '--kv-slots 0 turns the slots off');
    ServerArgs.Add('--decision-level'); ServerArgs.Add('raw');
    ServerArgs.Add('--decision-prior'); ServerArgs.Add('none');
    ServerArgs.Add('--decision-max-rotations'); ServerArgs.Add('2');
    ServerArgs.Add('--fp32');
    Check(ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and
      (DecisionOpt.Level = ajlRaw) and (DecisionOpt.Prior = ajpNone) and
      (DecisionOpt.MaxRotations = 2) and (ServerOpt.WeightMode = cwmFP32) and
      (ServerOpt.KVSlots = 0) and (ServerOpt.ModelDir = 'model'),
      '--decision-* flags parse beside the chat flags');
    ServerArgs.Add('--decision-level'); ServerArgs.Add('l2');
    Check(not ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and
      (Pos('--decision-level', ServerOpt.ErrorMsg) = 1),
      'an unknown --decision-level is an error naming the flag');
    ServerArgs.Clear;
    ServerArgs.Add('model');
    ServerArgs.Add('--decision-max-rotations');
    Check(not ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and
      (ServerOpt.ErrorMsg = '--decision-max-rotations needs a value'),
      '--decision-max-rotations without a value is an error');
    ServerArgs.Clear;
    ServerArgs.AddStrings(['model', '--decision-adapter', 'kev-0.8b',
      '--decision-temperature', '1.5', '--fp32']);
    Check(ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and
      (DecisionOpt.AdapterDir = 'kev-0.8b') and
      (Abs(DecisionOpt.Temperature - 1.5) < 1e-12) and
      (ServerOpt.WeightMode = cwmFP32) and (ServerOpt.ModelDir = 'model'),
      '--decision-adapter and --decision-temperature parse beside the chat flags');
    ServerArgs.AddStrings(['--decision-prior', 'none']);
    Check(not ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and
      (Pos('--decision-prior tunes the AnyJev', ServerOpt.ErrorMsg) = 1),
      '--decision-prior with --decision-adapter is refused naming the flag');
    ServerArgs.Clear;
    ServerArgs.AddStrings(['model', '--decision-level', 'raw',
      '--decision-adapter', 'kev-0.8b']);
    Check(not ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and
      (Pos('--decision-level tunes the AnyJev', ServerOpt.ErrorMsg) = 1),
      '--decision-level before --decision-adapter is refused too');
    ServerArgs.Clear;
    ServerArgs.AddStrings(['model', '--decision-adapter', 'a',
      '--decision-max-rotations', '2']);
    Check(not ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and
      (Pos('--decision-max-rotations tunes', ServerOpt.ErrorMsg) = 1),
      '--decision-max-rotations with --decision-adapter is refused');
    ServerArgs.Clear;
    ServerArgs.AddStrings(['model', '--decision-temperature', '2']);
    Check(not ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and
      (Pos('--decision-temperature needs --decision-adapter', ServerOpt.ErrorMsg) = 1),
      '--decision-temperature without --decision-adapter is refused');
    ServerArgs.Clear;
    ServerArgs.AddStrings(['model', '--decision-adapter', 'a',
      '--decision-temperature', '-1']);
    Check(not ParseServerArgs(ServerArgs, ServerOpt, DecisionOpt) and
      (Pos('--decision-temperature: not a positive number', ServerOpt.ErrorMsg) = 1),
      'a non-positive --decision-temperature is refused');
  finally
    ServerArgs.Free;
  end;

  // --decision-adapter layouts on empty placeholder files.
  CreatedPaths := TStringList.Create();
  LayoutRoot := IncludeTrailingPathDelimiter(GetTempDir(false)) +
    Format('chatserver-selftest-%d', [GetProcessID()]);
  try
    CreateFiles(LayoutRoot + DirectorySeparator + 'kev-0.8b',
      ['head.pt', 'adapter_config.json', 'adapter_model.safetensors', 'tokenizer.json']);
    CreateFiles(LayoutRoot + DirectorySeparator + 'kev-27b',
      ['head.pt', 'config.json', 'model-00001-of-00011.safetensors']);
    CreateFiles(LayoutRoot + DirectorySeparator + 'Open-Jev-2B',
      ['package/checkpoint/head.pt', 'package/checkpoint/temperature.json',
      'package/checkpoint/model.json', 'package/checkpoint/adapter/adapter_config.json']);
    CreateFiles(LayoutRoot + DirectorySeparator + 'openjev-flat',
      ['head.pt', 'temperature.json']);
    CreateFiles(LayoutRoot + DirectorySeparator + 'no-weights',
      ['head.pt', 'adapter_config.json']);
    CreateFiles(LayoutRoot + DirectorySeparator + 'empty', []);
    Check(DetectDecisionAdapterLayout(LayoutRoot + DirectorySeparator + 'kev-0.8b') =
      dalKevLoRA, 'head.pt + adapter_config.json + adapter weights is a Kev LoRA');
    Check(DetectDecisionAdapterLayout(LayoutRoot + DirectorySeparator + 'kev-27b') =
      dalKevFullWeights, 'head.pt + config.json + model shards is Kev full weights');
    Check(DetectDecisionAdapterLayout(LayoutRoot + DirectorySeparator + 'Open-Jev-2B') =
      dalOpenJev, 'an Open-Jev repo root (package/checkpoint) is Open-Jev');
    Check(DetectDecisionAdapterLayout(LayoutRoot + DirectorySeparator + 'Open-Jev-2B' +
      DirectorySeparator + 'package' + DirectorySeparator + 'checkpoint') = dalOpenJev,
      'an Open-Jev checkpoint directory itself is Open-Jev');
    Check(DetectDecisionAdapterLayout(LayoutRoot + DirectorySeparator + 'openjev-flat') =
      dalOpenJev, 'head.pt + temperature.json is Open-Jev');
    Check(DetectDecisionAdapterLayout(LayoutRoot + DirectorySeparator + 'no-weights') =
      dalUnknown, 'an adapter_config.json without adapter weights is not a layout');
    Check(DetectDecisionAdapterLayout(LayoutRoot + DirectorySeparator + 'empty') =
      dalUnknown, 'an empty directory is not a layout');
    Check(DecisionAdapterModelName(LayoutRoot + DirectorySeparator + 'kev-0.8b' +
      DirectorySeparator) = 'kev-0.8b', 'a Kev model is named after its directory');
    Check(DecisionAdapterModelName(LayoutRoot + DirectorySeparator + 'Open-Jev-2B' +
      DirectorySeparator + 'package' + DirectorySeparator + 'checkpoint') =
      'Open-Jev-2B', 'an Open-Jev package/checkpoint is named after the repo root');
    ServerOpt := DefaultChatOptions();
    ServerOpt.ModelDir := LayoutRoot + DirectorySeparator + 'empty';
    Check(not PrepareDecisionAdapter(ServerOpt, LayoutRoot + DirectorySeparator +
      'kev-27b', AdapterInfo, ErrMsg) and (Pos('Kev full-weight', ErrMsg) > 0) and
      (Pos('as <model-dir> too', ErrMsg) > 0) and not ServerOpt.OmitLMHead,
      'a Kev full-weight checkpoint with another <model-dir> is refused');
    ServerOpt.ModelDir := LayoutRoot + DirectorySeparator + 'kev-27b' +
      DirectorySeparator;
    Check(not PrepareDecisionAdapter(ServerOpt, LayoutRoot + DirectorySeparator +
      'kev-27b', AdapterInfo, ErrMsg) and (Pos('as <model-dir> too', ErrMsg) = 0),
      'a Kev full-weight checkpoint as <model-dir> passes the directory check' +
      ' (the empty placeholder head.pt then fails to parse)');
    AdapterInfo.Layout := dalKevFullWeights;
    AdapterInfo.LoRAAdapterDir := '';
    ErrMsg := DecisionOnlyReasonText(AdapterInfo, 'kev-27b');
    Check((Pos('full weights are fine-tuned', ErrMsg) > 0) and
      (Pos('without its LM head', ErrMsg) > 0),
      'the Kev full-weight decision-only reason names the weights and the LM head');
    ServerOpt := DefaultChatOptions();
    ServerOpt.ModelDir := LayoutRoot + DirectorySeparator + 'empty';
    Check(not PrepareDecisionAdapter(ServerOpt, LayoutRoot + DirectorySeparator +
      'empty', AdapterInfo, ErrMsg) and (Pos('not a decision checkpoint', ErrMsg) > 0) and
      (Pos('adapter_config.json', ErrMsg) > 0) and (Pos('temperature.json', ErrMsg) > 0),
      'an unknown layout is refused naming the expected files');
    AdapterInfo.Layout := dalKevLoRA;
    AdapterInfo.LoRAAdapterDir := 'kev-0.8b';
    ErrMsg := DecisionOnlyReasonText(AdapterInfo, 'kev-0.8b');
    Check((Pos('--decision-adapter kev-0.8b', ErrMsg) > 0) and
      (Pos('LoRA adapter is merged', ErrMsg) > 0) and (Pos('-Base', ErrMsg) > 0),
      'the Kev decision-only reason names the flag, the merge and the -Base model');
  finally
    RemoveCreatedPaths();
    CreatedPaths.Free;
  end;
  Base := DefaultChatOptions();
  Base.Temperature := 0.7;
  Base.TopP := 0.8;
  Base.MaxNewTokens := 100;

  // Absent fields keep the launch values.
  Req := ParseObj('{"messages":[{"role":"user","content":"hi"}]}');
  try
    Check(OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'empty overlay accepted');
    Check((Abs(GenOpt.Temperature - 0.7) < 1e-6) and
      (Abs(GenOpt.TopP - 0.8) < 1e-6) and (GenOpt.MaxNewTokens = 100),
      'absent fields keep the launch defaults');
    Check(not IgnoredStop, 'no stop field reported');
    Check(ParseRequestMessages(Req, Msgs, ErrMsg) and (Length(Msgs) = 1) and
      (Msgs[0].Role = 'user') and (Msgs[0].Content = 'hi'),
      'messages array parses');
  finally
    Req.Free;
  end;

  // Present fields override - including explicit zeros (JSON-level
  // presence, not value sentinels).
  Req := ParseObj('{"temperature":0.0,"top_p":0.5,"max_tokens":7,' +
    '"presence_penalty":0.25,"stop":["x"]}');
  try
    Check(OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'override overlay accepted');
    Check(Abs(GenOpt.Temperature) < 1e-6, 'explicit 0.0 temperature applies');
    Check(Abs(GenOpt.TopP - 0.5) < 1e-6, 'request top_p overrides');
    Check(GenOpt.MaxNewTokens = 7, 'request max_tokens overrides');
    Check(Abs(GenOpt.PresencePenalty - 0.25) < 1e-6,
      'request presence_penalty overrides');
    Check(IgnoredStop, 'stop field reported as ignored');
  finally
    Req.Free;
  end;

  // top_k maps to the weighted top-k; max_completion_tokens beats max_tokens.
  Req := ParseObj('{"top_k":20,"max_tokens":5,"max_completion_tokens":9}');
  try
    Check(OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage) and
      (GenOpt.TopK = 20) and GenOpt.WeightedTopK,
      'request top_k maps to weighted top-k');
    Check(GenOpt.MaxNewTokens = 9, 'max_completion_tokens wins');
  finally
    Req.Free;
  end;

  // stream must be a literal boolean; stream_options rides on stream:true.
  Req := ParseObj('{"stream":true}');
  try
    Check(OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage) and Stream and not IncludeUsage,
      'stream:true accepted and reported');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"stream":false}');
  try
    Check(OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage) and not Stream,
      'stream:false accepted, not streaming');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[]}');
  try
    Check(OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage) and not Stream and not IncludeUsage,
      'absent stream defaults to non-streaming');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"stream":true,"stream_options":{"include_usage":true}}');
  try
    Check(OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage) and Stream and IncludeUsage,
      'stream_options.include_usage reported');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"stream":true,"stream_options":{"include_usage":false}}');
  try
    Check(OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage) and Stream and not IncludeUsage,
      'include_usage:false stays off');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"stream_options":{"include_usage":true}}');
  try
    Check(not OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'stream_options without stream:true rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"stream":true,"stream_options":{"include_usage":"yes"}}');
  try
    Check(not OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'non-boolean include_usage rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"stream":1}');
  try
    Check(not OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'stream as a number rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"n":2}');
  try
    Check(not OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'n=2 rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"n":1}');
  try
    Check(OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'n=1 accepted');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"n":1.0}');
  try
    Check(OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'n=1.0 accepted (float one)');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"stream":"true"}');
  try
    Check(not OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'stream as a string rejected (only a literal boolean streams or not)');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"n":"1"}');
  try
    Check(not OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'n as a string rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"max_tokens":0}');
  try
    Check(not OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'max_tokens=0 rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"max_tokens":1e12}');
  try
    Check(not OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'absurd max_tokens rejected as 400, not a Round overflow 500');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"top_k":-1}');
  try
    Check(not OverlayRequestOptions(Base, Req, GenOpt, ErrMsg, IgnoredStop,
      Stream, IncludeUsage),
      'negative top_k rejected');
  finally
    Req.Free;
  end;

  // Malformed messages arrays.
  Req := ParseObj('{}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ErrMsg),
      'missing messages rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ErrMsg),
      'empty messages rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user"}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ErrMsg),
      'message without content rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"","content":"x"}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ErrMsg),
      'empty role rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"system","content":"a"},' +
    '{"role":"user","content":"b"}]}');
  try
    Check(ParseRequestMessages(Req, Msgs, ErrMsg) and (Length(Msgs) = 2) and
      (Msgs[0].Role = 'system') and (Msgs[1].Content = 'b'),
      'multi-message array parses in order');
  finally
    Req.Free;
  end;

  // OpenAI content-parts arrays (what openai-python / smolagents send).
  Req := ParseObj('{"messages":[{"role":"user","content":' +
    '[{"type":"text","text":"Hi!"}]}]}');
  try
    Check(ParseRequestMessages(Req, Msgs, ErrMsg) and (Length(Msgs) = 1) and
      (Msgs[0].Content = 'Hi!'),
      'single text content part flattens to its text');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user","content":' +
    '[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}');
  try
    Check(ParseRequestMessages(Req, Msgs, ErrMsg) and (Length(Msgs) = 1) and
      (Msgs[0].Content = 'a' + LineEnding + 'b'),
      'multiple text parts join with newlines');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user","content":[]}]}');
  try
    Check(ParseRequestMessages(Req, Msgs, ErrMsg) and (Length(Msgs) = 1) and
      (Msgs[0].Content = ''),
      'empty content-parts array is empty text');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user","content":' +
    '[{"type":"image_url","image_url":{"url":"x"}}]}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ErrMsg) and
      (Pos('image_url', ErrMsg) > 0),
      'an image_url that is not a data: URI rejected');
  finally
    Req.Free;
  end;
  // attachments: markers where the parts are, the parts in order
  Req := ParseObj('{"messages":[{"role":"user","content":[' +
    '{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},' +
    '{"type":"input_audio","input_audio":{"data":"BBBB","format":"wav"}},' +
    '{"type":"text","text":"What is it?"}]}]}');
  try
    Check(ParseRequestMessages(Req, Msgs, ReqAtts, ErrMsg) and
      (Length(ReqAtts) = 2) and (ReqAtts[0].Kind = cakImage) and
      (ReqAtts[0].Ext = '.png') and (ReqAtts[0].Data64 = 'AAAA') and
      (ReqAtts[1].Kind = cakAudio) and (ReqAtts[1].Data64 = 'BBBB') and
      (Msgs[0].Content = '<|image|><|audio|>What is it?'),
      'image_url + input_audio parts become markers and attachments');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user","content":[' +
    '{"type":"image_url","image_url":"data:image/webp;base64,AAAA"}]}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ReqAtts, ErrMsg) and
      (Pos('webp', ErrMsg) > 0), 'an unsupported image type rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user","content":[' +
    '{"type":"input_audio","input_audio":{"data":"AAAA","format":"mp3"}}]}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ReqAtts, ErrMsg) and
      (Pos('wav', ErrMsg) > 0), 'audio other than wav rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user","content":' +
    '[{"type":"video_url","video_url":{"url":"x"}}]}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ErrMsg) and
      (Pos('video_url', ErrMsg) > 0), 'other part types rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user","content":' +
    '"look: <|image|>"}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ErrMsg) and
      (Pos('reserved marker <|image|>', ErrMsg) > 0),
      'a typed marker in string content rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user","content":[' +
    '{"type":"text","text":"hear <|audio|>"}]}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ReqAtts, ErrMsg) and
      (Pos('content[0].text', ErrMsg) > 0),
      'a typed marker in a text part rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user","content":[{"type":"text"}]}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ErrMsg),
      'text part without text rejected');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"user","content":42}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ErrMsg),
      'numeric content rejected');
  finally
    Req.Free;
  end;

  // POST /v1/systemone through HandleRequest (Engine stays nil: no route here may touch it).
  DecisionBody := '{"model":"fixed-test","state":"s","questions":{' +
    '"pick":{"type":"choice","instructions":"which?",' +
    '"criteria":{"a":"first","b":null}},' +
    '"level":{"type":"score","criteria":["low","mid","high"]},' +
    '"yes":{"type":"noul"}}}';
  App := TServerApp.Create();
  try
    App.ModelName := 'chat-test';
    Reply := Serve(App, 'POST', '/v1/systemone', DecisionBody, Code);
    Check((Code = 501) and (Pos('"detail":', Reply) = 2) and
      (Pos('no decision scorer', Reply) > 0),
      'systemone without a scorer answers 501 {"detail": reason}');
    Scorer := TFixedDecisionScorer.Create('fixed-test');
    App.DecisionScorer := Scorer;
    SetLength(Scorer.FixedProbabilities, 3);
    Scorer.FixedProbabilities[0] := [0.75, 0.25];
    Scorer.FixedProbabilities[1] := [0, 0.57, 0.43];
    Scorer.FixedProbabilities[2] := [0.2, 0.8];
    Reply := Serve(App, 'POST', '/v1/systemone', DecisionBody, Code);
    Check((Code = 200) and (Reply = '{"model":"fixed-test","answers":{' +
      '"pick":{"type":"choice","choice":"a","probabilities":{"a":0.75,' +
      '"b":0.25},"confidence":0.5},"level":{"type":"score","score":1.43,' +
      '"legend":{"0":"low","1":"mid","2":"high"},"probabilities":{"0":0.0,' +
      '"1":0.57,"2":0.43},"confidence":0.355},"yes":{"type":"noul",' +
      '"noul":0.8}},"usage":{"input_tokens":11,"output_tokens":3}}'),
      'systemone with a fixed scorer returns the exact response JSON');
    Reply := Serve(App, 'POST', '/v1/systemone',
      StringReplace(DecisionBody, '"fixed-test"', '"other"', []), Code);
    Check((Code = 200) and (Pos('{"model":"fixed-test"', Reply) = 1),
      'systemone answers any model name with the loaded scorer''s name');
    Reply := Serve(App, 'POST', '/v1/systemone',
      StringReplace(DecisionBody, '"model":"fixed-test",', '', []), Code);
    Check((Code = 200) and (Pos('{"model":"fixed-test"', Reply) = 1),
      'systemone answers a request without a model');
    Reply := Serve(App, 'POST', '/v1/systemone', '{"model":"fixed-test",' +
      '"questions":{"q":{"type":"box"}}}', Code);
    Check((Code = 422) and (Pos('{"detail":[{"loc":["body",', Reply) = 1),
      'systemone answers a malformed request with the 422 detail list');
    Reply := Serve(App, 'POST', '/v1/systemone', '{not json', Code);
    Check((Code = 422) and (Pos('json_invalid', Reply) > 0),
      'systemone answers invalid JSON with a 422 json_invalid detail');
    Scorer.FailMessage := 'scorer exploded';
    Reply := Serve(App, 'POST', '/v1/systemone', DecisionBody, Code);
    Check((Code = 500) and (Reply = '{"detail":"scorer exploded"}'),
      'a scorer exception answers 500 {"detail": message}');
    Scorer.FailMessage := '';
    Scorer.UnsupportedMessage := 'too many options';
    Reply := Serve(App, 'POST', '/v1/systemone', DecisionBody, Code);
    Check((Code = 422) and (Reply = '{"detail":"too many options"}'),
      'a request the scorer cannot answer is a 422 {"detail": message}');
    Scorer.UnsupportedMessage := '';
    Scorer.LabelTokenMessage := 'label "Yes" is not a single token';
    Reply := Serve(App, 'POST', '/v1/systemone', DecisionBody, Code);
    Check((Code = 422) and
      (Reply = '{"detail":"label \"Yes\" is not a single token"}'),
      'an AnyJev label that is not one token is a 422 {"detail": message}');
    Scorer.LabelTokenMessage := '';
    Reply := Serve(App, 'POST', '/v1/systemone', DecisionBody, Code);
    Check(Code = 200, 'systemone answers again after a scorer exception');
    Reply := Serve(App, 'GET', '/v1/models', '', Code);
    Check((Code = 200) and (Pos('"chat-test"', Reply) > 0) and
      (Pos('"fixed-test"', Reply) > 0),
      '/v1/models lists the chat model and the decision scorer model');
    App.DecisionOnlyReason := 'the server was launched with --decision-adapter';
    Reply := Serve(App, 'POST', '/v1/chat/completions',
      '{"messages":[{"role":"user","content":"hi"}]}', Code);
    Check((Code = 501) and (Pos('--decision-adapter', Reply) > 0) and
      (Pos('"error"', Reply) > 0),
      'decision-only mode answers chat completions with 501 naming the reason');
    Reply := Serve(App, 'POST', '/v1/completions', '{"prompt":"hi"}', Code);
    Check((Code = 501) and (Pos('--decision-adapter', Reply) > 0),
      'decision-only mode answers completions with 501 naming the reason');
    Reply := Serve(App, 'POST', '/v1/systemone', DecisionBody, Code);
    Check(Code = 200, 'decision-only mode still answers systemone');
    Reply := Serve(App, 'GET', '/v1/models', '', Code);
    Check((Code = 200) and (Pos('"chat-test"', Reply) = 0) and
      (Pos('"fixed-test"', Reply) > 0),
      'decision-only /v1/models lists only the decision scorer model');
  finally
    App.DecisionScorer.Free;
    App.Free;
  end;

  if Failures = 0 then WriteLn('SELFTEST OK')
  else
  begin
    WriteLn('SELFTEST FAILED: ', Failures, ' check(s)');
    Halt(1);
  end;
end;

// ---------------------------------------------------------------------------
// Main.
// ---------------------------------------------------------------------------
var
  Opt: TChatOptions;
  DecisionOpt: TDecisionServerOptions;
  AdapterInfo: TDecisionAdapterInfo;
  HeadScorer: TDecisionHeadScorer;
  Args: TStringList;
  App: TServerApp;
  Server: TChatHTTPServer;
  Cnt: integer;
  ErrorMsg, ScorerText: string;
begin
  Args := TStringList.Create();
  for Cnt := 1 to ParamCount do Args.Add(ParamStr(Cnt));
  if not ParseServerArgs(Args, Opt, DecisionOpt) then
  begin
    WriteLn('Error: ', Opt.ErrorMsg);
    WriteLn;
    PrintUsage();
    Args.Free;
    Halt(1);
  end;
  Args.Free;
  if Opt.SelfTest then
  begin
    SelfTest();
    Halt(0);
  end;
  if Opt.ShowHelp or (Opt.ModelDir = '') then
  begin
    PrintUsage();
    if Opt.ModelDir = '' then Halt(1);
    Halt(0);
  end;
  // A load error is one stderr line and exit code 1, never an unhandled exception.
  try
    if (DecisionOpt.AdapterDir = '') and
      (DetectDecisionAdapterLayout(Opt.ModelDir) = dalKevFullWeights) then
    begin
      WriteLn(StdErr, 'Error: ', Opt.ModelDir, ' is a Kev full-weight decision checkpoint' +
        ' (no LM head, nothing to chat with): add --decision-adapter ', Opt.ModelDir);
      Halt(1);
    end;
    if (DecisionOpt.AdapterDir <> '') and
      not PrepareDecisionAdapter(Opt, DecisionOpt.AdapterDir, AdapterInfo, ErrorMsg) then
    begin
      WriteLn(StdErr, 'Error: --decision-adapter: ', ErrorMsg);
      Halt(1);
    end;

    App := TServerApp.Create();
    App.Engine := TChatEngine.Create();
    App.Engine.OnNotice := @App.NoticeOut; // load progress + notices to console
    App.RequestCount := 0;
    if not App.Engine.LoadModel(Opt, ErrorMsg) then
    begin
      WriteLn(StdErr, 'Error: ', ErrorMsg);
      App.Engine.Free;
      App.Free;
      Halt(1);
    end;
    App.ModelName :=
      ExtractFileName(ExcludeTrailingPathDelimiter(App.Engine.Opt.ModelDir));
    if App.ModelName = '' then App.ModelName := App.Engine.ModelType;
    if DecisionOpt.AdapterDir = '' then
    begin
      // The decision model name is the chat model name, so /v1/models lists one id.
      App.DecisionScorer := TAnyJevL0Scorer.Create(App.Engine, App.ModelName,
        DecisionOpt.Level, DecisionOpt.Prior, DecisionOpt.MaxRotations);
      ScorerText := 'AnyJev ' + DecisionLevelText(DecisionOpt) +
        ' readout on the chat model';
    end
    else
    begin
      try
        if AdapterInfo.Layout = dalOpenJev then
        begin
          HeadScorer := TOpenJevScorer.Create(App.Engine,
            DecisionAdapterModelName(DecisionOpt.AdapterDir), AdapterInfo.CheckpointDir);
          ScorerText := 'Open-Jev candidate head';
        end
        else
        begin
          HeadScorer := TKevScorer.Create(App.Engine,
            DecisionAdapterModelName(DecisionOpt.AdapterDir),
            AdapterInfo.CheckpointDir + csOpenJevHeadFile);
          ScorerText := 'Kev pointer head';
        end;
      except
        on E: Exception do
        begin
          WriteLn(StdErr, 'Error: --decision-adapter: ', E.Message);
          App.Engine.Free;
          App.Free;
          Halt(1);
        end;
      end;
      App.DecisionScorer := HeadScorer;
      if DecisionOpt.Temperature > 0 then HeadScorer.Temperature := DecisionOpt.Temperature;
      ScorerText := Format('%s from %s, temperature %.6g (checkpoint %.6g)',
        [ScorerText, DecisionOpt.AdapterDir, HeadScorer.Temperature,
        HeadScorer.HeadTemperature]);
      App.DecisionOnlyReason := DecisionOnlyReasonText(AdapterInfo,
        DecisionOpt.AdapterDir);
      App.ModelName := HeadScorer.ModelName;
    end;
  except
    on E: Exception do
    begin
      WriteLn(StdErr, 'Error: ', E.Message);
      Halt(1);
    end;
  end;

  Server := TChatHTTPServer.Create(nil);
  try
    Server.Address := App.Engine.Opt.Host;
    Server.Port := App.Engine.Opt.Port;
    Server.Threaded := false; // one request at a time on the accept loop:
                              // the engine's serialization guarantee
    Server.OnRequest := @App.HandleRequest;
    if App.DecisionOnlyReason = '' then
      WriteLn(Format('Serving %s on http://%s:%d/v1 (SSE streaming with' +
        ' "stream":true; Ctrl+C stops)', [App.ModelName, App.Engine.Opt.Host,
        App.Engine.Opt.Port]))
    else
      WriteLn(Format('Serving decision model %s on http://%s:%d/v1, POST' +
        ' /v1/systemone only (Ctrl+C stops)', [App.ModelName,
        App.Engine.Opt.Host, App.Engine.Opt.Port]));
    WriteLn(Format('POST /v1/systemone: %s (answers as "%s" whatever model' +
      ' the request names)', [ScorerText, App.DecisionScorer.ModelName]));
    Server.Active := true; // blocks: the accept/serve loop
  finally
    Server.Free;
    App.DecisionScorer.Free;
    App.Engine.Free;
    App.Free;
  end;
end.
