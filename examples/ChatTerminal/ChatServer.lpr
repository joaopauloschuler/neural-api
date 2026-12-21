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
and --port (default 8080). The chat endpoints below, with their SSE
streaming, are TChatHTTPHandler (neural/neuralchathttp.pas); this program
adds POST /v1/systemone and the --decision-* flags.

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
generation_config.json, or general.sampling.* of a .gguf > built-in
fallback - the ChatTerminal precedence).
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
  Classes, SysUtils, Math, fpjson, jsonparser, fphttpserver,
  neuralvolume, neuralchat, neuralchatengine, neuralchathttp, neuralpretrained,
  neuraldecision, neuralanyjev, neuraldecisionheads;

type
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
  WriteLn('autodetection) tokenizer_config.json. <model-dir> may instead be a');
  WriteLn('.gguf checkpoint file: it holds the weights, the tokenizer and, when');
  WriteLn('present, the chat template and the sampling defaults in one file.');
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
// The server: the neuralchathttp chat endpoints plus POST /v1/systemone, one
// engine, one accept loop (non-threaded = serialized).
// ---------------------------------------------------------------------------
type
  TServerApp = class(TChatHTTPHandler)
  public
    DecisionScorer: TDecisionScorer;  // owned; nil = /v1/systemone answers 501
    // Non-empty = decision-only: the chat endpoints answer 501 with this reason.
    DecisionOnlyReason: string;
    procedure NoticeOut(const S: string);
    function RouteRequest(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse): boolean; override;
  protected
    procedure AddModelEntries(Models: TJSONArray); override;
    function EndpointListText(): string; override;
  private
    function DecisionResponse(const Body: string; out Code: integer): string;
    procedure HandleDecision(const Body: string;
      AResponse: TFPHTTPConnectionResponse);
  end;

procedure TServerApp.NoticeOut(const S: string);
begin
  WriteLn(S);
end;

procedure TServerApp.AddModelEntries(Models: TJSONArray);
begin
  if DecisionOnlyReason = '' then inherited AddModelEntries(Models);
  if Assigned(DecisionScorer) and
    ((DecisionOnlyReason <> '') or (DecisionScorer.ModelName <> ModelName)) then
    Models.Add(ModelListEntry(DecisionScorer.ModelName));
end;

function TServerApp.EndpointListText(): string;
begin
  Result := 'POST /v1/chat/completions, POST /v1/completions,' +
    ' POST /v1/systemone, GET /v1/models';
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
  AResponse: TFPHTTPConnectionResponse);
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

function TServerApp.RouteRequest(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse): boolean;
var
  Path: string;
begin
  Result := true;
  Path := ARequest.URI;
  if (ARequest.Method = 'POST') and (Path = '/v1/systemone') then
  begin
    HandleDecision(ARequest.Content, AResponse);
    exit;
  end;
  if (ARequest.Method = 'POST') and (DecisionOnlyReason <> '') and
    ((Path = '/v1/chat/completions') or (Path = '/v1/completions')) then
  begin
    SendError(AResponse, 501, DecisionOnlyReason +
      ', so this server only answers POST /v1/systemone');
    exit;
  end;
  Result := inherited RouteRequest(ARequest, AResponse);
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
    Result := ParseChatServerArgs(ChatArgs, Opt);
  finally
    ChatArgs.Free;
  end;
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
// head against <model-dir> (config.json or .gguf), sets Opt.LoRAAdapterDir, OmitLMHead.
function PrepareDecisionAdapter(var Opt: TChatOptions; const AdapterDir: string;
  out Info: TDecisionAdapterInfo; out ErrorMsg: string): boolean;
var
  BaseConfig: TLlamaConfig;
  BaseHiddenSize: integer;
  RecordedBase, GGUFFile: string;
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
    if ResolvePretrainedGGUFFile(Opt.ModelDir, GGUFFile) then
      CreateLlamaGGUFReader(GGUFFile, BaseConfig).Free
    else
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
  // Qwen3.5 (HandleChatCompletions): text parts joined with nothing, no image
  // in a system message.
  Req := ParseObj('{"messages":[{"role":"user","content":[' +
    '{"type":"text","text":"a"},' +
    '{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},' +
    '{"type":"text","text":"b"},{"type":"text","text":"c"}]}]}');
  try
    Check(ParseRequestMessages(Req, Msgs, ReqAtts, ErrMsg, '', false) and
      (Msgs[0].Content = 'a<|image|>bc'),
      'Qwen3.5: text parts join with no separator');
  finally
    Req.Free;
  end;
  Req := ParseObj('{"messages":[{"role":"system","content":[' +
    '{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]},' +
    '{"role":"user","content":"Hi"}]}');
  try
    Check(not ParseRequestMessages(Req, Msgs, ReqAtts, ErrMsg, '', false) and
      (Pos('system message', ErrMsg) > 0),
      'Qwen3.5: an image in a system message rejected');
    Check(ParseRequestMessages(Req, Msgs, ReqAtts, ErrMsg) and
      (Length(ReqAtts) = 1), 'other families: an image in a system message' +
      ' kept');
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
