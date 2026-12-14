unit uwebuichat;

(*
uwebuichat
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

// uwebuichat -- the chat feature of WebUIServer: loads catalogue entries of
// family "chat-engine" into the checkpoint slot (a TChatEngine) and serves
// TChatHTTPHandler's OpenAI-style endpoints through compute-lane jobs:
//   POST /api/chat/load        {"model": id} -> the load job, or loaded: true
//   POST /api/chat/stop        {"request_id": id} -> cancels that reply's job
//   GET  /api/chat/defaults/<id>  the sampling defaults a reply of id uses
//   POST /v1/chat/completions  and POST /v1/completions (streamed or not)
//   GET  /v1/models            the chat entries that are on disk
// The HTTP thread of a completion checks the request, submits one job and
// waits for it; the job loads the model when needed, then writes the reply.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver,
  neuralchat, neuralchatengine, neuralchathttp, uwebuioptions, uwebuijobs,
  uwebuihttp, uwebuicheckpoints, uwebuisettings;

const
  // Longest "request_id" a completion request may carry.
  csWebUIChatMaxRequestIdBytes = 100;
  // Stop requests remembered for replies that have not arrived yet.
  csWebUIChatMaxEarlyStops = 64;

type
  // A loaded chat checkpoint: owns its engine.
  TWebUIChatCheckpoint = class(TWebUILoadedCheckpoint)
  public
    Engine: TChatEngine;
    destructor Destroy; override;
    procedure Unload(); override;
  end;

  // TChatHTTPHandler whose /v1/models lists the chat entries on disk.
  TWebUIChatHTTPHandler = class(TChatHTTPHandler)
  protected
    procedure AddModelEntries(Models: TJSONArray); override;
  public
    Catalogue: TWebUICheckpointCatalogue;   // not owned
  end;

  // A compute-lane job that needs a chat engine and loads its checkpoint into
  // the slot when needed. It never calls back into the feature.
  TWebUIChatEngineJob = class(TWebUIJob)
  protected
    FCatalogue: TWebUICheckpointCatalogue;
    FSlot: TWebUICheckpointSlot;
    FEntry: TWebUICheckpointEntry;
    FEngineSettings: TWebUIEngineSettings;   // not owned
    FChatOptions: TChatOptions;    // of the engine settings when the job starts
    procedure NoticeToPhase(const S: string);
    function LoadChatCheckpoint(Job: TWebUIJob;
      const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
    // The engine of FEntry built with the engine settings in force now,
    // loaded (again) through BeginCheckpointLoad when needed.
    function EnsureEngine(): TChatEngine;
  public
    constructor Create(const AKind, ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings);
    property Entry: TWebUICheckpointEntry read FEntry;
  end;

  // Loads a chat checkpoint (POST /api/chat/load).
  TWebUIChatLoadJob = class(TWebUIChatEngineJob)
  protected
    procedure Execute(); override;
  end;

  // Answers one checked completion request: loads its model when needed, then
  // the TChatHTTPHandler endpoint writes the reply into Response.
  TWebUIChatJob = class(TWebUIChatEngineJob)
  private
    FRequestObject: TJSONObject;     // owned
    FChatMode: boolean;              // chat completions, else text completions
    FResponse: TFPHTTPConnectionResponse;
    FTokenDelayMs: integer;
    FTokenCount: integer;
    FPrefillStarted: boolean;
    // TChatEngine.OnPrefillStep: stops the call on a cancel.
    procedure PrefillStep();
    // TChatEngine.OnDecodeStep: counts tokens and stops the reply on a cancel.
    procedure DecodeStep();
  protected
    procedure Execute(); override;
  public
    // Takes ownership of ARequestObject.
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings;
      ARequestObject: TJSONObject; AChatMode: boolean;
      AResponse: TFPHTTPConnectionResponse; ATokenDelayMs: integer);
    destructor Destroy; override;
  end;

  // The chat routes. The catalogue is not owned and must outlive the job system.
  TWebUIChatFeature = class(TWebUIFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FLock: TCriticalSection;
    FLoadJobs: TWebUIHeldJobs;       // entry id -> held load job
    FReplyJobs: TStringList;         // request id -> job its HTTP thread holds
    FEarlyStops: TStringList;        // request ids stopped before they arrived
    // The chat entry the request names (or the default one); false after it
    // sent 400, 404 or 409.
    function FindChatEntry(const ModelId: string;
      AResponse: TFPHTTPConnectionResponse;
      out Entry: TWebUICheckpointEntry): boolean;
    // The launch options of the engine settings in force.
    function LaunchOptions(): TChatOptions;
    // Checks everything the endpoint reads before a job may unload or load a
    // checkpoint; false after it sent 400.
    function IsValidCompletionRequest(RequestObject: TJSONObject;
      ChatMode: boolean; AResponse: TFPHTTPConnectionResponse): boolean;
    procedure HandleDefaults(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleLoad(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleStop(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure ServeCompletion(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; ChatMode: boolean);
    procedure HandleChatCompletion(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleTextCompletion(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleModels(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

// True for a catalogue entry this unit can load.
function IsWebUIChatEntry(Entry: TWebUICheckpointEntry): boolean;
// The sampling fields of a request that a reply of the model in ModelDir
// uses when the request leaves them out (LoadModel's resolution).
function ChatSamplingDefaultsJSON(const LaunchOptions: TChatOptions;
  const ModelDir: string): TJSONObject;
// True when the chat format of the model in ModelDir writes a reasoning
// section ("<think>...</think>") before the answer.
function ChatFormatHasReasoning(const LaunchOptions: TChatOptions;
  const ModelDir: string): boolean;
// The text a completion request is about: the last user message of a chat
// request, else the prompt; '' when there is none.
function ChatRequestTopic(RequestObject: TJSONObject): string;

implementation

uses
  neuralpretrained;

const
  // A cancel from the jobs list or the program stopping; also before the reply started.
  csCancelledReplyText = 'The answer was stopped before it was finished.' +
    ' Send the message again to get a whole answer.';

var
  // Completion ids ("chatcmpl-N") count across the per-request handlers.
  ChatRequestCount: longint = 0;

function IsWebUIChatEntry(Entry: TWebUICheckpointEntry): boolean;
begin
  Result := (Entry <> nil) and (Entry.Task = 'chat') and
    (Entry.Family = csWebUIChatFamily);
end;

function ChatSamplingDefaultsJSON(const LaunchOptions: TChatOptions;
  const ModelDir: string): TJSONObject;
var
  Opt: TChatOptions;
  Cfg: TGenConfigDefaults;
begin
  Opt := LaunchOptions;
  Opt.ModelDir := ModelDir;
  ApplyModelSamplingDefaults(Opt, Cfg);
  Result := TJSONObject.Create([
    'temperature', Opt.Temperature,
    'top_p', Opt.TopP,
    'top_k', Opt.TopK,
    'min_p', Opt.MinP,
    'repetition_penalty', Opt.RepetitionPenalty,
    'frequency_penalty', Opt.FrequencyPenalty,
    'presence_penalty', Opt.PresencePenalty,
    'max_tokens', Opt.MaxNewTokens]);
end;

function ChatFormatHasReasoning(const LaunchOptions: TChatOptions;
  const ModelDir: string): boolean;
var
  ConfigFile: string;
begin
  if LaunchOptions.FormatName <> '' then
    exit(FormatHasReasoningControl(ChatFormatFromName(LaunchOptions.FormatName)));
  ConfigFile := IncludeTrailingPathDelimiter(ModelDir) + 'tokenizer_config.json';
  Result := FileExists(ConfigFile) and
    (Pos('</think>', LoadChatTemplateString(ConfigFile)) > 0);
end;

function ChatRequestTopic(RequestObject: TJSONObject): string;
var
  Messages: TJSONArray;
  Message: TJSONObject;
  MessagePos: integer;
  Atts: TRequestAttachments;
  ErrMsg: string;
begin
  Result := '';
  if RequestObject.Find('messages') is TJSONArray then
  begin
    Messages := RequestObject.Arrays['messages'];
    for MessagePos := Messages.Count - 1 downto 0 do
    begin
      if not (Messages.Items[MessagePos] is TJSONObject) then continue;
      Message := Messages.Objects[MessagePos];
      if Message.Get('role', '') <> 'user' then continue;
      if not ContentNodeToText(Message.Find('content'), MessagePos, Result,
        Atts, ErrMsg) then Result := '';
      exit;
    end;
  end
  else if RequestObject.Find('prompt') is TJSONString then
    Result := RequestObject.Get('prompt', '');
end;

{ TWebUIChatCheckpoint }

destructor TWebUIChatCheckpoint.Destroy;
begin
  Unload();
  inherited Destroy;
end;

procedure TWebUIChatCheckpoint.Unload();
begin
  FreeAndNil(Engine);
end;

{ TWebUIChatHTTPHandler }

procedure TWebUIChatHTTPHandler.AddModelEntries(Models: TJSONArray);
var
  Entry: TWebUICheckpointEntry;
  List: TWebUICheckpointEntryArray;
  EntryPos: integer;
  BytesOnDisk: int64;
  ModelEntry: TJSONObject;
begin
  // Models another program downloaded or deleted count (at most one disk
  // scan per interval).
  Catalogue.RescanAll();
  List := Catalogue.Entries();
  for EntryPos := 0 to High(List) do
  begin
    Entry := List[EntryPos];
    if not IsWebUIChatEntry(Entry) then continue;
    if Catalogue.StoredDiskState(Entry, BytesOnDisk) <> wdsOnDisk then continue;
    ModelEntry := ModelListEntry(Entry.Id);
    ModelEntry.Add('name', Entry.Name);
    Models.Add(ModelEntry);
  end;
end;

{ TWebUIChatEngineJob }

constructor TWebUIChatEngineJob.Create(const AKind, ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings);
begin
  inherited Create(AKind, ATitle, wjlCompute);
  FCatalogue := ACatalogue;
  FSlot := ASlot;
  FEntry := AEntry;
  FEngineSettings := AEngineSettings;
end;

// Engine notices are bracketed console lines; the phase log shows them bare.
procedure TWebUIChatEngineJob.NoticeToPhase(const S: string);
var
  Line: string;
begin
  Line := Trim(S);
  if (Length(Line) >= 2) and (Line[1] = '[') and (Line[Length(Line)] = ']') then
    Line := Trim(Copy(Line, 2, Length(Line) - 2));
  if Line <> '' then AddPhase(Line);
end;

function TWebUIChatEngineJob.LoadChatCheckpoint(Job: TWebUIJob;
  const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
const
  csPrefillFlagPrefix = '--prefill-';
var
  Opt: TChatOptions;
  Engine: TChatEngine;
  Loaded: TWebUIChatCheckpoint;
  ErrorMsg: string;
  IsLoaded: boolean;
begin
  Opt := FChatOptions;
  Opt.ModelDir := Local.SourceDirs[0];
  Job.SetResultValue('stage', TJSONString.Create('loading'));
  Job.AddPhase('Loading ' + Local.Entry.Name);
  Job.ReportProgress(-1, 0, 0, 'Loading ' + Local.Entry.Name);
  Engine := TChatEngine.Create();
  try
    Engine.OnNotice := @NoticeToPhase;
    try
      try
        IsLoaded := Engine.LoadModel(Opt, ErrorMsg);
      except
        // The network builder refuses a kind of model it cannot build: the
        // files are fine, so not the damaged-files sentence.
        on E: EPretrainedImportError do
          raise Exception.Create(CheckpointKindFailureText(Local.Entry.Name,
            E.Message));
        on E: Exception do
          if E is EWebUIJobCancelled then raise
          else
            raise Exception.Create(CheckpointLoadFailureText(Local.Entry.Name,
              E.Message));
      end;
      if not IsLoaded then
      begin
        // LoadModel names the flag first when a prefill window is the cause.
        if Copy(ErrorMsg, 1, Length(csPrefillFlagPrefix)) = csPrefillFlagPrefix
        then
          raise Exception.Create(Format('%s could not be loaded with the' +
            ' Prefill window under Speed and memory (%s). Choose a smaller' +
            ' Prefill window there, or use the defaults, then try again.',
            [Local.Entry.Name, ErrorMsg]));
        raise Exception.Create(CheckpointLoadFailureText(Local.Entry.Name,
          ErrorMsg));
      end;
    finally
      // The job ends before the engine does.
      Engine.OnNotice := nil;
    end;
    Job.CheckCancelled();
  except
    Engine.Free;
    raise;
  end;
  {$IFDEF OpenCL}
  if Opt.Gpu then
  begin
    if Assigned(Engine.GpuCL) then
      FEngineSettings.NoteOpenCLOutcome(true, 'OpenCL on ' +
        Engine.GpuCL.PlatformNames[Engine.Opt.GpuPlatform] + ' / ' +
        Engine.GpuCL.DeviceNames[Engine.Opt.GpuDevice])
    else
      FEngineSettings.NoteOpenCLOutcome(false, 'no OpenCL device could be used');
  end;
  {$ENDIF}
  Loaded := TWebUIChatCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  Loaded.Engine := Engine;
  Job.AddPhase('Loaded ' + Local.Entry.Name);
  Result := Loaded;
end;

function TWebUIChatEngineJob.EnsureEngine(): TChatEngine;
var
  Values: TWebUIEngineSettingValues;
begin
  Values := FEngineSettings.Values();
  FChatOptions := FEngineSettings.ChatLaunchOptions(Values);
  Result := (BeginCheckpointLoad(Self, FCatalogue, FSlot, FEntry.Id,
    @LoadChatCheckpoint, Values, csWebUIChatEngineSettings) as
    TWebUIChatCheckpoint).Engine;
end;

{ TWebUIChatLoadJob }

procedure TWebUIChatLoadJob.Execute();
begin
  EnsureEngine();
  ReportProgress(1, 0, 0, FEntry.Name + ' is ready');
end;

{ TWebUIChatJob }

constructor TWebUIChatJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings;
  ARequestObject: TJSONObject; AChatMode: boolean;
  AResponse: TFPHTTPConnectionResponse; ATokenDelayMs: integer);
begin
  inherited Create('chat', ATitle, ACatalogue, ASlot, AEntry, AEngineSettings);
  FRequestObject := ARequestObject;
  // The page finds its reply's job in GET /api/jobs by this id.
  if FRequestObject.Find('request_id') is TJSONString then
    SetResultValue('request_id', TJSONString.Create(
      FRequestObject.Get('request_id', '')));
  FChatMode := AChatMode;
  FResponse := AResponse;
  FTokenDelayMs := ATokenDelayMs;
end;

destructor TWebUIChatJob.Destroy;
begin
  FRequestObject.Free;
  inherited Destroy;
end;

procedure TWebUIChatJob.PrefillStep();
begin
  if not FPrefillStarted then
  begin
    FPrefillStarted := true;
    ReportProgress(-1, 0, 0, 'Reading the message');
  end;
  if FTokenDelayMs > 0 then Sleep(FTokenDelayMs);
  if CancelRequested then raise EWebUIJobCancelled.Create(csCancelledReplyText);
end;

procedure TWebUIChatJob.DecodeStep();
begin
  Inc(FTokenCount);
  ReportProgress(-1, 0, 0, Format('%d tokens', [FTokenCount]));
  if FTokenDelayMs > 0 then Sleep(FTokenDelayMs);
  if CancelRequested then raise EWebUIJobCancelled.Create(csCancelledReplyText);
end;

procedure TWebUIChatJob.Execute();
var
  Engine: TChatEngine;
  ChatHandler: TWebUIChatHTTPHandler;
begin
  Engine := EnsureEngine();
  CheckCancelled();
  SetResultValue('stage', TJSONString.Create('generating'));
  ReportProgress(-1, 0, 0, '0 tokens');
  ChatHandler := TWebUIChatHTTPHandler.Create;
  try
    ChatHandler.Catalogue := FCatalogue;
    ChatHandler.Engine := Engine;
    ChatHandler.ModelName := FEntry.Id;
    ChatHandler.RequestCount := InterLockedIncrement(ChatRequestCount) - 1;
    Engine.OnPrefillStep := @PrefillStep;
    Engine.OnDecodeStep := @DecodeStep;
    try
      if FChatMode then
        ChatHandler.HandleChatCompletions(FRequestObject, FResponse)
      else
        ChatHandler.HandleCompletions(FRequestObject, FResponse);
    finally
      Engine.OnPrefillStep := nil;
      Engine.OnDecodeStep := nil;
    end;
  finally
    ChatHandler.Free;
  end;
end;

{ TWebUIChatFeature }

constructor TWebUIChatFeature.Create(ACatalogue: TWebUICheckpointCatalogue);
begin
  inherited Create;
  FCatalogue := ACatalogue;
  FLock := TCriticalSection.Create;
  FLoadJobs := TWebUIHeldJobs.Create;
  FReplyJobs := TStringList.Create;
  FEarlyStops := TStringList.Create;
end;

destructor TWebUIChatFeature.Destroy;
begin
  FLoadJobs.Free;
  FReplyJobs.Free;
  FEarlyStops.Free;
  FLock.Free;
  inherited Destroy;
end;

procedure TWebUIChatFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', '/api/chat/load', @HandleLoad);
  Handler.AddRoute('POST', '/api/chat/stop', @HandleStop);
  Handler.AddRoute('GET', '/api/chat/defaults/', @HandleDefaults);
  Handler.AddRoute('POST', '/v1/chat/completions', @HandleChatCompletion);
  Handler.AddRoute('POST', '/v1/completions', @HandleTextCompletion);
  Handler.AddRoute('GET', '/v1/models', @HandleModels);
end;

function TWebUIChatFeature.LaunchOptions(): TChatOptions;
begin
  Result := Handler.EngineSettings.ChatLaunchOptions(
    Handler.EngineSettings.Values());
end;

function TWebUIChatFeature.FindChatEntry(const ModelId: string;
  AResponse: TFPHTTPConnectionResponse;
  out Entry: TWebUICheckpointEntry): boolean;
var
  Local: TWebUICheckpointLocal;
  SlotState, SlotId, ErrorText: string;
begin
  Result := false;
  Entry := nil;
  if ModelId <> '' then Entry := FCatalogue.FindById(ModelId)
  else
  begin
    // No model named: the chat model in memory, else the recommended one.
    Handler.JobSystem.CheckpointSlot.ReadState(SlotState, SlotId);
    if SlotState <> 'empty' then Entry := FCatalogue.FindById(SlotId);
    if not IsWebUIChatEntry(Entry) then Entry := FCatalogue.Recommended('chat');
    if Entry = nil then
    begin
      SendError(AResponse, 404, 'There is no chat model in the model list.' +
        ' Add one to the model list (webui/catalogue), then restart the' +
        ' program.');
      exit;
    end;
  end;
  if Entry = nil then
  begin
    FCatalogue.ResolveLocal(ModelId, Local, ErrorText);
    SendError(AResponse, 404, ErrorText);
    exit;
  end;
  if not IsWebUIChatEntry(Entry) then
  begin
    SendError(AResponse, 400, Format('%s is not a chat model. Choose a chat' +
      ' model in the list above the conversation.', [Entry.Name]));
    exit;
  end;
  if not FCatalogue.ResolveLocal(Entry.Id, Local, ErrorText) then
  begin
    SendError(AResponse, 409, ErrorText);
    exit;
  end;
  Result := true;
end;

procedure TWebUIChatFeature.HandleDefaults(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Entry: TWebUICheckpointEntry;
  ModelId: string;
  Reply: TJSONObject;
begin
  ModelId := '';
  if not PercentDecode(PathRest, ModelId) or (ModelId = '') then
  begin
    SendError(AResponse, 404, 'No such address: GET ' + RequestPath(ARequest) +
      '. Name a chat model: /api/chat/defaults/<id>.');
    exit;
  end;
  if not FindChatEntry(ModelId, AResponse, Entry) then exit;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'model', Entry.Id]);
  Reply.Add('defaults', ChatSamplingDefaultsJSON(LaunchOptions(),
    Entry.SnapshotDir(0)));
  Reply.Add('reasoning', ChatFormatHasReasoning(LaunchOptions(),
    Entry.SnapshotDir(0)));
  SendJSON(AResponse, 200, Reply);
end;

procedure TWebUIChatFeature.HandleLoad(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject, Reply: TJSONObject;
  Entry: TWebUICheckpointEntry;
  Job: TWebUIJob;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    if not FindChatEntry(RequestObject.Get('model', ''), AResponse, Entry) then
      exit;
  finally
    RequestObject.Free;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'model', Entry.Id]);
  if Handler.JobSystem.CheckpointSlot.IsLoadedWith(Entry.Id,
    Handler.EngineSettings.Values()) then
  begin
    Reply.Add('loaded', true);
    Reply.Add('job', TJSONNull.Create());
    SendJSON(AResponse, 200, Reply);
    exit;
  end;
  FLock.Enter;
  try
  try
    // Reuse the active load of the same entry unless its cancel was
    // requested (a new load then queues behind it).
    FLoadJobs.ReleaseFinished(nil);
    Job := FLoadJobs.Active(Entry.Id, true);
    if Job = nil then
    begin
      Job := Handler.JobSystem.SubmitHeld(TWebUIChatLoadJob.Create('load',
        'Load ' + Entry.Name, FCatalogue, Handler.JobSystem.CheckpointSlot,
        Entry, Handler.EngineSettings));
      FLoadJobs.Add(Entry.Id, Job);
    end;
    Reply.Add('loaded', false);
    Reply.Add('job', Handler.JobSystem.Jobs.SnapshotJSON(Job.Id));
  except
    Reply.Free;
    raise;
  end;
  finally
    FLock.Leave;
  end;
  SendJSON(AResponse, 200, Reply);
end;

function TWebUIChatFeature.IsValidCompletionRequest(RequestObject: TJSONObject;
  ChatMode: boolean; AResponse: TFPHTTPConnectionResponse): boolean;
var
  Msgs: TChatMessages;
  Atts: TRequestAttachments;
  GenOpt: TChatOptions;
  ErrMsg: string;
  IgnoredStop, Stream, IncludeUsage: boolean;
  Node: TJSONData;
begin
  ErrMsg := '';
  Node := RequestObject.Find('model');
  Result := (Node = nil) or (Node is TJSONString);
  if not Result then ErrMsg := '"model" must be a string';
  if Result then
  begin
    Node := RequestObject.Find('request_id');
    Result := (Node = nil) or ((Node is TJSONString) and (Node.AsString <> '')
      and (Length(Node.AsString) <= csWebUIChatMaxRequestIdBytes));
    if not Result then
      ErrMsg := Format('"request_id" must be a text of 1 to %d bytes',
        [csWebUIChatMaxRequestIdBytes]);
  end;
  if Result and ChatMode then
  begin
    Result := ParseRequestMessages(RequestObject, Msgs, Atts, ErrMsg);
    // The web UI serves text only (TChatHTTPHandler would accept them).
    if Result and (Length(Atts) > 0) then
    begin
      Result := false;
      ErrMsg := 'image_url and input_audio parts are not supported here' +
        ' (text only)';
    end;
  end;
  if Result and not ChatMode then
  begin
    Result := RequestObject.Find('prompt') is TJSONString;
    if not Result then ErrMsg := '"prompt" must be a string';
  end;
  if Result then
    Result := OverlayRequestOptions(LaunchOptions(), RequestObject,
      GenOpt, ErrMsg, IgnoredStop, Stream, IncludeUsage);
  if not Result then SendError(AResponse, 400, ErrMsg);
end;

procedure TWebUIChatFeature.HandleStop(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  RequestId: string;
  JobPos: integer;
  WasActive: boolean;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    RequestId := RequestObject.Get('request_id', '');
  finally
    RequestObject.Free;
  end;
  if RequestId = '' then
  begin
    SendError(AResponse, 400, 'Name the reply to stop: {"request_id": "..."}.');
    exit;
  end;
  WasActive := false;
  FLock.Enter;
  try
    JobPos := FReplyJobs.IndexOf(RequestId);
    if JobPos >= 0 then
      Handler.JobSystem.Jobs.RequestCancel(
        TWebUIJob(FReplyJobs.Objects[JobPos]).Id, WasActive)
    else if FEarlyStops.IndexOf(RequestId) < 0 then
    begin
      // The reply has not arrived yet: refuse it when it does.
      if FEarlyStops.Count >= csWebUIChatMaxEarlyStops then FEarlyStops.Delete(0);
      FEarlyStops.Add(RequestId);
    end;
  finally
    FLock.Leave;
  end;
  SendJSON(AResponse, 200, TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'request_id', RequestId, 'stopped', WasActive]));
end;

procedure TWebUIChatFeature.ServeCompletion(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; ChatMode: boolean);
var
  RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry;
  Job: TWebUIJob;
  ErrMsg, TitlePrefix, Title, RequestId: string;
  StopPos: integer;
  IsAccepted: boolean;
begin
  if not ParseWebUIBody(ARequest.Content, RequestObject, ErrMsg) then
  begin
    SendError(AResponse, 400, ErrMsg);
    exit;
  end;
  try
    IsAccepted := IsValidCompletionRequest(RequestObject, ChatMode, AResponse)
      and FindChatEntry(RequestObject.Get('model', ''), AResponse, Entry);
    if IsAccepted then
    begin
      RequestId := RequestObject.Get('request_id', '');
      if ChatMode then TitlePrefix := 'Chat' else TitlePrefix := 'Complete';
      Title := WebUIJobTitle(TitlePrefix, ChatRequestTopic(RequestObject));
    end;
  except
    RequestObject.Free;
    raise;
  end;
  if not IsAccepted then
  begin
    RequestObject.Free;
    exit;
  end;
  Job := nil;
  FLock.Enter;
  try
    StopPos := -1;
    if RequestId <> '' then StopPos := FEarlyStops.IndexOf(RequestId);
    if StopPos >= 0 then
    begin
      FEarlyStops.Delete(StopPos);
      RequestObject.Free;
    end
    else
    begin
      // The job owns RequestObject from here, also when the submit fails.
      Job := Handler.JobSystem.SubmitHeld(TWebUIChatJob.Create(Title,
        FCatalogue, Handler.JobSystem.CheckpointSlot, Entry,
        Handler.EngineSettings, RequestObject, ChatMode, AResponse,
        Handler.Options.TestChatTokenDelayMs));
      if RequestId <> '' then FReplyJobs.AddObject(RequestId, Job);
    end;
  finally
    FLock.Leave;
  end;
  if Job = nil then
  begin
    SendError(AResponse, 409, csCancelledReplyText);
    exit;
  end;
  try
    Job.WaitUntilFinishedForever();
    // A job that ended before it wrote anything: answer here.
    if (Job.State <> wjsDone) and not AResponse.HeadersSent and
      (AResponse.Content = '') then
    begin
      if Job.State = wjsCancelled then
        SendError(AResponse, 409, csCancelledReplyText)
      else
        SendError(AResponse, 500, Job.ErrorText());
    end;
  finally
    if RequestId <> '' then
    begin
      FLock.Enter;
      try
        StopPos := FReplyJobs.IndexOfObject(Job);
        if StopPos >= 0 then FReplyJobs.Delete(StopPos);
      finally
        FLock.Leave;
      end;
    end;
    Job.Release();
  end;
end;

procedure TWebUIChatFeature.HandleChatCompletion(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  ServeCompletion(ARequest, AResponse, true);
end;

procedure TWebUIChatFeature.HandleTextCompletion(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  ServeCompletion(ARequest, AResponse, false);
end;

procedure TWebUIChatFeature.HandleModels(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  ChatHandler: TWebUIChatHTTPHandler;
begin
  ChatHandler := TWebUIChatHTTPHandler.Create;
  try
    ChatHandler.Catalogue := FCatalogue;
    ChatHandler.HandleModels(AResponse);
  finally
    ChatHandler.Free;
  end;
end;

end.
