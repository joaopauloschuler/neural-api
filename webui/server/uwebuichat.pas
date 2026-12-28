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
//   GET  /api/chat/defaults/<id>  the sampling defaults and context length of id
//   POST /v1/chat/completions  and POST /v1/completions (streamed or not);
//        a chat request may ask for an answer format (TWebUIAnswerFormat or
//        the OpenAI field "response_format")
//   GET  /v1/models            the chat entries that are on disk
// The HTTP thread of a completion checks the request, borrows the picture
// and sound uploads its image_upload / audio_upload parts name (the store
// holds them for the conversation's later turns), submits one job and waits
// for it; the job loads the model when needed, then writes the reply. The
// HTTP thread gives the uploads back when the job has ended.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, fphttpserver,
  neuralchat, neuralchatengine, neuralchathttp, uwebuioptions, uwebuijobs,
  uwebuihttp, uwebuicheckpoints, uwebuisettings, uwebuiuploads;

const
  // Longest "request_id" a completion request may carry.
  csWebUIChatMaxRequestIdBytes = 100;
  // Stop requests remembered for replies that have not arrived yet.
  csWebUIChatMaxEarlyStops = 64;
  // Pictures and sounds one chat request may carry, all messages together.
  csWebUIChatMaxAttachments = 10;
  // The longest sound the model reads: Gemma 4 hears the first 30 s only.
  csWebUIChatMaxSoundSeconds = 30;
  // Bounds of "answer_choices": how many, and the bytes of one (also of the
  // name of an answer field).
  csWebUIChatMinAnswerChoices = 2;
  csWebUIChatMaxAnswerChoices = 20;
  csWebUIChatMaxAnswerChoiceBytes = 100;
  // The most "answer_fields" of one request.
  csWebUIChatMaxAnswerFields = 20;
  // Lines of an answer in the list format, and texts of a text_list field.
  csWebUIChatMaxListItems = 50;
  // The message part that names an upload, per kind.
  csWebUIChatUploadPartTypes: array[TWebUIAttachmentKind] of string =
    ('image_upload', 'audio_upload');

type
  // "answer_format" of a chat request; free text is the absent field.
  TWebUIAnswerFormat = (wafFreeText, wafYesNo, wafChoices, wafList, wafJSON,
    wafFields);

  // A picture or sound a chat request names; FileName and HasAlpha are set
  // once the HTTP thread has borrowed the upload.
  TWebUIChatAttachment = record
    Kind: TWebUIAttachmentKind;
    UploadId: string;
    FileName: string;
    HasAlpha: boolean;
  end;
  TWebUIChatAttachments = array of TWebUIChatAttachment;

  // What a chat model's files say before it is loaded, resolved as LoadModel
  // resolves them (ReadWebUIChatModelSettings).
  TWebUIChatModelSettings = record
    Options: TChatOptions;    // launch options, the model's sampling and CtxLen
    ChatTemplate: string;     // '' when the model has none, or under --format
  end;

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
    function FailureText(E: Exception): string; override;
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
    procedure NoticeToPhase(const S: string); virtual;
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
    FAttachments: TWebUIChatAttachments;   // taken uploads, in prompt order
    // TChatEngine.OnPrefillStep: stops the call on a cancel.
    procedure PrefillStep();
    // TChatEngine.OnDecodeStep: counts tokens and stops the reply on a cancel.
    procedure DecodeStep();
    // Answers the chat request with FAttachments read from their files.
    procedure AnswerWithAttachments(ChatHandler: TChatHTTPHandler;
      Engine: TChatEngine);
    // The processor that holds the reply to GBNFText (the caller frees it), nil
    // for ''. Sends 400 and raises when the model cannot follow a format.
    function CreateAnswerGrammar(Engine: TChatEngine;
      const GBNFText: string): TChatGrammarProcessor;
    // Puts web UI sentences in place of the engine's in a 400 the handler
    // wrote but did not send: context too long, attachments refused.
    procedure ReplaceEngineRefusal();
  protected
    procedure Execute(); override;
  public
    // Takes ownership of ARequestObject; the caller gives the borrowed
    // uploads back after the job has ended.
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AEntry: TWebUICheckpointEntry; AEngineSettings: TWebUIEngineSettings;
      ARequestObject: TJSONObject; AChatMode: boolean;
      AResponse: TFPHTTPConnectionResponse; ATokenDelayMs: integer;
      const AAttachments: TWebUIChatAttachments);
    destructor Destroy; override;
  end;

  // The chat routes. The catalogue is not owned and must outlive the job system.
  TWebUIChatFeature = class(TWebUIFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FUploads: TWebUIUploadStore;     // not owned
    FLock: TCriticalSection;
    FLoadJobs: TWebUIHeldJobs;       // entry id -> held load job
    FReplyJobs: TStringList;         // request id -> job its HTTP thread holds
    FEarlyStops: TStringList;        // request ids stopped before they arrived
    // The chat entry the request names (or the default one); false after it
    // sent 400, 404 or 409.
    function FindChatEntry(const ModelId: string;
      AResponse: TFPHTTPConnectionResponse;
      out Entry: TWebUICheckpointEntry; RequireLoaded: boolean = false): boolean;
    // The launch options of the engine settings in force.
    function LaunchOptions(): TChatOptions;
    // Checks everything the endpoint reads before a job may unload or load a
    // checkpoint; false after it sent 400.
    function IsValidCompletionRequest(RequestObject: TJSONObject;
      ChatMode: boolean; AResponse: TFPHTTPConnectionResponse;
      out Attachments: TWebUIChatAttachments): boolean;
    // False after sending 400 when Entry's files read no attachment of a kind
    // Attachments has.
    function IsAttachmentKindReadable(Entry: TWebUICheckpointEntry;
      const Attachments: TWebUIChatAttachments;
      AResponse: TFPHTTPConnectionResponse): boolean;
    // Borrows the uploads after a look that changes nothing; false after
    // sending 404 or 400, every upload left as it was.
    // Sends 404 upload_unknown naming every upload of Attachments the store
    // does not hold with its kind; true when it sent it.
    function SendMissingUploads(const Attachments: TWebUIChatAttachments;
      AResponse: TFPHTTPConnectionResponse): boolean;
    function BorrowAttachmentUploads(Entry: TWebUICheckpointEntry;
      var Attachments: TWebUIChatAttachments;
      AResponse: TFPHTTPConnectionResponse): boolean;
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
    // The catalogue and the upload store are not owned.
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AUploads: TWebUIUploadStore);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
  end;

// True for a catalogue entry this unit can load.
function IsWebUIChatEntry(Entry: TWebUICheckpointEntry): boolean;
// The chat entry ModelId names, on disk ('': the chat model in memory, else the
// recommended one); false after it sent 400, 404 or 409.
function FindWebUIChatEntry(Catalogue: TWebUICheckpointCatalogue;
  Slot: TWebUICheckpointSlot; const ModelId: string;
  AResponse: TFPHTTPConnectionResponse;
  out Entry: TWebUICheckpointEntry): boolean;
// Reads the .gguf file of ModelDir when the engine would load it, else the
// JSON files. A .gguf is parsed with its whole vocabulary: call it once.
function ReadWebUIChatModelSettings(const LaunchOptions: TChatOptions;
  const ModelDir: string): TWebUIChatModelSettings;
// The sampling fields of a request that a reply of the model uses when the
// request leaves them out.
function ChatSamplingDefaultsJSON(
  const Settings: TWebUIChatModelSettings): TJSONObject;
// True when the chat format of the model writes a reasoning section
// ("<think>...</think>") before the answer.
function ChatFormatHasReasoning(
  const Settings: TWebUIChatModelSettings): boolean;
// True when the generation prompt of the model ends with an open "<think>", so
// a reply starts inside its reasoning without the opening mark.
function ChatPromptOpensReasoning(
  const Settings: TWebUIChatModelSettings): boolean;
// The text a completion request is about: the last user message of a chat
// request, else the prompt; '' when there is none.
function ChatRequestTopic(RequestObject: TJSONObject): string;
// The csWebUIAttachmentKindNames the checkpoint in ModelDir reads, by the
// engine's own test of its files (ReadChatAttachmentConfig). Problem: why a
// checkpoint with a picture or sound part reads none ('' when it has none).
function ChatAttachmentKindsOnDisk(const ModelDir: string;
  out Problem: string): TStringArray;
function ChatAttachmentKindsOnDisk(const ModelDir: string): TStringArray;
// {"start", "end"}: the marks of a thinking block the chat format of the model
// may write inside a reply (Gemma 4); null for other formats.
function ChatReasoningMarksJSON(
  const Settings: TWebUIChatModelSettings): TJSONData;
// Replaces the image_upload / audio_upload parts by the data-less parts that
// ParseRequestMessages turns into markers, listing the uploads in prompt order.
function ReadUploadParts(RequestObject: TJSONObject;
  out Attachments: TWebUIChatAttachments; out ErrorCode, ErrMsg: string): boolean;
// The GBNF grammar of an answer format, '' for free text. ReadAnswerFormat
// makes Choices (wafChoices only) and FieldsSchema (wafFields only).
function AnswerFormatGrammar(AnswerFormat: TWebUIAnswerFormat;
  const Choices: TStringArray; const FieldsSchema: string): string;
// Reads "answer_format" with "answer_choices" or "answer_fields", or
// "response_format", into the grammar of the reply.
function ReadAnswerFormat(RequestObject: TJSONObject;
  out GBNFText, ErrorCode, ErrMsg: string): boolean;
// Whether Text may be a choice or a field name. The grammar needs one line of
// text; the display check trims first.
function IsAnswerChoiceText(const Text: string): boolean;
// The JSON Schema of the answer field type "text", "number", "yes_no" or
// "text_list"; '' for another name.
function AnswerFieldTypeSchema(const TypeName: string): string;

implementation

uses
  neuralvolume, neuraldatasets, neuralpretrained, neuraldecode;

const
  // A cancel from the jobs list or the program stopping; also before the reply started.
  csCancelledReplyText = 'The answer was stopped before it was finished.' +
    ' Send the message again to get a whole answer.';
  csReplyOutOfMemoryText = 'The server ran out of memory while writing the' +
    ' answer. Start a new conversation or choose a smaller model.';
  csChatModelNotLoaded = 'chat_model_not_loaded';
  csChatModelNotLoadedText = 'The requested model is not loaded with the' +
    ' current settings. Load it in Chat, then try again.';
  // Format argument: the model's name.
  csNoAttachmentsText = '%s cannot read pictures or sounds. Remove them from' +
    ' the message, or choose a model that can read them.';
  // The noun of each kind in a sentence, one and several.
  csAttachmentNoun: array[TWebUIAttachmentKind] of string = ('picture', 'sound');
  csAttachmentNouns: array[TWebUIAttachmentKind] of string = ('pictures', 'sounds');

  csAnswerFormatField = 'answer_format';
  csAnswerChoicesField = 'answer_choices';
  csAnswerFieldsField = 'answer_fields';
  csAnswerFormatNames: array[TWebUIAnswerFormat] of string = ('', 'yes_no',
    'choices', 'list', 'json', 'fields');
  // The "type" of an answer field and its JSON Schema. %d = the most texts.
  csAnswerFieldTypes: array[0..3] of record Name, Schema: string; end = (
    (Name: 'text'; Schema: '{"type":"string"}'),
    (Name: 'number'; Schema: '{"type":"number"}'),
    (Name: 'yes_no'; Schema: '{"type":"boolean"}'),
    (Name: 'text_list';
      Schema: '{"type":"array","items":{"type":"string"},"maxItems":%d}'));
  csAnswerFormatNotSupported = 'answer_format_not_supported';
  // "- " lines that start with something other than a space. %d = lines after
  // the first.
  csListGrammar =
    'root ::= item ("\n" item){0,%d}'#10 +
    'item ::= "- " ([!-~] | wide) ([ -~] | wide)*'#10 +
    csGBNFWideCharacterRules;
  csJSONGrammar = 'root ::= object | array'#10 + csGBNFJSONRules;
  csJSONObjectGrammar = 'root ::= object'#10 + csGBNFJSONRules;

  csResponseFormatField = 'response_format';
  csResponseFormatInvalid = 'response_format_invalid';
  csResponseSchemaNotSupported = 'response_schema_not_supported';
  csResponseSchemaMaxNameBytes = 64;

var
  // Completion ids ("chatcmpl-N") count across the per-request handlers.
  ChatRequestCount: longint = 0;

function IsWebUIChatEntry(Entry: TWebUICheckpointEntry): boolean;
begin
  Result := (Entry <> nil) and (Entry.Task = 'chat') and
    (Entry.Family = csWebUIChatFamily);
end;

// Both threads check the catalogue and the slot snapshot. Only the compute
// thread can read the engine, which may change while a job waits.
function LoadedChatEntry(Catalogue: TWebUICheckpointCatalogue;
  Slot: TWebUICheckpointSlot; EngineSettings: TWebUIEngineSettings;
  const ModelId: string): TWebUICheckpointEntry;
var
  Local: TWebUICheckpointLocal;
  ErrorText: string;
begin
  Result := nil;
  if not Catalogue.ResolveLocal(ModelId, Local, ErrorText) then exit;
  if IsWebUIChatEntry(Local.Entry) and
    Slot.IsLoadedWith(ModelId, EngineSettings.Values()) then
    Result := Local.Entry;
end;

function ReadWebUIChatModelSettings(const LaunchOptions: TChatOptions;
  const ModelDir: string): TWebUIChatModelSettings;
var
  GGUFFile, ConfigFile: string;
  GGUFSettings: TGGUFChatSettings;
  IgnoredCfg: TGenConfigDefaults;
  ContextTokens: integer;
begin
  Result.Options := LaunchOptions;
  Result.Options.ModelDir := ModelDir;
  Result.ChatTemplate := '';
  if ResolvePretrainedGGUFFile(ModelDir, GGUFFile) then
  begin
    GGUFSettings := ReadGGUFChatSettings(GGUFFile);
    ApplySamplingDefaults(Result.Options, GGUFSettings.GenCfg);
    ContextTokens := GGUFSettings.ContextLength;
    if LaunchOptions.FormatName = '' then
      Result.ChatTemplate := GGUFSettings.ChatTemplate;
  end
  else
  begin
    ApplyModelSamplingDefaults(Result.Options, IgnoredCfg);
    ContextTokens := ReadConfigInt(IncludeTrailingPathDelimiter(ModelDir) +
      'config.json', 'max_position_embeddings', DefaultCtxCap);
    ConfigFile := IncludeTrailingPathDelimiter(ModelDir) +
      'tokenizer_config.json';
    if (LaunchOptions.FormatName = '') and FileExists(ConfigFile) then
      Result.ChatTemplate := LoadChatTemplateString(ConfigFile);
  end;
  if LaunchOptions.CtxLen > 0 then exit;
  if (ContextTokens <= 0) or (ContextTokens > DefaultCtxCap) then
    ContextTokens := DefaultCtxCap;
  Result.Options.CtxLen := ContextTokens;
end;

function ChatSamplingDefaultsJSON(
  const Settings: TWebUIChatModelSettings): TJSONObject;
begin
  Result := TJSONObject.Create([
    'temperature', Settings.Options.Temperature,
    'top_p', Settings.Options.TopP,
    'top_k', Settings.Options.TopK,
    'min_p', Settings.Options.MinP,
    'repetition_penalty', Settings.Options.RepetitionPenalty,
    'frequency_penalty', Settings.Options.FrequencyPenalty,
    'presence_penalty', Settings.Options.PresencePenalty,
    'max_tokens', Settings.Options.MaxNewTokens]);
end;

// The chat format TChatEngine.LoadModel picks: --format, else the one the
// template shows, else ChatML.
function ChatFormatOfModel(
  const Settings: TWebUIChatModelSettings): TNeuralChatFormat;
begin
  if Settings.Options.FormatName <> '' then
    exit(ChatFormatFromName(Settings.Options.FormatName));
  Result := DetectChatFormat(Settings.ChatTemplate);
  if Result = cfUnknown then Result := cfChatML;
end;

function ChatFormatHasReasoning(
  const Settings: TWebUIChatModelSettings): boolean;
begin
  if Settings.Options.FormatName <> '' then
    Result := FormatHasReasoningControl(ChatFormatOfModel(Settings))
  else Result := Pos('</think>', Settings.ChatTemplate) > 0;
end;

function ChatPromptOpensReasoning(
  const Settings: TWebUIChatModelSettings): boolean;
var
  ChatFormat: TNeuralChatFormat;
begin
  ChatFormat := ChatFormatOfModel(Settings);
  Result := (ChatFormat in [cfQwen3_5, cfQwen3_8]) and
    (ResolveReasoningEffort(ChatFormat, Settings.Options.ReasoningEffort) <> reOff);
end;

function ChatRequestTopic(RequestObject: TJSONObject): string;
var
  Messages: TJSONArray;
  Message: TJSONObject;
  MessagePos: integer;
  Atts: TRequestAttachments;
  ErrMsg: string;
  Kind: TChatAttachmentKind;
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
      // The title shows the words only, not the attachment markers.
      for Kind := Low(TChatAttachmentKind) to High(TChatAttachmentKind) do
        Result := StringReplace(Result, ChatAttachmentMarker(Kind), '',
          [rfReplaceAll]);
      Result := Trim(Result);
      exit;
    end;
  end
  else if RequestObject.Find('prompt') is TJSONString then
    Result := RequestObject.Get('prompt', '');
end;

function ChatAttachmentKindsOnDisk(const ModelDir: string): TStringArray;
var
  Problem: string;
begin
  Result := ChatAttachmentKindsOnDisk(ModelDir, Problem);
end;

function ChatAttachmentKindsOnDisk(const ModelDir: string;
  out Problem: string): TStringArray;
var
  Config: TChatAttachmentConfig;
begin
  Result := nil;
  if not ReadChatAttachmentConfig(ModelDir, ReadModelType(
    IncludeTrailingPathDelimiter(ModelDir) + 'config.json'), Config,
    Problem) then exit;
  if Config.HasVision then
    Result := Concat(Result, [csWebUIAttachmentKindNames[wukImage]]);
  if Config.HasAudio then
    Result := Concat(Result, [csWebUIAttachmentKindNames[wukAudio]]);
end;

function ChatReasoningMarksJSON(
  const Settings: TWebUIChatModelSettings): TJSONData;
begin
  if ChatFormatOfModel(Settings) = cfGemma4 then
    Result := TJSONObject.Create(['start', csGemma4ThinkingStart,
      'end', csGemma4ThinkingEnd])
  else Result := TJSONNull.Create();
end;

function ReadUploadParts(RequestObject: TJSONObject;
  out Attachments: TWebUIChatAttachments; out ErrorCode, ErrMsg: string): boolean;
const
  csUploadPaths: array[TWebUIAttachmentKind] of string = (csWebUIUploadsPath,
    csWebUIAudioUploadsPath);
var
  Messages, Parts: TJSONArray;
  Part: TJSONObject;
  UploadNode: TJSONData;
  MessagePos, PartPos: integer;
  PartType, Where: string;
  Kind: TWebUIAttachmentKind;
  IsUploadPart: boolean;
begin
  Result := true;
  Attachments := nil;
  ErrorCode := '';
  ErrMsg := '';
  // A malformed request is left to ParseRequestMessages.
  if not (RequestObject.Find('messages') is TJSONArray) then exit;
  Messages := RequestObject.Arrays['messages'];
  for MessagePos := 0 to Messages.Count - 1 do
  begin
    if not ((Messages.Items[MessagePos] is TJSONObject) and
      (Messages.Objects[MessagePos].Find('content') is TJSONArray)) then continue;
    Parts := Messages.Objects[MessagePos].Arrays['content'];
    for PartPos := 0 to Parts.Count - 1 do
    begin
      if not ((Parts.Items[PartPos] is TJSONObject) and
        (Parts.Objects[PartPos].Find('type') is TJSONString)) then continue;
      Part := Parts.Objects[PartPos];
      PartType := Part.Strings['type'];
      Where := Format('messages[%d].content[%d]', [MessagePos, PartPos]);
      if (PartType = 'image_url') or (PartType = 'input_audio') then
      begin
        ErrorCode := 'attachment_inline';
        ErrMsg := Format('%s: this program takes pictures and sounds as' +
          ' uploads only. Send the file to POST %s or POST %s, then name its' +
          ' id in an image_upload or audio_upload part.', [Where,
          csWebUIUploadsPath, csWebUIAudioUploadsPath]);
        exit(false);
      end;
      IsUploadPart := false;
      for Kind := Low(TWebUIAttachmentKind) to High(TWebUIAttachmentKind) do
        if PartType = csWebUIChatUploadPartTypes[Kind] then
        begin
          IsUploadPart := true;
          break;
        end;
      if not IsUploadPart then continue;
      UploadNode := Part.Find('upload');
      if not ((UploadNode is TJSONString) and (UploadNode.AsString <> '')) then
      begin
        ErrorCode := 'source_invalid';
        ErrMsg := Format('%s.upload must be the id that POST %s gave. Choose' +
          ' the %s again.', [Where, csUploadPaths[Kind],
          csAttachmentNoun[Kind]]);
        exit(false);
      end;
      SetLength(Attachments, Length(Attachments) + 1);
      Attachments[High(Attachments)].Kind := Kind;
      Attachments[High(Attachments)].UploadId := UploadNode.AsString;
      // The array frees Part here; the attachment's bytes stay in its upload.
      if Kind = wukImage then
        Parts.Items[PartPos] := TJSONObject.Create(['type', 'image_url',
          'image_url', TJSONObject.Create(['url', 'data:image/png;base64,'])])
      else
        Parts.Items[PartPos] := TJSONObject.Create(['type', 'input_audio',
          'input_audio', TJSONObject.Create(['data', '', 'format', 'wav'])]);
    end;
  end;
end;

function AnswerFormatGrammar(AnswerFormat: TWebUIAnswerFormat;
  const Choices: TStringArray; const FieldsSchema: string): string;
var
  ChoicePos: integer;
begin
  case AnswerFormat of
    wafYesNo: Result := 'root ::= "Yes" | "No"';
    wafChoices:
      begin
        Result := 'root ::=';
        for ChoicePos := 0 to High(Choices) do
        begin
          if ChoicePos > 0 then Result := Result + ' |';
          Result := Result + ' "' + StringReplace(StringReplace(
            Choices[ChoicePos], '\', '\\', [rfReplaceAll]), '"', '\"',
            [rfReplaceAll]) + '"';
        end;
      end;
    wafList: Result := Format(csListGrammar, [csWebUIChatMaxListItems - 1]);
    wafJSON: Result := csJSONGrammar;
    wafFields: Result := CompileJSONSchemaToGBNF(FieldsSchema);
  else Result := '';
  end;
end;

// The "response_format" of a request, nil when it is absent or null.
function SentResponseFormat(RequestObject: TJSONObject): TJSONData;
begin
  Result := RequestObject.Find(csResponseFormatField);
  if (Result <> nil) and (Result.JSONType = jtNull) then Result := nil;
end;

// Reads the OpenAI field "response_format" into the grammar of the reply; '' in
// ErrorCode means that it is fine.
procedure ReadResponseFormat(FormatNode: TJSONData;
  out GBNFText, ErrorCode, ErrMsg: string);
var
  TypeNode, SchemaNode, NameNode: TJSONData;
  SchemaFormat: TJSONObject;
  FormatType, SchemaName, SchemaText: string;
  IsNameValid: boolean;
  NameChar: char;

  procedure Refuse(const ACode, AText: string);
  begin
    ErrorCode := ACode;
    ErrMsg := AText;
  end;

begin
  GBNFText := '';
  ErrorCode := '';
  ErrMsg := '';
  FormatType := '';
  if FormatNode is TJSONObject then
  begin
    TypeNode := TJSONObject(FormatNode).Find('type');
    if TypeNode is TJSONString then FormatType := TypeNode.AsString;
  end;
  case FormatType of
    'text': exit;
    'json_object':
      begin
        GBNFText := csJSONObjectGrammar;
        exit;
      end;
    'json_schema': ;
  else
    Refuse(csResponseFormatInvalid, '"response_format" must be null or an' +
      ' object with "type": "text", "json_object" or "json_schema".');
    exit;
  end;

  NameNode := nil;
  SchemaNode := nil;
  if TJSONObject(FormatNode).Find('json_schema') is TJSONObject then
  begin
    SchemaFormat := TJSONObject(FormatNode).Objects['json_schema'];
    NameNode := SchemaFormat.Find('name');
    SchemaNode := SchemaFormat.Find('schema');
  end;
  SchemaName := '';
  if NameNode is TJSONString then SchemaName := NameNode.AsString;
  IsNameValid := (SchemaName <> '') and
    (Length(SchemaName) <= csResponseSchemaMaxNameBytes);
  for NameChar in SchemaName do
    IsNameValid := IsNameValid and
      (NameChar in ['A'..'Z', 'a'..'z', '0'..'9', '_', '-']);
  if not IsNameValid then
    Refuse(csResponseFormatInvalid, Format('"response_format.json_schema.name"' +
      ' must be a text of 1 to %d letters A to Z, digits, "_" or "-".',
      [csResponseSchemaMaxNameBytes]))
  else if not (SchemaNode is TJSONObject) then
    Refuse(csResponseFormatInvalid, '"response_format.json_schema.schema" must' +
      ' be a JSON Schema object.')
  else
  begin
    SchemaText := SchemaNode.FormatJSON(AsCompressedJSON);
    ErrMsg := JSONSchemaProblem(SchemaText);
    TypeNode := TJSONObject(SchemaNode).Find('type');
    if (ErrMsg = '') and
      not ((TypeNode is TJSONString) and (TypeNode.AsString = 'object')) then
      ErrMsg := 'The root of the JSON Schema must have "type": "object".';
    if ErrMsg = '' then GBNFText := CompileJSONSchemaToGBNF(SchemaText)
    else ErrorCode := csResponseSchemaNotSupported;
  end;
end;

function IsAnswerChoiceText(const Text: string): boolean;
begin
  Result := (Length(Text) <= csWebUIChatMaxAnswerChoiceBytes) and
    (Text = Trim(Text)) and
    IsWebUIDisplayText(Text, csWebUIChatMaxAnswerChoiceBytes);
end;

function AnswerFieldTypeSchema(const TypeName: string): string;
var
  TypePos: integer;
begin
  Result := '';
  for TypePos := 0 to High(csAnswerFieldTypes) do
    if TypeName = csAnswerFieldTypes[TypePos].Name then
      Exit(Format(csAnswerFieldTypes[TypePos].Schema,
        [csWebUIChatMaxListItems]));
end;

// Reads "answer_fields" into the JSON Schema of the reply; '' in ErrorCode
// means that it is fine.
procedure ReadAnswerFields(FieldsNode: TJSONData;
  out SchemaText, ErrorCode, ErrMsg: string);
var
  FieldNode, NameNode, TypeNode, RequiredNode: TJSONData;
  FieldPos: integer;
  FieldName, FieldSchema, NameJSON, PropertiesText, RequiredText: string;
  FieldNames: TStringArray;

  procedure Refuse(const ACode, AText: string);
  begin
    ErrorCode := ACode;
    ErrMsg := AText;
  end;

begin
  SchemaText := '';
  ErrorCode := '';
  ErrMsg := '';
  if not (FieldsNode is TJSONArray) or (FieldsNode.Count < 1) or
    (FieldsNode.Count > csWebUIChatMaxAnswerFields) then
  begin
    Refuse('answer_fields_count', Format('"answer_fields" must be a list of' +
      ' 1 to %d fields.', [csWebUIChatMaxAnswerFields]));
    exit;
  end;
  FieldNames := nil;
  PropertiesText := '';
  RequiredText := '';
  for FieldPos := 0 to FieldsNode.Count - 1 do
  begin
    FieldNode := FieldsNode.Items[FieldPos];
    NameNode := nil;
    TypeNode := nil;
    RequiredNode := nil;
    if FieldNode is TJSONObject then
    begin
      NameNode := TJSONObject(FieldNode).Find('name');
      TypeNode := TJSONObject(FieldNode).Find('type');
      RequiredNode := TJSONObject(FieldNode).Find('required');
    end;
    FieldName := '';
    if NameNode is TJSONString then FieldName := NameNode.AsString;
    if not IsAnswerChoiceText(FieldName) then
    begin
      Refuse('answer_field_invalid', Format('The "name" of field %d must be a' +
        ' text of 1 to %d bytes, with no space at either end, line breaks,' +
        ' control characters or text-direction marks.', [FieldPos + 1,
        csWebUIChatMaxAnswerChoiceBytes]));
      exit;
    end;
    FieldSchema := '';
    if TypeNode is TJSONString then
      FieldSchema := AnswerFieldTypeSchema(TypeNode.AsString);
    if FieldSchema = '' then
    begin
      Refuse('answer_field_invalid', Format('The "type" of field %d must be' +
        ' "text", "number", "yes_no" or "text_list".', [FieldPos + 1]));
      exit;
    end;
    if (RequiredNode <> nil) and not (RequiredNode is TJSONBoolean) then
    begin
      Refuse('answer_field_invalid', Format('"required" of field %d must be' +
        ' true or false.', [FieldPos + 1]));
      exit;
    end;
    if IsStringInList(FieldName, FieldNames) then
    begin
      Refuse('answer_field_repeated', Format('Field %d repeats the name of an' +
        ' earlier field. Remove it, or give it another name.', [FieldPos + 1]));
      exit;
    end;
    FieldNames := Concat(FieldNames, [FieldName]);
    NameJSON := '"' + StringToJSONString(FieldName) + '"';
    if PropertiesText <> '' then PropertiesText := PropertiesText + ',';
    PropertiesText := PropertiesText + NameJSON + ':' + FieldSchema;
    if (RequiredNode = nil) or RequiredNode.AsBoolean then
    begin
      if RequiredText <> '' then RequiredText := RequiredText + ',';
      RequiredText := RequiredText + NameJSON;
    end;
  end;
  SchemaText := '{"type":"object","properties":{' + PropertiesText +
    '},"required":[' + RequiredText + ']}';
end;

function ReadAnswerFormat(RequestObject: TJSONObject;
  out GBNFText, ErrorCode, ErrMsg: string): boolean;
var
  ResponseFormatNode: TJSONData;
  FormatNode, ChoicesNode, FieldsNode: TJSONData;
  AnswerFormat, NamedFormat: TWebUIAnswerFormat;
  Choices: TStringArray;
  Choice, FieldsSchema: string;
  ChoicePos: integer;

  function Refuse(const ACode, AText: string): boolean;
  begin
    ErrorCode := ACode;
    ErrMsg := AText;
    Result := false;
  end;

begin
  Result := true;
  GBNFText := '';
  ErrorCode := '';
  ErrMsg := '';
  AnswerFormat := wafFreeText;
  Choices := nil;
  FieldsSchema := '';
  FormatNode := RequestObject.Find(csAnswerFormatField);
  ResponseFormatNode := SentResponseFormat(RequestObject);
  if (FormatNode <> nil) and (ResponseFormatNode <> nil) then
    exit(Refuse('answer_format_conflict', 'Send "answer_format" or' +
      ' "response_format", not both.'));
  if FormatNode is TJSONString then
    for NamedFormat := wafYesNo to High(TWebUIAnswerFormat) do
      if FormatNode.AsString = csAnswerFormatNames[NamedFormat] then
        AnswerFormat := NamedFormat;
  if (FormatNode <> nil) and (AnswerFormat = wafFreeText) then
    exit(Refuse('answer_format_unknown', '"answer_format" must be "yes_no",' +
      ' "choices", "list", "json" or "fields". Leave it out for free text.'));
  ChoicesNode := RequestObject.Find(csAnswerChoicesField);
  if AnswerFormat <> wafChoices then
  begin
    if ChoicesNode <> nil then
      exit(Refuse('answer_choices_unused', '"answer_choices" needs' +
        ' "answer_format": "choices".'));
  end
  else
  begin
    if not (ChoicesNode is TJSONArray) or
      (ChoicesNode.Count < csWebUIChatMinAnswerChoices) or
      (ChoicesNode.Count > csWebUIChatMaxAnswerChoices) then
      exit(Refuse('answer_choices_count', Format('"answer_choices" must be a' +
        ' list of %d to %d texts.', [csWebUIChatMinAnswerChoices,
        csWebUIChatMaxAnswerChoices])));
    for ChoicePos := 0 to ChoicesNode.Count - 1 do
    begin
      Choice := '';
      if ChoicesNode.Items[ChoicePos] is TJSONString then
        Choice := ChoicesNode.Items[ChoicePos].AsString;
      if not IsAnswerChoiceText(Choice) then
        exit(Refuse('answer_choice_invalid', Format('Choice %d must be a text' +
          ' of 1 to %d bytes, with no space at either end, line breaks,' +
          ' control characters or text-direction marks.', [ChoicePos + 1,
          csWebUIChatMaxAnswerChoiceBytes])));
      if IsStringInList(Choice, Choices) then
        exit(Refuse('answer_choice_repeated', Format('Choice %d repeats an' +
          ' earlier choice. Remove it.', [ChoicePos + 1])));
      Choices := Concat(Choices, [Choice]);
    end;
  end;
  FieldsNode := RequestObject.Find(csAnswerFieldsField);
  if AnswerFormat = wafFields then
  begin
    ReadAnswerFields(FieldsNode, FieldsSchema, ErrorCode, ErrMsg);
    if ErrorCode <> '' then exit(false);
  end
  else if FieldsNode <> nil then
    exit(Refuse('answer_fields_unused', '"answer_fields" needs' +
      ' "answer_format": "fields".'));
  if ResponseFormatNode <> nil then
  begin
    ReadResponseFormat(ResponseFormatNode, GBNFText, ErrorCode, ErrMsg);
    Result := ErrorCode = '';
  end
  else GBNFText := AnswerFormatGrammar(AnswerFormat, Choices, FieldsSchema);
end;

// The upload ids of Attachments, in order.
function AttachmentUploadIds(const Attachments: TWebUIChatAttachments):
  TStringArray;
var
  AttachmentPos: integer;
begin
  SetLength(Result, Length(Attachments));
  for AttachmentPos := 0 to High(Attachments) do
    Result[AttachmentPos] := Attachments[AttachmentPos].UploadId;
end;

// The 404 sentence of an attachment the store no longer holds.
function AttachmentGoneText(Kind: TWebUIAttachmentKind): string;
begin
  Result := Format('This %s is no longer on the server. Add it again, or' +
    ' remove it from the message.', [csAttachmentNoun[Kind]]);
end;

// 404 upload_unknown with "uploads", the ids of MissingIds; the sentence names
// the kind of the first one.
procedure SendUploadsGone(AResponse: TFPHTTPConnectionResponse;
  FirstKind: TWebUIAttachmentKind; const MissingIds: TStringArray);
var
  ErrorObject: TJSONObject;
begin
  ErrorObject := TJSONObject.Create(['message', AttachmentGoneText(FirstKind),
    'type', 'invalid_request_error', 'code', 'upload_unknown']);
  ErrorObject.Add('uploads', StringArrayJSON(MissingIds));
  SendJSON(AResponse, 404, TJSONObject.Create(['error', ErrorObject]));
  WriteLn('[error 404] ', AttachmentGoneText(FirstKind));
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

function TWebUIChatHTTPHandler.FailureText(E: Exception): string;
begin
  if E is EOutOfMemory then Result := csReplyOutOfMemoryText
  else Result := inherited FailureText(E);
end;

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
            raise Exception.Create(CheckpointLoadExceptionText(
              Local.Entry.Name, E, 'Free some memory or choose a smaller' +
              ' model.'));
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
      FEngineSettings.NoteOpenCLOutcome(false, Engine.OpenCLProblem);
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
  // An engine whose reply OpenCL stopped takes no more calls: load it again.
  if (FSlot.Current is TWebUIChatCheckpoint) and
    not TWebUIChatCheckpoint(FSlot.Current).Engine.Loaded then FSlot.Unload();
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
  AResponse: TFPHTTPConnectionResponse; ATokenDelayMs: integer;
  const AAttachments: TWebUIChatAttachments);
begin
  inherited Create('chat', ATitle, ACatalogue, ASlot, AEntry, AEngineSettings);
  FRequestObject := ARequestObject;
  FAttachments := Copy(AAttachments);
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

procedure TWebUIChatJob.AnswerWithAttachments(ChatHandler: TChatHTTPHandler;
  Engine: TChatEngine);
var
  Msgs: TChatMessages;
  RequestAttachments: TRequestAttachments;
  Attachments: TChatAttachments;
  ErrMsg, FileName: string;
  AttachmentPos: integer;
  AttachmentKind: TChatAttachmentKind;
begin
  // The files showed towers; the tokenizer must also spell the markers.
  if not (Engine.HasMM and Engine.MMMarkersOK) then
  begin
    SendError(FResponse, 400, Format(csNoAttachmentsText, [FEntry.Name]),
      'attachments_not_supported');
    exit;
  end;
  // The HTTP thread checked the request, so this parse succeeds.
  if not ParseRequestMessages(FRequestObject, Msgs, RequestAttachments, ErrMsg)
  then raise Exception.Create(ErrMsg);
  SetLength(Attachments, Length(FAttachments));
  for AttachmentPos := 0 to High(Attachments) do
    Attachments[AttachmentPos] := ChatAttachment(cakImage, nil);
  try
    for AttachmentPos := 0 to High(FAttachments) do
    begin
      FileName := FAttachments[AttachmentPos].FileName;
      // A server-written PNG or a checked WAV, borrowed so nothing deletes it;
      // a failure names the attachment, never the server's path.
      try
        if FAttachments[AttachmentPos].HasAlpha then
        begin
          AttachmentKind := cakImage;
          Attachments[AttachmentPos].Data := TNNetVolume.Create;
          if not LoadImageFromFileIntoVolume(FileName,
            Attachments[AttachmentPos].Data, true) then
            raise Exception.Create('not read');
          LayImageOverWhite(Attachments[AttachmentPos].Data);
        end
        else
          Attachments[AttachmentPos].Data := LoadChatAttachmentFile(FileName,
            AttachmentKind);
      except
        on E: EOutOfMemory do raise;
        on E: Exception do
          raise Exception.Create(Format('This %s could not be read. Add it' +
            ' again, or remove it from the message.',
            [csAttachmentNoun[FAttachments[AttachmentPos].Kind]]));
      end;
      Attachments[AttachmentPos].Kind := AttachmentKind;
    end;
    ChatHandler.HandleChatWithAttachments(FRequestObject, Msgs, Attachments,
      FResponse);
    SetResultValue('attachments_encoded', TJSONIntegerNumber.Create(
      Engine.LastEncodedAttachments));
    SetResultValue('attachment_ms', TJSONInt64Number.Create(
      Round(Engine.LastAttachmentMs)));
  finally
    for AttachmentPos := 0 to High(Attachments) do
      Attachments[AttachmentPos].Data.Free;
  end;
end;

function TWebUIChatJob.CreateAnswerGrammar(Engine: TChatEngine;
  const GBNFText: string): TChatGrammarProcessor;
var
  StartTick: QWord;
  RefusalText: string;
begin
  if GBNFText = '' then exit(nil);
  StartTick := GetTickCount64();
  try
    Result := Engine.CreateGrammarProcessor(GBNFText);
  except
    on E: ENeuralChatError do
    begin
      RefusalText := Format('%s cannot keep to an answer format: %s. Choose' +
        ' free text, or another model.', [FEntry.Name, E.Message]);
      SendError(FResponse, 400, RefusalText, csAnswerFormatNotSupported);
      raise Exception.Create(RefusalText);
    end;
  end;
  AddPhase(Format('Prepared the answer format in %d ms',
    [GetTickCount64() - StartTick]));
end;

procedure TWebUIChatJob.ReplaceEngineRefusal();
const
  csTemplateErrorPrefix = 'chat template error: ';
var
  ReplyObject: TJSONObject;
  ErrorCode, RefusalText: string;
begin
  if FResponse.HeadersSent or (FResponse.Code <> 400) then exit;
  if not ParseWebUIBody(FResponse.Content, ReplyObject, RefusalText) then exit;
  try
    if (ReplyObject = nil) or not (ReplyObject.Find('error') is TJSONObject) then
      exit;
    ErrorCode := ReplyObject.Objects['error'].Get('code', '');
    RefusalText := ReplyObject.Objects['error'].Get('message', '');
  finally
    ReplyObject.Free;
  end;
  if ErrorCode = csContextLengthExceeded then
  begin
    if Length(FAttachments) > 0 then
      RefusalText := Format('This conversation with its pictures and sounds is' +
        ' longer than %s can read at once. Start a new conversation, or' +
        ' remove a picture or sound.', [FEntry.Name])
    else if FChatMode then
      RefusalText := Format('This conversation is longer than %s can read at' +
        ' once. Start a new conversation, or send a shorter message.',
        [FEntry.Name])
    else
      RefusalText := Format('This text is longer than %s can read at once.' +
        ' Send a shorter text.', [FEntry.Name]);
    SendError(FResponse, 400, RefusalText, csContextLengthExceeded);
  end
  else if (Length(FAttachments) > 0) and
    (Copy(RefusalText, 1, Length(csTemplateErrorPrefix)) = csTemplateErrorPrefix)
  then
    SendError(FResponse, 400, Format('%s could not read the pictures and sounds' +
      ' of this conversation. Remove them, or start a new conversation.',
      [FEntry.Name]), 'attachments_not_read');
end;

procedure TWebUIChatJob.Execute();
var
  Loaded: TWebUILoadedCheckpoint;
  Engine: TChatEngine;
  ChatHandler: TWebUIChatHTTPHandler;
  AnswerGrammar, LaunchGrammar: TChatGrammarProcessor;
  LaunchReasoningEffort: TChatReasoningEffort;
  GBNFText, ErrorCode, ErrMsg: string;
begin
  // The HTTP thread checked the request, so this read succeeds.
  if not ReadAnswerFormat(FRequestObject, GBNFText, ErrorCode, ErrMsg) then
    raise Exception.Create(ErrMsg);
  if FRequestObject.Get('require_loaded', false) then
  begin
    Engine := nil;
    Loaded := FSlot.Current;
    if (Loaded is TWebUIChatCheckpoint) and
      (LoadedChatEntry(FCatalogue, FSlot, FEngineSettings, FEntry.Id) = FEntry)
    then Engine := TWebUIChatCheckpoint(Loaded).Engine;
    if (Engine = nil) or not Engine.Loaded then
    begin
      SendError(FResponse, 409, csChatModelNotLoadedText, csChatModelNotLoaded);
      raise Exception.Create(csChatModelNotLoadedText);
    end;
  end
  else Engine := EnsureEngine();
  CheckCancelled();
  SetResultValue('stage', TJSONString.Create('generating'));
  ReportProgress(-1, 0, 0, '0 tokens');
  ChatHandler := TWebUIChatHTTPHandler.Create;
  try
    ChatHandler.Catalogue := FCatalogue;
    ChatHandler.Engine := Engine;
    ChatHandler.ModelName := FEntry.Id;
    ChatHandler.RequestCount := InterLockedIncrement(ChatRequestCount) - 1;
    AnswerGrammar := CreateAnswerGrammar(Engine, GBNFText);
    LaunchGrammar := Engine.Grammar;
    LaunchReasoningEffort := Engine.Opt.ReasoningEffort;
    Engine.OnPrefillStep := @PrefillStep;
    Engine.OnDecodeStep := @DecodeStep;
    try
      if AnswerGrammar <> nil then
      begin
        Engine.Grammar := AnswerGrammar;
        // The grammar holds from the first token, so there is no room to reason.
        Engine.Opt.ReasoningEffort := reOff;
      end;
      try
        if Length(FAttachments) > 0 then
          AnswerWithAttachments(ChatHandler, Engine)
        else if FChatMode then
          ChatHandler.HandleChatCompletions(FRequestObject, FResponse)
        else
          ChatHandler.HandleCompletions(FRequestObject, FResponse);
      except
        // Nothing is sent yet: a started stream reports its failure itself.
        on E: EOutOfMemory do
          raise Exception.Create(ChatHandler.FailureText(E));
      end;
    finally
      // The engine outlives the job, and Coder borrows it too.
      Engine.OnPrefillStep := nil;
      Engine.OnDecodeStep := nil;
      Engine.Grammar := LaunchGrammar;
      Engine.Opt.ReasoningEffort := LaunchReasoningEffort;
      AnswerGrammar.Free;
    end;
    ReplaceEngineRefusal();
  finally
    ChatHandler.Free;
  end;
end;

{ TWebUIChatFeature }

constructor TWebUIChatFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AUploads: TWebUIUploadStore);
begin
  inherited Create;
  FCatalogue := ACatalogue;
  FUploads := AUploads;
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

function FindWebUIChatEntry(Catalogue: TWebUICheckpointCatalogue;
  Slot: TWebUICheckpointSlot; const ModelId: string;
  AResponse: TFPHTTPConnectionResponse;
  out Entry: TWebUICheckpointEntry): boolean;
var
  Local: TWebUICheckpointLocal;
  SlotState, SlotId, ErrorText: string;
begin
  Result := false;
  Entry := nil;
  if ModelId <> '' then Entry := Catalogue.FindById(ModelId)
  else
  begin
    // No model named: the chat model in memory, else the recommended one.
    Slot.ReadState(SlotState, SlotId);
    if SlotState <> 'empty' then Entry := Catalogue.FindById(SlotId);
    if not IsWebUIChatEntry(Entry) then Entry := Catalogue.Recommended('chat');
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
    Catalogue.ResolveLocal(ModelId, Local, ErrorText);
    SendError(AResponse, 404, ErrorText);
    exit;
  end;
  if not IsWebUIChatEntry(Entry) then
  begin
    SendError(AResponse, 400, Format('%s is not a chat model. Choose a chat' +
      ' model.', [Entry.Name]));
    exit;
  end;
  if not Catalogue.ResolveLocal(Entry.Id, Local, ErrorText) then
  begin
    SendError(AResponse, 409, ErrorText);
    exit;
  end;
  Result := true;
end;

function TWebUIChatFeature.FindChatEntry(const ModelId: string;
  AResponse: TFPHTTPConnectionResponse;
  out Entry: TWebUICheckpointEntry; RequireLoaded: boolean): boolean;
begin
  if RequireLoaded then
  begin
    Entry := LoadedChatEntry(FCatalogue, Handler.JobSystem.CheckpointSlot,
      Handler.EngineSettings, ModelId);
    if Entry = nil then
      SendError(AResponse, 409, csChatModelNotLoadedText, csChatModelNotLoaded);
    exit(Entry <> nil);
  end;
  Result := FindWebUIChatEntry(FCatalogue, Handler.JobSystem.CheckpointSlot,
    ModelId, AResponse, Entry);
end;

procedure TWebUIChatFeature.HandleDefaults(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Entry: TWebUICheckpointEntry;
  ModelId, Problem: string;
  Settings: TWebUIChatModelSettings;
  Reply: TJSONObject;
  Kinds: TStringArray;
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
  try
    Settings := ReadWebUIChatModelSettings(LaunchOptions(), Entry.SnapshotDir(0));
    Reply.Add('defaults', ChatSamplingDefaultsJSON(Settings));
    Reply.Add('context_tokens', Settings.Options.CtxLen);
    Reply.Add('reasoning', ChatFormatHasReasoning(Settings));
    Reply.Add('reasoning_in_prompt', ChatPromptOpensReasoning(Settings));
    Reply.Add('reasoning_marks', ChatReasoningMarksJSON(Settings));
    Kinds := ChatAttachmentKindsOnDisk(Entry.SnapshotDir(0), Problem);
    Reply.Add('attachments', StringArrayJSON(Kinds));
    Reply.Add('attachments_incomplete', (Length(Kinds) = 0) and (Problem <> ''));
    if Length(Kinds) > 0 then
      Reply.Add('attachment_limits', TJSONObject.Create([
        'attachments_max', csWebUIChatMaxAttachments,
        'sound_seconds_max', csWebUIChatMaxSoundSeconds,
        'picture', UploadedImageLimitsJSON(),
        'sound', TJSONObject.Create(['upload_bytes_max', csWebUIMaxUploadAudioBytes])]))
    else Reply.Add('attachment_limits', TJSONNull.Create());
  except
    on E: Exception do
    begin
      Reply.Free;
      SendError(AResponse, 422, Format('%s cannot be used: %s. Choose another' +
        ' model.', [Entry.Name, StringReplace(E.Message,
        IncludeTrailingPathDelimiter(Entry.SnapshotDir(0)), '', [rfReplaceAll])]),
        'model_files_unreadable');
      exit;
    end;
  end;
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
  ChatMode: boolean; AResponse: TFPHTTPConnectionResponse;
  out Attachments: TWebUIChatAttachments): boolean;
var
  Msgs: TChatMessages;
  Atts: TRequestAttachments;
  GenOpt: TChatOptions;
  ErrMsg, ErrorCode, GBNFText: string;
  IgnoredStop, Stream, IncludeUsage: boolean;
  Node: TJSONData;
begin
  Attachments := nil;
  ErrMsg := '';
  ErrorCode := '';
  Node := RequestObject.Find('model');
  Result := (Node = nil) or (Node is TJSONString);
  if not Result then ErrMsg := '"model" must be a string';
  if Result then
  begin
    Node := RequestObject.Find('require_loaded');
    Result := (Node = nil) or (Node.JSONType = jtBoolean);
    if not Result then ErrMsg := '"require_loaded" must be a JSON boolean'
    else if (Node <> nil) and Node.AsBoolean and
      (Trim(RequestObject.Get('model', '')) = '') then
    begin
      Result := false;
      ErrMsg := '"require_loaded": true requires a nonempty "model" id';
    end;
  end;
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
    Result := ReadUploadParts(RequestObject, Attachments, ErrorCode, ErrMsg);
  if Result and ChatMode then
  begin
    Result := ParseRequestMessages(RequestObject, Msgs, Atts, ErrMsg);
    if Result and (Length(Atts) <> Length(Attachments)) then
      raise Exception.Create('the upload parts and the attachments differ');
    if Result and (Length(Attachments) > csWebUIChatMaxAttachments) then
    begin
      Result := false;
      ErrorCode := 'too_many_attachments';
      ErrMsg := Format('This conversation carries %d pictures and sounds; one' +
        ' message with its history may carry at most %d. Start a new' +
        ' conversation to send more.', [Length(Attachments),
        csWebUIChatMaxAttachments]);
    end;
  end;
  if Result and ChatMode then
    Result := ReadAnswerFormat(RequestObject, GBNFText, ErrorCode, ErrMsg);
  if Result and not ChatMode then
  begin
    Result := RequestObject.Find('prompt') is TJSONString;
    if not Result then ErrMsg := '"prompt" must be a string'
    else if (RequestObject.Find(csAnswerFormatField) <> nil) or
      (RequestObject.Find(csAnswerChoicesField) <> nil) or
      (RequestObject.Find(csAnswerFieldsField) <> nil) or
      (SentResponseFormat(RequestObject) <> nil) then
    begin
      Result := false;
      ErrorCode := csAnswerFormatNotSupported;
      ErrMsg := '"answer_format", "answer_choices", "answer_fields" and' +
        ' "response_format" work only with POST /v1/chat/completions.';
    end;
  end;
  if Result then
    Result := OverlayRequestOptions(LaunchOptions(), RequestObject,
      GenOpt, ErrMsg, IgnoredStop, Stream, IncludeUsage);
  if not Result then SendError(AResponse, 400, ErrMsg, ErrorCode);
end;

function TWebUIChatFeature.IsAttachmentKindReadable(Entry: TWebUICheckpointEntry;
  const Attachments: TWebUIChatAttachments;
  AResponse: TFPHTTPConnectionResponse): boolean;
var
  ReadableKinds: TStringArray;
  AttachmentPos: integer;
  Kind: TWebUIAttachmentKind;
begin
  Result := true;
  if Length(Attachments) = 0 then exit;
  ReadableKinds := ChatAttachmentKindsOnDisk(Entry.SnapshotDir(0));
  if Length(ReadableKinds) = 0 then
  begin
    SendError(AResponse, 400, Format(csNoAttachmentsText, [Entry.Name]),
      'attachments_not_supported');
    exit(false);
  end;
  for AttachmentPos := 0 to High(Attachments) do
  begin
    Kind := Attachments[AttachmentPos].Kind;
    if not IsStringInList(csWebUIAttachmentKindNames[Kind], ReadableKinds) then
    begin
      SendError(AResponse, 400, Format('%s cannot read %s. Remove the %s from' +
        ' the message, or choose a model that can read %s.', [Entry.Name,
        csAttachmentNouns[Kind], csAttachmentNouns[Kind],
        csAttachmentNouns[Kind]]), 'attachment_kind_not_supported');
      exit(false);
    end;
  end;
end;

function TWebUIChatFeature.SendMissingUploads(
  const Attachments: TWebUIChatAttachments;
  AResponse: TFPHTTPConnectionResponse): boolean;
var
  Upload: TWebUIUpload;
  MissingIds: TStringArray;
  AttachmentPos, FirstMissingPos: integer;
begin
  MissingIds := nil;
  FirstMissingPos := -1;
  for AttachmentPos := 0 to High(Attachments) do
    if not (FUploads.Find(Attachments[AttachmentPos].UploadId, Upload) and
      (Upload.Kind = Attachments[AttachmentPos].Kind)) then
    begin
      if FirstMissingPos < 0 then FirstMissingPos := AttachmentPos;
      SetLength(MissingIds, Length(MissingIds) + 1);
      MissingIds[High(MissingIds)] := Attachments[AttachmentPos].UploadId;
    end;
  Result := FirstMissingPos >= 0;
  if Result then
    SendUploadsGone(AResponse, Attachments[FirstMissingPos].Kind, MissingIds);
end;

function TWebUIChatFeature.BorrowAttachmentUploads(Entry: TWebUICheckpointEntry;
  var Attachments: TWebUIChatAttachments;
  AResponse: TFPHTTPConnectionResponse): boolean;
var
  Upload: TWebUIUpload;
  Uploads: TWebUIUploadArray;
  Kinds: array of TWebUIUploadKind;
  AttachmentPos, MissingPos: integer;
  Seconds: int64;
begin
  Result := true;
  if Length(Attachments) = 0 then exit;
  // First a look that changes nothing, so that every refusal leaves the
  // uploads waiting or held as they were.
  if SendMissingUploads(Attachments, AResponse) then exit(false);
  SetLength(Kinds, Length(Attachments));
  for AttachmentPos := 0 to High(Attachments) do
  begin
    Kinds[AttachmentPos] := Attachments[AttachmentPos].Kind;
    if FUploads.Find(Attachments[AttachmentPos].UploadId, Upload) and
      (Upload.Kind = wukAudio) and (Upload.Audio.FrameCount >
      int64(csWebUIChatMaxSoundSeconds) * Upload.Audio.SampleRate) then
    begin
      Seconds := (Upload.Audio.FrameCount + Upload.Audio.SampleRate - 1) div
        Upload.Audio.SampleRate;
      SendError(AResponse, 400, Format('This sound is %s long; %s reads at' +
        ' most %s of a sound. Send a shorter sound.', [SpokenDuration(Seconds),
        Entry.Name, SpokenDuration(csWebUIChatMaxSoundSeconds)]),
        'sound_too_long');
      exit(false);
    end;
  end;
  // All or nothing: an upload removed since the look borrows none.
  if not FUploads.Borrow(AttachmentUploadIds(Attachments), Kinds, Uploads,
    MissingPos) then
  begin
    if not SendMissingUploads(Attachments, AResponse) then
      SendUploadsGone(AResponse, Attachments[MissingPos].Kind,
        [Attachments[MissingPos].UploadId]);
    exit(false);
  end;
  for AttachmentPos := 0 to High(Attachments) do
  begin
    Attachments[AttachmentPos].FileName := Uploads[AttachmentPos].FileName;
    Attachments[AttachmentPos].HasAlpha := Uploads[AttachmentPos].HasAlpha;
  end;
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
  ErrMsg, Title, RequestId: string;
  StopPos: integer;
  IsAccepted, IsBorrowed: boolean;
  Attachments: TWebUIChatAttachments;
begin
  if not ParseWebUIBody(ARequest.Content, RequestObject, ErrMsg) then
  begin
    SendError(AResponse, 400, ErrMsg);
    exit;
  end;
  Attachments := nil;
  IsBorrowed := false;
  try
    // The uploads are borrowed last: every refusal leaves them as they were.
    IsAccepted := IsValidCompletionRequest(RequestObject, ChatMode, AResponse,
      Attachments) and FindChatEntry(RequestObject.Get('model', ''), AResponse,
      Entry, RequestObject.Get('require_loaded', false)) and
      IsAttachmentKindReadable(Entry, Attachments, AResponse);
    if IsAccepted then
    begin
      IsAccepted := BorrowAttachmentUploads(Entry, Attachments, AResponse);
      IsBorrowed := IsAccepted and (Length(Attachments) > 0);
    end;
    if IsAccepted then
    begin
      RequestId := RequestObject.Get('request_id', '');
      if ChatMode then Title := 'Chat' else Title := 'Complete';
      if not RequestObject.Get('require_loaded', false) then
        Title := WebUIJobTitle(Title, ChatRequestTopic(RequestObject));
      if RequestObject.Get('stream', false) then
        SetSocketSendTimeout(ARequest.Connection.Socket,
          (ARequest.Connection.Server as TWebUIHTTPServer).StreamSendTimeoutMs);
    end;
  except
    RequestObject.Free;
    if IsBorrowed then FUploads.GiveBack(AttachmentUploadIds(Attachments));
    raise;
  end;
  if not IsAccepted then
  begin
    RequestObject.Free;
    exit;
  end;
  try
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
          Handler.Options.TestChatTokenDelayMs, Attachments));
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
  finally
    // The job has ended (or never started): the store may trim or delete
    // the uploads again; it keeps them for the conversation's next turn.
    if IsBorrowed then FUploads.GiveBack(AttachmentUploadIds(Attachments));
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
