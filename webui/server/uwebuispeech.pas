unit uwebuispeech;

(*
uwebuispeech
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

// uwebuispeech -- the Speak feature of WebUIServer:
//   POST /api/speech  {"text", "voice"?, "speed"?, "model"?} -> the job
// The HTTP thread checks the request; a TWebUISpeechJob (a
// TWebUIGenerateJob of kind "speech") loads the catalogue entry of family
// "kokoro" into a TKokoroSession when needed and speaks the text into a WAV
// of the output store. The voices of an entry are in GET /api/checkpoints.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver,
  neuralkokorosession, neuralchathttp, uwebuijobs, uwebuihttp,
  uwebuicheckpoints, uwebuioutputs;

const
  // The catalogue "family" this unit loads.
  csWebUISpeechFamily = 'kokoro';

type
  // A loaded speech checkpoint: owns its session.
  TWebUISpeechCheckpoint = class(TWebUILoadedCheckpoint)
  public
    Session: TKokoroSession;
    destructor Destroy; override;
    procedure Unload(); override;
  end;

  // Speaks Settings.text with Settings.voice at Settings.speed into a WAV.
  TWebUISpeechJob = class(TWebUIGenerateJob)
  private
    FChunkIndex, FChunkCount: integer;
    // TNNetKokoro.OnChunk: progress per text part, test delay, cancel.
    procedure ChunkStep(ChunkIndex, ChunkCount: integer);
    // TNNetKokoro.OnStage: progress inside a part and cancel, no test delay.
    procedure StageStep(StageIndex, StageCount: integer);
  protected
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  end;

  // POST /api/speech. The catalogue and the store are not owned.
  TWebUISpeechFeature = class(TWebUIFeature)
  private
    FCatalogue: TWebUICheckpointCatalogue;
    FStore: TWebUIOutputStore;
    procedure HandleSpeak(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore);
    procedure RegisterRoutes(); override;
  end;

// True for a catalogue entry this unit can load.
function IsWebUISpeechEntry(Entry: TWebUICheckpointEntry): boolean;
// Checks a POST /api/speech body: true with Entry and Settings (text, voice,
// speed; caller frees), else false with Status, ErrorCode and ErrorText.
function CheckSpeechRequest(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;

implementation

uses
  neuralpretrained, neuralhftokenizer;

function IsWebUISpeechEntry(Entry: TWebUICheckpointEntry): boolean;
begin
  Result := (Entry <> nil) and (Entry.Task = 'speech') and
    (Entry.Family = csWebUISpeechFamily);
end;

function CheckSpeechRequest(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  Local: TWebUICheckpointLocal;
  Text, VoiceId, VoiceName, Accent, Gender: string;
  Speed: double;
  CharCount: integer;

  function Refuse(AStatus: integer; const ACode, AText: string): boolean;
  begin
    Status := AStatus;
    ErrorCode := ACode;
    ErrorText := AText;
    Result := false;
  end;

begin
  Entry := nil;
  Settings := nil;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Node := RequestObject.Find('model');
  if (Node <> nil) and not (Node is TJSONString) then
    Exit(Refuse(400, 'invalid_model', '"model" must be the id of a voice' +
      ' model. Choose a model on the Models screen.'));
  if Node = nil then Entry := Catalogue.Recommended('speech')
  else Entry := Catalogue.FindById(Node.AsString);
  if Entry = nil then
  begin
    if Node = nil then
      Exit(Refuse(404, 'unknown_model', 'There is no voice model in the model' +
        ' list. Add one to the catalogue file, then restart the program.'));
    Catalogue.ResolveLocal(Node.AsString, Local, ErrorText);
    Exit(Refuse(404, 'unknown_model', ErrorText));
  end;
  if not IsWebUISpeechEntry(Entry) then
    Exit(Refuse(400, 'wrong_model', Format('%s is not a voice model. Choose' +
      ' a voice model on the Models screen.', [Entry.Name])));
  if not Catalogue.ResolveLocal(Entry.Id, Local, ErrorText) then
    Exit(Refuse(409, 'model_not_downloaded', ErrorText));
  Node := RequestObject.Find('text');
  if (Node = nil) or not (Node is TJSONString) or (Trim(Node.AsString) = '') then
    Exit(Refuse(400, 'text_empty', 'There is no text to speak. Type the text,' +
      ' then press Speak.'));
  Text := Node.AsString;
  CharCount := CodePointCount(Text);
  if CharCount > csWebUISpeechMaxTextChars then
    Exit(Refuse(400, 'text_too_long', Format('The text has %d characters;' +
      ' this voice model reads at most %d in one go. Shorten the text and' +
      ' press Speak again.', [CharCount, csWebUISpeechMaxTextChars])));
  Node := RequestObject.Find('voice');
  VoiceId := Entry.DefaultVoice;
  if Node <> nil then
  begin
    if not (Node is TJSONString) then
      Exit(Refuse(400, 'voice_unknown', '"voice" must be a voice name such as' +
        ' af_heart. Choose a voice in the list and press Speak again.'));
    VoiceId := Node.AsString;
  end;
  if (Length(VoiceId) > 64) or not Entry.HasVoice(VoiceId) then
    Exit(Refuse(400, 'voice_unknown', Format('"%s" is not a voice of %s.' +
      ' Choose a voice in the list and press Speak again.',
      [Copy(VoiceId, 1, 64), Entry.Name])));
  if not IsVoiceOnDisk(Entry, VoiceId) then
  begin
    KokoroVoiceDisplay(VoiceId, VoiceName, Accent, Gender);
    Exit(Refuse(409, 'voice_not_downloaded', Format('The voice %s is not on' +
      ' this computer. Choose another voice and press Speak again.',
      [VoiceName])));
  end;
  Speed := 1;
  if Entry.Defaults <> nil then Speed := Entry.Defaults.Get('speed', 1.0);
  Node := RequestObject.Find('speed');
  if Node <> nil then
  begin
    if not (Node is TJSONNumber) then
      Exit(Refuse(400, 'speed_out_of_range', '"speed" must be a number. Move' +
        ' the Speed slider and press Speak again.'));
    Speed := Node.AsFloat;
  end;
  if not ((Speed >= csWebUISpeechMinSpeed) and (Speed <= csWebUISpeechMaxSpeed)) then
    Exit(Refuse(400, 'speed_out_of_range', Format('The speed must be from' +
      ' %.1f to %.1f. Move the Speed slider and press Speak again.',
      [csWebUISpeechMinSpeed, csWebUISpeechMaxSpeed])));
  Settings := TJSONObject.Create(['text', Text, 'voice', VoiceId,
    'speed', Speed]);
  Result := true;
end;

{ TWebUISpeechCheckpoint }

destructor TWebUISpeechCheckpoint.Destroy;
begin
  Unload();
  inherited Destroy;
end;

procedure TWebUISpeechCheckpoint.Unload();
begin
  FreeAndNil(Session);
end;

{ TWebUISpeechJob }

function TWebUISpeechJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
var
  Options: TKokoroSessionOptions;
  Session: TKokoroSession;
  Loaded: TWebUISpeechCheckpoint;
begin
  if not IsWebUISpeechEntry(Local.Entry) then
    raise Exception.CreateFmt('%s is not a voice model. Choose a voice model' +
      ' on the Models screen.', [Local.Entry.Name]);
  // KokoroTTS's defaults: dictionaries in <snapshot>/misaki, voices in
  // <snapshot>/voices, every CPU thread.
  Options := DefaultKokoroSessionOptions();
  Options.ModelDir := Local.SourceDirs[0];
  Options.VoiceName := Local.Entry.DefaultVoice;
  Session := nil;
  try
    try
      AddPhase('Reading the voice model');
      Session := TKokoroSession.Create(Options);
      CheckCancelled();
      AddPhase('Reading the pronunciation dictionaries');
      Session.CheckTextInput();
    except
      on E: EWebUIJobCancelled do raise;
      on E: Exception do
        raise Exception.Create(CheckpointLoadFailureText(Local.Entry.Name,
          E.Message));
    end;
  except
    Session.Free;
    raise;
  end;
  Loaded := TWebUISpeechCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  Loaded.Session := Session;
  Result := Loaded;
end;

procedure TWebUISpeechJob.ChunkStep(ChunkIndex, ChunkCount: integer);
begin
  FChunkIndex := ChunkIndex;
  FChunkCount := ChunkCount;
  ReportStep(ChunkIndex / ChunkCount, ChunkIndex + 1, ChunkCount,
    Format('Part %d of %d', [ChunkIndex + 1, ChunkCount]));
end;

procedure TWebUISpeechJob.StageStep(StageIndex, StageCount: integer);
begin
  ReportProgress((FChunkIndex + StageIndex / StageCount) / FChunkCount,
    FChunkIndex + 1, FChunkCount, Format('Part %d of %d',
    [FChunkIndex + 1, FChunkCount]));
  CheckCancelled();
end;

// The G2P outcomes of Report: a part cut to the chunk limit, the phoneme
// symbols outside the vocab, and words the G2P could not read.
procedure AddTextOutcomes(const Report: TKokoroTextReport; Info: TJSONObject);
var
  ChunkPos, TokenPos, CharPos, UnknownWordCount: integer;
  IsTruncated, HasWordChar: boolean;
  SkippedSymbols, TokenText: string;
begin
  IsTruncated := false;
  SkippedSymbols := '';
  UnknownWordCount := 0;
  for ChunkPos := 0 to High(Report) do
  begin
    IsTruncated := IsTruncated or Report[ChunkPos].G2PChunk.IsTruncated;
    SkippedSymbols := SkippedSymbols + Report[ChunkPos].SkippedSymbols;
    for TokenPos := 0 to High(Report[ChunkPos].G2PChunk.Tokens) do
    begin
      if Report[ChunkPos].G2PChunk.Tokens[TokenPos].IsKnown then continue;
      TokenText := Report[ChunkPos].G2PChunk.Tokens[TokenPos].Text;
      HasWordChar := false;
      for CharPos := 1 to Length(TokenText) do
        HasWordChar := HasWordChar or (TokenText[CharPos] in
          ['A'..'Z', 'a'..'z', '0'..'9', #128..#255]);
      if HasWordChar then Inc(UnknownWordCount);
    end;
  end;
  Info.Add('truncated', IsTruncated);
  Info.Add('skipped_symbols', SkippedSymbols);
  Info.Add('unknown_word_count', UnknownWordCount);
end;

procedure TWebUISpeechJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Session: TKokoroSession;
  Line: TKokoroLineResult;
  VoiceId, VoiceName, Accent, Gender: string;
begin
  Session := (Loaded as TWebUISpeechCheckpoint).Session;
  VoiceId := Settings.Get('voice', Entry.DefaultVoice);
  if Session.Voice.Name <> VoiceId then Session.SelectVoice(VoiceId);
  Session.Speed := Settings.Get('speed', 1.0);
  FChunkIndex := 0;
  FChunkCount := 1;
  Session.Kokoro.OnChunk := @ChunkStep;
  Session.Kokoro.OnStage := @StageStep;
  try
    try
      Line := Session.SpeakTextToWav(Settings.Get('text', ''), FileName);
    except
      on E: EKokoroNoWords do
        raise EWebUIOutputError.Create('The text has no words that can be' +
          ' spoken. Type words in English, then press Speak again.');
    end;
  finally
    Session.Kokoro.OnChunk := nil;
    Session.Kokoro.OnStage := nil;
  end;
  ReportProgress(1, Length(Line.Report), Length(Line.Report), '');
  KokoroVoiceDisplay(VoiceId, VoiceName, Accent, Gender);
  Info.Add('duration_seconds', Line.SampleCount / KokoroSampleRate);
  Info.Add('sample_rate', KokoroSampleRate);
  Info.Add('part_count', Length(Line.Report));
  Info.Add('voice_name', VoiceName);
  AddTextOutcomes(Line.Report, Info);
end;

function TWebUISpeechJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The text could not be spoken (' + Reason + '). Change the text' +
    ' and press Speak again.';
end;

{ TWebUISpeechFeature }

constructor TWebUISpeechFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore);
begin
  inherited Create;
  FCatalogue := ACatalogue;
  FStore := AStore;
end;

procedure TWebUISpeechFeature.RegisterRoutes();
begin
  Handler.AddRoute('POST', '/api/speech', @HandleSpeak);
end;

procedure TWebUISpeechFeature.HandleSpeak(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry;
  Settings, Snapshot: TJSONObject;
  Status, JobId: integer;
  ErrorCode, ErrorText: string;
  IsAccepted: boolean;
begin
  if not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    IsAccepted := CheckSpeechRequest(FCatalogue, RequestObject, Entry,
      Settings, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  if not IsAccepted then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  // The job owns Settings from here, also when the submit fails.
  JobId := Handler.JobSystem.Submit(TWebUISpeechJob.Create('speech',
    WebUIJobTitle('Speak', Settings.Get('text', '')), FCatalogue,
    Handler.JobSystem.CheckpointSlot, FStore, Entry, Settings, 'wav',
    Handler.Options.TestStepDelayMs));
  Snapshot := Handler.JobSystem.Jobs.SnapshotJSON(JobId);
  if Snapshot = nil then
    SendJSONWithTime(AResponse, 200, 'job', TJSONNull.Create())
  else SendJSONWithTime(AResponse, 200, 'job', Snapshot);
end;

end.
