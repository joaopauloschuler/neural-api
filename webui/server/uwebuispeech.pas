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
// "kokoro" into a TKokoroSession when needed (its stage A on the graphics
// card when the engine settings say so) and speaks the text into a WAV
// of the output store. The voices of an entry are in GET /api/checkpoints/<id>.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver,
  neuralkokorosession, neuralchathttp, uwebuioptions, uwebuijobs, uwebuihttp,
  uwebuicheckpoints, uwebuioutputs;

type
  // A loaded speech checkpoint: owns its session.
  TWebUISpeechCheckpoint = specialize TWebUISessionCheckpoint<TKokoroSession>;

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
    function EngineSettingKinds(): TWebUIEngineSettingSet; override;
  public
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
  end;

  // POST /api/speech. The catalogue and the store are not owned.
  TWebUISpeechFeature = class(TWebUIGenerateFeature)
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore);
  end;

// Checks a POST /api/speech body: true with Entry and Settings (text, voice,
// speed; caller frees), else false with Status, ErrorCode and ErrorText.
function CheckSpeechRequest(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;

implementation

uses
  neuralpretrained;

function CheckSpeechRequest(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  Text, VoiceId, VoiceName, Accent, Gender: string;
  Speed: double;
begin
  Settings := nil;
  if not FindGenerateEntry(Catalogue, RequestObject, 'speech', 'voice model',
    Entry, Status, ErrorCode, ErrorText) then
    Exit(false);
  if not CheckRequestPrompt(RequestObject, 'text', 'There is no text to speak.' +
    ' Type the text, then press Speak.', 'The text has %d characters; this' +
    ' voice model reads at most %d in one go. Shorten the text and press Speak' +
    ' again.', csWebUISpeechMaxTextChars, Text, Status, ErrorCode, ErrorText) then
    Exit(false);
  Node := FindRequestValue(RequestObject, 'voice');
  VoiceId := Entry.DefaultVoice;
  if Node <> nil then
  begin
    if not (Node is TJSONString) then
      Exit(WebUIRefuse(400, 'voice_unknown', '"voice" must be a voice name' +
        ' such as af_heart. Choose a voice in the list and press Speak again.',
        Status, ErrorCode, ErrorText));
    VoiceId := Node.AsString;
  end;
  if (Length(VoiceId) > 64) or not Entry.HasVoice(VoiceId) then
    Exit(WebUIRefuse(400, 'voice_unknown', Format('"%s" is not a voice of %s.' +
      ' Choose a voice in the list and press Speak again.',
      [Copy(VoiceId, 1, 64), Entry.Name]), Status, ErrorCode, ErrorText));
  if not IsVoiceOnDisk(Entry, VoiceId) then
  begin
    KokoroVoiceDisplay(VoiceId, VoiceName, Accent, Gender);
    Exit(WebUIRefuse(409, 'voice_not_downloaded', Format('The voice %s is not' +
      ' on this computer. Choose another voice and press Speak again.',
      [VoiceName]), Status, ErrorCode, ErrorText));
  end;
  Speed := 1;
  if Entry.Defaults <> nil then Speed := Entry.Defaults.Get('speed', 1.0);
  Node := FindRequestValue(RequestObject, 'speed');
  if Node <> nil then
  begin
    if not (Node is TJSONNumber) then
      Exit(WebUIRefuse(400, 'speed_out_of_range', '"speed" must be a number.' +
        ' Move the Speed slider and press Speak again.', Status, ErrorCode,
        ErrorText));
    Speed := Node.AsFloat;
  end;
  if not ((Speed >= csWebUISpeechMinSpeed) and
    (Speed <= csWebUISpeechMaxSpeed)) then
    Exit(WebUIRefuse(400, 'speed_out_of_range', Format('The speed must be' +
      ' from %.1f to %.1f. Move the Speed slider and press Speak again.',
      [csWebUISpeechMinSpeed, csWebUISpeechMaxSpeed]), Status, ErrorCode,
      ErrorText));
  Settings := TJSONObject.Create(['text', Text, 'voice', VoiceId,
    'speed', Speed]);
  Result := true;
end;

{ TWebUISpeechJob }

constructor TWebUISpeechJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('speech', ATitle, ACatalogue, ASlot, AStore, AEntry,
    ASettings, 'wav', AStepDelayMs);
  FDoingText := 'speaking the text';
  FSmallerText := 'Shorten the text or choose a smaller model.';
end;

function TWebUISpeechJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
var
  Options: TKokoroSessionOptions;
  OpenCL: TWebUIOpenCLChoice;
  Session: TKokoroSession;
  Loaded: TWebUISpeechCheckpoint;
begin
  // KokoroTTS's defaults: dictionaries in <snapshot>/misaki, voices in
  // <snapshot>/voices, every CPU thread.
  Options := DefaultKokoroSessionOptions();
  Options.ModelDir := Local.SourceDirs[0];
  Options.VoiceName := Local.Entry.DefaultVoice;
  OpenCL := OpenCLChoice();
  Options.Gpu := OpenCL.IsEnabled;
  Options.GpuPlatform := OpenCL.PlatformIndex;
  Options.GpuDevice := OpenCL.DeviceIndex;
  Session := nil;
  try
    AddPhase('Reading the voice model');
    Session := TKokoroSession.Create(Options);
    ReportCompute({$IFDEF OpenCL}Session.Kokoro.OpenCLEnabled(){$ELSE}false{$ENDIF},
      Session.ComputeDescription);
    CheckCancelled();
    AddPhase('Reading the pronunciation dictionaries');
    Session.CheckTextInput();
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

function TWebUISpeechJob.EngineSettingKinds(): TWebUIEngineSettingSet;
begin
  Result := csWebUIOpenCLEngineSettings;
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
  inherited Create(ACatalogue, AStore, '/api/speech');
end;

function TWebUISpeechFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Result := CheckSpeechRequest(FCatalogue, RequestObject, Entry, Settings,
    Status, ErrorCode, ErrorText);
end;

function TWebUISpeechFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
begin
  Result := TWebUISpeechJob.Create(WebUIJobTitle('Speak',
    Settings.Get('text', '')), FCatalogue, Handler.JobSystem.CheckpointSlot,
    FStore, Entry, Settings, Handler.Options.TestStepDelayMs);
end;

end.
