unit uwebuimusic;

(*
uwebuimusic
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

// uwebuimusic -- the Music feature of WebUIServer:
//   POST /api/music  {"prompt", "seconds"?, "model"?, "guidance"?, "top_k"?,
//                     "temperature"?, "seed"?} -> the job
// The HTTP thread checks the request; a TWebUIMusicJob (a TWebUIGenerateJob
// of kind "music") loads the catalogue entry of family "musicgen" (three
// snapshot folders in MusicGenSessionFiles order) into a TMusicGenSession
// when needed and writes the clip into a WAV of the output store. Limits and
// resolved defaults of an entry are in GET /api/checkpoints.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson,
  neuralmusicgensession, uwebuijobs, uwebuicheckpoints, uwebuioutputs;

type
  // How a music job runs the session; copied from the program's options.
  TWebUIMusicRunOptions = record
    Gpu: boolean;            // T5 encoder and MusicGen decoder on OpenCL
    GpuPlatform, GpuDevice: integer;
    TestFrameRate: integer;  // > 0: frames per second asked (tiny test model)
  end;

  // A loaded music checkpoint: owns its session.
  TWebUIMusicCheckpoint = specialize TWebUISessionCheckpoint<TMusicGenSession>;

  // Composes Settings.prompt for Settings.seconds into a WAV.
  TWebUIMusicJob = class(TWebUIGenerateJob)
  private
    FRunOptions: TWebUIMusicRunOptions;
    FRequest: TMusicGenRequest;
    FIsRequestResolved: boolean;
    FStepCount: integer;
    FIsBuilding: boolean;  // reading weights: a failure gets the load's text
    // The request of Settings with the checkpoint's defaults and a seed.
    function ResolvedRequest(): TMusicGenRequest;
    // TMusicGenSession.OnStep: "Generated i of n seconds", test delay, cancel.
    procedure DecodeStep(StepIndex, StepCount: integer);
    // TMusicGenSession.OnBuild: a phase line, the "Preparing" detail, cancel.
    procedure BuildStep(const PartName: string);
  protected
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer;
      const ARunOptions: TWebUIMusicRunOptions);
  end;

  // POST /api/music. The catalogue and the store are not owned.
  TWebUIMusicFeature = class(TWebUIGenerateFeature)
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

const
  // The detail of a job while the session reads weights for a new request.
  csWebUIMusicPreparingText = 'Preparing the model for this request';
  // The detail after the last decode step (EnCodec decode, WAV write).
  csWebUIMusicFinishingText = 'Finishing the clip';

// Checks a POST /api/music body: true with Entry and Settings (prompt,
// seconds and the advanced fields given; caller frees), else the refusal.
function CheckMusicRequest(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// MusicCheckpointRequest(Entry) with the values Settings gives; KV cache on,
// Seed -1 when Settings has none.
function MusicRequestFromSettings(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TMusicGenRequest;

implementation

uses
  Math, neuralhftokenizer;

function CheckMusicRequest(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  Prompt: string;
  CharCount: integer;
  Fields: TJSONObject;

  // Under Advanced: the refusal of a value outside its range.
  function RefuseAdvanced(const ACode, What: string): boolean;
  begin
    Result := WebUIRefuse(400, ACode, What + '. Change it under Advanced, or' +
      ' empty the box to use the model''s default.', Status, ErrorCode,
      ErrorText);
  end;

begin
  Settings := nil;
  if not FindGenerateEntry(Catalogue, RequestObject, 'music',
    csWebUIMusicFamily, 'music model', Entry, Status, ErrorCode, ErrorText) then
    Exit(false);
  Node := RequestObject.Find('prompt');
  if (Node = nil) or not (Node is TJSONString) or (Trim(Node.AsString) = '') then
    Exit(WebUIRefuse(400, 'prompt_empty', 'There is no description of the' +
      ' music. Describe the music, then press Generate.', Status, ErrorCode,
      ErrorText));
  Prompt := Node.AsString;
  CharCount := CodePointCount(Prompt);
  if CharCount > csWebUIMusicMaxPromptChars then
    Exit(WebUIRefuse(400, 'prompt_too_long', Format('The description has %d' +
      ' characters; the limit is %d. Shorten it and press Generate again.',
      [CharCount, csWebUIMusicMaxPromptChars]), Status, ErrorCode, ErrorText));
  Fields := TJSONObject.Create(['prompt', Prompt]);
  try
    Node := FindRequestValue(RequestObject, 'seconds');
    if Node = nil then
      Fields.Add('seconds', MusicDefaultSeconds(Entry))
    else if IsWebUINumberIn(Node, csWebUIMusicMinSeconds,
      csWebUIMusicMaxSeconds, false) then
      Fields.Add('seconds', Node.AsFloat)
    else
      Exit(WebUIRefuse(400, 'seconds_out_of_range', Format('The length must' +
        ' be from %d to %d seconds. Move the Length slider and press Generate' +
        ' again.', [csWebUIMusicMinSeconds, csWebUIMusicMaxSeconds]), Status,
        ErrorCode, ErrorText));
    Node := FindRequestValue(RequestObject, 'guidance');
    if Node <> nil then
    begin
      if not IsWebUINumberIn(Node, csWebUIMusicMinGuidance,
        csWebUIMusicMaxGuidance, false) then
        Exit(RefuseAdvanced('guidance_out_of_range', Format('Guidance must be' +
          ' a number from %g to %g', [csWebUIMusicMinGuidance,
          csWebUIMusicMaxGuidance])));
      Fields.Add('guidance', Node.AsFloat);
    end;
    Node := FindRequestValue(RequestObject, 'top_k');
    if Node <> nil then
    begin
      if not IsWebUINumberIn(Node, csWebUIMusicMinTopK, csWebUIMusicMaxTopK,
        true) then
        Exit(RefuseAdvanced('top_k_out_of_range', Format('Top-k must be a' +
          ' whole number from %d to %d', [csWebUIMusicMinTopK,
          csWebUIMusicMaxTopK])));
      Fields.Add('top_k', Node.AsInteger);
    end;
    Node := FindRequestValue(RequestObject, 'temperature');
    if Node <> nil then
    begin
      if not IsWebUINumberIn(Node, csWebUIMusicMinTemperature,
        csWebUIMusicMaxTemperature, false) then
        Exit(RefuseAdvanced('temperature_out_of_range', Format('Temperature' +
          ' must be a number from %g to %g', [csWebUIMusicMinTemperature,
          csWebUIMusicMaxTemperature])));
      Fields.Add('temperature', Node.AsFloat);
    end;
    Node := FindRequestValue(RequestObject, 'seed');
    if (Node is TJSONString) and (Node.AsString = 'random') then Node := nil;
    if Node <> nil then
    begin
      if not IsWebUINumberIn(Node, 0, csWebUIMusicMaxSeed, true) then
        Exit(WebUIRefuse(400, 'seed_invalid', Format('The seed must be a' +
          ' whole number from 0 to %d. Change it under Advanced, or choose' +
          ' Random.', [csWebUIMusicMaxSeed]), Status, ErrorCode, ErrorText));
      Fields.Add('seed', Node.AsInt64);
    end;
    Settings := Fields;
    Fields := nil;
    Result := true;
  finally
    Fields.Free;
  end;
end;

function MusicRequestFromSettings(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TMusicGenRequest;
begin
  Result := MusicCheckpointRequest(Entry);
  Result.UseCache := true;
  Result.Seconds := Settings.Get('seconds', double(Result.Seconds));
  Result.GuidanceScale := Settings.Get('guidance', double(Result.GuidanceScale));
  Result.TopK := Settings.Get('top_k', Result.TopK);
  Result.Temperature := Settings.Get('temperature', double(Result.Temperature));
  Result.Seed := Settings.Get('seed', -1);
end;

{ TWebUIMusicJob }

constructor TWebUIMusicJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer;
  const ARunOptions: TWebUIMusicRunOptions);
begin
  inherited Create('music', ATitle, ACatalogue, ASlot, AStore, AEntry,
    ASettings, 'wav', AStepDelayMs);
  FRunOptions := ARunOptions;
  FIsRequestResolved := false;
end;

function TWebUIMusicJob.ResolvedRequest(): TMusicGenRequest;
begin
  if not FIsRequestResolved then
  begin
    FRequest := MusicRequestFromSettings(Entry, Settings);
    if FRequest.Seed < 0 then
    begin
      // The compute thread owns RandSeed; GenerateCodes sets it from Seed.
      Randomize();
      FRequest.Seed := Random(csWebUIMusicMaxSeed);
    end;
    if FRunOptions.TestFrameRate > 0 then
      FRequest.Frames := Max(1, Round(FRequest.Seconds * FRunOptions.TestFrameRate));
    FIsRequestResolved := true;
  end;
  Result := FRequest;
end;

procedure TWebUIMusicJob.BuildStep(const PartName: string);
begin
  FIsBuilding := true;
  AddPhase('Reading the ' + PartName);
  ReportStep(-1, 0, 0, csWebUIMusicPreparingText);
end;

procedure TWebUIMusicJob.DecodeStep(StepIndex, StepCount: integer);
var
  Seconds: double;
  Detail: string;
begin
  FStepCount := StepCount;
  FIsBuilding := false;
  // The ETA counts decode steps only, not the reading of rebuilt networks.
  if StepIndex = 0 then RestartGeneratingClock();
  Seconds := ResolvedRequest().Seconds;
  if StepIndex + 1 >= StepCount then Detail := csWebUIMusicFinishingText
  else
    Detail := Format('Generated %d of %d seconds', [Round(Seconds *
      (StepIndex + 1) / StepCount), Round(Seconds)]);
  ReportStep((StepIndex + 1) / StepCount, StepIndex + 1, StepCount, Detail);
end;

function TWebUIMusicJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
var
  Options: TMusicGenSessionOptions;
  Session: TMusicGenSession;
  Loaded: TWebUIMusicCheckpoint;
  Request: TMusicGenRequest;
  TokenCount: integer;
begin
  if not IsWebUIMusicEntry(Local.Entry) or (Length(Local.SourceDirs) <> 3) then
    raise Exception.CreateFmt('%s is not a music model. Choose a music model' +
      ' on the Models screen.', [Local.Entry.Name]);
  Options := MusicGenSessionOptionsFromDirs(Local.SourceDirs[0],
    Local.SourceDirs[1], Local.SourceDirs[2]);
  Options.Gpu := FRunOptions.Gpu;
  Options.GpuPlatform := FRunOptions.GpuPlatform;
  Options.GpuDevice := FRunOptions.GpuDevice;
  Session := nil;
  try
    try
      AddPhase('Reading the settings');
      Session := TMusicGenSession.Create(Options);
      AddPhase('Running on ' + Session.ComputeDescription);
      Session.OnBuild := @BuildStep;
      AddPhase('Reading the word list');
      Session.LoadTokenizer();
      CheckCancelled();
      Session.LoadCodec();
      // The networks of this request's sizes, so the first clip starts at once.
      Request := ResolvedRequest();
      TokenCount := Length(Session.TokenizePrompt(Settings.Get('prompt', '')));
      Session.LoadTextEncoder(TokenCount);
      Session.LoadMusicGenModel(TokenCount, Session.FrameCountFor(Request));
      Session.OnBuild := nil;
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
  Loaded := TWebUIMusicCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  Loaded.Session := Session;
  Result := Loaded;
end;

procedure TWebUIMusicJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Session: TMusicGenSession;
  Request: TMusicGenRequest;
  Clip: TMusicGenResult;
begin
  Session := (Loaded as TWebUIMusicCheckpoint).Session;
  Request := ResolvedRequest();
  FStepCount := 0;
  FIsBuilding := false;
  // Stop arrives through ReportStep in these events, never Session.Cancel:
  // its flag must not outlive this GenerateToWav call.
  Session.OnStep := @DecodeStep;
  Session.OnBuild := @BuildStep;
  try
    Clip := Session.GenerateToWav(Settings.Get('prompt', ''), FileName, Request);
  finally
    Session.OnStep := nil;
    Session.OnBuild := nil;
  end;
  ReportProgress(1, FStepCount, FStepCount, csWebUIMusicFinishingText);
  Info.Add('duration_seconds', Clip.SampleCount / Clip.SampleRate);
  Info.Add('sample_rate', Clip.SampleRate);
  Info.Add('frame_count', Clip.FrameCount);
  Info.Add('step_count', FStepCount);
  Info.Add('token_count', Clip.TokenCount);
  Info.Add('seed', Request.Seed);
  Info.Add('guidance', WebUISettingNumber(Request.GuidanceScale));
  Info.Add('top_k', Request.TopK);
  Info.Add('temperature', WebUISettingNumber(Request.Temperature));
end;

function TWebUIMusicJob.GenerateFailureText(const Reason: string): string;
begin
  // A network the session rebuilt for this request could not be read.
  if FIsBuilding then
    Exit(CheckpointLoadFailureText(Entry.Name, Reason));
  Result := 'The music could not be made (' + Reason + '). Change the' +
    ' description or choose a shorter length, then press Generate again.';
end;

{ TWebUIMusicFeature }

constructor TWebUIMusicFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore);
begin
  inherited Create(ACatalogue, AStore, '/api/music');
end;

function TWebUIMusicFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Result := CheckMusicRequest(FCatalogue, RequestObject, Entry, Settings,
    Status, ErrorCode, ErrorText);
end;

function TWebUIMusicFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
var
  RunOptions: TWebUIMusicRunOptions;
begin
  RunOptions.Gpu := Handler.Options.ChatOptions.Gpu;
  RunOptions.GpuPlatform := Handler.Options.ChatOptions.GpuPlatform;
  RunOptions.GpuDevice := Handler.Options.ChatOptions.GpuDevice;
  RunOptions.TestFrameRate := Handler.Options.TestMusicFrameRate;
  Result := TWebUIMusicJob.Create(WebUIJobTitle('Music',
    Settings.Get('prompt', '')), FCatalogue, Handler.JobSystem.CheckpointSlot,
    FStore, Entry, Settings, Handler.Options.TestStepDelayMs, RunOptions);
end;

end.
