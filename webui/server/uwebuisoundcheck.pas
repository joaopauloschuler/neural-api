unit uwebuisoundcheck;

(*
uwebuisoundcheck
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

// uwebuisoundcheck -- Check a Sound, Set the Loudness, Put Music behind a Voice,
// Reduce Background Noise, Cut a Sound and Add Echo or Room Sound of WebUIServer
// (no model):
//   POST /api/sound-check     {"upload": "<id>", "name"?, "level_db"?} -> the job
//   POST /api/sound-loudness  the same and "target_lufs" -> the job
//   POST /api/sound-mix       "voice" and "music", each the first object, and
//                             "music_below_db" -> the job
//   POST /api/sound-noise     as sound-check and "strength" -> the job
//   POST /api/sound-cut       {"upload", "name"?, "action", "from_seconds",
//                             "to_seconds"} -> the job
//   POST /api/sound-effect    as sound-check, "effect" and "strength" -> the job
// The HTTP thread checks the request and takes the upload. A
// TWebUISoundCheckJob (output kind "sound_check") measures it with
// SynthCheckRecording and writes the picture (PNG); a TWebUISoundLoudnessJob
// ("sound_loudness") writes the sound at another level (WAV); a
// TWebUISoundMixJob ("sound_mix") writes the voice with the music behind it
// (WAV); a TWebUISoundNoiseJob ("sound_noise") writes the sound with less steady
// noise (WAV); a TWebUISoundCutJob ("sound_cut") keeps the upload, which the page
// has cut already (WAV); a TWebUISoundEffectJob ("sound_effect") writes the sound
// in a room, with an echo or as over a telephone (WAV). The figures are the item's
// "info". The uploads are deleted when the job ends.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralaudio, neuralsynthdsp,
  neuralsynthrender, neuralsynthscore, uwebuioutputs, uwebuiuploads;

const
  csWebUISoundCheckPath = '/api/sound-check';
  csWebUISoundCheckKind = 'sound_check';
  // "level_db": how far the client may have turned the sound down, in dB.
  csWebUISoundCheckMaxLevelDb = 40;
  csWebUISoundLoudnessPath = '/api/sound-loudness';
  csWebUISoundLoudnessKind = 'sound_loudness';
  csWebUISoundLoudnessMinLufs = -30;
  csWebUISoundLoudnessMaxLufs = -10;
  // Set the Loudness leaves the highest peak at or under this.
  csWebUISoundLoudnessPeakDb = -1;
  csWebUISoundMixPath = '/api/sound-mix';
  csWebUISoundMixKind = 'sound_mix';
  // "music_below_db": how far the music's loudness lies under the voice's.
  csWebUISoundMixBelowDb: array[0..2] of integer = (12, 18, 24);
  csWebUISoundNoisePath = '/api/sound-noise';
  csWebUISoundNoiseKind = 'sound_noise';
  // "strength" of Sound noise and Sound effect.
  csWebUISoundStrengthNames: array[TNNetNoiseReductionStrength] of string =
    ('light', 'medium', 'strong');
  csWebUISoundCutPath = '/api/sound-cut';
  csWebUISoundCutKind = 'sound_cut';
  csWebUISoundEffectPath = '/api/sound-effect';
  csWebUISoundEffectKind = 'sound_effect';

type
  TWebUISoundEffect = (wseRoom, wseEcho, wseTelephone);
  // The Fraction (0 to 1) of a sound that is done; it may raise to stop.
  TWebUISoundFractionEvent = procedure(Fraction: double) of object;

  // A job that reads one uploaded WAV. Settings: source, level_db.
  // Coded by Claude (AI).
  TWebUISoundFileJob = class(TWebUIOutputJob)
  private
    FSource: TWebUISourceFile;
    FSound: TWebUIWavInfo;
    // The measuring's OnProgress: the step, the test delay, Stop.
    function MeasuringStep(const Progress: TSynthRenderProgress): boolean;
    // The 16-bit value that is full scale: under 32768 when the client turned the sound down.
    function FullScale(LevelDb: double): double;
    // The upload Source, LevelDb undone; raises with a sentence when it is gone.
    function ReadSamples(const Source: TWebUISourceFile; LevelDb: double;
      const Detail: string; out SampleRate: integer): TSynthChannels;
    // Raises with a sentence when Source's upload is gone.
    procedure CheckUploadIsHere(const Source: TWebUISourceFile);
    // The upload's samples times Factor into the WAV FileName, a block at a time.
    procedure WriteScaledSound(const FileName: string; Factor: double);
    // Writes Sound (48 kHz, not silent), turned down to csWebUISoundLoudnessPeakDb when it peaks higher,
    // and adds its facts to Info; measuring reports Detail from FirstFraction on.
    procedure WriteUnderPeakLimit(const FileName: string; var Sound: TSynthChannels;
      FirstFraction: double; const Detail: string; Info: TJSONObject);
    // "duration_seconds", "sample_rate" and "channels" of the upload.
    procedure AddSoundFacts(Info: TJSONObject);
  protected
    procedure Finished(); override;
  public
    // Takes the source CheckUploadSourceRequest put into ASettings; ASound: its facts.
    constructor CreateForSound(const AKind, ATitlePrefix, AExtension: string;
      AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const ASound: TWebUIWavInfo; AStepDelayMs: integer);
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const ASound: TWebUIWavInfo; AStepDelayMs: integer); virtual; abstract;
    destructor Destroy; override;
  end;
  TWebUISoundFileJobClass = class of TWebUISoundFileJob;

  // Measures the sound and writes its picture.
  // Coded by Claude (AI).
  TWebUISoundCheckJob = class(TWebUISoundFileJob)
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const ASound: TWebUIWavInfo; AStepDelayMs: integer); override;
  end;

  // Writes the sound at the loudness Settings.target_lufs, or as near as its peaks allow.
  // Coded by Claude (AI).
  TWebUISoundLoudnessJob = class(TWebUISoundFileJob)
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const ASound: TWebUIWavInfo; AStepDelayMs: integer); override;
  end;

  // Writes the voice (the source) with Settings.music behind it, at 48 kHz.
  // Coded by Claude (AI).
  TWebUISoundMixJob = class(TWebUISoundFileJob)
  private
    FMusic: TWebUISourceFile;
    FMeasuredCount: integer;   // of the two sounds
    // SynthMeasureRecordingLevels' OnProgress over both sounds.
    function MeasuringSoundsStep(const Progress: TSynthRenderProgress): boolean;
    // Sound's loudness; leaves it at 48 kHz. Raises when it has none (SoundName: 'voice').
    function MeasuredLoudness(var Sound: TSynthChannels; SampleRate: integer;
      const SoundName: string): double;
    // Adds Music times Gain to Voice, repeated and faded, in place (both at 48 kHz).
    procedure AddMusic(var Voice: TSynthChannels; const Music: TSynthChannels;
      Gain: double; IsRepeated: boolean);
  protected
    procedure Finished(); override;
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // ASound: the voice's facts.
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const ASound: TWebUIWavInfo; AStepDelayMs: integer); override;
    destructor Destroy; override;
  end;

  // Writes the sound with its steady noise lowered by Settings.strength.
  // Coded by Claude (AI).
  TWebUISoundNoiseJob = class(TWebUISoundFileJob)
  private
    FSourceStream, FOutputStream: TFileStream;
    FFirstSampleOffset: int64;   // in FSourceStream
    FSamples: array of smallint;
    // The events of TNNetSteadyNoiseReducer.
    procedure ReadSoundBlock(FirstSample, SampleCount: integer;
      const Channels: array of TNNetVolume);
    procedure WriteSoundBlock(FirstSample, SampleCount: integer;
      const Channels: array of TNNetVolume);
    procedure ReducingStep(IsListening: boolean; Fraction: double);
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const ASound: TWebUIWavInfo; AStepDelayMs: integer); override;
  end;

  // Keeps the upload, which the page has cut already, as the output.
  // Coded by Claude (AI).
  TWebUISoundCutJob = class(TWebUISoundFileJob)
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const ASound: TWebUIWavInfo; AStepDelayMs: integer); override;
  end;

  // Writes the sound with Settings.effect at Settings.strength, at 48 kHz.
  // Coded by Claude (AI).
  TWebUISoundEffectJob = class(TWebUISoundFileJob)
  private
    procedure EffectStep(Fraction: double);
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const ASound: TWebUIWavInfo; AStepDelayMs: integer); override;
  end;

  // The POST route of a TWebUISoundFileJob. The stores are not owned.
  // Coded by Claude (AI).
  TWebUISoundFileFeature = class(TWebUIOutputFeature)
  private
    FUploads: TWebUIUploadStore;
    FJobClass: TWebUISoundFileJobClass;
    FActionWord, FButtonName: string;
    // Adds Field, one of Choices, to Settings; else refuses with <Field>_invalid. Meaning ends the sentence.
    function CheckChoice(RequestObject, Settings: TJSONObject; const Field: string;
      const Choices: array of string; const Meaning: string;
      out Status: integer; out ErrorCode, ErrorText: string): boolean;
  protected
    // The feature's own request fields, checked first (it adds them to Settings); true: accepted.
    function CheckOwnFields(RequestObject, Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; virtual;
    function AcceptRequest(RequestObject: TJSONObject; out Job: TWebUIOutputJob;
      out Status: integer; out ErrorCode, ErrorText: string;
      out Details: TJSONObject): boolean; override;
  end;

  // POST /api/sound-check.
  // Coded by Claude (AI).
  TWebUISoundCheckFeature = class(TWebUISoundFileFeature)
  public
    constructor Create(AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

  // POST /api/sound-loudness.
  // Coded by Claude (AI).
  TWebUISoundLoudnessFeature = class(TWebUISoundFileFeature)
  protected
    function CheckOwnFields(RequestObject, Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

  // POST /api/sound-mix.
  // Coded by Claude (AI).
  TWebUISoundMixFeature = class(TWebUISoundFileFeature)
  protected
    function AcceptRequest(RequestObject: TJSONObject; out Job: TWebUIOutputJob;
      out Status: integer; out ErrorCode, ErrorText: string;
      out Details: TJSONObject): boolean; override;
  public
    constructor Create(AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

  // POST /api/sound-noise.
  // Coded by Claude (AI).
  TWebUISoundNoiseFeature = class(TWebUISoundFileFeature)
  protected
    function CheckOwnFields(RequestObject, Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

  // POST /api/sound-cut.
  // Coded by Claude (AI).
  TWebUISoundCutFeature = class(TWebUISoundFileFeature)
  protected
    // No "level_db": the stored file is the upload as it is.
    function CheckOwnFields(RequestObject, Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

  // POST /api/sound-effect.
  // Coded by Claude (AI).
  TWebUISoundEffectFeature = class(TWebUISoundFileFeature)
  protected
    function CheckOwnFields(RequestObject, Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

const
  // "effect".
  csWebUISoundEffectNames: array[TWebUISoundEffect] of string =
    ('room', 'echo', 'telephone');

// Adds Effect to Sound (48 kHz; stereo for a room) in place, a window at a time. A room and an echo
// make it longer by their tail, up to 10 minutes, and fade its last 50 ms.
procedure WebUIAddSoundEffect(var Sound: TSynthChannels; Effect: TWebUISoundEffect;
  Strength: TNNetNoiseReductionStrength; OnFraction: TWebUISoundFractionEvent);
// The room and the echo WebUIAddSoundEffect adds (Delay in seconds: a beat of csSynthRate samples).
function WebUISoundRoom(Strength: TNNetNoiseReductionStrength): TSynthReverb;
function WebUISoundEcho(Strength: TNNetNoiseReductionStrength): TSynthEcho;

implementation

uses
  Math, StrUtils, neuraldatasets, neuralsynthcheck, neuralsyntheffects,
  neuralsynthpicture, neuralsynthcatalogue, uwebuijobs, uwebuicheckpoints;

{ TWebUISoundFileJob }

constructor TWebUISoundFileJob.CreateForSound(const AKind, ATitlePrefix,
  AExtension: string; AStore: TWebUIOutputStore; ASettings: TJSONObject;
  const ASound: TWebUIWavInfo; AStepDelayMs: integer);
begin
  FSource := TakeSourceFileSettings(ASettings);
  FSound := ASound;
  inherited Create(AKind, WebUIJobTitle(ATitlePrefix,
    ASettings.Objects['source'].Get('name', 'sound file')), AStore, ASettings,
    AExtension, AStepDelayMs);
  FSmallerText := 'Choose a shorter sound.';
end;

destructor TWebUISoundFileJob.Destroy;
begin
  // A job freed without running (the job system was stopping).
  DeleteSourceUpload(FSource);
  inherited Destroy;
end;

procedure TWebUISoundFileJob.Finished();
begin
  DeleteSourceUpload(FSource);
end;

function TWebUISoundFileJob.MeasuringStep(
  const Progress: TSynthRenderProgress): boolean;
begin
  ReportStep(Progress.Fraction, 0, 0, 'Measuring the sound');
  Result := true;
end;

function TWebUISoundFileJob.FullScale(LevelDb: double): double;
begin
  Result := 32768 / Power(10, LevelDb / 20);
end;

procedure TWebUISoundFileJob.CheckUploadIsHere(const Source: TWebUISourceFile);
begin
  if not FileExists(Source.FileName) then
    raise EWebUIOutputError.Create(UploadNotHereText(wukAudio));
end;

function TWebUISoundFileJob.ReadSamples(const Source: TWebUISourceFile;
  LevelDb: double; const Detail: string; out SampleRate: integer): TSynthChannels;
begin
  ReportStep(-1, 0, 0, Detail);
  CheckUploadIsHere(Source);
  // The upload passed CheckUploadedWav.
  Result := SynthReadWav(Source.FileName, SampleRate, FullScale(LevelDb));
end;

procedure TWebUISoundFileJob.AddSoundFacts(Info: TJSONObject);
begin
  Info.Add('duration_seconds', SynthRoundedJSON(FSound.FrameCount /
    FSound.SampleRate, 3));
  Info.Add('sample_rate', FSound.SampleRate);
  Info.Add('channels', FSound.ChannelCount);
end;

procedure TWebUISoundFileJob.WriteScaledSound(const FileName: string;
  Factor: double);
const
  csBlockFrames = 256 * 1024;
var
  Source, Scaled: TFileStream;
  Block: array of smallint;
  ChannelCount: word;
  SampleRate, FrameCount: longword;
  SamplesLeft: int64;
  BlockLength, SamplePos: integer;
begin
  Scaled := nil;
  Source := TFileStream.Create(FSource.FileName, fmOpenRead or fmShareDenyWrite);
  try
    ReadWav16Header(Source, 'the sound', ChannelCount, SampleRate, FrameCount);
    Scaled := TFileStream.Create(FileName, fmCreate);
    WriteWav16Header(Scaled, ChannelCount, SampleRate, FrameCount);
    SetLength(Block, csBlockFrames * ChannelCount);
    SamplesLeft := int64(FrameCount) * ChannelCount;
    while SamplesLeft > 0 do
    begin
      ReportStep(-1, 0, 0, 'Writing the sound');
      BlockLength := Min(SamplesLeft, Length(Block));
      Source.ReadBuffer(Block[0], BlockLength * SizeOf(smallint));
      for SamplePos := 0 to BlockLength - 1 do
        Block[SamplePos] := Round(EnsureRange(Block[SamplePos] * Factor,
          Low(smallint), High(smallint)));
      Scaled.WriteBuffer(Block[0], BlockLength * SizeOf(smallint));
      Dec(SamplesLeft, BlockLength);
    end;
  finally
    Scaled.Free;
    Source.Free;
  end;
end;

procedure TWebUISoundFileJob.WriteUnderPeakLimit(const FileName: string;
  var Sound: TSynthChannels; FirstFraction: double; const Detail: string;
  Info: TJSONObject);
var
  OneChannel: TSynthChannels;
  ChannelPos: integer;
  Peak, PeakDb, GainDb: double;
begin
  Peak := 0;
  SetLength(OneChannel, 1);
  for ChannelPos := 0 to High(Sound) do
  begin
    ReportStep(FirstFraction + (1 - FirstFraction) * ChannelPos / Length(Sound),
      0, 0, Detail);
    OneChannel[0] := Sound[ChannelPos];
    Peak := Max(Peak, SynthTruePeak(OneChannel));
  end;
  OneChannel := nil;
  PeakDb := 20 * Log10(Peak);
  GainDb := Min(0, csWebUISoundLoudnessPeakDb - PeakDb);
  if GainDb < 0 then SynthFinishMusicInPlace(Sound, Power(10, GainDb / 20));
  ReportStep(-1, 0, 0, 'Writing the sound');
  SynthWriteWav(FileName, Sound);
  Info.Add('duration_seconds', SynthRoundedJSON(Length(Sound[0]) / csSynthRate, 3));
  Info.Add('sample_rate', csSynthRate);
  Info.Add('channels', Length(Sound));
  Info.Add('turned_down_db', SynthRoundedJSON(Abs(GainDb), 2));
  Info.Add('true_peak_dbtp', SynthRoundedJSON(PeakDb + GainDb, 2));
end;

{ TWebUISoundCheckJob }

constructor TWebUISoundCheckJob.Create(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const ASound: TWebUIWavInfo; AStepDelayMs: integer);
begin
  CreateForSound(csWebUISoundCheckKind, 'Sound check', 'png', AStore, ASettings,
    ASound, AStepDelayMs);
  FDoingText := 'checking the sound';
end;

// The times where Report's voice-range level is above the limit, joined:
// [{"start_seconds", "end_seconds"}]; null without a loudness.
function LoudVoiceRangesJSON(const Report: TSynthCheckReport): TJSONData;
var
  BlockPos, FirstPos: integer;
  Ranges: TJSONArray;
begin
  if Report.Facts.BarVoiceDb = nil then Exit(TJSONNull.Create());
  Ranges := TJSONArray.Create;
  Result := Ranges;
  FirstPos := -1;
  for BlockPos := 0 to Length(Report.Facts.BarVoiceDb) do
    if (BlockPos < Length(Report.Facts.BarVoiceDb)) and
      (Report.Facts.BarVoiceDb[BlockPos] > csSynthCheckVoiceBarLimitDb) then
    begin
      if FirstPos < 0 then FirstPos := BlockPos;
    end
    else if FirstPos >= 0 then
    begin
      Ranges.Add(TJSONObject.Create([
        'start_seconds', SynthNumberJSON(FirstPos * csSynthCheckBlockSeconds),
        'end_seconds', SynthRoundedJSON(Min(BlockPos *
          csSynthCheckBlockSeconds, Report.Seconds), 3)]));
      FirstPos := -1;
    end;
end;

procedure TWebUISoundCheckJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Samples: TSynthChannels;
  Report: TSynthCheckReport;
  Picture: TNNetVolume;
  LevelDb: double;
  SampleRate: integer;
begin
  LevelDb := Settings.Get('level_db', 0.0);
  Samples := ReadSamples(FSource, LevelDb, 'Reading the sound', SampleRate);
  Report := SynthCheckRecording(Samples, SampleRate, 1 / FullScale(LevelDb),
    @MeasuringStep);
  Samples := nil;
  if IsInfinite(Report.Facts.TruePeak) then
    raise EWebUIOutputError.Create('This sound is silent, so there is nothing' +
      ' to measure. Choose another file.');
  Picture := SynthCheckPicture([Report]);
  try
    if not SaveImageFromVolumeIntoPNGFile(Picture, FileName) then
      raise EWebUIOutputError.Create(WebUIOutputWriteFailureText(
        ExtractFilePath(FileName)));
    Info.Add('width', Picture.SizeX);
    Info.Add('height', Picture.SizeY);
  finally
    Picture.Free;
  end;
  with Report.Facts do
  begin
    Info.Add('loudness_lufs', SynthRoundedJSON(FileLufs, 2));
    Info.Add('true_peak_dbtp', SynthRoundedJSON(TruePeak, 2));
    Info.Add('clipped_runs', ClippedRuns);
    Info.Add('voice_share', SynthRoundedJSON(VoiceShare, 3));
    Info.Add('bass_share', SynthRoundedJSON(BassShare, 3));
    Info.Add('highs_db', SynthRoundedJSON(HighsDb, 1));
  end;
  Info.Add('loud_voice_ranges', LoudVoiceRangesJSON(Report));
  AddSoundFacts(Info);
end;

function TWebUISoundCheckJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The sound could not be checked (' + Reason + '). Choose another' +
    ' sound file, or save this one again.';
end;

{ TWebUISoundLoudnessJob }

constructor TWebUISoundLoudnessJob.Create(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const ASound: TWebUIWavInfo; AStepDelayMs: integer);
begin
  CreateForSound(csWebUISoundLoudnessKind, 'Loudness', 'wav', AStore, ASettings,
    ASound, AStepDelayMs);
  FDoingText := 'setting the loudness';
end;

procedure TWebUISoundLoudnessJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
const
  // A target missed by less shows as reached: the page gives one decimal.
  csReachedDb = 0.05;
var
  Samples: TSynthChannels;
  LevelDb, LoudnessLufs, TruePeakDb, WantedGainDb, GainDb: double;
  SampleRate: integer;
begin
  LevelDb := Settings.Get('level_db', 0.0);
  Samples := ReadSamples(FSource, LevelDb, 'Reading the sound', SampleRate);
  SynthMeasureRecordingLevels(Samples, SampleRate, LoudnessLufs, TruePeakDb,
    @MeasuringStep);
  Samples := nil;
  if IsInfinite(TruePeakDb) then
    raise EWebUIOutputError.Create('This sound is silent, so its loudness' +
      ' cannot be set. Choose another file.');
  if IsInfinite(LoudnessLufs) then
    raise EWebUIOutputError.Create('This sound is too short or too quiet to' +
      ' measure its loudness, so it cannot be set.');
  WantedGainDb := Settings.Get('target_lufs', 0.0) - LoudnessLufs;
  GainDb := Min(WantedGainDb, csWebUISoundLoudnessPeakDb - TruePeakDb);
  WriteScaledSound(FileName, Power(10, (GainDb + LevelDb) / 20));
  Info.Add('loudness_before_lufs', SynthRoundedJSON(LoudnessLufs, 2));
  Info.Add('loudness_after_lufs', SynthRoundedJSON(LoudnessLufs + GainDb, 2));
  Info.Add('true_peak_before_dbtp', SynthRoundedJSON(TruePeakDb, 2));
  Info.Add('true_peak_after_dbtp', SynthRoundedJSON(TruePeakDb + GainDb, 2));
  Info.Add('gain_db', SynthRoundedJSON(GainDb, 2));
  Info.Add('peak_limited', WantedGainDb - GainDb >= csReachedDb);
  AddSoundFacts(Info);
end;

function TWebUISoundLoudnessJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The loudness could not be set (' + Reason + '). Choose another' +
    ' sound file, or save this one again.';
end;

{ TWebUISoundMixJob }

constructor TWebUISoundMixJob.Create(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const ASound: TWebUIWavInfo; AStepDelayMs: integer);
begin
  FMusic := TakeSourceFileSettings(ASettings.Objects['music']);
  CreateForSound(csWebUISoundMixKind, 'Voice and music', 'wav', AStore,
    ASettings, ASound, AStepDelayMs);
  FDoingText := 'mixing the sounds';
  FSmallerText := 'Choose shorter sounds.';
end;

destructor TWebUISoundMixJob.Destroy;
begin
  DeleteSourceUpload(FMusic);
  inherited Destroy;
end;

procedure TWebUISoundMixJob.Finished();
begin
  DeleteSourceUpload(FMusic);
  inherited Finished();
end;

function TWebUISoundMixJob.MeasuringSoundsStep(
  const Progress: TSynthRenderProgress): boolean;
begin
  ReportStep((FMeasuredCount + Progress.Fraction) / 2, 0, 0, 'Measuring the sounds');
  Result := true;
end;

function TWebUISoundMixJob.MeasuredLoudness(var Sound: TSynthChannels;
  SampleRate: integer; const SoundName: string): double;
var
  TruePeakDb: double;
begin
  SynthMeasureRecordingLevels(Sound, SampleRate, Result, TruePeakDb,
    @MeasuringSoundsStep);
  Inc(FMeasuredCount);
  if IsInfinite(TruePeakDb) then
    raise EWebUIOutputError.Create(Format('The %s is silent. Choose another' +
      ' file.', [SoundName]));
  if IsInfinite(Result) then
    raise EWebUIOutputError.Create(Format('The %s is too short or too quiet to' +
      ' measure its loudness. Choose another file.', [SoundName]));
end;

procedure TWebUISoundMixJob.AddMusic(var Voice: TSynthChannels;
  const Music: TSynthChannels; Gain: double; IsRepeated: boolean);
const
  csCrossfadeSeconds = 0.5;
  csFadeInSeconds = 0.5;
  csFadeOutSeconds = 2;
var
  MusicChannel: TSynthSignal;
  ChannelPos, SamplePos, SampleCount, MusicPos, CrossfadeCount, PeriodCount,
    FadeInCount, FadeOutCount, SamplesToEnd: integer;
  Sample, CrossfadeAngle: double;
begin
  SampleCount := Length(Voice[0]);
  CrossfadeCount := 0;
  if IsRepeated then
    CrossfadeCount := Min(SynthSampleCount(csCrossfadeSeconds), Length(Music[0]) div 2);
  // Each pass of the music starts this many samples after the one before.
  PeriodCount := Length(Music[0]) - CrossfadeCount;
  FadeInCount := Min(SynthSampleCount(csFadeInSeconds), SampleCount div 4);
  FadeOutCount := Min(SynthSampleCount(csFadeOutSeconds), SampleCount div 4);
  for ChannelPos := 0 to High(Voice) do
  begin
    ReportStep(ChannelPos / (2 * Length(Voice)), 0, 0, 'Mixing the sounds');
    MusicChannel := Music[Min(ChannelPos, High(Music))];
    MusicPos := 0;
    for SamplePos := 0 to SampleCount - 1 do
    begin
      if MusicPos = PeriodCount then
      begin
        // Music that lacks a last sample or two of the voice's length ends there.
        if not IsRepeated then break;
        MusicPos := 0;
      end;
      Sample := MusicChannel[MusicPos];
      if (MusicPos < CrossfadeCount) and (SamplePos >= PeriodCount) then
      begin
        CrossfadeAngle := csSynthPi / 2 * (MusicPos + 0.5) / CrossfadeCount;
        Sample := Sample * Sin(CrossfadeAngle) + MusicChannel[PeriodCount +
          MusicPos] * Cos(CrossfadeAngle);
      end;
      if SamplePos < FadeInCount then
        Sample := Sample * (0.5 - 0.5 * Cos(csSynthPi * SamplePos / FadeInCount));
      SamplesToEnd := SampleCount - 1 - SamplePos;
      if SamplesToEnd < FadeOutCount then
        Sample := Sample * (0.5 - 0.5 * Cos(csSynthPi * SamplesToEnd / FadeOutCount));
      Voice[ChannelPos][SamplePos] := Voice[ChannelPos][SamplePos] + Sample * Gain;
      Inc(MusicPos);
    end;
  end;
end;

procedure TWebUISoundMixJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Voice, Music: TSynthChannels;
  VoiceLufs, MusicLufs, WantedMusicLufs: double;
  SampleRate, NeededCount, ChannelPos: integer;
  MusicSettings: TJSONObject;
  IsRepeated: boolean;
  MusicFit: string;
begin
  Voice := ReadSamples(FSource, Settings.Get('level_db', 0.0),
    'Reading the sounds', SampleRate);
  VoiceLufs := MeasuredLoudness(Voice, SampleRate, 'voice');
  MusicSettings := Settings.Objects['music'];
  Music := ReadSamples(FMusic, MusicSettings.Get('level_db', 0.0),
    'Reading the sounds', SampleRate);
  MusicFit := 'whole';
  // Cut at its own rate: only what is heard is resampled and measured.
  NeededCount := Ceil(int64(Length(Voice[0])) * SampleRate / csSynthRate);
  if Length(Music[0]) > NeededCount then
  begin
    MusicFit := 'cut';
    for ChannelPos := 0 to High(Music) do
      SetLength(Music[ChannelPos], NeededCount);
  end;
  // One sample less comes from rounding the lengths of two sounds as long as each other.
  IsRepeated := Length(Music[0]) < NeededCount - 1;
  if IsRepeated then MusicFit := 'repeated';
  MusicLufs := MeasuredLoudness(Music, SampleRate, 'music');
  WantedMusicLufs := VoiceLufs - Settings.Get('music_below_db', 0);
  if Length(Voice) < Length(Music) then
  begin
    SetLength(Voice, 2);
    Voice[1] := Copy(Voice[0]);
  end;
  AddMusic(Voice, Music, Power(10, (WantedMusicLufs - MusicLufs) / 20), IsRepeated);
  Music := nil;
  WriteUnderPeakLimit(FileName, Voice, 0.5, 'Mixing the sounds', Info);
  Info.Add('voice_loudness_lufs', SynthRoundedJSON(VoiceLufs, 2));
  Info.Add('music_loudness_lufs', SynthRoundedJSON(WantedMusicLufs, 2));
  Info.Add('music_fit', MusicFit);
end;

function TWebUISoundMixJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The sounds could not be mixed (' + Reason + '). Choose other' +
    ' sound files, or save these again.';
end;

{ TWebUISoundNoiseJob }

constructor TWebUISoundNoiseJob.Create(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const ASound: TWebUIWavInfo; AStepDelayMs: integer);
begin
  CreateForSound(csWebUISoundNoiseKind, 'Noise reduction', 'wav', AStore,
    ASettings, ASound, AStepDelayMs);
  FDoingText := 'removing the noise';
end;

procedure TWebUISoundNoiseJob.ReadSoundBlock(FirstSample, SampleCount: integer;
  const Channels: array of TNNetVolume);
var
  ChannelPos, SamplePos, ReadPos: integer;
begin
  SetLength(FSamples, SampleCount * Length(Channels));
  FSourceStream.Position := FFirstSampleOffset +
    int64(FirstSample) * Length(Channels) * SizeOf(smallint);
  FSourceStream.ReadBuffer(FSamples[0], Length(FSamples) * SizeOf(smallint));
  ReadPos := 0;
  for SamplePos := 0 to SampleCount - 1 do
    for ChannelPos := 0 to High(Channels) do
    begin
      Channels[ChannelPos].FData[SamplePos] := FSamples[ReadPos] / 32768;
      Inc(ReadPos);
    end;
end;

procedure TWebUISoundNoiseJob.WriteSoundBlock(FirstSample, SampleCount: integer;
  const Channels: array of TNNetVolume);
var
  ChannelPos, SamplePos, WritePos: integer;
begin
  SetLength(FSamples, SampleCount * Length(Channels));
  WritePos := 0;
  for SamplePos := 0 to SampleCount - 1 do
    for ChannelPos := 0 to High(Channels) do
    begin
      FSamples[WritePos] := Round(EnsureRange(Channels[ChannelPos].FData[SamplePos] *
        32768, Low(smallint), High(smallint)));
      Inc(WritePos);
    end;
  FOutputStream.WriteBuffer(FSamples[0], Length(FSamples) * SizeOf(smallint));
end;

procedure TWebUISoundNoiseJob.ReducingStep(IsListening: boolean; Fraction: double);
const
  csListeningShare = 0.2;   // of the job's time
begin
  if IsListening then
    ReportStep(csListeningShare * Fraction, 0, 0, 'Listening for the noise')
  else
    ReportStep(csListeningShare + (1 - csListeningShare) * Fraction, 0, 0,
      'Removing the noise');
end;

procedure TWebUISoundNoiseJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Reducer: TNNetSteadyNoiseReducer;
  ChannelCount: word;
  SampleRate, FrameCount: longword;
begin
  CheckUploadIsHere(FSource);
  if FSound.FrameCount < FSound.SampleRate then
    raise EWebUIOutputError.Create('This sound is shorter than one second, too' +
      ' short to find its noise. Choose a longer one.');
  FOutputStream := nil;
  Reducer := nil;
  FSourceStream := TFileStream.Create(FSource.FileName, fmOpenRead or fmShareDenyWrite);
  try
    ReadWav16Header(FSourceStream, 'the sound', ChannelCount, SampleRate, FrameCount);
    FFirstSampleOffset := FSourceStream.Position;
    Reducer := TNNetSteadyNoiseReducer.Create(SampleRate, ChannelCount);
    Reducer.OnRead := @ReadSoundBlock;
    Reducer.OnWrite := @WriteSoundBlock;
    Reducer.OnStep := @ReducingStep;
    Reducer.Listen(FrameCount);
    if Reducer.IsSilent then
      raise EWebUIOutputError.Create('This sound is silent, so there is no noise' +
        ' to remove. Choose another file.');
    FOutputStream := TFileStream.Create(FileName, fmCreate);
    WriteWav16Header(FOutputStream, ChannelCount, SampleRate, FrameCount);
    Reducer.Reduce(TNNetNoiseReductionStrength(IndexStr(
      Settings.Get('strength', ''), csWebUISoundStrengthNames)));
    Info.Add('noise_before_db', SynthRoundedJSON(Reducer.NoiseBeforeDb, 1));
    Info.Add('noise_after_db', SynthRoundedJSON(Reducer.NoiseAfterDb, 1));
    Info.Add('has_quiet_part', Reducer.HasQuietPart);
  finally
    Reducer.Free;
    FreeAndNil(FOutputStream);
    FreeAndNil(FSourceStream);
    FSamples := nil;
  end;
  AddSoundFacts(Info);
end;

function TWebUISoundNoiseJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The noise could not be removed (' + Reason + '). Choose another' +
    ' sound file, or save this one again.';
end;

{ TWebUISoundCutJob }

constructor TWebUISoundCutJob.Create(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const ASound: TWebUIWavInfo; AStepDelayMs: integer);
begin
  CreateForSound(csWebUISoundCutKind, 'Cut', 'wav', AStore, ASettings, ASound,
    AStepDelayMs);
  FDoingText := 'saving the sound';
end;

procedure TWebUISoundCutJob.WriteOutput(const FileName: string; Info: TJSONObject);
begin
  CheckUploadIsHere(FSource);
  WriteScaledSound(FileName, 1);
  AddSoundFacts(Info);
end;

function TWebUISoundCutJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The sound could not be saved (' + Reason + '). Try again.';
end;

{ TWebUISoundEffectJob }

const
  csSoundRoomPredelaySeconds = 0.02;
  csSoundRoomToneHz = 5000;
  csSoundRoomSizeSeconds: array[TNNetNoiseReductionStrength] of double = (0.6, 1.2, 2.5);
  csSoundRoomMix: array[TNNetNoiseReductionStrength] of double = (0.15, 0.28, 0.45);
  csSoundEchoDelaySeconds: array[TNNetNoiseReductionStrength] of double = (0.18, 0.28, 0.4);
  csSoundEchoFeedback: array[TNNetNoiseReductionStrength] of double = (0.3, 0.4, 0.5);
  csSoundEchoRepeats: array[TNNetNoiseReductionStrength] of integer = (3, 4, 5);
  csSoundTelephoneLowHz: array[TNNetNoiseReductionStrength] of double = (200, 300, 500);
  csSoundTelephoneHighHz: array[TNNetNoiseReductionStrength] of double = (5000, 3400, 2500);

function WebUISoundRoom(Strength: TNNetNoiseReductionStrength): TSynthReverb;
begin
  Result.IsOn := true;
  Result.Size := csSoundRoomSizeSeconds[Strength];
  Result.Mix := csSoundRoomMix[Strength];
  Result.Tone := csSoundRoomToneHz;
  Result.Predelay := csSoundRoomPredelaySeconds;
end;

function WebUISoundEcho(Strength: TNNetNoiseReductionStrength): TSynthEcho;
begin
  Result.IsOn := true;
  Result.Delay := csSoundEchoDelaySeconds[Strength];
  Result.Feedback := csSoundEchoFeedback[Strength];
  Result.Repeats := csSoundEchoRepeats[Strength];
  Result.PingPong := false;
end;

procedure WebUIAddSoundEffect(var Sound: TSynthChannels; Effect: TWebUISoundEffect;
  Strength: TNNetNoiseReductionStrength; OnFraction: TWebUISoundFractionEvent);
const
  // Silence before a window's part of the sound: the filters also ring backwards in time.
  csRingCount = csSynthRate div 2;
  csSmallestFftSize = 1 shl 19;
  csLargestFftSize = 1 shl 21;
  csFadeOutSeconds = 0.05;
var
  Fft: TSynthFFT;
  Window, Carried: TSynthChannels;
  Room: TSynthReverb;
  Echo: TSynthEcho;
  SourceCount, TotalCount, TailCount, FftSize, WindowCount, PartMax, PartCount,
    ReadyCount, FirstPos, ChannelPos, SamplePos: integer;
  IsLastWindow: boolean;
begin
  Room := WebUISoundRoom(Strength);
  Echo := WebUISoundEcho(Strength);
  case Effect of
    wseRoom: TailCount := SynthSampleCount(Room.Size) + SynthSampleCount(Room.Predelay);
    wseEcho: TailCount := Round(Echo.Repeats * Echo.Delay * csSynthRate);
    else TailCount := 0;
  end;
  SourceCount := Length(Sound[0]);
  TotalCount := Max(SourceCount, Min(SourceCount + TailCount,
    csWebUIMaxUploadAudioSeconds * csSynthRate));
  // The smallest FFT that takes the sound in one window, or the largest.
  FftSize := csSmallestFftSize;
  repeat
    WindowCount := FftSize;
    // SynthAddReverb's FFT also holds the tail and 2 s on each side (SynthFoldedSize).
    if Effect = wseRoom then Dec(WindowCount, TailCount + 4 * csSynthRate);
    PartMax := WindowCount - TailCount - 2 * csRingCount;
    if (PartMax >= SourceCount) or (FftSize = csLargestFftSize) then break;
    FftSize := FftSize * 2;
  until false;
  Fft := Default(TSynthFFT);
  SetLength(Carried, Length(Sound));
  for ChannelPos := 0 to High(Sound) do SetLength(Sound[ChannelPos], TotalCount);
  FirstPos := 0;
  while FirstPos < SourceCount do
  begin
    if Assigned(OnFraction) then OnFraction(FirstPos / SourceCount);
    PartCount := Min(PartMax, SourceCount - FirstPos);
    IsLastWindow := FirstPos + PartCount = SourceCount;
    Window := nil;
    SetLength(Window, Length(Sound), WindowCount);
    for ChannelPos := 0 to High(Sound) do
      Move(Sound[ChannelPos][FirstPos], Window[ChannelPos][csRingCount],
        PartCount * SizeOf(double));
    case Effect of
      // One SeedText: the same room in every window.
      wseRoom: SynthAddReverb(Fft, Window, Room, {Wrap=}false, 'webui room');
      wseEcho: SynthAddEchoes(Window, Echo, csSynthRate, {Wrap=}false);
      wseTelephone: Window := SynthToneFilter(Fft, Window,
        csSoundTelephoneHighHz[Strength], csSoundTelephoneLowHz[Strength]);
    end;
    // What follows the part waits in Carried: Sound still holds the next part there.
    ReadyCount := PartCount;
    if IsLastWindow then ReadyCount := TotalCount - FirstPos;
    for ChannelPos := 0 to High(Sound) do
    begin
      for SamplePos := Max(0, csRingCount - FirstPos) to csRingCount - 1 do
        Sound[ChannelPos][FirstPos - csRingCount + SamplePos] +=
          Window[ChannelPos][SamplePos];
      Move(Window[ChannelPos][csRingCount], Sound[ChannelPos][FirstPos],
        ReadyCount * SizeOf(double));
      for SamplePos := 0 to Min(Length(Carried[ChannelPos]), ReadyCount) - 1 do
        Sound[ChannelPos][FirstPos + SamplePos] += Carried[ChannelPos][SamplePos];
      if not IsLastWindow then
        Carried[ChannelPos] := Copy(Window[ChannelPos], csRingCount + PartCount,
          TailCount + csRingCount);
    end;
    Inc(FirstPos, PartCount);
  end;
  if TailCount > 0 then
    for ChannelPos := 0 to High(Sound) do
      SynthLinearFadeOut(Sound[ChannelPos], SynthSampleCount(csFadeOutSeconds));
end;

constructor TWebUISoundEffectJob.Create(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const ASound: TWebUIWavInfo; AStepDelayMs: integer);
const
  csTitles: array[TWebUISoundEffect] of string = ('Room sound', 'Echo',
    'Telephone sound');
begin
  CreateForSound(csWebUISoundEffectKind, csTitles[TWebUISoundEffect(IndexStr(
    ASettings.Get('effect', ''), csWebUISoundEffectNames))], 'wav', AStore,
    ASettings, ASound, AStepDelayMs);
  FDoingText := 'adding the effect';
end;

const
  csSoundEffectShare = 0.7;   // of the job's time; then the peak is measured

procedure TWebUISoundEffectJob.EffectStep(Fraction: double);
begin
  ReportStep(csSoundEffectShare * Fraction, 0, 0, 'Adding the effect');
end;

procedure TWebUISoundEffectJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Samples: TSynthChannels;
  SampleRate, ChannelPos: integer;
  Effect: TWebUISoundEffect;
  Peak: double;
begin
  Effect := TWebUISoundEffect(IndexStr(Settings.Get('effect', ''),
    csWebUISoundEffectNames));
  Samples := ReadSamples(FSource, Settings.Get('level_db', 0.0),
    'Reading the sound', SampleRate);
  Peak := 0;
  for ChannelPos := 0 to High(Samples) do
    Peak := Max(Peak, SynthPeak(Samples[ChannelPos]));
  if Peak = 0 then
    raise EWebUIOutputError.Create('This sound is silent, so an effect would' +
      ' change nothing. Choose another file.');
  if SampleRate <> csSynthRate then
    for ChannelPos := 0 to High(Samples) do
    begin
      ReportStep(-1, 0, 0, 'Reading the sound');
      Samples[ChannelPos] := SynthResample(Samples[ChannelPos], SampleRate, csSynthRate);
    end;
  // The two sides of a room differ.
  if (Effect = wseRoom) and (Length(Samples) = 1) then
  begin
    SetLength(Samples, 2);
    Samples[1] := Copy(Samples[0]);
  end;
  WebUIAddSoundEffect(Samples, Effect, TNNetNoiseReductionStrength(IndexStr(
    Settings.Get('strength', ''), csWebUISoundStrengthNames)), @EffectStep);
  WriteUnderPeakLimit(FileName, Samples, csSoundEffectShare, 'Adding the effect', Info);
  Info.Add('source_seconds', SynthRoundedJSON(FSound.FrameCount /
    FSound.SampleRate, 3));
end;

function TWebUISoundEffectJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The effect could not be added (' + Reason + '). Choose another' +
    ' sound file, or save this one again.';
end;

{ TWebUISoundFileFeature }

function TWebUISoundFileFeature.CheckChoice(RequestObject, Settings: TJSONObject;
  const Field: string; const Choices: array of string; const Meaning: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  ChoiceNode: TJSONData;
begin
  ChoiceNode := FindRequestValue(RequestObject, Field);
  if not (ChoiceNode is TJSONString) or
    (IndexStr(ChoiceNode.AsString, Choices) < 0) then
    Exit(WebUIRefuse(400, Field + '_invalid', Format('"%s" must be %s: %s.',
      [Field, WebUIListText(Choices, {IsQuoted=}true, ' or '), Meaning]), Status, ErrorCode, ErrorText));
  Settings.Add(Field, ChoiceNode.AsString);
  Result := true;
end;

function TWebUISoundFileFeature.CheckOwnFields(RequestObject,
  Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  LevelNode: TJSONData;
begin
  Result := CheckAdvancedNumber(RequestObject, 'level_db', '"level_db"', 0,
    csWebUISoundCheckMaxLevelDb, false, LevelNode, Status, ErrorCode, ErrorText,
    ' It says how far the sound was turned down, in dB.');
  if not Result then exit;
  if LevelNode <> nil then Settings.Add('level_db', LevelNode.AsFloat)
  else Settings.Add('level_db', 0);
end;

function TWebUISoundFileFeature.AcceptRequest(RequestObject: TJSONObject;
  out Job: TWebUIOutputJob; out Status: integer; out ErrorCode,
  ErrorText: string; out Details: TJSONObject): boolean;
var
  Settings: TJSONObject;
  Source: TWebUISourceFile;
  Upload: TWebUIUpload;
begin
  Job := nil;
  Details := nil;
  Settings := TJSONObject.Create;
  // The source last: it takes the upload.
  Result := CheckOwnFields(RequestObject, Settings, Status, ErrorCode, ErrorText)
    and CheckUploadSourceRequest(RequestObject, FUploads, wukAudio, FActionWord,
    FButtonName, Settings, Source, Upload, Status, ErrorCode, ErrorText);
  if Result then
    Job := FJobClass.Create(FStore, Settings, Upload.Audio,
      Handler.Options.TestStepDelayMs)
  else Settings.Free;
end;

{ TWebUISoundCheckFeature }

constructor TWebUISoundCheckFeature.Create(AStore: TWebUIOutputStore;
  AUploads: TWebUIUploadStore);
begin
  inherited Create(AStore, csWebUISoundCheckPath);
  FUploads := AUploads;
  FJobClass := TWebUISoundCheckJob;
  FActionWord := 'check';
  FButtonName := 'Check';
end;

{ TWebUISoundLoudnessFeature }

constructor TWebUISoundLoudnessFeature.Create(AStore: TWebUIOutputStore;
  AUploads: TWebUIUploadStore);
begin
  inherited Create(AStore, csWebUISoundLoudnessPath);
  FUploads := AUploads;
  FJobClass := TWebUISoundLoudnessJob;
  FActionWord := 'set the loudness of';
  FButtonName := 'Set the loudness';
end;

function TWebUISoundLoudnessFeature.CheckOwnFields(RequestObject,
  Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  TargetNode: TJSONData;
begin
  TargetNode := FindRequestValue(RequestObject, 'target_lufs');
  if not IsWebUINumberIn(TargetNode, csWebUISoundLoudnessMinLufs,
    csWebUISoundLoudnessMaxLufs, false) then
    Exit(WebUIRefuse(400, 'target_lufs_out_of_range', Format('"target_lufs"' +
      ' must be a number from %d to %d: the loudness to set, in LUFS.',
      [csWebUISoundLoudnessMinLufs, csWebUISoundLoudnessMaxLufs]), Status,
      ErrorCode, ErrorText));
  Settings.Add('target_lufs', TargetNode.Clone);
  Result := inherited CheckOwnFields(RequestObject, Settings, Status, ErrorCode,
    ErrorText);
end;

{ TWebUISoundMixFeature }

constructor TWebUISoundMixFeature.Create(AStore: TWebUIOutputStore;
  AUploads: TWebUIUploadStore);
begin
  inherited Create(AStore, csWebUISoundMixPath);
  FUploads := AUploads;
  FJobClass := TWebUISoundMixJob;
  FActionWord := 'mix';
  FButtonName := 'Put music behind the voice';
end;

function TWebUISoundMixFeature.AcceptRequest(RequestObject: TJSONObject;
  out Job: TWebUIOutputJob; out Status: integer; out ErrorCode,
  ErrorText: string; out Details: TJSONObject): boolean;
var
  Settings, MusicSettings: TJSONObject;
  VoiceSource, MusicSource: TWebUISourceFile;
  VoiceUpload, MusicUpload: TWebUIUpload;

  function CheckMusicBelow(): boolean;
  var
    BelowNode: TJSONData;
    ChoicePos: integer;
  begin
    BelowNode := FindRequestValue(RequestObject, 'music_below_db');
    if IsWebUINumberIn(BelowNode, 0, csWebUISoundCheckMaxLevelDb, true) then
      for ChoicePos := 0 to High(csWebUISoundMixBelowDb) do
        if BelowNode.AsInteger = csWebUISoundMixBelowDb[ChoicePos] then
        begin
          Settings.Add('music_below_db', csWebUISoundMixBelowDb[ChoicePos]);
          Exit(true);
        end;
    Result := WebUIRefuse(400, 'music_below_db_invalid', '"music_below_db" must' +
      ' be 12, 18 or 24: how far the music is below the voice, in dB.', Status,
      ErrorCode, ErrorText);
  end;

  function CheckIsObject(const Field: string): boolean;
  begin
    Result := (RequestObject.Find(Field) is TJSONObject) or
      WebUIRefuse(400, 'source_invalid', Format('"%s" must be an object with' +
        ' "upload".', [Field]), Status, ErrorCode, ErrorText);
  end;

  // Title starts the text of a refusal of Sound's fields.
  function CheckLevel(const Field, Title: string; SoundSettings: TJSONObject): boolean;
  begin
    Result := CheckOwnFields(RequestObject.Objects[Field], SoundSettings, Status,
      ErrorCode, ErrorText);
    if not Result then ErrorText := Title + ': ' + ErrorText;
  end;

  function CheckSource(const Field, Title: string; SoundSettings: TJSONObject;
    out Source: TWebUISourceFile; out Upload: TWebUIUpload;
    IsCheckOnly: boolean): boolean;
  begin
    Result := CheckUploadSourceRequest(RequestObject.Objects[Field], FUploads,
      wukAudio, FActionWord, FButtonName, SoundSettings, Source, Upload, Status,
      ErrorCode, ErrorText, IsCheckOnly);
    if not Result then ErrorText := Title + ': ' + ErrorText;
  end;

  // The voice, then the music: both checked or both taken.
  function CheckSources(IsCheckOnly: boolean): boolean;
  begin
    Result := CheckSource('voice', 'Voice', Settings, VoiceSource, VoiceUpload,
      IsCheckOnly);
    if not Result then exit;
    Result := CheckSource('music', 'Music', MusicSettings, MusicSource,
      MusicUpload, IsCheckOnly);
    if not (Result or IsCheckOnly) then DeleteSourceUpload(VoiceSource);
  end;

  function CheckTwoUploads(): boolean;
  begin
    Result := (VoiceUpload.Id <> MusicUpload.Id) or
      WebUIRefuse(400, 'source_invalid', '"voice" and "music" name the same' +
        ' upload. Send each sound on its own.', Status, ErrorCode, ErrorText);
  end;

begin
  Job := nil;
  Details := nil;
  Settings := TJSONObject.Create;
  MusicSettings := TJSONObject.Create;
  // Every check before the first take.
  Result := CheckMusicBelow() and CheckIsObject('voice') and
    CheckIsObject('music') and CheckLevel('voice', 'Voice', Settings) and
    CheckLevel('music', 'Music', MusicSettings) and
    CheckSources({IsCheckOnly=}true) and CheckTwoUploads() and
    CheckSources({IsCheckOnly=}false);
  Settings.Add('music', MusicSettings);
  if Result then
    Job := FJobClass.Create(FStore, Settings, VoiceUpload.Audio,
      Handler.Options.TestStepDelayMs)
  else Settings.Free;
end;

{ TWebUISoundNoiseFeature }

constructor TWebUISoundNoiseFeature.Create(AStore: TWebUIOutputStore;
  AUploads: TWebUIUploadStore);
begin
  inherited Create(AStore, csWebUISoundNoisePath);
  FUploads := AUploads;
  FJobClass := TWebUISoundNoiseJob;
  FActionWord := 'reduce the noise of';
  FButtonName := 'Reduce the noise';
end;

function TWebUISoundNoiseFeature.CheckOwnFields(RequestObject,
  Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := CheckChoice(RequestObject, Settings, 'strength',
    csWebUISoundStrengthNames, 'how much of the noise to remove', Status,
    ErrorCode, ErrorText) and
    inherited CheckOwnFields(RequestObject, Settings, Status, ErrorCode, ErrorText);
end;

{ TWebUISoundCutFeature }

constructor TWebUISoundCutFeature.Create(AStore: TWebUIOutputStore;
  AUploads: TWebUIUploadStore);
begin
  inherited Create(AStore, csWebUISoundCutPath);
  FUploads := AUploads;
  FJobClass := TWebUISoundCutJob;
  FActionWord := 'cut';
  FButtonName := 'Cut the sound';
end;

function TWebUISoundCutFeature.CheckOwnFields(RequestObject,
  Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  FromNode, ToNode: TJSONData;
begin
  Result := CheckChoice(RequestObject, Settings, 'action', ['keep', 'remove'],
    'what was done with the part', Status, ErrorCode, ErrorText);
  if not Result then exit;
  FromNode := FindRequestValue(RequestObject, 'from_seconds');
  ToNode := FindRequestValue(RequestObject, 'to_seconds');
  if not (IsWebUINumberIn(FromNode, 0, MaxInt, false) and
    IsWebUINumberIn(ToNode, 0, MaxInt, false)) or
    (FromNode.AsFloat >= ToNode.AsFloat) then
    Exit(WebUIRefuse(400, 'cut_times_invalid', '"from_seconds" and' +
      ' "to_seconds" must be numbers from 0 up, "to_seconds" the larger one.',
      Status, ErrorCode, ErrorText));
  Settings.Add('from_seconds', FromNode.Clone);
  Settings.Add('to_seconds', ToNode.Clone);
end;

{ TWebUISoundEffectFeature }

constructor TWebUISoundEffectFeature.Create(AStore: TWebUIOutputStore;
  AUploads: TWebUIUploadStore);
begin
  inherited Create(AStore, csWebUISoundEffectPath);
  FUploads := AUploads;
  FJobClass := TWebUISoundEffectJob;
  FActionWord := 'add an effect to';
  FButtonName := 'Add the effect';
end;

function TWebUISoundEffectFeature.CheckOwnFields(RequestObject,
  Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := CheckChoice(RequestObject, Settings, 'effect',
    csWebUISoundEffectNames, 'how the sound is to be heard', Status, ErrorCode,
    ErrorText) and
    CheckChoice(RequestObject, Settings, 'strength', csWebUISoundStrengthNames,
    'how much of the effect to add', Status, ErrorCode, ErrorText) and
    inherited CheckOwnFields(RequestObject, Settings, Status, ErrorCode, ErrorText);
end;

end.
