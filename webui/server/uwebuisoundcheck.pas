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

// uwebuisoundcheck -- Check a Sound and Set the Loudness of WebUIServer (no model):
//   POST /api/sound-check     {"upload": "<id>", "name"?, "level_db"?} -> the job
//   POST /api/sound-loudness  the same and "target_lufs" -> the job
// The HTTP thread checks the request and takes the upload. A
// TWebUISoundCheckJob (output kind "sound_check") measures it with
// SynthCheckRecording and writes the picture (PNG); a TWebUISoundLoudnessJob
// ("sound_loudness") writes the sound at another level (WAV). The figures are
// the item's "info". The upload is deleted when the job ends.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralsynthdsp, neuralsynthrender, uwebuioutputs,
  uwebuiuploads;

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

type
  // A job that reads one uploaded WAV. Settings: source, level_db.
  // Coded by Claude (AI).
  TWebUISoundFileJob = class(TWebUIOutputJob)
  private
    FSource: TWebUISourceFile;
    FSound: TWebUIWavInfo;
    // The measuring's OnProgress: the step, the test delay, Stop.
    function MeasuringStep(const Progress: TSynthRenderProgress): boolean;
    // The 16-bit value that is full scale: under 32768 when the client turned the sound down.
    function FullScale(): double;
    // The upload, level_db undone; raises with a sentence when it is gone.
    function ReadSamples(): TSynthChannels;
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
  private
    // The upload's samples times Factor into the WAV FileName, a block at a time.
    procedure WriteScaledSound(const FileName: string; Factor: double);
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

implementation

uses
  Math, neuralvolume, neuraldatasets, neuralaudio, neuralsynthcheck,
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

function TWebUISoundFileJob.FullScale(): double;
begin
  Result := 32768 / Power(10, Settings.Get('level_db', 0.0) / 20);
end;

function TWebUISoundFileJob.ReadSamples(): TSynthChannels;
var
  FileRate: integer;
begin
  ReportStep(-1, 0, 0, 'Reading the sound');
  if not FileExists(FSource.FileName) then
    raise EWebUIOutputError.Create(UploadNotHereText(wukAudio));
  // The upload passed CheckUploadedWav.
  Result := SynthReadWav(FSource.FileName, FileRate, FullScale());
end;

procedure TWebUISoundFileJob.AddSoundFacts(Info: TJSONObject);
begin
  Info.Add('duration_seconds', SynthRoundedJSON(FSound.FrameCount /
    FSound.SampleRate, 3));
  Info.Add('sample_rate', FSound.SampleRate);
  Info.Add('channels', FSound.ChannelCount);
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
begin
  Samples := ReadSamples();
  Report := SynthCheckRecording(Samples, FSound.SampleRate, 1 / FullScale(),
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

procedure TWebUISoundLoudnessJob.WriteScaledSound(const FileName: string;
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

procedure TWebUISoundLoudnessJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
const
  // A target missed by less shows as reached: the page gives one decimal.
  csReachedDb = 0.05;
var
  Samples: TSynthChannels;
  LoudnessLufs, TruePeakDb, WantedGainDb, GainDb: double;
begin
  Samples := ReadSamples();
  SynthMeasureRecordingLevels(Samples, FSound.SampleRate, LoudnessLufs,
    TruePeakDb, @MeasuringStep);
  Samples := nil;
  if IsInfinite(TruePeakDb) then
    raise EWebUIOutputError.Create('This sound is silent, so its loudness' +
      ' cannot be set. Choose another file.');
  if IsInfinite(LoudnessLufs) then
    raise EWebUIOutputError.Create('This sound is too short or too quiet to' +
      ' measure its loudness, so it cannot be set.');
  WantedGainDb := Settings.Get('target_lufs', 0.0) - LoudnessLufs;
  GainDb := Min(WantedGainDb, csWebUISoundLoudnessPeakDb - TruePeakDb);
  WriteScaledSound(FileName, Power(10, (GainDb + Settings.Get('level_db', 0.0)) / 20));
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

{ TWebUISoundFileFeature }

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

end.
