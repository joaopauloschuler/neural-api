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

// uwebuisoundcheck -- the Check a Sound feature of WebUIServer (no model):
//   POST /api/sound-check  {"upload": "<id>", "name"?, "level_db"?} -> the job
// The HTTP thread checks the request and takes the upload; a
// TWebUISoundCheckJob (a TWebUIOutputJob of kind "sound_check") measures it
// with SynthCheckRecording and writes the picture (PNG); the figures are the
// item's "info". The upload is deleted when the job ends.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralsynthrender, uwebuioutputs, uwebuiuploads;

const
  csWebUISoundCheckPath = '/api/sound-check';
  csWebUISoundCheckKind = 'sound_check';
  // "level_db": how far the client may have turned the sound down, in dB.
  csWebUISoundCheckMaxLevelDb = 40;

type
  // Measures the uploaded WAV and writes its picture. Settings: source, level_db.
  // Coded by Claude (AI).
  TWebUISoundCheckJob = class(TWebUIOutputJob)
  private
    FSource: TWebUISourceFile;
    FSound: TWebUIWavInfo;
    // SynthCheckRecording's OnProgress: the step, the test delay, Stop.
    function MeasuringStep(const Progress: TSynthRenderProgress): boolean;
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
    procedure Finished(); override;
  public
    // Takes the source CheckUploadSourceRequest put into ASettings; ASound: its facts.
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const ASound: TWebUIWavInfo; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // POST /api/sound-check. The stores are not owned.
  // Coded by Claude (AI).
  TWebUISoundCheckFeature = class(TWebUIOutputFeature)
  private
    FUploads: TWebUIUploadStore;
  protected
    function AcceptRequest(RequestObject: TJSONObject; out Job: TWebUIOutputJob;
      out Status: integer; out ErrorCode, ErrorText: string;
      out Details: TJSONObject): boolean; override;
  public
    constructor Create(AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

implementation

uses
  Math, neuralvolume, neuraldatasets, neuralsynthdsp, neuralsynthcheck,
  neuralsynthpicture, neuralsynthcatalogue, uwebuijobs, uwebuicheckpoints;

{ TWebUISoundCheckJob }

constructor TWebUISoundCheckJob.Create(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const ASound: TWebUIWavInfo; AStepDelayMs: integer);
begin
  FSource := TakeSourceFileSettings(ASettings);
  FSound := ASound;
  inherited Create(csWebUISoundCheckKind, WebUIJobTitle('Sound check',
    ASettings.Objects['source'].Get('name', 'sound file')), AStore, ASettings,
    'png', AStepDelayMs);
  FDoingText := 'checking the sound';
  FSmallerText := 'Choose a shorter sound.';
end;

destructor TWebUISoundCheckJob.Destroy;
begin
  // A job freed without running (the job system was stopping).
  DeleteSourceUpload(FSource);
  inherited Destroy;
end;

procedure TWebUISoundCheckJob.Finished();
begin
  DeleteSourceUpload(FSource);
end;

function TWebUISoundCheckJob.MeasuringStep(
  const Progress: TSynthRenderProgress): boolean;
begin
  ReportStep(Progress.Fraction, 0, 0, 'Measuring the sound');
  Result := true;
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
  FileRate: integer;
  FullScale: double;
begin
  ReportStep(-1, 0, 0, 'Reading the sound');
  if not FileExists(FSource.FileName) then
    raise EWebUIOutputError.Create(UploadNotHereText(wukAudio));
  // The client turned the sound down by level_db: a smaller full scale undoes it.
  FullScale := 32768 / Power(10, Settings.Get('level_db', 0.0) / 20);
  // The upload passed CheckUploadedWav.
  Samples := SynthReadWav(FSource.FileName, FileRate, FullScale);
  Report := SynthCheckRecording(Samples, FileRate, 1 / FullScale,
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
  Info.Add('duration_seconds', SynthRoundedJSON(FSound.FrameCount /
    FSound.SampleRate, 3));
  Info.Add('sample_rate', FSound.SampleRate);
  Info.Add('channels', FSound.ChannelCount);
end;

function TWebUISoundCheckJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The sound could not be checked (' + Reason + '). Choose another' +
    ' sound file, or save this one again.';
end;

{ TWebUISoundCheckFeature }

constructor TWebUISoundCheckFeature.Create(AStore: TWebUIOutputStore;
  AUploads: TWebUIUploadStore);
begin
  inherited Create(AStore, csWebUISoundCheckPath);
  FUploads := AUploads;
end;

function TWebUISoundCheckFeature.AcceptRequest(RequestObject: TJSONObject;
  out Job: TWebUIOutputJob; out Status: integer; out ErrorCode,
  ErrorText: string; out Details: TJSONObject): boolean;
var
  LevelNode: TJSONData;
  Settings: TJSONObject;
  Source: TWebUISourceFile;
  Upload: TWebUIUpload;
begin
  Job := nil;
  Details := nil;
  LevelNode := FindRequestValue(RequestObject, 'level_db');
  if (LevelNode <> nil) and not IsWebUINumberIn(LevelNode, 0,
    csWebUISoundCheckMaxLevelDb, false) then
    Exit(WebUIRefuse(400, 'level_db_out_of_range', Format('"level_db" must be' +
      ' a number from 0 to %d: how far the sound was turned down, in dB.',
      [csWebUISoundCheckMaxLevelDb]), Status, ErrorCode, ErrorText));
  Settings := TJSONObject.Create;
  if LevelNode <> nil then Settings.Add('level_db', LevelNode.AsFloat)
  else Settings.Add('level_db', 0);
  // Last: it takes the upload.
  Result := CheckUploadSourceRequest(RequestObject, FUploads, wukAudio,
    'check', 'Check', Settings, Source, Upload, Status, ErrorCode, ErrorText);
  if not Result then
  begin
    Settings.Free;
    exit;
  end;
  Job := TWebUISoundCheckJob.Create(FStore, Settings, Upload.Audio,
    Handler.Options.TestStepDelayMs);
end;

end.
