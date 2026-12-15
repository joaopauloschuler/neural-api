unit uwebuivideo;

(*
uwebuivideo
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

// uwebuivideo -- videos through ffmpeg, and Video Enlarge:
//   TWebUIVideoProber      ffprobe on a video the page sent: its facts
//                          (TWebUIVideoInfo) and the limits of the feature;
//   TWebUIVideoFrameLoop   the frame loop: one ffmpeg decodes the video to raw
//                          RGB frames on its stdout, the caller's routine
//                          turns each frame into frames it writes, a second
//                          ffmpeg encodes them from its stdin into an H.264
//                          MP4 with the video's sound; no frame touches the disk;
//   TWebUIVideoUpscaleJob  the Image Enlarge model of the slot on each frame;
//   TWebUIVideoUpscaleFeature POST /api/upscale/video {"upload", "name"?,
//                          "model"?}: an upload of POST /api/uploads/video.
// The upload is hostile input: every run on it fixes the demuxer (mov), takes
// the local file system only and gets paths the server made
// (docs/SECURITY.md "The program ffmpeg").

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, uwebuijobs, uwebuicheckpoints,
  uwebuioutputs, uwebuiuploads, uwebuiffmpeg, uwebuiupscale;

const
  csWebUIVideoUpscalePath = '/api/upscale/video';
  csWebUIVideoUpscaleKind = 'video_upscale';
  // ffprobe reads the container's index only: seconds even for 512 MiB.
  csWebUIVideoProbeTimeLimitMs = 60 * 1000;
  // ffprobe's JSON kept: far above the few KB of a usual video; more is refused.
  csWebUIVideoProbeOutputBytes = 4 * 1024 * 1024;
  // The longest wait on ffmpeg in the frame loop: for one frame from the
  // decoder, for the encoder to take one frame, or for the end of the encode.
  csWebUIVideoStepTimeLimitMs = 300 * 1000;
  // A frame rate within this share of the container's average is fixed.
  csWebUIVideoFrameRateTolerance = 0.01;
  // Video jobs queued or running at once: each holds its upload (up to
  // csWebUIMaxUploadVideoBytes) on disk until it ends.
  csWebUIMaxActiveVideoJobs = 2;

type
  // TWebUIVideoProbe through ffprobe. The limits start at the feature's
  // (csWebUIMaxVideo*, Image Enlarge's picture limits); the selftest lowers them.
  TWebUIVideoProber = class(TWebUIVideoProbe)
  private
    FFfmpeg: TWebUIFfmpeg;
    // ffprobe's stdout on FileName (stderr kept apart), at most
    // csWebUIVideoProbeOutputBytes.
    function ProbeOutput(const FileName: string;
      StopCheck: TWebUIStopCheck): string;
    // The facts in ffprobe's JSON, each number range-checked.
    procedure ReadProbeReply(const Output: string; out Info: TWebUIVideoInfo;
      out AverageRate: double);
  public
    MaxSeconds, MaxFrames, MaxSide, MaxPixels: integer;
    constructor Create(AFfmpeg: TWebUIFfmpeg);
    function UnavailableText(): string; override;
    procedure Probe(const FileName: string; out Info: TWebUIVideoInfo;
      StopCheck: TWebUIStopCheck = nil); override;
    property Ffmpeg: TWebUIFfmpeg read FFfmpeg;
  end;

  // One video in, one H.264 MP4 out: Start, then ReadFrame and WriteFrame as
  // the routine needs (any number of frames out per frame in), then Finish.
  // Freed before Finish (Stop, a failure), it ends both ffmpeg runs.
  TWebUIVideoFrameLoop = class(TObject)
  private
    FFfmpeg: TWebUIFfmpeg;
    FVideoFileName, FOutFileName: string;
    FInfo: TWebUIVideoInfo;
    FOutWidth, FOutHeight: integer;
    FDecoder, FEncoder: TWebUIFfmpegRun;
    FInBytes, FOutBytes: array of byte;
    FFramesRead, FFramesWritten, FMaxFrames: integer;
    FStopCheck: TWebUIStopCheck;
    // Between two pipe steps: reads both stderr streams, applies the time
    // limits; raises EWebUIJobCancelled when StopCheck says so.
    procedure WaitStep();
    procedure RestartTimeLimits();
    // EWebUIJobCancelled after a Stop (a run it ended fails too), else
    // EWebUIOutputError with Text.
    procedure Fail(const Text: string);
  public
    // The frame rate of the MP4 ("N/D"); the video's unless changed before
    // Start (V4: more frames per second).
    OutFrameRate: string;
    // VideoFileName: probed into AInfo; frames out are AOutWidth x AOutHeight.
    constructor Create(AFfmpeg: TWebUIFfmpeg; const VideoFileName: string;
      const AInfo: TWebUIVideoInfo; AOutWidth, AOutHeight, AMaxFrames: integer;
      const OutFileName: string; AStopCheck: TWebUIStopCheck);
    destructor Destroy; override;
    // Starts both runs; raises EWebUIOutputError with the sentence.
    procedure Start();
    // The next frame into Frame (W, H, 3 of 0..255); false after the last.
    function ReadFrame(Frame: TNNetVolume): boolean;
    // Frame (AOutWidth, AOutHeight, 3 of 0..255, rounded and clamped) to the MP4.
    procedure WriteFrame(Frame: TNNetVolume);
    // Ends the encode; raises EWebUIOutputError unless the MP4 was written.
    procedure Finish();
    property FramesRead: integer read FFramesRead;
    property FramesWritten: integer read FFramesWritten;
  end;

  // Enlarges every frame of a video upload with the Image Enlarge model.
  TWebUIVideoUpscaleJob = class(TWebUIImageSourceJob)
  private
    procedure TileStep(TileIndex, TileCount: integer);
    function IsStopRequested(): boolean;
  protected
    function CreateSession(const Local: TWebUICheckpointLocal): TObject;
      override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // Not owned; set before the job is submitted.
    Prober: TWebUIVideoProber;
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); override;
  end;

  // POST /api/upscale/video. The catalogue, the stores and the prober are not owned.
  TWebUIVideoUpscaleFeature = class(TWebUIGenerateFeature)
  private
    FUploads: TWebUIUploadStore;
    FProber: TWebUIVideoProber;
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
      AProber: TWebUIVideoProber);
  end;

// '' when Video Enlarge can run with Ffmpeg, else the sentence of the refusal.
function VideoUnavailableText(Ffmpeg: TWebUIFfmpeg): string;
// "N/D" of Info's frame rate.
function VideoFrameRateText(const Info: TWebUIVideoInfo): string;
// True when the MP4 takes the sound codec as it is (and browsers play it).
function IsVideoSoundCopied(const AudioCodec: string): boolean;

implementation

uses
  Math, jsonparser, neuraldatasets, uwebuihttp;

const
  csVideoDamagedAdvice = ' Choose another file, or save this video again.';
  csVideoDamagedText = 'This video file is damaged or incomplete, so this' +
    ' program cannot read it.' + csVideoDamagedAdvice;
  csWriteAdvice = ' Try again; if it fails again, choose another video.';

function VideoUnavailableText(Ffmpeg: TWebUIFfmpeg): string;
begin
  if not Ffmpeg.IsAvailable() then Exit(Ffmpeg.UnavailableText);
  Result := Ffmpeg.VideoUnavailableText;
end;

function VideoFrameRateText(const Info: TWebUIVideoInfo): string;
begin
  Result := IntToStr(Info.FrameRateNum) + '/' + IntToStr(Info.FrameRateDen);
end;

function IsVideoSoundCopied(const AudioCodec: string): boolean;
begin
  Result := (AudioCodec = 'aac') or (AudioCodec = 'mp3');
end;

// "30000/1001" (Separator '/') into Num and Den, both 1..MaxDen; false otherwise.
function ParseRational(const Text: string; Separator: char; MaxDen: integer;
  out Num, Den: integer): boolean;
var
  SeparatorPos: integer;
begin
  SeparatorPos := Pos(Separator, Text);
  Result := (SeparatorPos > 1) and
    TryStrToInt(Copy(Text, 1, SeparatorPos - 1), Num) and
    TryStrToInt(Copy(Text, SeparatorPos + 1, MaxInt), Den) and (Num > 0) and
    (Den > 0) and (Num <= MaxDen) and (Den <= MaxDen);
end;

// A number ffprobe wrote as a JSON string ("0.467133") or number; 0 when
// absent; NaN when it is there but no finite number.
function JSONTextNumber(Obj: TJSONObject; const Name: string): double;
var
  Node: TJSONData;
  Settings: TFormatSettings;
begin
  Result := 0;
  Node := Obj.Find(Name);
  if (Node = nil) or (Node.JSONType = jtNull) then exit;
  Settings := DefaultFormatSettings;
  Settings.DecimalSeparator := '.';
  if Node is TJSONNumber then Result := Node.AsFloat
  else if (Node.JSONType <> jtString) or
    not TryStrToFloat(Node.AsString, Result, Settings) then Result := NaN;
  if IsNan(Result) or IsInfinite(Result) then Result := NaN;
end;

// The rotation of a stream in degrees: its display matrix, else an older
// "rotate" tag; NaN when it is no number.
function StreamRotation(Stream: TJSONObject): double;
var
  SideData: TJSONArray;
  ItemPos: integer;
begin
  Result := 0;
  if Stream.Find('side_data_list') is TJSONArray then
  begin
    SideData := Stream.Arrays['side_data_list'];
    for ItemPos := 0 to SideData.Count - 1 do
      if (SideData.Items[ItemPos] is TJSONObject) and
        (SideData.Objects[ItemPos].Find('rotation') <> nil) then
        Exit(JSONTextNumber(SideData.Objects[ItemPos], 'rotation'));
  end;
  if Stream.Find('tags') is TJSONObject then
    Result := JSONTextNumber(Stream.Objects['tags'], 'rotate');
end;

function GreatestCommonDivisor(A, B: integer): integer;
var
  Rest: integer;
begin
  while B <> 0 do
  begin
    Rest := A mod B;
    A := B;
    B := Rest;
  end;
  Result := A;
end;

{ TWebUIVideoProber }

constructor TWebUIVideoProber.Create(AFfmpeg: TWebUIFfmpeg);
begin
  inherited Create;
  FFfmpeg := AFfmpeg;
  MaxSeconds := csWebUIMaxVideoSeconds;
  MaxFrames := csWebUIMaxVideoFrames;
  MaxSide := csWebUIUpscaleMaxSide;
  MaxPixels := csWebUIUpscaleMaxPixels;
end;

function TWebUIVideoProber.UnavailableText(): string;
begin
  Result := VideoUnavailableText(FFfmpeg);
end;

function TWebUIVideoProber.ProbeOutput(const FileName: string;
  StopCheck: TWebUIStopCheck): string;
var
  Run: TWebUIFfmpegRun;
  Chunk: array[0..65535] of byte;
  ChunkBytes, OldLength: integer;
  FailureText: string;
begin
  Result := '';
  Run := TWebUIFfmpegRun.CreateWithFlags(FFfmpeg.ProbePath,
    csWebUIFfprobeGlobalFlags, FfprobeVideoArguments(FileName),
    csWebUIVideoProbeTimeLimitMs);
  try
    Run.StopCheck := StopCheck;
    if not Run.Start('ffprobe could not be started to read the video',
      ' Try again; if it fails again, start this program again.', FailureText)
    then raise EWebUIUploadRefused.Create('video_not_read', FailureText, 500);
    Run.CloseStdin();
    // stdout only: a warning on stderr never spoils the JSON.
    repeat
      ChunkBytes := Run.ReadStdout(Chunk, SizeOf(Chunk));
      if ChunkBytes > 0 then
      begin
        if Length(Result) + ChunkBytes > csWebUIVideoProbeOutputBytes then
          RefuseUpload('video_damaged', csVideoDamagedText);
        OldLength := Length(Result);
        SetLength(Result, OldLength + ChunkBytes);
        Move(Chunk, Result[OldLength + 1], ChunkBytes);
      end
      else if ChunkBytes = 0 then
      begin
        Run.Service();
        Sleep(2);
      end;
    until ChunkBytes < 0;
    if not Run.Wait('This video could not be read', csVideoDamagedAdvice,
      FailureText) then
    begin
      if Run.IsCancelled and Assigned(StopCheck) and StopCheck() then
        raise EWebUIJobCancelled.Create('cancelled');
      RefuseUpload('video_damaged', FailureText);
    end;
  finally
    Run.Free;
  end;
end;

procedure TWebUIVideoProber.ReadProbeReply(const Output: string;
  out Info: TWebUIVideoInfo; out AverageRate: double);
var
  Reply: TJSONData;
  Streams: TJSONArray;
  Stream, Disposition: TJSONObject;
  StreamPos, AverageNum, AverageDen, Divisor: integer;
  StreamFrames, BestFrames, Number: double;
  IsDefault, IsBestDefault: boolean;
  Chosen: TJSONObject;

  // Number as a whole count in 0..High: else the file is refused as damaged.
  function Count(Value: double; High: integer): integer;
  begin
    if IsNan(Value) or (Value < 0) or (Value > High) then
      RefuseUpload('video_damaged', csVideoDamagedText);
    Result := Round(Value);
  end;

  // The frames a stream says it has: nb_frames, else duration x rate.
  function FramesOf(AStream: TJSONObject): double;
  var
    RateNum, RateDen: integer;
  begin
    Result := JSONTextNumber(AStream, 'nb_frames');
    if (Result = 0) and ParseRational(AStream.Get('r_frame_rate', ''), '/',
      MaxInt, RateNum, RateDen) then
      Result := JSONTextNumber(AStream, 'duration') * RateNum / RateDen;
    if IsNan(Result) then Result := 0;
  end;

begin
  Info := Default(TWebUIVideoInfo);
  Info.VideoStreamIndex := -1;
  Info.AudioStreamIndex := -1;
  Info.SampleAspectNum := 1;
  Info.SampleAspectDen := 1;
  AverageRate := 0;
  Reply := nil;
  if IsJSONNestingWithin(Output) then Reply := GetJSON(Output);
  try
    if not ((Reply is TJSONObject) and
      (TJSONObject(Reply).Find('streams') is TJSONArray)) then
      RefuseUpload('video_damaged', csVideoDamagedText);
    // The picture: the video stream with the most frames (not a cover
    // picture); on a tie the one flagged default, then the first.
    Streams := TJSONObject(Reply).Arrays['streams'];
    Chosen := nil;
    BestFrames := -1;
    IsBestDefault := false;
    for StreamPos := 0 to Streams.Count - 1 do
    begin
      if not (Streams.Items[StreamPos] is TJSONObject) then continue;
      Stream := Streams.Objects[StreamPos];
      Disposition := nil;
      if Stream.Find('disposition') is TJSONObject then
        Disposition := Stream.Objects['disposition'];
      IsDefault := (Disposition <> nil) and (Disposition.Get('default', 0) = 1);
      if (Stream.Get('codec_type', '') = 'video') and not ((Disposition <> nil)
        and (Disposition.Get('attached_pic', 0) = 1)) then
      begin
        StreamFrames := FramesOf(Stream);
        if (StreamFrames > BestFrames) or ((StreamFrames = BestFrames) and
          IsDefault and not IsBestDefault) then
        begin
          Chosen := Stream;
          BestFrames := StreamFrames;
          IsBestDefault := IsDefault;
        end;
      end
      else if (Stream.Get('codec_type', '') = 'audio') and
        (Info.AudioStreamIndex < 0) then
      begin
        Info.AudioStreamIndex := Count(JSONTextNumber(Stream, 'index'), 65535);
        Info.HasAudio := true;
        Info.AudioCodec := Stream.Get('codec_name', '');
      end;
    end;
    if Chosen = nil then
      RefuseUpload('video_no_picture', 'This file holds no moving picture,' +
        ' only sound or data. Choose a video file.');
    Info.VideoStreamIndex := Count(JSONTextNumber(Chosen, 'index'), 65535);
    Info.Width := Count(JSONTextNumber(Chosen, 'width'), 1000000);
    Info.Height := Count(JSONTextNumber(Chosen, 'height'), 1000000);
    if not ParseRational(Chosen.Get('r_frame_rate', ''), '/', MaxInt,
      Info.FrameRateNum, Info.FrameRateDen) then
    begin
      Info.FrameRateNum := 0;
      Info.FrameRateDen := 1;
    end;
    if ParseRational(Chosen.Get('avg_frame_rate', ''), '/', MaxInt, AverageNum,
      AverageDen) then AverageRate := AverageNum / AverageDen;
    // Frames beyond the limit are refused below; the count only has to fit.
    Info.FrameCount := Count(Min(BestFrames, MaxFrames + 1.0), MaxInt);
    Number := JSONTextNumber(Chosen, 'duration');
    if (Number = 0) and (TJSONObject(Reply).Find('format') is TJSONObject) then
      Number := JSONTextNumber(TJSONObject(Reply).Objects['format'], 'duration');
    if IsNan(Number) or (Number < 0) then
      RefuseUpload('video_damaged', csVideoDamagedText);
    Info.DurationSeconds := Min(Number, MaxSeconds + 1.0);
    Number := StreamRotation(Chosen);
    if IsNan(Number) or (Abs(Number) > 360) then
      RefuseUpload('video_damaged', csVideoDamagedText);
    Info.Rotation := Round(Number);
    // Anamorphic video keeps its pixel shape; a missing or "0:1" one is square.
    if ParseRational(Chosen.Get('sample_aspect_ratio', ''), ':', 10000,
      Info.SampleAspectNum, Info.SampleAspectDen) then
    begin
      Divisor := GreatestCommonDivisor(Info.SampleAspectNum,
        Info.SampleAspectDen);
      Info.SampleAspectNum := Info.SampleAspectNum div Divisor;
      Info.SampleAspectDen := Info.SampleAspectDen div Divisor;
    end
    else
    begin
      Info.SampleAspectNum := 1;
      Info.SampleAspectDen := 1;
    end;
  finally
    Reply.Free;
  end;
end;

procedure TWebUIVideoProber.Probe(const FileName: string;
  out Info: TWebUIVideoInfo; StopCheck: TWebUIStopCheck);
var
  Side: integer;
  RateValue, AverageRate: double;
begin
  Info := Default(TWebUIVideoInfo);
  if UnavailableText() <> '' then
    raise EWebUIUploadRefused.Create('ffmpeg_missing', UnavailableText(), 409);
  try
    ReadProbeReply(ProbeOutput(FileName, StopCheck), Info, AverageRate);
  except
    on E: EWebUIUploadRefused do raise;
    on E: EWebUIJobCancelled do raise;
    on E: EOutOfMemory do raise;
    on E: Exception do
      raise EWebUIUploadRefused.Create('video_not_read', 'This video could' +
        ' not be read (' + E.Message + '). Try again; if it fails again,' +
        ' choose another video.', 500);
  end;
  if (Info.Width <= 0) or (Info.Height <= 0) then
    RefuseUpload('video_damaged', csVideoDamagedText);
  // Upright: ffmpeg turns the frames (and their pixel shape) as the rotation says.
  if Abs(Info.Rotation) mod 180 = 90 then
  begin
    Side := Info.Width;
    Info.Width := Info.Height;
    Info.Height := Side;
    Side := Info.SampleAspectNum;
    Info.SampleAspectNum := Info.SampleAspectDen;
    Info.SampleAspectDen := Side;
  end;
  RateValue := 0;
  if Info.FrameRateNum > 0 then RateValue := Info.FrameRateNum / Info.FrameRateDen;
  if (RateValue < csWebUIMinVideoFrameRate) or
    (RateValue > csWebUIMaxVideoFrameRate) or ((AverageRate > 0) and
    (Abs(AverageRate - RateValue) > csWebUIVideoFrameRateTolerance * RateValue))
  then
    RefuseUpload('video_frame_rate', Format('This video has no fixed frame' +
      ' rate between %d and %d frames a second, so this program cannot keep' +
      ' its timing. Save it again with a fixed frame rate (for example 30' +
      ' frames a second), then choose it again.', [csWebUIMinVideoFrameRate,
      csWebUIMaxVideoFrameRate]));
  if (Info.Width > MaxSide) or (Info.Height > MaxSide) or
    (int64(Info.Width) * Info.Height > MaxPixels) then
    RefuseUpload('video_too_large', Format('This video is %s × %s pixels;' +
      ' Video Enlarge takes frames of at most %s pixels a side and %s pixels in' +
      ' all, as Image Enlarge does for a picture. Choose a smaller video.',
      [GroupedNumber(Info.Width), GroupedNumber(Info.Height),
      GroupedNumber(MaxSide), GroupedNumber(MaxPixels)]));
  if Info.FrameCount <= 0 then
    Info.FrameCount := Round(Min(Info.DurationSeconds * RateValue,
      MaxFrames + 1.0));
  if Info.DurationSeconds <= 0 then
    Info.DurationSeconds := Info.FrameCount / RateValue;
  if Info.FrameCount <= 0 then
    RefuseUpload('video_damaged', 'This video holds no frames.' +
      csVideoDamagedAdvice);
  if Info.DurationSeconds > MaxSeconds then
    RefuseUpload('video_too_long', Format('This video is longer than %s;' +
      ' Video Enlarge takes at most that. Choose a shorter video, or cut this' +
      ' one first.', [SpokenDuration(MaxSeconds)]));
  if Info.FrameCount > MaxFrames then
    RefuseUpload('video_too_many_frames', Format('This video has more than' +
      ' %s frames, the most Video Enlarge takes (each frame is enlarged as one' +
      ' picture). Choose a shorter video, or cut this one first.',
      [GroupedNumber(MaxFrames)]));
end;

{ TWebUIVideoFrameLoop }

constructor TWebUIVideoFrameLoop.Create(AFfmpeg: TWebUIFfmpeg;
  const VideoFileName: string; const AInfo: TWebUIVideoInfo; AOutWidth,
  AOutHeight, AMaxFrames: integer; const OutFileName: string;
  AStopCheck: TWebUIStopCheck);
begin
  inherited Create;
  FFfmpeg := AFfmpeg;
  FVideoFileName := VideoFileName;
  FInfo := AInfo;
  FOutWidth := AOutWidth;
  FOutHeight := AOutHeight;
  FMaxFrames := AMaxFrames;
  FOutFileName := OutFileName;
  FStopCheck := AStopCheck;
  OutFrameRate := VideoFrameRateText(FInfo);
end;

destructor TWebUIVideoFrameLoop.Destroy;
begin
  FEncoder.Free;
  FDecoder.Free;
  inherited Destroy;
end;

procedure TWebUIVideoFrameLoop.Start();
var
  FailureText: string;
begin
  SetLength(FInBytes, FInfo.Width * FInfo.Height * 3);
  SetLength(FOutBytes, FOutWidth * FOutHeight * 3);
  // One frame more than the limit: a video longer than probed is refused.
  FDecoder := TWebUIFfmpegRun.Create(FFfmpeg.Path, FfmpegRawFramesOutArguments(
    FVideoFileName, FInfo.VideoStreamIndex, VideoFrameRateText(FInfo),
    FInfo.Width, FInfo.Height, FMaxFrames + 1), csWebUIVideoStepTimeLimitMs);
  FDecoder.StopCheck := FStopCheck;
  FEncoder := TWebUIFfmpegRun.Create(FFfmpeg.Path,
    FfmpegH264FromRawFramesArguments(FOutWidth, FOutHeight, OutFrameRate,
    IntToStr(FInfo.SampleAspectNum) + '/' + IntToStr(FInfo.SampleAspectDen),
    FVideoFileName, IntToStr(int64(FInfo.FrameCount) * FInfo.FrameRateDen *
    1000000 div FInfo.FrameRateNum) + 'us',
    FInfo.AudioStreamIndex, IsVideoSoundCopied(FInfo.AudioCodec),
    FOutFileName), csWebUIVideoStepTimeLimitMs);
  FEncoder.StopCheck := FStopCheck;
  if not FDecoder.Start('The video could not be read', csVideoDamagedAdvice,
    FailureText) then Fail(FailureText);
  if not FEncoder.Start('The enlarged video was not made', csWriteAdvice,
    FailureText) then Fail(FailureText);
end;

procedure TWebUIVideoFrameLoop.Fail(const Text: string);
begin
  if Assigned(FStopCheck) and FStopCheck() then
    raise EWebUIJobCancelled.Create('cancelled');
  raise EWebUIOutputError.Create(Text);
end;

procedure TWebUIVideoFrameLoop.RestartTimeLimits();
begin
  FDecoder.RestartTimeLimit();
  FEncoder.RestartTimeLimit();
end;

procedure TWebUIVideoFrameLoop.WaitStep();
begin
  if Assigned(FStopCheck) and FStopCheck() then
    raise EWebUIJobCancelled.Create('cancelled');
  FDecoder.Service();
  FEncoder.Service();
  Sleep(1);
end;

function TWebUIVideoFrameLoop.ReadFrame(Frame: TNNetVolume): boolean;
var
  ByteCount, ReadCount, BytePos: integer;
  FailureText: string;
begin
  ByteCount := Length(FInBytes);
  ReadCount := 0;
  BytePos := 0;
  RestartTimeLimits();
  while BytePos < ByteCount do
  begin
    ReadCount := FDecoder.ReadStdout(FInBytes[BytePos], ByteCount - BytePos);
    if ReadCount > 0 then Inc(BytePos, ReadCount)
    else if ReadCount < 0 then break
    else WaitStep();
  end;
  if BytePos < ByteCount then
  begin
    // The decoder ended: after the last frame, or on an error.
    if not FDecoder.Wait('The video could not be read', csVideoDamagedAdvice,
      FailureText) then Fail(FailureText);
    if BytePos > 0 then
      Fail('The video could not be read: its last frame is incomplete.' +
        csVideoDamagedAdvice);
    Exit(false);
  end;
  Inc(FFramesRead);
  if FFramesRead > FMaxFrames then
    raise EWebUIOutputError.Create(Format('This video has more than %s frames,' +
      ' more than its index said and more than Video Enlarge takes. Choose a' +
      ' shorter video, or cut this one first.', [GroupedNumber(FMaxFrames)]));
  Frame.ReSize(FInfo.Width, FInfo.Height, 3);
  for BytePos := 0 to ByteCount - 1 do
    Frame.FData[BytePos] := FInBytes[BytePos];
  Result := true;
end;

procedure TWebUIVideoFrameLoop.WriteFrame(Frame: TNNetVolume);
var
  ByteCount, WriteCount, BytePos: integer;
  FailureText: string;
begin
  ByteCount := Length(FOutBytes);
  if (Frame.SizeX <> FOutWidth) or (Frame.SizeY <> FOutHeight) or
    (Frame.Depth <> 3) then
    raise Exception.CreateFmt('a frame of %d x %d x %d instead of %d x %d x 3',
      [Frame.SizeX, Frame.SizeY, Frame.Depth, FOutWidth, FOutHeight]);
  for BytePos := 0 to ByteCount - 1 do
    FOutBytes[BytePos] := EnsureRange(Round(Frame.FData[BytePos]), 0, 255);
  BytePos := 0;
  RestartTimeLimits();
  while BytePos < ByteCount do
  begin
    WriteCount := FEncoder.WriteStdin(FOutBytes[BytePos], ByteCount - BytePos);
    if WriteCount > 0 then Inc(BytePos, WriteCount)
    else if WriteCount < 0 then
    begin
      // The encoder no longer reads: its own sentence says why.
      FEncoder.CloseStdin();
      if not FEncoder.Wait('The enlarged video was not made', csWriteAdvice,
        FailureText) then Fail(FailureText);
      Fail('The enlarged video was not made: ffmpeg stopped taking frames.' +
        csWriteAdvice);
    end
    else WaitStep();
  end;
  Inc(FFramesWritten);
end;

procedure TWebUIVideoFrameLoop.Finish();
var
  FailureText: string;
begin
  FEncoder.CloseStdin();
  RestartTimeLimits();
  if not FEncoder.Wait('The enlarged video was not made', csWriteAdvice,
    FailureText) then Fail(FailureText);
  if FileByteSize(FOutFileName) <= 0 then
    Fail('The enlarged video was not made: ffmpeg ended without writing it.' +
      csWriteAdvice);
end;

{ TWebUIVideoUpscaleJob }

constructor TWebUIVideoUpscaleJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(csWebUIVideoUpscaleKind, ATitle, TWebUIUpscaleCheckpoint,
    ACatalogue, ASlot, AStore, AEntry, ASettings, AStepDelayMs, false, 'mp4');
  AddCompanion('poster', 'poster.png');
  FDoingText := 'enlarging the video';
  FSmallerText := 'Choose a smaller video.';
end;

function TWebUIVideoUpscaleJob.CreateSession(
  const Local: TWebUICheckpointLocal): TObject;
begin
  Result := CreateUpscaleSession(Local);
end;

function TWebUIVideoUpscaleJob.IsStopRequested(): boolean;
begin
  Result := CancelRequested;
end;

procedure TWebUIVideoUpscaleJob.TileStep(TileIndex, TileCount: integer);
begin
  CheckCancelled();
end;

procedure TWebUIVideoUpscaleJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Upscaler: TWebUIUpscaler;
  Video: TWebUIVideoInfo;
  Loop: TWebUIVideoFrameLoop;
  Frame, Enlarged: TNNetVolume;
  StartTick, LoopStartTick: QWord;
  FrameCount: integer;
begin
  StartTick := GetTickCount64();
  Upscaler := (Loaded as TWebUIUpscaleCheckpoint).Session;
  AddPhase('Reading the video');
  ReportStep(-1, 0, 0, 'Reading the video');
  if not FileExists(SourceFile.FileName) then
    raise EWebUIOutputError.Create(UploadNotHereText(wukVideo));
  try
    Prober.Probe(SourceFile.FileName, Video, @IsStopRequested);
  except
    on E: EWebUIUploadRefused do raise EWebUIOutputError.Create(E.Message);
  end;
  Loop := TWebUIVideoFrameLoop.Create(Prober.Ffmpeg, SourceFile.FileName, Video,
    Video.Width * Upscaler.Scale(), Video.Height * Upscaler.Scale(),
    Prober.MaxFrames, FileName, @IsStopRequested);
  Frame := TNNetVolume.Create;
  try
    Loop.Start();
    AddPhase('Enlarging the frames');
    // The ETA counts the frames only.
    RestartGeneratingClock();
    LoopStartTick := GetTickCount64();
    FrameCount := Video.FrameCount;
    while Loop.ReadFrame(Frame) do
    begin
      // The index may count a frame more or less than the decoder gives.
      FrameCount := Max(FrameCount, Loop.FramesRead);
      ReportStep((Loop.FramesRead - 1) / FrameCount, Loop.FramesRead,
        FrameCount, Format('Frame %d of %d', [Loop.FramesRead, FrameCount]));
      Enlarged := Upscaler.Upscale(Frame, @TileStep);
      try
        if Loop.FramesRead = 1 then
          SaveImageFromVolumeIntoPNGFile(Enlarged, CompanionTempName('poster.png'));
        Loop.WriteFrame(Enlarged);
      finally
        Enlarged.Free;
      end;
    end;
    if Loop.FramesRead = 0 then
      raise EWebUIOutputError.Create('This video holds no frames.' +
        csVideoDamagedAdvice);
    AddPhase('Finishing the video');
    ReportProgress(1, Loop.FramesRead, Loop.FramesRead, 'Finishing the video');
    Loop.Finish();
    Info.Add('frames', Loop.FramesRead);
    Info.Add('input_width', Video.Width);
    Info.Add('input_height', Video.Height);
    Info.Add('width', Video.Width * Upscaler.Scale());
    Info.Add('height', Video.Height * Upscaler.Scale());
    Info.Add('scale', Upscaler.Scale());
    Info.Add('frame_rate', VideoFrameRateText(Video));
    Info.Add('frame_rate_value', RoundedNumberJSON(Video.FrameRateNum /
      Video.FrameRateDen, 3));
    Info.Add('duration_seconds', RoundedNumberJSON(Loop.FramesRead *
      Video.FrameRateDen / Video.FrameRateNum, 3));
    if not Video.HasAudio then Info.Add('sound', 'none')
    else if IsVideoSoundCopied(Video.AudioCodec) then Info.Add('sound', 'copied')
    else Info.Add('sound', 'aac');
    Info.Add('bytes', TJSONInt64Number.Create(FileByteSize(FileName)));
    Info.Add('seconds_per_frame', RoundedNumberJSON((GetTickCount64() -
      LoopStartTick) / 1000 / Loop.FramesRead, 3));
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    Frame.Free;
    Loop.Free;
  end;
end;

function TWebUIVideoUpscaleJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The video could not be enlarged (' + Reason + '). Choose another' +
    ' video and try again.';
end;

{ TWebUIVideoUpscaleFeature }

constructor TWebUIVideoUpscaleFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
  AProber: TWebUIVideoProber);
begin
  inherited Create(ACatalogue, AStore, csWebUIVideoUpscalePath);
  FUploads := AUploads;
  FProber := AProber;
end;

function TWebUIVideoUpscaleFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Source: TWebUISourceFile;
  Upload: TWebUIUpload;
begin
  Settings := nil;
  if not FindGenerateEntry(FCatalogue, RequestObject, 'upscale',
    'image enlarge model', Entry, Status, ErrorCode, ErrorText) then
    Exit(false);
  if FProber.UnavailableText() <> '' then
    Exit(WebUIRefuse(409, 'ffmpeg_missing', FProber.UnavailableText(), Status,
      ErrorCode, ErrorText));
  if Handler.JobSystem.Jobs.ActiveCount(csWebUIVideoUpscaleKind) >=
    csWebUIMaxActiveVideoJobs then
    Exit(WebUIRefuse(429, 'video_jobs_busy', Format('%d videos are already' +
      ' being enlarged or waiting. Wait until one is done, or stop one, then' +
      ' press Enlarge video again.', [csWebUIMaxActiveVideoJobs]), Status,
      ErrorCode, ErrorText));
  Settings := TJSONObject.Create;
  // Last: it takes the upload.
  Result := CheckUploadSourceRequest(RequestObject, FUploads, wukVideo,
    'enlarge', 'Enlarge', Settings, Source, Upload, Status, ErrorCode,
    ErrorText);
  if not Result then FreeAndNil(Settings);
end;

function TWebUIVideoUpscaleFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
var
  Job: TWebUIVideoUpscaleJob;
begin
  Job := TWebUIVideoUpscaleJob.CreateForSource(WebUIJobTitle('Enlarge video',
    TJSONObject(Settings.Objects['source']).Get('name', 'video')), FCatalogue,
    Handler.JobSystem.CheckpointSlot, FStore, Entry, Settings,
    Handler.Options.TestStepDelayMs);
  Job.Prober := FProber;
  Result := Job;
end;

end.
