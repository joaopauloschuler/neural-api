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

// uwebuivideo -- videos through ffmpeg: Video Enlarge, Video Cut Out and hiding
// faces in a video:
//   TWebUIVideoProber      ffprobe on a video the page sent: its facts
//                          (TWebUIVideoInfo) and the limits of the features;
//   TWebUIVideoFrameLoop   the frame loop: one ffmpeg decodes the video to raw
//                          RGB frames on its stdout, the caller's routine
//                          turns each frame into frames it writes, one more
//                          ffmpeg per output encodes them from its stdin (an
//                          H.264 MP4; a VP9 WebM with alpha from RGBA frames)
//                          with the video's sound; no frame touches the disk;
//   TWebUIVideoSourceJob   what the video jobs share: probe, frame loop,
//                          "Frame N of M", poster, the facts of the result;
//   TWebUIVideoUpscaleJob  the Image Enlarge model of the slot on each frame;
//   TWebUIVideoCutoutJob   the Cut Out model (RVM) on each frame, its recurrent
//                          state carried from frame to frame, over a plain
//                          colour, and a WebM with transparency when ffmpeg can;
//   TWebUIVideoHideFacesJob the faces RetinaFace finds, in two readings of the
//                          video: the first finds them in every frame, the
//                          second covers those of each frame and its neighbours;
//   TWebUIVideoSourceFeature the request check the routes share;
//   TWebUIVideoUpscaleFeature POST /api/upscale/video {"upload", "name"?,
//                          "model"?, "start_seconds"?, "end_seconds"?}: an
//                          upload of POST /api/uploads/video;
//   TWebUIVideoCutoutFeature POST /api/cutout/video: these and "background"?;
//   TWebUIVideoHideFacesFeature POST /api/detect/video: these and "style"?.
// The upload is hostile input: every run on it fixes the demuxer (mov), takes
// the local file system only and gets paths the server made
// (docs/SECURITY.md "The program ffmpeg").

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, uwebuioptions, uwebuijobs,
  uwebuicheckpoints, uwebuioutputs, uwebuiuploads, uwebuiffmpeg, uwebuiupscale, uwebuicutout, uwebuidetect;

const
  csWebUIVideoUpscalePath = '/api/upscale/video';
  csWebUIVideoUpscaleKind = 'video_upscale';
  csWebUIVideoCutoutPath = '/api/cutout/video';
  csWebUIVideoCutoutKind = 'video_cutout';
  csWebUIVideoHideFacesPath = '/api/detect/video';
  csWebUIVideoHideFacesKind = 'video_detect';
  csWebUISubtitleVideoKind = 'video_subtitle';    // uwebuisubtitlevideo
  // The score, in percent, from which a face of a video is covered: lower than
  // for a picture, where the user sees and chooses the faces.
  csWebUIVideoFaceMinConfidence = 30;
  // The faces this long before and after a frame are covered in it too.
  csWebUIVideoFaceWindowSeconds = 0.5;
  // The output kinds of the video jobs (csWebUIMaxActiveVideoJobs counts them all).
  csWebUIVideoJobKinds: array[0..3] of string = (csWebUIVideoUpscaleKind,
    csWebUIVideoCutoutKind, csWebUIVideoHideFacesKind, csWebUISubtitleVideoKind);
  // ffprobe reads the container's index only: seconds even for 512 MiB.
  csWebUIVideoProbeTimeLimitMs = 60 * 1000;
  // ffprobe's JSON kept: far above the few KB of a usual video; more is refused.
  csWebUIVideoProbeOutputBytes = 4 * 1024 * 1024;
  // The longest wait on ffmpeg in the frame loop: for one frame from the
  // decoder, for the encoder to take one frame, or for the end of the encode.
  csWebUIVideoStepTimeLimitMs = 300 * 1000;
  // A frame rate within this share of the container's average is fixed.
  csWebUIVideoFrameRateTolerance = 0.01;
  // A part is decoded from this long before its first frame: a decoder that starts
  // in an open GOP or an intra refresh gives damaged frames at first.
  csWebUIVideoPrerollSeconds = 10;
  // Video jobs of all kinds queued or running at once: each holds its upload (up to
  // csWebUIMaxUploadVideoBytes) on disk until it ends.
  csWebUIMaxActiveVideoJobs = 2;

type
  // TWebUIVideoProbe through ffprobe. The limits start at the feature's
  // (csWebUIMaxVideo*, Image Enlarge's picture limits); the selftest lowers them.
  TWebUIVideoProber = class(TWebUIVideoProbe)
  private
    FFfmpeg: TWebUIFfmpeg;
    FIsCopyOnly: boolean;
    // ffprobe's stdout on FileName (stderr kept apart), at most
    // csWebUIVideoProbeOutputBytes.
    function ProbeOutput(const FileName: string;
      StopCheck: TWebUIStopCheck): string;
    // The facts in ffprobe's JSON, each number range-checked.
    procedure ReadProbeReply(const Output: string; out Info: TWebUIVideoInfo;
      out AverageRate: double);
  public
    MaxSeconds, MaxFrames, MaxSide, MaxPixels: integer;
    // AIsCopyOnly: for a video whose streams are only copied, so any size and
    // frame rate, up to csWebUIMaxSubtitleVideoSeconds of the whole file.
    constructor Create(AFfmpeg: TWebUIFfmpeg; AIsCopyOnly: boolean = false);
    function UnavailableText(): string; override;
    procedure Probe(const FileName: string; out Info: TWebUIVideoInfo;
      StopCheck: TWebUIStopCheck = nil); override;
    property Ffmpeg: TWebUIFfmpeg read FFfmpeg;
  end;

  // One video in, an H.264 MP4 out (and the files AddOutput adds): Start, then
  // ReadFrame and WriteFrame as the routine needs (any number of frames out
  // per frame in), then Finish. Freed before Finish (Stop, a failure), it ends
  // every ffmpeg run.
  TWebUIVideoFrameLoop = class(TObject)
  private
    FFfmpeg: TWebUIFfmpeg;
    FVideoFileName: string;
    FInfo: TWebUIVideoInfo;
    FOutWidth, FOutHeight: integer;
    FDecoder: TWebUIFfmpegRun;
    // One per output, in AddOutput order; [0] is the constructor's MP4.
    FEncoders: array of TWebUIFfmpegRun;
    FEncodings: array of TWebUIVideoEncoding;
    FOutFileNames: array of string;
    FInBytes, FOutBytes: array of byte;
    FFramesRead, FFramesWritten, FMaxFrames: integer;
    FStopCheck: TWebUIStopCheck;
    // Between two pipe steps: reads every stderr stream, applies the time
    // limits; raises EWebUIJobCancelled when StopCheck says so.
    procedure WaitStep();
    procedure RestartTimeLimits();
    // EWebUIJobCancelled after a Stop (a run it ended fails too), else
    // EWebUIOutputError with Text.
    procedure Fail(const Text: string);
    // The time of half HalfFrames frames in whole microseconds: "1000000us".
    function HalfFramesTimeText(HalfFrames: int64): string;
  public
    // The frame rate of the outputs ("N/D"); the video's unless changed
    // before Start (V4: more frames per second).
    OutFrameRate: string;
    // The frames to read, the whole video unless changed before Start
    // (VideoPartFrames gives them); the sound is cut to the same time.
    FirstFrame, PartFrameCount: integer;
    // VideoFileName: probed into AInfo; frames out are AOutWidth x AOutHeight;
    // OutFileName: the H.264 MP4 (output 0); '': no output, the frames are only read.
    constructor Create(AFfmpeg: TWebUIFfmpeg; const VideoFileName: string;
      const AInfo: TWebUIVideoInfo; AOutWidth, AOutHeight, AMaxFrames: integer;
      const OutFileName: string; AStopCheck: TWebUIStopCheck);
    destructor Destroy; override;
    // Before Start: one more file of Encoding, of the same size and frame rate
    // and with the sound; the result is its OutputPos for WriteFrame.
    function AddOutput(Encoding: TWebUIVideoEncoding;
      const OutFileName: string): integer;
    // Starts every run; raises EWebUIOutputError with the sentence.
    procedure Start();
    // The next frame into Frame (W, H, 3 of 0..255); false after the last.
    function ReadFrame(Frame: TNNetVolume): boolean;
    // Frame (AOutWidth, AOutHeight, 3 or 4 by the output's encoding, of
    // 0..255, rounded and clamped) to output OutputPos.
    procedure WriteFrame(Frame: TNNetVolume; OutputPos: integer = 0);
    // Ends every encode; raises EWebUIOutputError unless each file was written.
    procedure Finish();
    // Fewer frames than the whole video are to be read.
    function IsPart(): boolean;
    // The MP4 takes the video's sound as it is: only from the video's start, since
    // a copied sound starts at one of its packets, not at the first frame.
    function IsSoundCopied(): boolean;
    property FramesRead: integer read FFramesRead;
    // The frames written to output 0.
    property FramesWritten: integer read FFramesWritten;
  end;

  TWebUIVideoFrameEvent = procedure(Frame: TNNetVolume) of object;

  // A job over every frame of a video upload: probes it, starts the frame loop
  // to an MP4 (and AddOutputs' files), writes the frame ConvertFrame gives for
  // each frame (the first also as the poster), then fills the result's facts.
  TWebUIVideoSourceJob = class(TWebUIImageSourceJob)
  private
    FVideo: TWebUIVideoInfo;
    FLoop: TWebUIVideoFrameLoop;
    FFirstFrame, FFrameCount: integer;    // the part of the video
    FEvenFrame: TNNetVolume;
    function IsStopRequested(): boolean;
    // The frame ConvertFrame gives to the MP4, the first also to the poster.
    procedure WriteConvertedFrame(Frame: TNNetVolume);
  protected
    // The phase while the frames run: 'Enlarging the frames'.
    FFramesPhaseText: string;
    // The part (0..1) of the progress that BeforeFrames takes; 0 by default.
    FBeforeFramesShare: double;
    // A loop over the video's part to OutFileName ('': only read), not started:
    // every loop of one job reads the same frames.
    function CreateFrameLoop(OutWidth, OutHeight: integer;
      const OutFileName: string): TWebUIVideoFrameLoop;
    // Starts ALoop and calls OnFrame for each frame; the progress goes from
    // StartFraction to EndFraction.
    procedure RunFrameLoop(ALoop: TWebUIVideoFrameLoop; const PhaseText: string;
      StartFraction, EndFraction: double; OnFrame: TWebUIVideoFrameEvent);
    // Frame, without its last column or row where that side is odd: H.264 and
    // VP9 in 4:2:0 take even sides only.
    function FrameOfEvenSides(Frame: TNNetVolume): TNNetVolume;
    // With the model loaded and the video probed: prepares the session for
    // AVideo's frames and gives the size of the frames out.
    procedure PrepareVideo(Loaded: TWebUILoadedCheckpoint;
      const AVideo: TWebUIVideoInfo; out OutWidth, OutHeight: integer);
      virtual; abstract;
    // Before the loop starts: more outputs (Loop.AddOutput); none by default.
    procedure AddOutputs(); virtual;
    // Work on the whole video before its first frame is converted (default: nothing).
    procedure BeforeFrames(); virtual;
    // Frame (W, H, 3 of 0..255) -> the MP4's frame, which the job keeps; it
    // writes the frames of the other outputs itself.
    function ConvertFrame(Frame: TNNetVolume): TNNetVolume; virtual; abstract;
    // After the frames, also after a Stop or a failure (default: nothing).
    procedure EndFrames(); virtual;
    // The job's own facts of the result (after the common ones).
    procedure AddVideoInfo(Info: TJSONObject); virtual;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    property Loop: TWebUIVideoFrameLoop read FLoop;
  public
    // Not owned; set before the job is submitted.
    Prober: TWebUIVideoProber;
    constructor Create(const AKind, ATitle: string;
      ACheckpointClass: TWebUIOwningCheckpointClass;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // Enlarges every frame of a video upload with the Image Enlarge model.
  TWebUIVideoUpscaleJob = class(TWebUIVideoSourceJob)
  private
    FUpscaler: TWebUIUpscaler;    // the session; not owned
    FEnlarged: TNNetVolume;       // the last enlarged frame
    procedure TileStep(TileIndex, TileCount: integer);
  protected
    function CreateSession(const Local: TWebUICheckpointLocal;
      const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession; override;
    procedure PrepareVideo(Loaded: TWebUILoadedCheckpoint;
      const AVideo: TWebUIVideoInfo; out OutWidth, OutHeight: integer); override;
    function ConvertFrame(Frame: TNNetVolume): TNNetVolume; override;
    procedure EndFrames(); override;
    procedure AddVideoInfo(Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); override;
  end;

  // Cuts the subject out of every frame of a video upload with the Cut Out
  // model, its recurrent state carried across the frames of this one video:
  // an MP4 over the colour Settings.background, and with Settings.transparent
  // a WebM (VP9 with alpha) companion "transparent".
  TWebUIVideoCutoutJob = class(TWebUIVideoSourceJob)
  private
    FMatter: TWebUIMatter;        // the session; not owned
    FBackground: TWebUICutoutBackground;
    FIsTransparent: boolean;
    FTransparentOutputPos: integer;
    FCutoutImage, FComposed: TNNetVolume;
  protected
    function CreateSession(const Local: TWebUICheckpointLocal;
      const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession; override;
    procedure PrepareVideo(Loaded: TWebUILoadedCheckpoint;
      const AVideo: TWebUIVideoInfo; out OutWidth, OutHeight: integer); override;
    procedure AddOutputs(); override;
    function ConvertFrame(Frame: TNNetVolume): TNNetVolume; override;
    procedure EndFrames(); override;
    procedure AddVideoInfo(Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); override;
    destructor Destroy; override;
  end;

  // Covers the faces of a video upload as Settings.style says. The first reading
  // finds the faces of every frame; the second, of the same frames, covers in each
  // the faces found near it in time, and fails rather than write another frame.
  TWebUIVideoHideFacesJob = class(TWebUIVideoSourceJob)
  private
    FDetector: TWebUIObjectDetector;    // the session; not owned
    FFramesFaces: TWebUIFramesObjects;  // of each frame of the first reading
    FWindowFrames: integer;
    procedure FindFaces(Frame: TNNetVolume);
    procedure RefuseOtherFrames();
  protected
    function CreateSession(const Local: TWebUICheckpointLocal;
      const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession; override;
    procedure PrepareVideo(Loaded: TWebUILoadedCheckpoint;
      const AVideo: TWebUIVideoInfo; out OutWidth, OutHeight: integer); override;
    procedure BeforeFrames(); override;
    function ConvertFrame(Frame: TNNetVolume): TNNetVolume; override;
    procedure AddVideoInfo(Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); override;
  end;

  // POST <Endpoint> {"upload", "name"?, "model"?} of a video job of Task:
  // ffmpeg, the model, the bound on video jobs, CheckOwnFields, then the
  // upload. The catalogue, the stores and the prober are not owned.
  TWebUIVideoSourceFeature = class(TWebUIGenerateFeature)
  protected
    FUploads: TWebUIUploadStore;
    FProber: TWebUIVideoProber;
    FJobClass: TWebUIImageSourceJobClass;
    FTask, FModelWord, FActionWord, FButtonName, FTitlePrefix: string;
    // The feature's own request fields into Settings (here start_seconds and
    // end_seconds, also against the waiting upload); true: accepted.
    function CheckOwnFields(RequestObject, Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; virtual;
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
    procedure Submitted(); override;
  public
    // ModelWord names the model in refusals ('image enlarge model'); ActionWord
    // and ButtonName are the source sentences' ('enlarge', 'Enlarge video').
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
      AProber: TWebUIVideoProber; AJobClass: TWebUIImageSourceJobClass;
      const AEndpoint, ATask, AModelWord, AActionWord, AButtonName,
      ATitlePrefix: string);
  end;

  // POST /api/upscale/video.
  TWebUIVideoUpscaleFeature = class(TWebUIVideoSourceFeature)
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
      AProber: TWebUIVideoProber);
  end;

  // POST /api/cutout/video: "background" one of csWebUICutoutBackgrounds'
  // names (default the first).
  TWebUIVideoCutoutFeature = class(TWebUIVideoSourceFeature)
  protected
    function CheckOwnFields(RequestObject, Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
      AProber: TWebUIVideoProber);
  end;

  // POST /api/detect/video: "style" as in POST /api/detect/hide.
  TWebUIVideoHideFacesFeature = class(TWebUIVideoSourceFeature)
  protected
    function CheckOwnFields(RequestObject, Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
      AProber: TWebUIVideoProber);
  end;

// '' when videos can be read and made with Ffmpeg, else the sentence of the refusal.
function VideoUnavailableText(Ffmpeg: TWebUIFfmpeg): string;
// Counts one more start of a video job of any kind against csWebUIMaxActiveVideoJobs;
// false with video_jobs_busy. After true: ReleaseVideoStart once the job is
// submitted or refused.
function ReserveVideoStart(Jobs: TWebUIJobList; const ButtonName: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
procedure ReleaseVideoStart();
// "N/D" of Info's frame rate.
function VideoFrameRateText(const Info: TWebUIVideoInfo): string;
// True when the MP4 takes the sound codec as it is (and browsers play it).
function IsVideoSoundCopied(const AudioCodec: string): boolean;
// The frames of Info's video from Settings' start_seconds (absent: 0) to end_seconds
// (absent: the end), each the nearest; false with the refusal when outside or empty.
function VideoPartFrames(const Info: TWebUIVideoInfo; Settings: TJSONObject;
  out FirstFrame, PartFrameCount: integer;
  out ErrorCode, ErrorText: string): boolean;

implementation

uses
  Math, syncobjs, jsonparser, neuraldatasets, uwebuihttp;

var
  // The bound on video jobs of all kinds: a start counts from its check to
  // its submit (VideoStartsReserved), so two requests cannot both pass.
  VideoStartLock: TCriticalSection;
  VideoStartsReserved: integer = 0;

procedure ReleaseVideoStart();
begin
  VideoStartLock.Enter;
  try
    Dec(VideoStartsReserved);
  finally
    VideoStartLock.Leave;
  end;
end;

function ReserveVideoStart(Jobs: TWebUIJobList; const ButtonName: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  KindPos, ActiveCount: integer;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  VideoStartLock.Enter;
  try
    ActiveCount := VideoStartsReserved;
    for KindPos := 0 to High(csWebUIVideoJobKinds) do
      Inc(ActiveCount, Jobs.ActiveCount(csWebUIVideoJobKinds[KindPos]));
    Result := ActiveCount < csWebUIMaxActiveVideoJobs;
    if Result then Inc(VideoStartsReserved);
  finally
    VideoStartLock.Leave;
  end;
  if not Result then
    WebUIRefuse(429, 'video_jobs_busy', Format('%d videos are already' +
      ' being made or waiting (Image Enlarge, Cut Out, Find Objects and' +
      ' Transcribe together). Wait until one is done, or stop one, then press' +
      ' %s again.', [csWebUIMaxActiveVideoJobs, ButtonName]), Status,
      ErrorCode, ErrorText);
end;

const
  csVideoDamagedAdvice = ' Choose another file, or save this video again.';
  csVideoDamagedText = 'This video file is damaged or incomplete, so this' +
    ' program cannot read it.' + csVideoDamagedAdvice;
  csWriteAdvice = ' Try again; if it fails again, choose another video.';
  csNotMadeText = 'The new video was not made';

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

function VideoPartFrames(const Info: TWebUIVideoInfo; Settings: TJSONObject;
  out FirstFrame, PartFrameCount: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  EndFrame: integer;

  // The nearest frame to the time Name (a half goes up, as in the page).
  function FrameAt(const Name: string; AbsentFrame: integer): integer;
  begin
    if Settings.Find(Name) = nil then Exit(AbsentFrame);
    Result := Trunc(Settings.Floats[Name] * Info.FrameRateNum /
      Info.FrameRateDen + 0.5);
  end;

  function Refuse(const Code, Text: string): boolean;
  begin
    ErrorCode := Code;
    ErrorText := Text;
    Result := false;
  end;

  function RefuseTime(const Name, Caption: string): boolean;
  begin
    Result := Refuse(Name + '_out_of_range', Format('This video is %s seconds' +
      ' long. Choose a %s time within it.', [FormatFloat('0.###',
      Info.FrameCount * Info.FrameRateDen / Info.FrameRateNum), Caption]));
  end;

begin
  ErrorCode := '';
  ErrorText := '';
  FirstFrame := FrameAt('start_seconds', 0);
  EndFrame := FrameAt('end_seconds', Info.FrameCount);
  PartFrameCount := 0;
  // One frame more: the length as the page or a player shows it is rounded.
  if EndFrame > Info.FrameCount + 1 then
    Exit(RefuseTime('end_seconds', 'To'));
  if FirstFrame >= Info.FrameCount then
    Exit(RefuseTime('start_seconds', 'From'));
  PartFrameCount := Min(EndFrame, Info.FrameCount) - FirstFrame;
  if PartFrameCount <= 0 then
    Exit(Refuse('video_part_empty', 'The part must hold at least one frame.' +
      ' Choose a To time later than From.'));
  Result := true;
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

constructor TWebUIVideoProber.Create(AFfmpeg: TWebUIFfmpeg;
  AIsCopyOnly: boolean);
begin
  inherited Create;
  FFfmpeg := AFfmpeg;
  MaxSeconds := csWebUIMaxVideoSeconds;
  MaxFrames := csWebUIMaxVideoFrames;
  MaxSide := csWebUIUpscaleMaxSide;
  MaxPixels := csWebUIUpscaleMaxPixels;
  FIsCopyOnly := AIsCopyOnly;
  if not FIsCopyOnly then exit;
  MaxSeconds := csWebUIMaxSubtitleVideoSeconds;
  MaxFrames := MaxInt - 1;
  MaxSide := MaxInt;
  MaxPixels := MaxInt;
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
  Stream, Disposition, Container: TJSONObject;
  StreamPos, AverageNum, AverageDen, Divisor: integer;
  StreamFrames, BestFrames, Number, SoundStart: double;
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
  SoundStart := 0;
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
        SoundStart := JSONTextNumber(Stream, 'start_time');
      end;
    end;
    if Chosen = nil then
      RefuseUpload('video_no_picture', 'This file holds no moving picture,' +
        ' only sound or data. Choose a video file.');
    Info.VideoStreamIndex := Count(JSONTextNumber(Chosen, 'index'), 65535);
    Info.VideoCodec := Chosen.Get('codec_name', '');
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
    if TJSONObject(Reply).Find('format') is TJSONObject then
    begin
      Container := TJSONObject(Reply).Objects['format'];
      // The whole file: its picture may start late or end before the sound.
      if (Number = 0) or FIsCopyOnly then
        Number := JSONTextNumber(Container, 'duration');
      SoundStart := SoundStart - JSONTextNumber(Container, 'start_time');
      if Info.HasAudio and not IsNan(SoundStart) then
        Info.SoundDelaySeconds := EnsureRange(SoundStart, 0, MaxSeconds);
    end;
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
  if not FIsCopyOnly and ((RateValue < csWebUIMinVideoFrameRate) or
    (RateValue > csWebUIMaxVideoFrameRate) or ((AverageRate > 0) and
    (Abs(AverageRate - RateValue) > csWebUIVideoFrameRateTolerance *
    RateValue))) then
    RefuseUpload('video_frame_rate', Format('This video has no fixed frame' +
      ' rate between %d and %d frames a second, so this program cannot keep' +
      ' its timing. Save it again with a fixed frame rate (for example 30' +
      ' frames a second), then choose it again.', [csWebUIMinVideoFrameRate,
      csWebUIMaxVideoFrameRate]));
  if (Info.Width > MaxSide) or (Info.Height > MaxSide) or
    (int64(Info.Width) * Info.Height > MaxPixels) then
    RefuseUpload('video_too_large', Format('This video is %s × %s pixels;' +
      ' this program takes video frames of at most %s pixels a side and %s' +
      ' pixels in all, as it does for a picture. Choose a smaller video.',
      [GroupedNumber(Info.Width), GroupedNumber(Info.Height),
      GroupedNumber(MaxSide), GroupedNumber(MaxPixels)]));
  if Info.FrameCount <= 0 then
    Info.FrameCount := Round(Min(Info.DurationSeconds * RateValue,
      MaxFrames + 1.0));
  if (Info.DurationSeconds <= 0) and (RateValue > 0) then
    Info.DurationSeconds := Info.FrameCount / RateValue;
  if Info.FrameCount <= 0 then
    RefuseUpload('video_damaged', 'This video holds no frames.' +
      csVideoDamagedAdvice);
  if Info.DurationSeconds > MaxSeconds then
    RefuseUpload('video_too_long', Format('This video is longer than %s;' +
      ' this program takes videos of at most that. Choose a shorter video, or' +
      ' cut this one first.', [SpokenDuration(MaxSeconds)]));
  if Info.FrameCount > MaxFrames then
    RefuseUpload('video_too_many_frames', Format('This video has more than' +
      ' %s frames, the most this program takes (each frame is one picture''s' +
      ' work). Choose a shorter video, or cut this one first.',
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
  FStopCheck := AStopCheck;
  OutFrameRate := VideoFrameRateText(FInfo);
  PartFrameCount := FInfo.FrameCount;
  if OutFileName <> '' then AddOutput(wveH264Mp4, OutFileName);
end;

destructor TWebUIVideoFrameLoop.Destroy;
var
  OutputPos: integer;
begin
  for OutputPos := 0 to High(FEncoders) do FEncoders[OutputPos].Free;
  FDecoder.Free;
  inherited Destroy;
end;

function TWebUIVideoFrameLoop.AddOutput(Encoding: TWebUIVideoEncoding;
  const OutFileName: string): integer;
begin
  Result := Length(FEncodings);
  SetLength(FEncodings, Result + 1);
  SetLength(FOutFileNames, Result + 1);
  SetLength(FEncoders, Result + 1);
  FEncodings[Result] := Encoding;
  FOutFileNames[Result] := OutFileName;
  FEncoders[Result] := nil;
end;

function TWebUIVideoFrameLoop.HalfFramesTimeText(HalfFrames: int64): string;
var
  RateTime: int64;
begin
  // Divided in two steps: the product of all three may not fit an int64.
  RateTime := HalfFrames * FInfo.FrameRateDen;
  Result := IntToStr(RateTime div FInfo.FrameRateNum * 500000 +
    RateTime mod FInfo.FrameRateNum * 500000 div FInfo.FrameRateNum) + 'us';
end;

function TWebUIVideoFrameLoop.IsPart(): boolean;
begin
  Result := (FirstFrame > 0) or (PartFrameCount < FInfo.FrameCount);
end;

function TWebUIVideoFrameLoop.IsSoundCopied(): boolean;
begin
  Result := (FirstFrame = 0) and IsVideoSoundCopied(FInfo.AudioCodec);
end;

procedure TWebUIVideoFrameLoop.Start();
var
  FailureText, SeekTime, SoundStart: string;
  OutputPos, SeekFrame, MaxFramesToRead: integer;
begin
  SetLength(FInBytes, FInfo.Width * FInfo.Height * 3);
  SetLength(FOutBytes, FOutWidth * FOutHeight * 4);
  // One frame more than the limit: a video longer than probed is refused.
  MaxFramesToRead := FMaxFrames + 1;
  if IsPart() then MaxFramesToRead := PartFrameCount;
  SeekFrame := Max(0, FirstFrame - Round(csWebUIVideoPrerollSeconds *
    FInfo.FrameRateNum / FInfo.FrameRateDen));
  SeekTime := '';
  if SeekFrame > 0 then SeekTime := HalfFramesTimeText(2 * SeekFrame - 1);
  SoundStart := '';
  if FirstFrame > 0 then SoundStart := HalfFramesTimeText(2 * FirstFrame);
  FDecoder := TWebUIFfmpegRun.Create(FFfmpeg.Path, FfmpegRawFramesOutArguments(
    FVideoFileName, FInfo.VideoStreamIndex, VideoFrameRateText(FInfo),
    FInfo.Width, FInfo.Height, MaxFramesToRead, SeekTime,
    FirstFrame - SeekFrame), csWebUIVideoStepTimeLimitMs);
  FDecoder.StopCheck := FStopCheck;
  for OutputPos := 0 to High(FEncoders) do
  begin
    FEncoders[OutputPos] := TWebUIFfmpegRun.Create(FFfmpeg.Path,
      FfmpegVideoFromRawFramesArguments(FEncodings[OutputPos], FOutWidth,
      FOutHeight, OutFrameRate, IntToStr(FInfo.SampleAspectNum) + '/' +
      IntToStr(FInfo.SampleAspectDen), FVideoFileName,
      HalfFramesTimeText(2 * PartFrameCount), FInfo.AudioStreamIndex,
      IsSoundCopied(), FOutFileNames[OutputPos], SoundStart), csWebUIVideoStepTimeLimitMs);
    FEncoders[OutputPos].StopCheck := FStopCheck;
  end;
  if not FDecoder.Start('The video could not be read', csVideoDamagedAdvice,
    FailureText) then Fail(FailureText);
  for OutputPos := 0 to High(FEncoders) do
    if not FEncoders[OutputPos].Start(csNotMadeText, csWriteAdvice,
      FailureText) then Fail(FailureText);
end;

procedure TWebUIVideoFrameLoop.Fail(const Text: string);
begin
  if Assigned(FStopCheck) and FStopCheck() then
    raise EWebUIJobCancelled.Create('cancelled');
  raise EWebUIOutputError.Create(Text);
end;

procedure TWebUIVideoFrameLoop.RestartTimeLimits();
var
  OutputPos: integer;
begin
  FDecoder.RestartTimeLimit();
  for OutputPos := 0 to High(FEncoders) do
    FEncoders[OutputPos].RestartTimeLimit();
end;

procedure TWebUIVideoFrameLoop.WaitStep();
var
  OutputPos: integer;
begin
  if Assigned(FStopCheck) and FStopCheck() then
    raise EWebUIJobCancelled.Create('cancelled');
  FDecoder.Service();
  for OutputPos := 0 to High(FEncoders) do FEncoders[OutputPos].Service();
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
      ' more than its index said and more than this program takes. Choose a' +
      ' shorter video, or cut this one first.', [GroupedNumber(FMaxFrames)]));
  Frame.ReSize(FInfo.Width, FInfo.Height, 3);
  for BytePos := 0 to ByteCount - 1 do
    Frame.FData[BytePos] := FInBytes[BytePos];
  Result := true;
end;

procedure TWebUIVideoFrameLoop.WriteFrame(Frame: TNNetVolume;
  OutputPos: integer);
var
  Depth, ByteCount, WriteCount, BytePos: integer;
  Encoder: TWebUIFfmpegRun;
  FailureText: string;
begin
  Depth := VideoEncodingDepth(FEncodings[OutputPos]);
  Encoder := FEncoders[OutputPos];
  ByteCount := FOutWidth * FOutHeight * Depth;
  if (Frame.SizeX <> FOutWidth) or (Frame.SizeY <> FOutHeight) or
    (Frame.Depth <> Depth) then
    raise Exception.CreateFmt('a frame of %d x %d x %d instead of %d x %d x %d',
      [Frame.SizeX, Frame.SizeY, Frame.Depth, FOutWidth, FOutHeight, Depth]);
  for BytePos := 0 to ByteCount - 1 do
    FOutBytes[BytePos] := EnsureRange(Round(Frame.FData[BytePos]), 0, 255);
  BytePos := 0;
  RestartTimeLimits();
  while BytePos < ByteCount do
  begin
    WriteCount := Encoder.WriteStdin(FOutBytes[BytePos], ByteCount - BytePos);
    if WriteCount > 0 then Inc(BytePos, WriteCount)
    else if WriteCount < 0 then
    begin
      // The encoder no longer reads: its own sentence says why.
      Encoder.CloseStdin();
      if not Encoder.Wait(csNotMadeText, csWriteAdvice, FailureText) then
        Fail(FailureText);
      Fail(csNotMadeText + ': ffmpeg stopped taking frames.' + csWriteAdvice);
    end
    else WaitStep();
  end;
  if OutputPos = 0 then Inc(FFramesWritten);
end;

procedure TWebUIVideoFrameLoop.Finish();
var
  FailureText: string;
  OutputPos: integer;
begin
  for OutputPos := 0 to High(FEncoders) do FEncoders[OutputPos].CloseStdin();
  for OutputPos := 0 to High(FEncoders) do
  begin
    RestartTimeLimits();
    if not FEncoders[OutputPos].Wait(csNotMadeText, csWriteAdvice,
      FailureText) then Fail(FailureText);
    if FileByteSize(FOutFileNames[OutputPos]) <= 0 then
      Fail(csNotMadeText + ': ffmpeg ended without writing it.' +
        csWriteAdvice);
  end;
end;

{ TWebUIVideoSourceJob }

constructor TWebUIVideoSourceJob.Create(const AKind, ATitle: string;
  ACheckpointClass: TWebUIOwningCheckpointClass;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(AKind, ATitle, ACheckpointClass, ACatalogue, ASlot, AStore,
    AEntry, ASettings, AStepDelayMs, false, 'mp4');
  AddCompanion('poster', 'poster.png');
  FSmallerText := 'Choose a smaller video.';
  FEvenFrame := TNNetVolume.Create;
end;

destructor TWebUIVideoSourceJob.Destroy;
begin
  FEvenFrame.Free;
  inherited Destroy;
end;

function TWebUIVideoSourceJob.IsStopRequested(): boolean;
begin
  Result := CancelRequested;
end;

procedure TWebUIVideoSourceJob.AddOutputs();
begin
end;

procedure TWebUIVideoSourceJob.BeforeFrames();
begin
end;

procedure TWebUIVideoSourceJob.EndFrames();
begin
end;

procedure TWebUIVideoSourceJob.AddVideoInfo(Info: TJSONObject);
begin
end;

function TWebUIVideoSourceJob.CreateFrameLoop(OutWidth, OutHeight: integer;
  const OutFileName: string): TWebUIVideoFrameLoop;
begin
  Result := TWebUIVideoFrameLoop.Create(Prober.Ffmpeg, SourceFile.FileName,
    FVideo, OutWidth, OutHeight, Prober.MaxFrames, OutFileName,
    @IsStopRequested);
  Result.FirstFrame := FFirstFrame;
  Result.PartFrameCount := FFrameCount;
end;

procedure TWebUIVideoSourceJob.RunFrameLoop(ALoop: TWebUIVideoFrameLoop;
  const PhaseText: string; StartFraction, EndFraction: double;
  OnFrame: TWebUIVideoFrameEvent);
var
  Frame: TNNetVolume;
  ShownCount: integer;
begin
  Frame := TNNetVolume.Create;
  try
    ALoop.Start();
    ShownCount := FFrameCount;
    while ALoop.ReadFrame(Frame) do
    begin
      // The index may count a frame more or less than the decoder gives.
      ShownCount := Max(ShownCount, ALoop.FramesRead);
      // With the first frame: the detail still names a frame of the reading before.
      if ALoop.FramesRead = 1 then AddPhase(PhaseText);
      ReportStep(StartFraction + (EndFraction - StartFraction) *
        (ALoop.FramesRead - 1) / ShownCount, ALoop.FramesRead, ShownCount,
        Format('Frame %d of %d', [ALoop.FramesRead, ShownCount]));
      OnFrame(Frame);
    end;
  finally
    Frame.Free;
  end;
end;

function TWebUIVideoSourceJob.FrameOfEvenSides(Frame: TNNetVolume): TNNetVolume;
begin
  if not (Odd(Frame.SizeX) or Odd(Frame.SizeY)) then Exit(Frame);
  FEvenFrame.CopyCropping(Frame, 0, 0, Frame.SizeX and not 1,
    Frame.SizeY and not 1);
  Result := FEvenFrame;
end;

procedure TWebUIVideoSourceJob.WriteConvertedFrame(Frame: TNNetVolume);
var
  OutFrame: TNNetVolume;
begin
  OutFrame := ConvertFrame(Frame);
  if FLoop.FramesRead = 1 then
    SaveImageFromVolumeIntoPNGFile(OutFrame, CompanionTempName('poster.png'));
  FLoop.WriteFrame(OutFrame);
end;

procedure TWebUIVideoSourceJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  StartTick, LoopStartTick: QWord;
  OutWidth, OutHeight: integer;
  PartErrorCode, PartErrorText: string;
begin
  StartTick := GetTickCount64();
  AddPhase('Reading the video');
  ReportStep(-1, 0, 0, 'Reading the video');
  if not FileExists(SourceFile.FileName) then
    raise EWebUIOutputError.Create(UploadNotHereText(wukVideo));
  try
    Prober.Probe(SourceFile.FileName, FVideo, @IsStopRequested);
  except
    on E: EWebUIUploadRefused do raise EWebUIOutputError.Create(E.Message);
  end;
  // The request check already refused these for the same facts.
  if not VideoPartFrames(FVideo, Settings, FFirstFrame, FFrameCount,
    PartErrorCode, PartErrorText) then
    raise EWebUIOutputError.Create(PartErrorText);
  PrepareVideo(Loaded, FVideo, OutWidth, OutHeight);
  FLoop := CreateFrameLoop(OutWidth, OutHeight, FileName);
  try
    try
      AddOutputs();
      // The ETA counts the frames only.
      RestartGeneratingClock();
      LoopStartTick := GetTickCount64();
      BeforeFrames();
      RunFrameLoop(FLoop, FFramesPhaseText, FBeforeFramesShare, 1,
        @WriteConvertedFrame);
    finally
      EndFrames();
    end;
    if FLoop.FramesRead = 0 then
      raise EWebUIOutputError.Create('This video holds no frames.' +
        csVideoDamagedAdvice);
    AddPhase('Finishing the video');
    ReportProgress(1, FLoop.FramesRead, FLoop.FramesRead, 'Finishing the video');
    FLoop.Finish();
    Info.Add('frames', FLoop.FramesRead);
    Info.Add('input_width', FVideo.Width);
    Info.Add('input_height', FVideo.Height);
    Info.Add('width', OutWidth);
    Info.Add('height', OutHeight);
    Info.Add('frame_rate', VideoFrameRateText(FVideo));
    Info.Add('frame_rate_value', RoundedNumberJSON(FVideo.FrameRateNum /
      FVideo.FrameRateDen, 3));
    Info.Add('duration_seconds', RoundedNumberJSON(FLoop.FramesRead *
      FVideo.FrameRateDen / FVideo.FrameRateNum, 3));
    if FLoop.IsPart() then
    begin
      Info.Add('start_seconds', RoundedNumberJSON(FFirstFrame *
        FVideo.FrameRateDen / FVideo.FrameRateNum, 3));
      Info.Add('end_seconds', RoundedNumberJSON((FFirstFrame +
        FLoop.FramesRead) * FVideo.FrameRateDen / FVideo.FrameRateNum, 3));
    end;
    if not FVideo.HasAudio then Info.Add('sound', 'none')
    else if FLoop.IsSoundCopied() then Info.Add('sound', 'copied')
    else Info.Add('sound', 'aac');
    Info.Add('bytes', TJSONInt64Number.Create(FileByteSize(FileName)));
    AddVideoInfo(Info);
    Info.Add('seconds_per_frame', RoundedNumberJSON((GetTickCount64() -
      LoopStartTick) / 1000 / FLoop.FramesRead, 3));
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    FreeAndNil(FLoop);
  end;
end;

{ TWebUIVideoUpscaleJob }

constructor TWebUIVideoUpscaleJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(csWebUIVideoUpscaleKind, ATitle, TWebUIUpscaleCheckpoint,
    ACatalogue, ASlot, AStore, AEntry, ASettings, AStepDelayMs);
  FDoingText := 'enlarging the video';
  FFramesPhaseText := 'Enlarging the frames';
end;

function TWebUIVideoUpscaleJob.CreateSession(
  const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := CreateUpscaleSession(Local, OpenCL);
end;

procedure TWebUIVideoUpscaleJob.TileStep(TileIndex, TileCount: integer);
begin
  CheckCancelled();
end;

procedure TWebUIVideoUpscaleJob.PrepareVideo(Loaded: TWebUILoadedCheckpoint;
  const AVideo: TWebUIVideoInfo; out OutWidth, OutHeight: integer);
begin
  FUpscaler := (Loaded as TWebUIUpscaleCheckpoint).Session;
  OutWidth := AVideo.Width * FUpscaler.Scale();
  OutHeight := AVideo.Height * FUpscaler.Scale();
end;

function TWebUIVideoUpscaleJob.ConvertFrame(Frame: TNNetVolume): TNNetVolume;
begin
  FreeAndNil(FEnlarged);
  FEnlarged := FUpscaler.Upscale(Frame, @TileStep);
  Result := FEnlarged;
end;

procedure TWebUIVideoUpscaleJob.EndFrames();
begin
  FreeAndNil(FEnlarged);
end;

procedure TWebUIVideoUpscaleJob.AddVideoInfo(Info: TJSONObject);
begin
  Info.Add('scale', FUpscaler.Scale());
end;

function TWebUIVideoUpscaleJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The video could not be enlarged (' + Reason + '). Choose another' +
    ' video and try again.';
end;

{ TWebUIVideoCutoutJob }

constructor TWebUIVideoCutoutJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(csWebUIVideoCutoutKind, ATitle, TWebUICutoutCheckpoint,
    ACatalogue, ASlot, AStore, AEntry, ASettings, AStepDelayMs);
  FDoingText := 'cutting out the video';
  FFramesPhaseText := 'Cutting out the frames';
  // The feature checked the name.
  FBackground := csWebUICutoutBackgrounds[Max(0, CutoutBackgroundIndex(
    Settings.Get('background', '')))];
  FIsTransparent := Settings.Get('transparent', false);
  if FIsTransparent then AddCompanion('transparent', 'webm');
  FCutoutImage := TNNetVolume.Create;
  FComposed := TNNetVolume.Create;
end;

destructor TWebUIVideoCutoutJob.Destroy;
begin
  FComposed.Free;
  FCutoutImage.Free;
  inherited Destroy;
end;

function TWebUIVideoCutoutJob.CreateSession(
  const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := CreateMatterSession(Local, OpenCL);
end;

procedure TWebUIVideoCutoutJob.PrepareVideo(Loaded: TWebUILoadedCheckpoint;
  const AVideo: TWebUIVideoInfo; out OutWidth, OutHeight: integer);
var
  ShapeText: string;
begin
  OutWidth := AVideo.Width and not 1;
  OutHeight := AVideo.Height and not 1;
  ShapeText := CutoutShapeText('video', AVideo.Width, AVideo.Height, OutWidth,
    OutHeight);
  if ShapeText <> '' then raise EWebUIOutputError.Create(ShapeText);
  FMatter := (Loaded as TWebUICutoutCheckpoint).Session;
  if FMatter.NeedsBuild(OutWidth, OutHeight) then
    BuildModelForSize(@FMatter.Build, OutWidth, OutHeight);
  ReportSessionCompute(FMatter);
  // One video is one clip for RVM: its state starts empty here only.
  FMatter.ResetState();
end;

procedure TWebUIVideoCutoutJob.AddOutputs();
begin
  if FIsTransparent then
    FTransparentOutputPos := Loop.AddOutput(wveVp9AlphaWebm,
      CompanionTempName('webm'));
end;

function TWebUIVideoCutoutJob.ConvertFrame(Frame: TNNetVolume): TNNetVolume;
begin
  FMatter.CutOut(FrameOfEvenSides(Frame), FCutoutImage);
  if FIsTransparent then Loop.WriteFrame(FCutoutImage, FTransparentOutputPos);
  ComposeOverBackground(FCutoutImage, FBackground, FComposed);
  Result := FComposed;
end;

procedure TWebUIVideoCutoutJob.EndFrames();
begin
  if FMatter <> nil then FMatter.ReleaseOutputs();
end;

procedure TWebUIVideoCutoutJob.AddVideoInfo(Info: TJSONObject);
begin
  Info.Add('background', FBackground.Name);
  Info.Add('transparent', FIsTransparent);
  if FIsTransparent then
    Info.Add('transparent_bytes', TJSONInt64Number.Create(FileByteSize(
      CompanionTempName('webm'))));
  FMatter.AddInfo(Info);
end;

function TWebUIVideoCutoutJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The video could not be cut out (' + Reason + '). Choose another' +
    ' video and try again.';
end;

{ TWebUIVideoHideFacesJob }

constructor TWebUIVideoHideFacesJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(csWebUIVideoHideFacesKind, ATitle, TWebUIDetectCheckpoint,
    ACatalogue, ASlot, AStore, AEntry, ASettings, AStepDelayMs);
  FDoingText := 'hiding the faces';
  FFramesPhaseText := 'Covering faces';
  // The net takes far longer for a frame than reading and writing it does.
  FBeforeFramesShare := 0.9;
end;

function TWebUIVideoHideFacesJob.CreateSession(
  const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := CreateDetectorSession(Local, OpenCL);
end;

procedure TWebUIVideoHideFacesJob.PrepareVideo(Loaded: TWebUILoadedCheckpoint;
  const AVideo: TWebUIVideoInfo; out OutWidth, OutHeight: integer);
begin
  OutWidth := AVideo.Width and not 1;
  OutHeight := AVideo.Height and not 1;
  if (OutWidth = 0) or (OutHeight = 0) then
    raise EWebUIOutputError.Create(Format('This video is %d × %d pixels, too' +
      ' narrow to hide faces in. Choose another video.', [AVideo.Width,
      AVideo.Height]));
  FDetector := (Loaded as TWebUIDetectCheckpoint).Session;
  FWindowFrames := Ceil(csWebUIVideoFaceWindowSeconds * AVideo.FrameRateNum /
    AVideo.FrameRateDen);
end;

procedure TWebUIVideoHideFacesJob.FindFaces(Frame: TNNetVolume);
begin
  Frame := FrameOfEvenSides(Frame);
  SetLength(FFramesFaces, Length(FFramesFaces) + 1);
  FFramesFaces[High(FFramesFaces)] := JoinedFaces(FDetector.FindObjects(Frame,
    csWebUIVideoFaceMinConfidence / 100), Frame.SizeX, Frame.SizeY);
end;

procedure TWebUIVideoHideFacesJob.BeforeFrames();
var
  SearchLoop: TWebUIVideoFrameLoop;
begin
  FDetector.IsForHiding := true;
  SearchLoop := CreateFrameLoop(0, 0, '');
  try
    RunFrameLoop(SearchLoop, 'Finding faces', 0, FBeforeFramesShare, @FindFaces);
  finally
    SearchLoop.Free;
    // The picture jobs use the same session.
    FDetector.IsForHiding := false;
  end;
end;

procedure TWebUIVideoHideFacesJob.RefuseOtherFrames();
begin
  raise EWebUIOutputError.Create('This video could not be read the same way' +
    ' twice, so a face could stay visible. Save this video again, then choose' +
    ' it again.');
end;

function TWebUIVideoHideFacesJob.ConvertFrame(Frame: TNNetVolume): TNNetVolume;
begin
  if Loop.FramesRead > Length(FFramesFaces) then RefuseOtherFrames();
  Result := FrameOfEvenSides(Frame);
  HideAreas(Result, FacesToCover(FFramesFaces, Loop.FramesRead - 1,
    FWindowFrames, Result.SizeX, Result.SizeY),
    Settings.Get('style', '') = csWebUIDetectPixelsStyle);
end;

procedure TWebUIVideoHideFacesJob.AddVideoInfo(Info: TJSONObject);
var
  FramePos, FramesWithFaces, MaxFaceCount: integer;
begin
  if Loop.FramesRead <> Length(FFramesFaces) then RefuseOtherFrames();
  FramesWithFaces := 0;
  MaxFaceCount := 0;
  for FramePos := 0 to High(FFramesFaces) do
  begin
    if Length(FFramesFaces[FramePos]) > 0 then Inc(FramesWithFaces);
    MaxFaceCount := Max(MaxFaceCount, DistinctFaceCount(FFramesFaces[FramePos]));
  end;
  Info.Add('style', Settings.Get('style', ''));
  Info.Add('frames_with_faces', FramesWithFaces);
  Info.Add('faces_max', MaxFaceCount);
end;

function TWebUIVideoHideFacesJob.GenerateFailureText(
  const Reason: string): string;
begin
  Result := 'The faces could not be hidden (' + Reason + '). Choose another' +
    ' video and try again.';
end;

{ TWebUIVideoSourceFeature }

constructor TWebUIVideoSourceFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
  AProber: TWebUIVideoProber; AJobClass: TWebUIImageSourceJobClass;
  const AEndpoint, ATask, AModelWord, AActionWord, AButtonName,
  ATitlePrefix: string);
begin
  inherited Create(ACatalogue, AStore, AEndpoint);
  FUploads := AUploads;
  FProber := AProber;
  FJobClass := AJobClass;
  FTask := ATask;
  FModelWord := AModelWord;
  FActionWord := AActionWord;
  FButtonName := AButtonName;
  FTitlePrefix := ATitlePrefix;
end;

function TWebUIVideoSourceFeature.CheckOwnFields(RequestObject,
  Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
const
  csNames: array[0..1] of string = ('start_seconds', 'end_seconds');
  csCaptions: array[0..1] of string = ('From', 'To');
var
  Node, UploadNode: TJSONData;
  Upload: TWebUIUpload;
  NamePos, FirstFrame, PartFrameCount: integer;
begin
  for NamePos := 0 to High(csNames) do
  begin
    if not CheckAdvancedNumber(RequestObject, csNames[NamePos],
      csCaptions[NamePos], 0, csWebUIMaxVideoSeconds, false, Node, Status,
      ErrorCode, ErrorText, ' Give a time in seconds within the video, or' +
      ' choose the whole video.') then Exit(false);
    if Node <> nil then Settings.Add(csNames[NamePos], Node.Clone);
  end;
  Upload := Default(TWebUIUpload);
  // An upload that is not there is refused when it is taken.
  UploadNode := FindRequestValue(RequestObject, 'upload');
  if not ((UploadNode is TJSONString) and
    FUploads.Find(UploadNode.AsString, Upload) and (Upload.Kind = wukVideo)) then
    Exit(true);
  Result := VideoPartFrames(Upload.Video, Settings, FirstFrame, PartFrameCount,
    ErrorCode, ErrorText);
  if not Result then Status := 400;
end;

function TWebUIVideoSourceFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Source: TWebUISourceFile;
  Upload: TWebUIUpload;

  // wrong_model for a model of FTask that takes pictures only.
  function PicturesOnlyText(): string;
  var
    PictureEntry, VideoEntry: TWebUICheckpointEntry;
  begin
    Result := ErrorText;
    PictureEntry := FCatalogue.FindById(FindRequestValue(RequestObject,
      'model').AsString);
    VideoEntry := FCatalogue.Recommended(FTask, @IsWebUIVideoEntry);
    if (PictureEntry <> nil) and (PictureEntry.Task = FTask) and
      (VideoEntry <> nil) then
      Result := Format('%s can %s images, not videos. Choose %s.',
        [PictureEntry.Name, FActionWord, VideoEntry.Name]);
  end;

begin
  Settings := nil;
  Entry := nil;
  if FProber.UnavailableText() <> '' then
    Exit(WebUIRefuse(409, 'ffmpeg_missing', FProber.UnavailableText(), Status,
      ErrorCode, ErrorText));
  if not FindGenerateEntry(FCatalogue, RequestObject, FTask, FModelWord, Entry,
    Status, ErrorCode, ErrorText, @IsWebUIVideoEntry) then
  begin
    if ErrorCode = 'wrong_model' then ErrorText := PicturesOnlyText();
    Exit(false);
  end;
  if not ReserveVideoStart(Handler.JobSystem.Jobs, FButtonName, Status,
    ErrorCode, ErrorText) then Exit(false);
  Result := false;
  Settings := TJSONObject.Create;
  try
    Result := CheckOwnFields(RequestObject, Settings, Status, ErrorCode,
      ErrorText);
    // Last: it takes the upload.
    if Result then
      Result := CheckUploadSourceRequest(RequestObject, FUploads, wukVideo,
        FActionWord, FButtonName, Settings, Source, Upload, Status, ErrorCode,
        ErrorText);
  finally
    // Accepted: Submitted releases the start.
    if not Result then
    begin
      FreeAndNil(Settings);
      ReleaseVideoStart();
    end;
  end;
end;

procedure TWebUIVideoSourceFeature.Submitted();
begin
  ReleaseVideoStart();
end;

function TWebUIVideoSourceFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
var
  Job: TWebUIImageSourceJob;
begin
  Job := FJobClass.CreateForSource(WebUIJobTitle(FTitlePrefix,
    TJSONObject(Settings.Objects['source']).Get('name', 'video')), FCatalogue,
    Handler.JobSystem.CheckpointSlot, FStore, Entry, Settings,
    Handler.Options.TestStepDelayMs);
  (Job as TWebUIVideoSourceJob).Prober := FProber;
  Result := Job;
end;

{ TWebUIVideoUpscaleFeature }

constructor TWebUIVideoUpscaleFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
  AProber: TWebUIVideoProber);
begin
  inherited Create(ACatalogue, AStore, AUploads, AProber, TWebUIVideoUpscaleJob,
    csWebUIVideoUpscalePath, 'upscale', 'image enlarge model', 'enlarge',
    'Enlarge video', 'Enlarge video');
end;

{ TWebUIVideoCutoutFeature }

constructor TWebUIVideoCutoutFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
  AProber: TWebUIVideoProber);
begin
  inherited Create(ACatalogue, AStore, AUploads, AProber, TWebUIVideoCutoutJob,
    csWebUIVideoCutoutPath, 'cutout', 'cut out model', 'cut out',
    'Cut out video', 'Cut out video');
end;

function TWebUIVideoCutoutFeature.CheckOwnFields(RequestObject,
  Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Value: TJSONData;
  Name: string;
  Names: array of string;
  BackgroundPos: integer;
begin
  Result := inherited CheckOwnFields(RequestObject, Settings, Status, ErrorCode,
    ErrorText);
  if not Result then exit;
  Name := csWebUICutoutBackgrounds[0].Name;
  Value := FindRequestValue(RequestObject, 'background');
  if Value <> nil then
  begin
    Name := '';
    if Value.JSONType = jtString then Name := Value.AsString;
    if CutoutBackgroundIndex(Name) < 0 then
    begin
      SetLength(Names, Length(csWebUICutoutBackgrounds));
      for BackgroundPos := 0 to High(Names) do
        Names[BackgroundPos] := csWebUICutoutBackgrounds[BackgroundPos].Name;
      Exit(WebUIRefuse(400, 'background_not_supported', 'Choose the' +
        ' background colour from the list: ' + WebUIListText(Names, false,
        ' or ') + '.', Status, ErrorCode, ErrorText));
    end;
  end;
  Settings.Add('background', Name);
  Settings.Add('transparent', FProber.Ffmpeg.TransparentVideoUnavailableText = '');
end;

{ TWebUIVideoHideFacesFeature }

constructor TWebUIVideoHideFacesFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
  AProber: TWebUIVideoProber);
begin
  inherited Create(ACatalogue, AStore, AUploads, AProber, TWebUIVideoHideFacesJob,
    csWebUIVideoHideFacesPath, 'detect', 'object detection model', 'search',
    'Hide faces', 'Hide faces');
end;

function TWebUIVideoHideFacesFeature.CheckOwnFields(RequestObject,
  Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Style: string;
begin
  Result := inherited CheckOwnFields(RequestObject, Settings, Status, ErrorCode,
    ErrorText) and CheckHideStyle(RequestObject, Style, Status, ErrorCode,
    ErrorText);
  if Result then Settings.Add('style', Style);
end;

initialization
  VideoStartLock := TCriticalSection.Create;
finalization
  VideoStartLock.Free;
end.
