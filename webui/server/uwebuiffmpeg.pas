unit uwebuiffmpeg;

(*
uwebuiffmpeg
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


// uwebuiffmpeg -- the programs ffmpeg and ffprobe, called by command line (no
// linking):
//   TWebUIFfmpeg        found once at start (--ffmpeg, else the PATH; ffprobe
//                       beside it), its version and whether it has the
//                       encoders libmp3lame (MP3), libx264 (H.264) and aac;
//   TWebUIFfmpegRun     one run: an argument list given to the process
//                       directly (no shell), stdin closed, the output read
//                       and bounded, a time limit, Cancel, a failure sentence;
//                       or piped (Start): stdin and stdout are the caller's
//                       (raw frames), stderr is read and bounded;
//   TWebUIFfmpegFeature the "ffmpeg" field of GET /api/system and
//                       POST /api/outputs/<kind>/<id>/mp3 (an MP3 kept beside
//                       a stored WAV output, made once).
// Every path given to ffmpeg is one the server made; no request text reaches
// an argument (docs/SECURITY.md "The program ffmpeg").

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, process, fpjson, fphttpserver, neuralchathttp,
  uwebuihttp, uwebuijobs, uwebuioutputs;

const
  // ffmpeg's MP3 encoder (LAME); some builds leave it out.
  csWebUIMp3EncoderName = 'libmp3lame';
  // The H.264 encoder every video needs (browsers play H.264 in MP4), and
  // the AAC encoder for a sound that MP4 cannot take as it is.
  csWebUIH264EncoderName = 'libx264';
  csWebUIAacEncoderName = 'aac';
  // x264's quality (constant rate factor; 18 keeps the enlarged fine detail,
  // x264's default 23 smooths it) and its default speed preset.
  csWebUIVideoH264Crf = '18';
  csWebUIVideoH264Preset = 'medium';
  // A sound MP4 cannot take as it is becomes AAC at this rate.
  csWebUIVideoAacBitrate = '192k';
  // The encoders of a video with transparency: VP9 with its alpha plane in
  // WebM (Chromium and Firefox play it so), its sound as Opus.
  csWebUIVp9EncoderName = 'libvpx-vp9';
  csWebUIOpusEncoderName = 'libopus';
  // libvpx-vp9's constant quality (0..63; lower keeps more) and Opus's rate.
  csWebUIVideoVp9Crf = '30';
  csWebUIVideoOpusBitrate = '128k';
  // A hung ffmpeg is stopped after this. The longest WAV the features make
  // (Speak: 2000 characters at half speed, a few minutes) encodes in seconds.
  csWebUIMp3TimeLimitMs = 300 * 1000;
  // ffmpeg -version and -encoders at start.
  csWebUIFfmpegProbeTimeLimitMs = 20 * 1000;
  // The last bytes of ffmpeg's output that a run keeps (an error's last line).
  csWebUIFfmpegKeptOutputBytes = 8192;
  // What a probe keeps: far above any -encoders list (about 20 KB).
  csWebUIFfmpegProbeOutputBytes = 4 * 1024 * 1024;
  // After SIGTERM a run waits this long for the program, then sends SIGKILL.
  csWebUIFfmpegTermWaitMs = 2000;
  // The global flags of every ffprobe run: no banner, only errors.
  csWebUIFfprobeGlobalFlags: array[0..2] of string = ('-hide_banner',
    '-loglevel', 'error');

type
  // The ffmpeg program this run of the server uses; read-only after Create.
  TWebUIFfmpeg = class(TObject)
  private
    FPath: string;              // absolute; '' when none can be used
    FVersion: string;           // "6.1.1-3ubuntu5"; '' when it did not run
    FProbePath: string;         // ffprobe beside FPath; '' when none can be used
    FHasMp3Encoder, FHasH264Encoder, FHasAacEncoder: boolean;
    FHasVp9Encoder, FHasOpusEncoder: boolean;
    FUnavailableText: string;   // why it cannot be used; '' when it can
    FMp3UnavailableText: string;
    FVideoUnavailableText: string;
    FTransparentVideoUnavailableText: string;
    // "The ffmpeg on the server (...) cannot make Things: it was built
    // without EncoderWords EncoderName. Install ...".
    function MissingEncoderText(const Things, EncoderWords,
      EncoderName: string): string;
  public
    // OptionPath: --ffmpeg ('' = search SearchPath, the PATH's folder list).
    // Runs ffmpeg -version and -encoders, ffprobe -version; never raises.
    constructor Create(const OptionPath, SearchPath: string);
    function IsAvailable(): boolean;
    // The start-up line: found (path, version, encoders, ffprobe) or what is off.
    function StartLine(): string;
    // GET /api/system "ffmpeg" (docs/API.md); caller frees.
    function StatusJSON(): TJSONObject;
    property Path: string read FPath;
    property Version: string read FVersion;
    property ProbePath: string read FProbePath;
    property HasMp3Encoder: boolean read FHasMp3Encoder;
    property UnavailableText: string read FUnavailableText;
    // '' when MP3 files can be made, else the sentence of the refusal.
    property Mp3UnavailableText: string read FMp3UnavailableText;
    // '' when videos can be read (ffprobe) and made (libx264, aac), else the
    // sentence of the refusal.
    property VideoUnavailableText: string read FVideoUnavailableText;
    // '' when videos with transparency (VP9 and Opus in WebM) can be made as
    // well, else the sentence of why not.
    property TransparentVideoUnavailableText: string
      read FTransparentVideoUnavailableText;
  end;

  // The file an encoder of raw frames writes: H.264 in MP4 from RGB frames, or
  // VP9 with its alpha plane in WebM from RGBA frames.
  TWebUIVideoEncoding = (wveH264Mp4, wveVp9AlphaWebm);

  // One run of the program at ExePath: a fixed set of global flags plus
  // Arguments, a short environment of its own, no inherited files (Unix).
  TWebUIFfmpegRun = class(TObject)
  private
    FExePath: string;
    FArguments: TStringList;
    FTimeLimitMs: integer;
    FCancelRequested: longint;
    FOutput: string;
    FIsTimedOut, FIsCancelled: boolean;
    FChild: TProcess;           // nil before Start and after Wait
    FIsPiped: boolean;
    FIsStopping: boolean;       // SIGTERM sent; SIGKILL at FStopTick
    FStopTick: QWord;           // the time limit, then the SIGKILL time
    FBuffer: string;
    procedure KeepOutput(const Chunk: string);
    // OnForkEvent: in the child, between fork and exec.
    procedure CloseInheritedFiles(Sender: TObject);
    // Starts the child (piped: stdin and stdout apart from stderr); false with
    // FailureText when it could not be started.
    function StartChild(const What, Advice: string; AIsPiped: boolean;
      out FailureText: string): boolean;
    // What the program wrote to the kept stream (stderr when piped) into Output.
    procedure ReadAvailableOutput();
  public
    // Polled during the run; true stops it as a cancel (nil: none).
    StopCheck: TWebUIStopCheck;
    // The last bytes of the output kept (default csWebUIFfmpegKeptOutputBytes).
    KeptOutputBytes: integer;
    // Global flags of ffmpeg before Arguments.
    constructor Create(const AExePath: string; const Arguments: array of string;
      ATimeLimitMs: integer);
    // GlobalFlags instead of ffmpeg's (ffprobe takes other ones).
    constructor CreateWithFlags(const AExePath: string; const GlobalFlags,
      Arguments: array of string; ATimeLimitMs: integer);
    destructor Destroy; override;
    // True when the program exited by itself with code 0; else false with
    // FailureText: What ('The MP3 was not made'), the cause and Advice.
    function Execute(const What, Advice: string; out FailureText: string): boolean;
    // Piped run: starts the program with its stdin and stdout for ReadStdout
    // and WriteStdin; Wait ends it. False with FailureText when not started.
    function Start(const What, Advice: string; out FailureText: string): boolean;
    // Reads stderr, then applies Cancel, StopCheck and the time limit
    // (SIGTERM, SIGKILL 2 s later). Call it while waiting on the program.
    procedure Service();
    // The time limit counts again from now (a piped run's wait for one step).
    procedure RestartTimeLimit();
    // Up to Count bytes of stdout without blocking: how many, 0 when none is
    // there yet, -1 at its end.
    function ReadStdout(var Buffer; Count: integer): integer;
    // Up to Count bytes to stdin without blocking (Unix): how many, 0 when the
    // pipe is full, -1 when the program no longer reads.
    function WriteStdin(const Buffer; Count: integer): integer;
    procedure CloseStdin();
    // Waits for the end of a started run (stdout read and dropped meanwhile);
    // the result and FailureText as Execute's.
    function Wait(const What, Advice: string; out FailureText: string): boolean;
    // Any thread: stops the running program (a job's cancel target).
    procedure Cancel();
    // stdout and stderr together (piped: stderr), at most the last KeptOutputBytes.
    property Output: string read FOutput;
    property IsCancelled: boolean read FIsCancelled;
  end;

  // GET /api/system "ffmpeg" and POST /api/outputs/<kind>/<id>/mp3.
  // The store and Ffmpeg are not owned.
  TWebUIFfmpegFeature = class(TWebUIFeature)
  private
    FStore: TWebUIOutputStore;
    FFfmpeg: TWebUIFfmpeg;
    FOutputsFeature: TWebUIOutputsFeature;
    // One MP3 encode at a time: a second request for the same file waits and
    // then finds it made.
    FMp3Lock: TCriticalSection;
    procedure HandleMp3(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    // Nothing is owned; AOutputsFeature is in the same handler.
    constructor Create(AStore: TWebUIOutputStore; AFfmpeg: TWebUIFfmpeg;
      AOutputsFeature: TWebUIOutputsFeature);
    destructor Destroy; override;
    // Adds no route: AOutputsFeature has the POST route and passes MP3 requests on.
    procedure RegisterRoutes(); override;
    procedure AddSystemFields(Reply: TJSONObject); override;
    // Makes <id>.mp3 beside the WAV of Kind/Id unless it is there (IsMade
    // false); false with the refusal. Any thread.
    function MakeMp3(const Kind, Id: string; out Mp3Name: string;
      out IsMade: boolean; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
  end;

// The arguments that read FileName (a path the server made) with the demuxer
// Demuxer only (no format probing), from the local file system only.
function FfmpegInputArguments(const Demuxer, FileName: string): TStringArray;
// The arguments that write FileName (a temporary path of the server) with
// the muxer Muxer, replacing it if present.
function FfmpegOutputArguments(const Muxer, FileName: string): TStringArray;
// The MP3 arguments for WavFileName to Mp3TempName (VBR quality 2).
function FfmpegMp3Arguments(const WavFileName, Mp3TempName: string): TStringArray;
// False with the 409 refusal (ffmpeg_missing, mp3_encoder_missing) when Ffmpeg (nil: none) cannot make MP3 files.
function WebUIMp3Possible(Ffmpeg: TWebUIFfmpeg; out Status: integer; out ErrorCode, ErrorText: string): boolean;
// WavFileName as the MP3 Mp3TempName; false with FailureText (Mp3TempName deleted) when not made.
function WebUIEncodeMp3(Ffmpeg: TWebUIFfmpeg; const WavFileName, Mp3TempName: string;
  StopCheck: TWebUIStopCheck; out FailureText: string): boolean;
// ffprobe's arguments: the streams and the container of the MP4/MOV FileName
// as JSON on stdout.
function FfprobeVideoArguments(const FileName: string): TStringArray;
// At most MaxFrames raw RGB frames of a stream, upright, at FrameRate ("N/D"), from
// SkippedFrames after SeekTime ('': the start; "1000000us": half a frame before one).
function FfmpegRawFramesOutArguments(const FileName: string;
  StreamIndex: integer; const FrameRate: string; Width, Height,
  MaxFrames: integer; const SeekTime: string = '';
  SkippedFrames: integer = 0): TStringArray;
// Raw frames from stdin and SoundSeconds ("1000000us") from SoundStart ('': 0) of the
// sound AudioStreamIndex (-1: none) of SoundFileName; IsSoundCopied: the MP4 only.
function FfmpegVideoFromRawFramesArguments(Encoding: TWebUIVideoEncoding;
  Width, Height: integer; const FrameRate, SampleAspect, SoundFileName,
  SoundSeconds: string; AudioStreamIndex: integer; IsSoundCopied: boolean;
  const OutFileName: string; const SoundStart: string = ''): TStringArray;
// VideoFileName (an MP4/MOV) with the plain text of SrtFileName as a subtitle track:
// the picture as it is (IsHevc: tagged as Apple's players want it) and the sound
// AudioStreamIndex (-1: none) as it is or as AAC, on the times they had.
function FfmpegSubtitleVideoArguments(const VideoFileName, SrtFileName: string;
  VideoStreamIndex, AudioStreamIndex: integer; IsHevc, IsSoundCopied: boolean;
  const OutFileName: string): TStringArray;
// The bytes of one raw frame of Encoding per pixel: 3 (RGB) or 4 (RGBA).
function VideoEncodingDepth(Encoding: TWebUIVideoEncoding): integer;

implementation

uses
  {$IFDEF UNIX}BaseUnix,{$ENDIF}{$IFDEF LINUX} syscall,{$ENDIF} Math, pipes;

const
  // Before every caller's arguments: no banner, no reading of stdin, no
  // progress lines, only errors in the output, stop at the first error.
  csGlobalFlags: array[0..5] of string = ('-hide_banner', '-nostdin',
    '-nostats', '-loglevel', 'error', '-xerror');
  // The environment variables the child keeps; LC_ALL=C is added. FFREPORT,
  // AV_LOG_FORCE_* and the rest of the server's environment are left out.
  csKeptEnvironment: array[0..1] of string = ('LD_LIBRARY_PATH', 'SystemRoot');
  csInstallAdvice = ' Install ffmpeg (on Linux from the system''s packages,' +
    ' on Windows and macOS from ffmpeg.org), then start this program again.';
  csDamagedAdvice = ' Try again; if it fails again, the file may be damaged.';
{$IFDEF LINUX}
  // close_range(2), Linux 5.9 and later; the same number on every architecture
  // but alpha.
  csSyscallCloseRange = 436;
{$ENDIF}

function JoinArrays(const Parts: array of TStringArray): TStringArray;
var
  PartPos, ItemPos, Count: integer;
begin
  Count := 0;
  for PartPos := 0 to High(Parts) do Inc(Count, Length(Parts[PartPos]));
  SetLength(Result, Count);
  Count := 0;
  for PartPos := 0 to High(Parts) do
    for ItemPos := 0 to High(Parts[PartPos]) do
    begin
      Result[Count] := Parts[PartPos][ItemPos];
      Inc(Count);
    end;
end;

function FfmpegInputArguments(const Demuxer, FileName: string): TStringArray;
begin
  // "file:" keeps a name with ':' from naming another protocol.
  Result := TStringArray.Create('-protocol_whitelist', 'file', '-f', Demuxer,
    '-i', 'file:' + FileName);
end;

function FfmpegOutputArguments(const Muxer, FileName: string): TStringArray;
begin
  Result := TStringArray.Create('-f', Muxer, '-y', 'file:' + FileName);
end;

function FfmpegMp3Arguments(const WavFileName, Mp3TempName: string): TStringArray;
begin
  // The first audio stream only, no metadata copied from the WAV; LAME VBR
  // quality 2 (about 190 kbit/s for stereo), the sample rate kept.
  Result := JoinArrays([FfmpegInputArguments('wav', WavFileName),
    TStringArray.Create('-map', '0:a:0', '-map_metadata', '-1', '-codec:a',
      csWebUIMp3EncoderName, '-q:a', '2'),
    FfmpegOutputArguments('mp3', Mp3TempName)]);
end;

function WebUIMp3Possible(Ffmpeg: TWebUIFfmpeg; out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  if Ffmpeg = nil then
    Exit(WebUIRefuse(409, 'ffmpeg_missing', 'MP3 files cannot be made: this server runs' +
      ' without ffmpeg.' + csInstallAdvice, Status, ErrorCode, ErrorText));
  if not Ffmpeg.IsAvailable() then
    Exit(WebUIRefuse(409, 'ffmpeg_missing', Ffmpeg.UnavailableText, Status,
      ErrorCode, ErrorText));
  if not Ffmpeg.HasMp3Encoder then
    Exit(WebUIRefuse(409, 'mp3_encoder_missing', Ffmpeg.Mp3UnavailableText,
      Status, ErrorCode, ErrorText));
  Result := true;
end;

function WebUIEncodeMp3(Ffmpeg: TWebUIFfmpeg; const WavFileName, Mp3TempName: string;
  StopCheck: TWebUIStopCheck; out FailureText: string): boolean;
var
  Run: TWebUIFfmpegRun;
begin
  Run := TWebUIFfmpegRun.Create(Ffmpeg.Path, FfmpegMp3Arguments(WavFileName,
    Mp3TempName), csWebUIMp3TimeLimitMs);
  try
    Run.StopCheck := StopCheck;
    Result := Run.Execute('The MP3 was not made', csDamagedAdvice, FailureText);
  finally
    Run.Free;
  end;
  if Result and (FileByteSize(Mp3TempName) <= 0) then
  begin
    Result := false;
    FailureText := 'The MP3 was not made: ffmpeg ended without writing it.' +
      csDamagedAdvice;
  end;
  if not Result then DeleteFile(Mp3TempName);
end;

function FfprobeVideoArguments(const FileName: string): TStringArray;
begin
  Result := JoinArrays([FfmpegInputArguments('mov', FileName),
    TStringArray.Create('-show_streams', '-show_format', '-of', 'json')]);
end;

function FfmpegRawFramesOutArguments(const FileName: string;
  StreamIndex: integer; const FrameRate: string; Width, Height,
  MaxFrames: integer; const SeekTime: string;
  SkippedFrames: integer): TStringArray;
var
  Seek: TStringArray;
  RateFilter, FirstPts: string;
begin
  Seek := nil;
  RateFilter := 'fps=' + FrameRate;
  if SeekTime <> '' then
  begin
    // Time 0 is now half a frame before a frame: down gives that frame number 0.
    Seek := TStringArray.Create('-ss', SeekTime);
    RateFilter := RateFilter + ':round=down';
  end;
  if SkippedFrames > 0 then
  begin
    // After fps a timestamp is the frame's number.
    FirstPts := IntToStr(SkippedFrames);
    RateFilter := RateFilter + ',trim=start_pts=' + FirstPts +
      ',setpts=PTS-' + FirstPts;
  end;
  // The scale fixes every frame's size even where the stream changes its own,
  // so the reader never falls out of step with the bytes.
  Result := JoinArrays([Seek, FfmpegInputArguments('mov', FileName),
    TStringArray.Create('-map', '0:' + IntToStr(StreamIndex), '-an', '-sn',
      '-dn', '-vf', RateFilter + ',scale=' + IntToStr(Width) + ':' +
      IntToStr(Height) + ':flags=bicubic,setsar=1,format=rgb24', '-frames:v',
      IntToStr(MaxFrames), '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1')]);
end;

function VideoEncodingDepth(Encoding: TWebUIVideoEncoding): integer;
begin
  if Encoding = wveVp9AlphaWebm then Result := 4
  else Result := 3;
end;

// The sound AudioStreamIndex of input InputPos into an MP4; nil for -1.
function Mp4SoundArguments(InputPos, AudioStreamIndex: integer;
  IsSoundCopied: boolean): TStringArray;
begin
  if AudioStreamIndex < 0 then Exit(nil);
  Result := TStringArray.Create('-map', IntToStr(InputPos) + ':' +
    IntToStr(AudioStreamIndex), '-c:a');
  if IsSoundCopied then Result := Concat(Result, ['copy'])
  else Result := Concat(Result, [csWebUIAacEncoderName, '-b:a',
    csWebUIVideoAacBitrate]);
end;

function FfmpegVideoFromRawFramesArguments(Encoding: TWebUIVideoEncoding;
  Width, Height: integer; const FrameRate, SampleAspect, SoundFileName,
  SoundSeconds: string; AudioStreamIndex: integer; IsSoundCopied: boolean;
  const OutFileName, SoundStart: string): TStringArray;
const
  csPixelFormats: array[TWebUIVideoEncoding] of string = ('rgb24', 'rgba');
  csEncodedFormats: array[TWebUIVideoEncoding] of string = ('yuv420p',
    'yuva420p');
var
  SoundInput, SoundOutput, VideoOutput: TStringArray;
begin
  SoundInput := nil;
  SoundOutput := nil;
  if AudioStreamIndex >= 0 then
  begin
    // -t on the sound's input, not -shortest: ffmpeg 6.1's -shortest drops
    // the last frame of the picture.
    SoundInput := JoinArrays([TStringArray.Create('-t', SoundSeconds),
      FfmpegInputArguments('mov', SoundFileName)]);
    if SoundStart <> '' then
      SoundInput := JoinArrays([TStringArray.Create('-ss', SoundStart),
        SoundInput]);
    if Encoding = wveVp9AlphaWebm then
      SoundOutput := TStringArray.Create('-map', '1:' +
        IntToStr(AudioStreamIndex), '-c:a', csWebUIOpusEncoderName, '-b:a',
        csWebUIVideoOpusBitrate)
    else SoundOutput := Mp4SoundArguments(1, AudioStreamIndex, IsSoundCopied);
  end;
  if Encoding = wveVp9AlphaWebm then
    // Constant quality (-b:v 0); no alternate reference frames, which
    // libvpx does not make with an alpha plane.
    VideoOutput := JoinArrays([TStringArray.Create('-c:v',
      csWebUIVp9EncoderName, '-crf', csWebUIVideoVp9Crf, '-b:v', '0',
      '-deadline', 'good', '-cpu-used', '4', '-row-mt', '1', '-auto-alt-ref',
      '0'), FfmpegOutputArguments('webm', OutFileName)])
  else
    VideoOutput := JoinArrays([TStringArray.Create('-c:v',
      csWebUIH264EncoderName, '-preset', csWebUIVideoH264Preset, '-crf',
      csWebUIVideoH264Crf, '-movflags', '+faststart'),
      FfmpegOutputArguments('mp4', OutFileName)]);
  // BT.709 limited range 4:2:0, tagged so (what browsers expect), the
  // upload's pixel shape kept; none of its metadata or chapters.
  Result := JoinArrays([TStringArray.Create('-f', 'rawvideo',
    '-pixel_format', csPixelFormats[Encoding], '-video_size', IntToStr(Width) +
    'x' + IntToStr(Height), '-framerate', FrameRate, '-i', 'pipe:0'),
    SoundInput, TStringArray.Create('-map', '0:v:0'), SoundOutput,
    TStringArray.Create('-map_metadata', '-1', '-map_chapters', '-1',
      '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=' +
      csEncodedFormats[Encoding] + ',setsar=' + SampleAspect,
      '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc',
      'bt709', '-color_range', 'tv'), VideoOutput]);
end;

function FfmpegSubtitleVideoArguments(const VideoFileName, SrtFileName: string;
  VideoStreamIndex, AudioStreamIndex: integer; IsHevc, IsSoundCopied: boolean;
  const OutFileName: string): TStringArray;
var
  Tag: TStringArray;
begin
  Tag := nil;
  if IsHevc then Tag := TStringArray.Create('-tag:v', 'hvc1');
  Result := JoinArrays([FfmpegInputArguments('mov', VideoFileName),
    // Decoded as plain text: ffmpeg's subtitle readers drop or change <, { and }.
    TStringArray.Create('-c:s', 'text', '-keep_ass_markup', '1'),
    FfmpegInputArguments('srt', SrtFileName), TStringArray.Create('-map',
      '0:' + IntToStr(VideoStreamIndex), '-c:v', 'copy'), Tag,
    Mp4SoundArguments(0, AudioStreamIndex, IsSoundCopied),
    TStringArray.Create('-map', '1:0', '-c:s', 'mov_text', '-disposition:s:0',
      'default', '-map_metadata', '-1', '-map_chapters', '-1', '-movflags',
      '+faststart'), FfmpegOutputArguments('mp4', OutFileName)]);
end;

// The last line of Text that is not empty, at most 300 characters.
function LastOutputLine(const Text: string): string;
var
  Lines: TStringList;
  LinePos: integer;
begin
  Result := '';
  Lines := TStringList.Create;
  try
    Lines.Text := Text;
    for LinePos := Lines.Count - 1 downto 0 do
      if Trim(Lines[LinePos]) <> '' then
      begin
        Result := Trim(Lines[LinePos]);
        break;
      end;
  finally
    Lines.Free;
  end;
  if Length(Result) > 300 then Result := Copy(Result, 1, 300) + '...';
end;

{ TWebUIFfmpegRun }

constructor TWebUIFfmpegRun.Create(const AExePath: string;
  const Arguments: array of string; ATimeLimitMs: integer);
begin
  CreateWithFlags(AExePath, csGlobalFlags, Arguments, ATimeLimitMs);
end;

constructor TWebUIFfmpegRun.CreateWithFlags(const AExePath: string;
  const GlobalFlags, Arguments: array of string; ATimeLimitMs: integer);
var
  ArgPos: integer;
begin
  inherited Create;
  FExePath := AExePath;
  FTimeLimitMs := ATimeLimitMs;
  KeptOutputBytes := csWebUIFfmpegKeptOutputBytes;
  FArguments := TStringList.Create;
  for ArgPos := 0 to High(GlobalFlags) do FArguments.Add(GlobalFlags[ArgPos]);
  for ArgPos := 0 to High(Arguments) do FArguments.Add(Arguments[ArgPos]);
end;

destructor TWebUIFfmpegRun.Destroy;
begin
  // A piped run its caller left (Stop, a failure): ended, never left running.
  if FChild <> nil then
  begin
    if FChild.Running then
    begin
      {$IFDEF UNIX}
      fpKill(FChild.ProcessID, SIGKILL);
      {$ELSE}
      FChild.Terminate(1);
      {$ENDIF}
      FChild.WaitOnExit();
    end;
    FChild.Free;
  end;
  FArguments.Free;
  inherited Destroy;
end;

procedure TWebUIFfmpegRun.Cancel();
begin
  InterLockedExchange(FCancelRequested, 1);
end;

procedure TWebUIFfmpegRun.KeepOutput(const Chunk: string);
begin
  FOutput := FOutput + Chunk;
  if Length(FOutput) > KeptOutputBytes then
    Delete(FOutput, 1, Length(FOutput) - KeptOutputBytes);
end;

procedure TWebUIFfmpegRun.CloseInheritedFiles(Sender: TObject);
{$IFDEF UNIX}
var
  Limit: TRLimit;
  MaxFilePos, FilePos: cint;
begin
  // System calls only (no memory is allocated between fork and exec): the
  // listening socket, the connections and open files stay with the server.
  {$IFDEF LINUX}
  if do_syscall(csSyscallCloseRange, 3, TSysParam(High(cuint)), 0) = 0 then
    exit;
  {$ENDIF}
  MaxFilePos := 65535;
  if (fpGetRLimit(RLIMIT_NOFILE, @Limit) = 0) and
    (Limit.rlim_cur < 65536) then MaxFilePos := cint(Limit.rlim_cur) - 1;
  for FilePos := 3 to MaxFilePos do fpClose(FilePos);
end;
{$ELSE}
begin
end;
{$ENDIF}

function TWebUIFfmpegRun.StartChild(const What, Advice: string;
  AIsPiped: boolean; out FailureText: string): boolean;
var
  EnvPos: integer;
begin
  FailureText := '';
  FOutput := '';
  FIsTimedOut := false;
  FIsCancelled := false;
  FIsStopping := false;
  FIsPiped := AIsPiped;
  SetLength(FBuffer, 4096);
  FChild := TProcess.Create(nil);
  FChild.Executable := FExePath;
  FChild.Parameters.Assign(FArguments);
  // Not piped: one pipe for both streams, read in one loop, so a full pipe
  // never blocks the program.
  if FIsPiped then FChild.Options := [poUsePipes, poNoConsole]
  else FChild.Options := [poUsePipes, poStderrToOutPut, poNoConsole];
  {$IFDEF UNIX}
  FChild.OnForkEvent := @CloseInheritedFiles;
  {$ENDIF}
  FChild.Environment.Add('LC_ALL=C');
  for EnvPos := 0 to High(csKeptEnvironment) do
    if GetEnvironmentVariable(csKeptEnvironment[EnvPos]) <> '' then
      FChild.Environment.Add(csKeptEnvironment[EnvPos] + '=' +
        GetEnvironmentVariable(csKeptEnvironment[EnvPos]));
  try
    FChild.Execute();
  except
    on E: Exception do
    begin
      FreeAndNil(FChild);
      FailureText := Format('%s: the program %s could not be started (%s).',
        [What, FExePath, E.Message]) + Advice;
      Exit(false);
    end;
  end;
  if FIsPiped then
  begin
    {$IFDEF UNIX}
    // WriteStdin never blocks: a full pipe returns 0 and the caller reads
    // stderr meanwhile.
    fpFcntl(FChild.Input.Handle, F_SETFL, fpFcntl(FChild.Input.Handle,
      F_GETFL) or O_NONBLOCK);
    {$ENDIF}
  end
  else FChild.CloseInput();
  RestartTimeLimit();
  Result := true;
end;

procedure TWebUIFfmpegRun.ReadAvailableOutput();
var
  Stream: TInputPipeStream;
  ReadCount: integer;
begin
  if FIsPiped then Stream := FChild.Stderr else Stream := FChild.Output;
  while Stream.NumBytesAvailable > 0 do
  begin
    ReadCount := Stream.Read(FBuffer[1], Length(FBuffer));
    if ReadCount <= 0 then break;
    KeepOutput(Copy(FBuffer, 1, ReadCount));
  end;
end;

procedure TWebUIFfmpegRun.RestartTimeLimit();
begin
  if not FIsStopping then
    FStopTick := GetTickCount64() + QWord(FTimeLimitMs);
end;

procedure TWebUIFfmpegRun.Service();
begin
  if FChild = nil then exit;
  ReadAvailableOutput();
  if not FIsStopping then
  begin
    if (InterLockedExchangeAdd(FCancelRequested, 0) <> 0) or
      (Assigned(StopCheck) and StopCheck()) then FIsCancelled := true
    else if GetTickCount64() > FStopTick then FIsTimedOut := true;
    if FIsCancelled or FIsTimedOut then
    begin
      FIsStopping := true;
      FStopTick := GetTickCount64() + csWebUIFfmpegTermWaitMs;
      {$IFDEF UNIX}
      // ffmpeg ends at its next step on SIGTERM; SIGKILL follows below.
      fpKill(FChild.ProcessID, SIGTERM);
      {$ELSE}
      FChild.Terminate(1);
      {$ENDIF}
    end;
  end
  {$IFDEF UNIX}
  else if GetTickCount64() > FStopTick then
  begin
    fpKill(FChild.ProcessID, SIGKILL);
    FStopTick := High(QWord);
  end
  {$ENDIF};
end;

function TWebUIFfmpegRun.Start(const What, Advice: string;
  out FailureText: string): boolean;
begin
  Result := StartChild(What, Advice, true, FailureText);
end;

function TWebUIFfmpegRun.ReadStdout(var Buffer; Count: integer): integer;
var
  AvailableCount: integer;
begin
  // Running first: what the program wrote before it ended is still readable.
  if FChild.Running then Result := 0 else Result := -1;
  AvailableCount := FChild.Output.NumBytesAvailable;
  if AvailableCount > 0 then
    Result := FChild.Output.Read(Buffer, Min(Count, AvailableCount));
end;

function TWebUIFfmpegRun.WriteStdin(const Buffer; Count: integer): integer;
begin
  if FChild.Input = nil then Exit(-1);
  {$IFDEF UNIX}
  Result := fpWrite(FChild.Input.Handle, Buffer, Count);
  if Result < 0 then
  begin
    if fpGetErrno() = ESysEAGAIN then Result := 0 else Result := -1;
  end;
  {$ELSE}
  // Blocking; ffmpeg's few error lines fit the stderr pipe meanwhile.
  try
    Result := FChild.Input.Write(Buffer, Count);
  except
    Result := -1;
  end;
  {$ENDIF}
end;

procedure TWebUIFfmpegRun.CloseStdin();
begin
  if (FChild <> nil) and (FChild.Input <> nil) then FChild.CloseInput();
end;

function TWebUIFfmpegRun.Execute(const What, Advice: string;
  out FailureText: string): boolean;
begin
  Result := StartChild(What, Advice, false, FailureText) and
    Wait(What, Advice, FailureText);
end;

function TWebUIFfmpegRun.Wait(const What, Advice: string;
  out FailureText: string): boolean;
var
  ExitCode: integer;
  IsSignalled: boolean;

  function HasPendingOutput(): boolean;
  begin
    Result := (FChild.Output.NumBytesAvailable > 0) or (FIsPiped and
      (FChild.Stderr.NumBytesAvailable > 0));
  end;

begin
  Result := false;
  FailureText := '';
  IsSignalled := false;
  try
    while FChild.Running do
    begin
      // A piped program's stdout nobody reads any more must not block it.
      if FIsPiped then
        while FChild.Output.NumBytesAvailable > 0 do
          if FChild.Output.Read(FBuffer[1], Length(FBuffer)) <= 0 then break;
      Service();
      if not HasPendingOutput() then Sleep(10);
    end;
    ReadAvailableOutput();
    // TProcess.ExitCode is 0 for a program a signal ended: read the status.
    {$IFDEF UNIX}
    IsSignalled := not wifexited(FChild.ExitStatus);
    if IsSignalled then ExitCode := wtermsig(FChild.ExitStatus)
    else ExitCode := wexitstatus(FChild.ExitStatus);
    {$ELSE}
    ExitCode := FChild.ExitStatus;
    {$ENDIF}
  finally
    FreeAndNil(FChild);
  end;
  if FIsCancelled then FailureText := What + ': it was stopped.'
  else if FIsTimedOut then
    FailureText := Format('%s: ffmpeg did not finish within %d seconds.',
      [What, FTimeLimitMs div 1000]) + Advice
  else if IsSignalled then
    FailureText := Format('%s: ffmpeg was ended by the system (signal %d),' +
      ' for example for lack of memory or a fault in ffmpeg.', [What,
      ExitCode]) + Advice
  else if ExitCode <> 0 then
  begin
    FailureText := Format('%s: ffmpeg stopped with exit code %d', [What,
      ExitCode]);
    if LastOutputLine(FOutput) <> '' then
      FailureText := FailureText + ' ("' + LastOutputLine(FOutput) + '")';
    FailureText := FailureText + '.' + Advice;
  end
  else Result := true;
end;

{ TWebUIFfmpeg }

// True for "/usr/bin", "C:\x", "\\server\x"; false for "", "." and "bin".
function IsAbsoluteFolder(const Folder: string): boolean;
begin
  {$IFDEF WINDOWS}
  Result := ((Length(Folder) >= 3) and (Folder[2] = ':') and
    (Folder[3] in ['\', '/'])) or (Copy(Folder, 1, 2) = '\\');
  {$ELSE}
  Result := (Folder <> '') and (Folder[1] = '/');
  {$ENDIF}
end;

// True when FileName is a file this user may run (Unix: the x bit).
function IsRunnableFile(const FileName: string): boolean;
begin
  Result := FileExists(FileName) and not DirectoryExists(FileName);
  {$IFDEF UNIX}
  Result := Result and (fpAccess(PChar(FileName), X_OK) = 0);
  {$ENDIF}
end;

// Folder/Name of the first absolute folder of SearchPath that holds a runnable
// Name, or ''. Relative entries are skipped; quotes around an entry removed.
function FindProgramOnPath(const Name, SearchPath: string): string;
var
  Folders: TStringArray;
  Folder: string;
  FolderPos: integer;
begin
  Folders := SearchPath.Split(PathSeparator);
  for FolderPos := 0 to High(Folders) do
  begin
    Folder := Folders[FolderPos];
    {$IFDEF WINDOWS}
    Folder := StringReplace(Folder, '"', '', [rfReplaceAll]);
    {$ENDIF}
    if not IsAbsoluteFolder(Folder) then continue;
    Result := IncludeTrailingPathDelimiter(Folder) + Name;
    if IsRunnableFile(Result) then exit;
  end;
  Result := '';
end;

// True when a line of ffmpeg -encoders names the encoder Name.
function IsEncoderListed(Lines: TStrings; const Name: string): boolean;
var
  LinePos: integer;
begin
  for LinePos := 0 to Lines.Count - 1 do
    if Pos(' ' + Name + ' ', Lines[LinePos] + ' ') > 0 then Exit(true);
  Result := false;
end;

constructor TWebUIFfmpeg.Create(const OptionPath, SearchPath: string);
var
  Run: TWebUIFfmpegRun;
  FailureText, FirstLine: string;
  Lines: TStringList;
  CopyrightPos: integer;
  IsListed: boolean;
begin
  inherited Create;
  FPath := '';
  if OptionPath <> '' then
  begin
    if DirectoryExists(OptionPath) then
      FUnavailableText := Format('This needs the program ffmpeg, but %s, given' +
        ' with --ffmpeg, is a folder. Give the path of the ffmpeg program' +
        ' itself, or leave --ffmpeg out to use the one on the PATH, then start' +
        ' this program again.', [OptionPath])
    else if not FileExists(OptionPath) then
      FUnavailableText := Format('This needs the program ffmpeg, but the file' +
        ' given with --ffmpeg, %s, does not exist. Give the path of the ffmpeg' +
        ' program, or leave --ffmpeg out to use the one on the PATH, then' +
        ' start this program again.', [OptionPath])
    else FPath := ExpandFileName(OptionPath);
  end
  else
  begin
    FPath := FindProgramOnPath({$IFDEF WINDOWS}'ffmpeg.exe'{$ELSE}'ffmpeg'{$ENDIF},
      SearchPath);
    if FPath = '' then
      FUnavailableText := 'This needs the program ffmpeg, which was not' +
      ' found on the server.' + csInstallAdvice;
  end;
  if FPath <> '' then
  begin
    Run := TWebUIFfmpegRun.Create(FPath, ['-version'],
      csWebUIFfmpegProbeTimeLimitMs);
    try
      if Run.Execute('it did not run', '', FailureText) then
      begin
        Lines := TStringList.Create;
        try
          Lines.Text := Run.Output;
          FirstLine := '';
          if Lines.Count > 0 then FirstLine := Trim(Lines[0]);
        finally
          Lines.Free;
        end;
        if Pos('ffmpeg version ', FirstLine) = 1 then
        begin
          FVersion := Copy(FirstLine, Length('ffmpeg version ') + 1, MaxInt);
          CopyrightPos := Pos(' Copyright', FVersion);
          if CopyrightPos > 0 then FVersion := Copy(FVersion, 1, CopyrightPos - 1);
        end
        else FailureText := Format('it does not answer -version as ffmpeg' +
          ' does ("%s").', [LastOutputLine(FirstLine)]);
      end;
    finally
      Run.Free;
    end;
    if FVersion = '' then
    begin
      FUnavailableText := 'This needs the program ffmpeg, but ' + FPath +
        ' could not be used: ' + FailureText + csInstallAdvice;
      FPath := '';
    end;
  end;
  if FVersion = '' then
  begin
    FMp3UnavailableText := FUnavailableText;
    FVideoUnavailableText := FUnavailableText;
    FTransparentVideoUnavailableText := FUnavailableText;
    exit;
  end;
  Run := TWebUIFfmpegRun.Create(FPath, ['-encoders'],
    csWebUIFfmpegProbeTimeLimitMs);
  try
    // The whole list: an encoder need not be among its last lines.
    Run.KeptOutputBytes := csWebUIFfmpegProbeOutputBytes;
    IsListed := Run.Execute('ffmpeg -encoders failed', '', FailureText);
    if IsListed then
    begin
      Lines := TStringList.Create;
      try
        Lines.Text := Run.Output;
        FHasMp3Encoder := IsEncoderListed(Lines, csWebUIMp3EncoderName);
        FHasH264Encoder := IsEncoderListed(Lines, csWebUIH264EncoderName);
        FHasAacEncoder := IsEncoderListed(Lines, csWebUIAacEncoderName);
        FHasVp9Encoder := IsEncoderListed(Lines, csWebUIVp9EncoderName);
        FHasOpusEncoder := IsEncoderListed(Lines, csWebUIOpusEncoderName);
      finally
        Lines.Free;
      end;
    end;
  finally
    Run.Free;
  end;
  if not IsListed then
  begin
    FMp3UnavailableText := Format('The ffmpeg on the server (%s, version' +
      ' %s) did not list its encoders, so this program cannot tell whether it' +
      ' makes MP3 files (%s). Start this program again; if it happens again,' +
      ' install ffmpeg again.', [FPath, FVersion, FailureText]);
    FVideoUnavailableText := StringReplace(FMp3UnavailableText, 'MP3 files',
      'videos', []);
    FTransparentVideoUnavailableText := FVideoUnavailableText;
    exit;
  end;
  if not FHasMp3Encoder then
    FMp3UnavailableText := MissingEncoderText('MP3 files', 'the MP3 encoder',
      csWebUIMp3EncoderName);
  if not FHasH264Encoder then
    FVideoUnavailableText := MissingEncoderText('H.264 videos',
      'the H.264 encoder', csWebUIH264EncoderName)
  else if not FHasAacEncoder then
    FVideoUnavailableText := MissingEncoderText('the sound of videos',
      'the AAC encoder', csWebUIAacEncoderName)
  else
  begin
    // ffprobe of the same installation: the one in ffmpeg's folder.
    FProbePath := ExtractFilePath(FPath) +
      {$IFDEF WINDOWS}'ffprobe.exe'{$ELSE}'ffprobe'{$ENDIF};
    if not IsRunnableFile(FProbePath) then
      FailureText := 'it is not there'
    else
    begin
      Run := TWebUIFfmpegRun.CreateWithFlags(FProbePath,
        csWebUIFfprobeGlobalFlags, ['-version'], csWebUIFfmpegProbeTimeLimitMs);
      try
        if Run.Execute('it did not run', '', FailureText) and
          (Pos('ffprobe version ', Run.Output) <> 1) then
          FailureText := Format('it does not answer -version as ffprobe does' +
            ' ("%s").', [LastOutputLine(Copy(Run.Output, 1, 300))]);
      finally
        Run.Free;
      end;
    end;
    if (FailureText <> '') and (FailureText[Length(FailureText)] = '.') then
      SetLength(FailureText, Length(FailureText) - 1);
    if FailureText <> '' then
    begin
      FVideoUnavailableText := Format('Videos need the program' +
        ' ffprobe, which comes with ffmpeg, but %s could not be used: %s.' +
        ' Install ffmpeg with its ffprobe (the system''s ffmpeg package has' +
        ' both), then start this program again.', [FProbePath,
        FailureText]);
      FProbePath := '';
    end;
  end;
  if FVideoUnavailableText <> '' then
    FTransparentVideoUnavailableText := FVideoUnavailableText
  else if not FHasVp9Encoder then
    FTransparentVideoUnavailableText := MissingEncoderText('videos with' +
      ' transparency', 'the VP9 encoder', csWebUIVp9EncoderName)
  else if not FHasOpusEncoder then
    FTransparentVideoUnavailableText := MissingEncoderText('the sound of' +
      ' videos with transparency', 'the Opus encoder', csWebUIOpusEncoderName);
end;

function TWebUIFfmpeg.MissingEncoderText(const Things, EncoderWords,
  EncoderName: string): string;
begin
  Result := Format('The ffmpeg on the server (%s, version %s) cannot make' +
    ' %s: it was built without %s %s. Install an ffmpeg that has %s (most' +
    ' packages do), then start this program again.', [FPath, FVersion, Things,
    EncoderWords, EncoderName, EncoderName]);
end;

function TWebUIFfmpeg.IsAvailable(): boolean;
begin
  Result := FVersion <> '';
end;

function TWebUIFfmpeg.StartLine(): string;
begin
  if not IsAvailable() then
    Exit('ffmpeg:            cannot be used; Save as MP3 and the videos of' +
      ' Image Enlarge, Cut Out, Find Objects and Transcribe are off. ' + FUnavailableText);
  Result := Format('ffmpeg:            %s (version %s)', [FPath, FVersion]);
  if FHasMp3Encoder then Result := Result + ', MP3 encoder ' +
    csWebUIMp3EncoderName
  else Result := Result + '; Save as MP3 is off. ' + FMp3UnavailableText;
  if FVideoUnavailableText = '' then Result := Result + ', H.264 encoder ' +
    csWebUIH264EncoderName + ', ffprobe ' + FProbePath
  else Result := Result + '; the videos of Image Enlarge, Cut Out and Find' +
    ' Objects are off. ' + FVideoUnavailableText;
  if FTransparentVideoUnavailableText = '' then Result := Result +
    ', VP9 encoder ' + csWebUIVp9EncoderName + ', Opus encoder ' +
    csWebUIOpusEncoderName
  else if FVideoUnavailableText = '' then Result := Result + '; Cut Out makes'
    + ' no videos with transparency. ' + FTransparentVideoUnavailableText;
end;

function TWebUIFfmpeg.StatusJSON(): TJSONObject;

  function TextOrNull(const Text: string): TJSONData;
  begin
    if Text = '' then Result := TJSONNull.Create()
    else Result := TJSONString.Create(Text);
  end;

begin
  Result := TJSONObject.Create(['available', IsAvailable(),
    'mp3_encoder', FHasMp3Encoder]);
  Result.Add('version', TextOrNull(FVersion));
  Result.Add('path', TextOrNull(FPath));
  Result.Add('unavailable_text', TextOrNull(FUnavailableText));
  Result.Add('mp3_unavailable_text', TextOrNull(FMp3UnavailableText));
  Result.Add('ffprobe_path', TextOrNull(FProbePath));
  Result.Add('video_encoder', FHasH264Encoder);
  Result.Add('video_unavailable_text', TextOrNull(FVideoUnavailableText));
  Result.Add('transparent_video_unavailable_text',
    TextOrNull(FTransparentVideoUnavailableText));
end;

{ TWebUIFfmpegFeature }

constructor TWebUIFfmpegFeature.Create(AStore: TWebUIOutputStore;
  AFfmpeg: TWebUIFfmpeg; AOutputsFeature: TWebUIOutputsFeature);
begin
  inherited Create;
  FStore := AStore;
  FFfmpeg := AFfmpeg;
  FOutputsFeature := AOutputsFeature;
  FMp3Lock := TCriticalSection.Create;
end;

destructor TWebUIFfmpegFeature.Destroy;
begin
  FMp3Lock.Free;
  inherited Destroy;
end;

procedure TWebUIFfmpegFeature.RegisterRoutes();
begin
  FOutputsFeature.Mp3Handler := @HandleMp3;
end;

procedure TWebUIFfmpegFeature.AddSystemFields(Reply: TJSONObject);
begin
  Reply.Add('ffmpeg', FFfmpeg.StatusJSON());
end;

function TWebUIFfmpegFeature.MakeMp3(const Kind, Id: string;
  out Mp3Name: string; out IsMade: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Item: TJSONObject;
  WavName, TempName, FailureText: string;
begin
  Mp3Name := '';
  IsMade := false;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Item := FStore.ItemJSON(Kind, Id);
  if Item = nil then
    Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  try
    WavName := Item.Get('file', '');
  finally
    Item.Free;
  end;
  if LowerCase(ExtractFileExt(WavName)) <> '.wav' then
    Exit(WebUIRefuse(400, 'not_audio', 'This output is not a sound clip, so' +
      ' it cannot be saved as MP3.', Status, ErrorCode, ErrorText));
  if not WebUIMp3Possible(FFfmpeg, Status, ErrorCode, ErrorText) then Exit(false);
  Mp3Name := Id + '.mp3';
  FMp3Lock.Enter;
  try
    if FileExists(FStore.ItemFileName(Kind, Id, 'mp3')) then Exit(true);
    // A request that waited for the lock while the program began to stop.
    if IsStopping() then
      Exit(WebUIRefuse(503, 'stopping', csWebUIStoppingText, Status,
        ErrorCode, ErrorText));
    TempName := FStore.TempFileName(Kind, Id, 'mp3');
    if not WebUIEncodeMp3(FFfmpeg, FStore.KindDir(Kind) + WavName, TempName,
      @IsStopping, FailureText) then
      Exit(WebUIRefuse(500, 'mp3_failed', FailureText, Status, ErrorCode,
        ErrorText));
    // Renamed only while the output still exists (a Delete may have come).
    if not FStore.PublishItemFile(Kind, Id, 'mp3') then
      Exit(WebUIRefuse(404, 'unknown_output', 'The output was deleted while' +
        ' its MP3 was made. Reload the page to see the current list.', Status,
        ErrorCode, ErrorText));
    IsMade := true;
    Result := true;
  finally
    FMp3Lock.Leave;
  end;
end;

procedure TWebUIFfmpegFeature.HandleMp3(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
var
  Parts: TStringArray;
  Mp3Name, ErrorCode, ErrorText: string;
  IsMade: boolean;
  Status: integer;
  StartTick: QWord;
  Reply: TJSONObject;
begin
  Parts := PathRest.Split('/');
  if (Length(Parts) <> 3) or (Parts[2] <> 'mp3') or
    not IsWebUIOutputKind(Parts[0]) then
  begin
    SendNoSuchOutputPost(ARequest, AResponse);
    exit;
  end;
  StartTick := GetTickCount64();
  if not MakeMp3(Parts[0], Parts[1], Mp3Name, IsMade, Status, ErrorCode,
    ErrorText) then
  begin
    SendError(AResponse, Status, ErrorText, ErrorCode);
    exit;
  end;
  Reply := TJSONObject.Create(['now_ms', WebUIUnixMs(), 'kind', Parts[0],
    'id', Parts[1], 'file', Mp3Name, 'url', csWebUIFilesURL + Parts[0] + '/' +
    Mp3Name, 'made', IsMade]);
  Reply.Add('bytes', TJSONInt64Number.Create(FileByteSize(
    FStore.ItemFileName(Parts[0], Parts[1], 'mp3'))));
  if IsMade then Reply.Add('encode_ms', TJSONInt64Number.Create(
    GetTickCount64() - StartTick));
  SendJSON(AResponse, 200, Reply);
end;

end.
