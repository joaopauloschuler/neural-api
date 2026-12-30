unit uwebuisubtitlevideo;

(*
uwebuisubtitlevideo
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

// uwebuisubtitlevideo -- subtitles into a video (no model):
//   POST /api/subtitle-video  {"upload": "<id>", "name"?,
//                              "transcripts": ["<id>", ...] or
//                              "translation": "<id>"} -> the job
// The HTTP thread reads the lines of the transcripts (corrections included) or
// of one translated transcript or subtitle file, puts them on the time of the video and takes the
// upload (POST /api/uploads/subtitle-video). A TWebUISubtitleVideoJob (kind
// "video_subtitle") then runs ffmpeg once: an MP4 with the picture as it was
// and the lines as a text track the player can turn on.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, uwebuioutputs, uwebuiuploads, uwebuiffmpeg,
  uwebuitranscribe;

const
  csWebUISubtitleVideoPath = '/api/subtitle-video';
  // The most transcripts of one video: the parts of a recording.
  csWebUISubtitleVideoMaxTranscripts = 100;
  // Copying 512 MiB takes seconds; making the AAC sound of 4 hours, minutes.
  csWebUISubtitleVideoTimeLimitMs = 10 * 60 * 1000;

type
  // The lines for one video, in time order: LineCount of them (lines that start
  // together share a cue); LeftOutCount more start after its end.
  TWebUIVideoLines = record
    Cues: TWebUITimedTexts;
    LineCount, LeftOutCount: integer;
  end;

  // Writes the uploaded video with Lines. Settings: source, transcripts or
  // translation.
  // Coded by Claude (AI).
  TWebUISubtitleVideoJob = class(TWebUIOutputJob)
  private
    FSource: TWebUISourceFile;
    FVideo: TWebUIVideoInfo;
    FLines: TWebUIVideoLines;
    FFfmpeg: TWebUIFfmpeg;
    function IsStopRequested(): boolean;
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
    procedure Finished(); override;
  public
    // Takes the source CheckUploadSourceRequest put into ASettings; AVideo: its
    // facts. AFfmpeg is not owned.
    constructor Create(AStore: TWebUIOutputStore; ASettings: TJSONObject;
      const AVideo: TWebUIVideoInfo; const ALines: TWebUIVideoLines;
      AFfmpeg: TWebUIFfmpeg; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // POST /api/subtitle-video. The stores and ffmpeg are not owned.
  // Coded by Claude (AI).
  TWebUISubtitleVideoFeature = class(TWebUIOutputFeature)
  private
    FUploads: TWebUIUploadStore;
    FFfmpeg: TWebUIFfmpeg;
    // Every line of the request's transcripts or translation, each on the time of
    // its recording. TextField: which of the two fields it has; IsOnVideoTime: time
    // 0 of the lines is the start of the video, not of its sound.
    function ReadLines(RequestObject: TJSONObject; out TextField: string;
      out Cues: TWebUITimedTexts; out IsOnVideoTime: boolean; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
  protected
    function AcceptRequest(RequestObject: TJSONObject; out Job: TWebUIOutputJob;
      out Status: integer; out ErrorCode, ErrorText: string;
      out Details: TJSONObject): boolean; override;
    procedure Submitted(); override;
  public
    constructor Create(AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
      AFfmpeg: TWebUIFfmpeg);
  end;

implementation

uses
  Math, StrUtils, uwebuijobs, uwebuihttp, uwebuicheckpoints,
  uwebuivideo;

const
  csButtonName = 'Add subtitles';
  csNotMadeText = 'The video with subtitles was not made';
  csNotMadeAdvice = ' Try again; if it fails again, choose another video.';

// Cues on the time of Video: sorted, without those after its end, the others
// ended there. Lines that start in the same millisecond become one cue, since
// ffmpeg refuses two text samples at one time.
function LinesForVideo(const Cues: TWebUITimedTexts;
  const Video: TWebUIVideoInfo): TWebUIVideoLines;
var
  Order: TStringList;
  Cue: TWebUITimedText;
  CuePos, OrderPos, LastPos: integer;
  EndSeconds: double;
begin
  Result := Default(TWebUIVideoLines);
  EndSeconds := Floor(Video.DurationSeconds * 1000) / 1000;
  Order := TStringList.Create;
  try
    for CuePos := 0 to High(Cues) do
      // Half a millisecond: a start that the file would round up to the end.
      if Cues[CuePos].StartSeconds + Video.SoundDelaySeconds >=
        EndSeconds - 0.0005 then Inc(Result.LeftOutCount)
      else
        Order.AddObject(Format('%.10d %.10d', [Round((Cues[CuePos].StartSeconds +
          Video.SoundDelaySeconds) * 1000), CuePos]), TObject(PtrInt(CuePos)));
    Order.Sort;
    Result.LineCount := Order.Count;
    SetLength(Result.Cues, Order.Count);
    LastPos := -1;
    for OrderPos := 0 to Order.Count - 1 do
    begin
      Cue := Cues[PtrInt(Order.Objects[OrderPos])];
      Cue.StartSeconds := StrToInt(Copy(Order[OrderPos], 1, 10)) / 1000;
      Cue.EndSeconds := Min(Cue.EndSeconds + Video.SoundDelaySeconds, EndSeconds);
      if (LastPos >= 0) and
        (Result.Cues[LastPos].StartSeconds = Cue.StartSeconds) then
      begin
        Result.Cues[LastPos].Text := Result.Cues[LastPos].Text + #10 + Cue.Text;
        Result.Cues[LastPos].EndSeconds := Max(Result.Cues[LastPos].EndSeconds,
          Cue.EndSeconds);
        continue;
      end;
      Inc(LastPos);
      Result.Cues[LastPos] := Cue;
    end;
    SetLength(Result.Cues, LastPos + 1);
  finally
    Order.Free;
  end;
end;

// Cues as the .srt file ffmpeg reads. It takes "\N" for a line break and "{\" for
// a style: an invisible word joiner on both sides of each "\" keeps them text.
function SrtTextForFfmpeg(const Cues: TWebUITimedTexts): string;
const
  csWordJoiner = #$E2#$81#$A0;
begin
  Result := StringReplace(SrtText(Cues), '\', csWordJoiner + '\' + csWordJoiner,
    [rfReplaceAll]);
end;

{ TWebUISubtitleVideoJob }

constructor TWebUISubtitleVideoJob.Create(AStore: TWebUIOutputStore;
  ASettings: TJSONObject; const AVideo: TWebUIVideoInfo;
  const ALines: TWebUIVideoLines; AFfmpeg: TWebUIFfmpeg; AStepDelayMs: integer);
begin
  FSource := TakeSourceFileSettings(ASettings);
  FVideo := AVideo;
  FLines := ALines;
  FFfmpeg := AFfmpeg;
  inherited Create(csWebUISubtitleVideoKind, WebUIJobTitle('Add subtitles',
    ASettings.Objects['source'].Get('name', 'video')), AStore, ASettings,
    'mp4', AStepDelayMs);
  FDoingText := 'adding the subtitles';
  FSmallerText := 'Choose a smaller video.';
end;

destructor TWebUISubtitleVideoJob.Destroy;
begin
  // A job freed without running (the job system was stopping).
  DeleteSourceUpload(FSource);
  inherited Destroy;
end;

procedure TWebUISubtitleVideoJob.Finished();
begin
  DeleteSourceUpload(FSource);
end;

function TWebUISubtitleVideoJob.IsStopRequested(): boolean;
begin
  Result := CancelRequested;
end;

procedure TWebUISubtitleVideoJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  SrtName, FailureText: string;
  Run: TWebUIFfmpegRun;
  IsMade, IsSoundCopied: boolean;
begin
  ReportStep(-1, 0, 0, 'Adding the subtitles');
  if not FileExists(FSource.FileName) then
    raise EWebUIOutputError.Create(UploadNotHereText(wukSubtitleVideo));
  IsSoundCopied := IsVideoSoundCopied(FVideo.AudioCodec);
  SrtName := CompanionTempName('srt');
  Run := TWebUIFfmpegRun.Create(FFfmpeg.Path, FfmpegSubtitleVideoArguments(
    FSource.FileName, SrtName, FVideo.VideoStreamIndex, FVideo.AudioStreamIndex,
    FVideo.VideoCodec = 'hevc', IsSoundCopied, FileName),
    csWebUISubtitleVideoTimeLimitMs);
  try
    SaveTextFile(SrtName, SrtTextForFfmpeg(FLines.Cues));
    Run.StopCheck := @IsStopRequested;
    IsMade := Run.Execute(csNotMadeText, csNotMadeAdvice, FailureText);
  finally
    Run.Free;
    DeleteFile(SrtName);
  end;
  CheckCancelled();
  if not IsMade then raise EWebUIOutputError.Create(FailureText);
  Info.Add('cue_count', FLines.LineCount);
  Info.Add('left_out_cue_count', FLines.LeftOutCount);
  Info.Add('duration_seconds', RoundedNumberJSON(FVideo.DurationSeconds, 3));
  Info.Add('width', FVideo.Width);
  Info.Add('height', FVideo.Height);
  if not FVideo.HasAudio then Info.Add('sound', 'none')
  else Info.Add('sound', IfThen(IsSoundCopied, 'copied', 'aac'));
  Info.Add('bytes', TJSONInt64Number.Create(FileByteSize(FileName)));
end;

function TWebUISubtitleVideoJob.GenerateFailureText(
  const Reason: string): string;
begin
  Result := 'The subtitles could not be added (' + Reason + ').' +
    csNotMadeAdvice;
end;

{ TWebUISubtitleVideoFeature }

constructor TWebUISubtitleVideoFeature.Create(AStore: TWebUIOutputStore;
  AUploads: TWebUIUploadStore; AFfmpeg: TWebUIFfmpeg);
begin
  inherited Create(AStore, csWebUISubtitleVideoPath);
  FUploads := AUploads;
  FFfmpeg := AFfmpeg;
end;

procedure TWebUISubtitleVideoFeature.Submitted();
begin
  ReleaseVideoStart();
end;

function TWebUISubtitleVideoFeature.ReadLines(RequestObject: TJSONObject;
  out TextField: string; out Cues: TWebUITimedTexts; out IsOnVideoTime: boolean;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Item, ItemSettings: TJSONObject;
  IdsNode, TranslationNode: TJSONData;
  Ids: TStringList;
  IdPos, CuePos: integer;
  Kind, Text, SubtitleText, NoSubtitlesText: string;
  ItemCues: TWebUITimedTexts;
  PartStart: double;
begin
  Cues := nil;
  IsOnVideoTime := false;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  IdsNode := FindRequestValue(RequestObject, 'transcripts');
  TranslationNode := FindRequestValue(RequestObject, 'translation');
  TextField := 'transcripts';
  Kind := 'transcript';
  NoSubtitlesText := 'A transcript has no subtitles to add. Transcribe the' +
    ' sound again.';
  if TranslationNode <> nil then
  begin
    TextField := 'translation';
    Kind := csWebUITranslationKind;
    NoSubtitlesText := 'This translation has no subtitles. Translate a text of' +
      ' Transcribe or a subtitle file instead.';
  end;
  Ids := TStringList.Create;
  try
    if (TranslationNode is TJSONString) and (IdsNode = nil) then
      Ids.Add(TranslationNode.AsString)
    else if (IdsNode is TJSONArray) and (TranslationNode = nil) then
    begin
      for IdPos := 0 to IdsNode.Count - 1 do
        if (IdsNode.Items[IdPos] is TJSONString) and
          (Ids.IndexOf(IdsNode.Items[IdPos].AsString) < 0) then
          Ids.Add(IdsNode.Items[IdPos].AsString);
      if Ids.Count <> IdsNode.Count then Ids.Clear;
    end;
    if (Ids.Count = 0) or
      (Ids.Count > csWebUISubtitleVideoMaxTranscripts) then
      Exit(WebUIRefuse(400, 'transcripts_invalid', Format('Send either' +
        ' "transcripts", a list of 1 to %d different ids of transcripts, or' +
        ' "translation", the id of one translation.',
        [csWebUISubtitleVideoMaxTranscripts]), Status, ErrorCode, ErrorText));
    for IdPos := 0 to Ids.Count - 1 do
    begin
      Item := FStore.ItemWithTexts(Kind, Ids[IdPos], 'vtt', Text, SubtitleText);
      if Item = nil then
        Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
      PartStart := 0;
      if Item.Find('settings') is TJSONObject then
      begin
        ItemSettings := Item.Objects['settings'];
        PartStart := ItemSettings.Get('part_start_seconds', 0.0);
        // Only a translation has the times of a file; a transcript's upload is sound.
        IsOnVideoTime := (Kind = csWebUITranslationKind) and
          (ItemSettings.Find('source') is TJSONObject) and
          (ItemSettings.Objects['source'].Get('kind', '') = 'upload');
      end;
      Item.Free;
      if not ParseVttText(SubtitleText, ItemCues) then
        Exit(WebUIRefuse(409, 'transcript_without_subtitles', NoSubtitlesText,
          Status, ErrorCode, ErrorText));
      for CuePos := 0 to High(ItemCues) do
      begin
        ItemCues[CuePos].StartSeconds := ItemCues[CuePos].StartSeconds + PartStart;
        ItemCues[CuePos].EndSeconds := ItemCues[CuePos].EndSeconds + PartStart;
      end;
      Cues := Concat(Cues, ItemCues);
    end;
  finally
    Ids.Free;
  end;
  Result := true;
end;

function TWebUISubtitleVideoFeature.AcceptRequest(RequestObject: TJSONObject;
  out Job: TWebUIOutputJob; out Status: integer; out ErrorCode,
  ErrorText: string; out Details: TJSONObject): boolean;
const
  // What an MP4 may hold and players know.
  csVideoCodecs: array[0..4] of string = ('h264', 'hevc', 'av1', 'vp9', 'mpeg4');
var
  UploadNode: TJSONData;
  Settings: TJSONObject;
  Source: TWebUISourceFile;
  Upload: TWebUIUpload;
  Cues: TWebUITimedTexts;
  Lines: TWebUIVideoLines;
  TextField: string;
  IsOnVideoTime: boolean;
begin
  Job := nil;
  Details := nil;
  if VideoUnavailableText(FFfmpeg) <> '' then
    Exit(WebUIRefuse(409, 'ffmpeg_missing', VideoUnavailableText(FFfmpeg),
      Status, ErrorCode, ErrorText));
  if not ReadLines(RequestObject, TextField, Cues, IsOnVideoTime, Status,
    ErrorCode, ErrorText) then Exit(false);
  Lines := Default(TWebUIVideoLines);
  UploadNode := FindRequestValue(RequestObject, 'upload');
  // An upload that is not there is refused when it is taken.
  if (UploadNode is TJSONString) and FUploads.Find(UploadNode.AsString, Upload)
    and (Upload.Kind = wukSubtitleVideo) then
  begin
    if not IsStringInList(Upload.Video.VideoCodec, csVideoCodecs) then
      Exit(WebUIRefuse(400, 'video_codec_not_supported', 'Subtitles cannot be' +
        ' added to this kind of video. Save it as an MP4 video with H.264' +
        ' first, then choose it again.', Status, ErrorCode, ErrorText));
    if IsOnVideoTime then Upload.Video.SoundDelaySeconds := 0;
    Lines := LinesForVideo(Cues, Upload.Video);
    if Lines.Cues = nil then
      Exit(WebUIRefuse(400, 'subtitles_outside_video', 'Every line of the text' +
        ' starts after the end of this video. Choose the video this text was' +
        ' made from.', Status, ErrorCode, ErrorText));
  end;
  if not ReserveVideoStart(Handler.JobSystem.Jobs, csButtonName, Status,
    ErrorCode, ErrorText) then Exit(false);
  Settings := TJSONObject.Create;
  try
    // Last: it takes the upload.
    if CheckUploadSourceRequest(RequestObject, FUploads, wukSubtitleVideo,
      'add subtitles to', csButtonName, Settings, Source, Upload, Status,
      ErrorCode, ErrorText) then
    begin
      Settings.Add(TextField, FindRequestValue(RequestObject, TextField).Clone);
      Job := TWebUISubtitleVideoJob.Create(FStore, Settings, Upload.Video,
        Lines, FFfmpeg, Handler.Options.TestStepDelayMs);
    end
    else Settings.Free;
  finally
    // Accepted: Submitted releases the start.
    if Job = nil then ReleaseVideoStart();
  end;
  Result := Job <> nil;
end;

end.
