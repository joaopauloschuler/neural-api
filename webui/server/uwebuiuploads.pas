unit uwebuiuploads;

(*
uwebuiuploads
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

// uwebuiuploads -- images, sounds and videos the page sends for a later job:
//   DecodeUploadedImage   checks the structure of an image file, then decodes
//                         it with the one fcl-image reader of its format;
//   CheckUploadedWav      checks that a file is a 16-bit PCM WAV within the
//                         limits, before anything reads it;
//   CheckUploadedVideo    checks that a file is an MP4/MOV box structure;
//   TWebUIUploadStore     <data>/uploads/<id>.png (each image decoded once and
//                         stored as a PNG this server wrote), <id>.wav and
//                         <id>.mp4 (the checked bytes; a video also probed by
//                         ffprobe), kept until one job takes them (at
//                         most csWebUIMaxWaitingUploads of each kind), or
//                         held for chat conversations once a chat request
//                         names them (Borrow, GiveBack, Remove);
//   TWebUIUploadsFeature  POST /api/uploads with the raw bytes of one image,
//                         POST /api/uploads/audio with those of one WAV file,
//                         POST /api/uploads/video with those of one MP4 video,
//                         POST /api/uploads/subtitle-video with those of one
//                         MP4 video that only gets subtitles (longer, any rate),
//                         POST /api/uploads/classifier with those of one saved
//                         classifier (a ZIP; uwebuiclassifierfiles checks it),
//                         DELETE /api/uploads/<id>.
// The checks exist because the fcl-image 3.2.2 readers and LoadWav16ToVolume
// trust their headers: webui/docs/SECURITY.md ("Uploaded images", "Uploaded
// sounds") lists what each check prevents.

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, SyncObjs, fpjson, FPImage, fphttpserver, neuralchathttp,
  neuralvolume, neuralpretrained, uwebuioptions, uwebuihttp, uwebuijobs, uwebuicheckpoints,
  uwebuioutputs;

const
  csWebUIUploadsFolder = 'uploads';
  csWebUIUploadsPath = '/api/uploads';
  csWebUIAudioUploadsPath = '/api/uploads/audio';
  csWebUIVideoUploadsPath = '/api/uploads/video';
  csWebUISubtitleVideoUploadsPath = '/api/uploads/subtitle-video';
  csWebUIClassifierUploadsPath = '/api/uploads/classifier';
  // The largest file POST /api/uploads reads (413 above, unread). Its
  // sentence says "32 MB": the page's sizes count 1 MB as 1024 x 1024 bytes.
  csWebUIMaxUploadBytes = 32 * 1024 * 1024;
  // The whole file must arrive within this time: on 127.0.0.1 32 MiB takes
  // under a second; a remote browser needs about 2.3 Mbit/s for 32 MiB.
  csWebUIUploadBodyTimeMs = 120 * 1000;
  // The store's ceiling for a decoded image; a caller may pass smaller limits.
  csWebUIMaxUploadSide = 4096;
  csWebUIMaxUploadPixels = 2048 * 2048;
  // Uploads of one kind no job has taken yet; the oldest of that kind goes
  // when another of it arrives.
  csWebUIMaxWaitingUploads = 10;
  // Uploads chat conversations hold, by count and by stored bytes: four
  // conversations of csWebUIChatMaxAttachments; the least recently used one
  // that no reply reads goes first.
  csWebUIMaxHeldUploads = 40;
  csWebUIMaxHeldUploadBytes = int64(512) * 1024 * 1024;
  // A JPEG with more scans is refused: each scan walks the whole image.
  // Encoders write 6 to about 20.
  csWebUIMaxJPEGScans = 100;
  // The WAV files POST /api/uploads/audio takes: 16-bit PCM, at most this
  // long, rate and channels in these ranges; the largest such sound (10 minutes
  // at 48 kHz stereo: 115.2 MB) fits csWebUIMaxUploadAudioBytes.
  csWebUIMaxUploadAudioSeconds = 600;
  csWebUIMaxUploadAudioBytes = 110 * 1024 * 1024;
  csWebUIMinUploadSampleRate = 8000;
  csWebUIMaxUploadSampleRate = 48000;
  csWebUIMaxUploadChannels = 2;
  // The largest video POST /api/uploads/video reads (413 above, unread):
  // fcl-web holds a body in memory while it arrives, one video at a time.
  csWebUIMaxUploadVideoBytes = 512 * 1024 * 1024;
  // The whole video must arrive within this time (about 7 Mbit/s for 512 MiB).
  csWebUIVideoUploadBodyTimeMs = 10 * 60 * 1000;
  // The largest saved classifier POST /api/uploads/classifier reads: the text
  // of csWebUIMaxNetworkWeights weights, deflated to about half.
  csWebUIMaxUploadClassifierBytes = 64 * 1024 * 1024;
  // Videos of one kind, or saved classifiers, that nothing has taken yet.
  csWebUIMaxWaitingVideoUploads = 2;
  // The videos Video Enlarge and Video Cut Out take: at most this long and this
  // many frames (each frame is one picture's run), at a frame rate of 1 to 120.
  csWebUIMaxVideoSeconds = 600;
  csWebUIMaxVideoFrames = 36000;
  csWebUIMinVideoFrameRate = 1;
  csWebUIMaxVideoFrameRate = 120;
  // The longest video that only gets subtitles.
  csWebUIMaxSubtitleVideoSeconds = 4 * 60 * 60;

type
  TWebUIImageFormat = (wifPNG, wifJPEG, wifBMP, wifPNM, wifPCX);
  TWebUITryReserveImagePixels = function(PixelCount: integer): boolean is nested;

const
  csWebUIImageFormatNames: array[TWebUIImageFormat] of string =
    ('png', 'jpeg', 'bmp', 'pnm', 'pcx');

type
  // wukSubtitleVideo: checked against wider limits than wukVideo, so no job
  // that reads frames may take it.
  TWebUIUploadKind = (wukImage, wukAudio, wukVideo, wukSubtitleVideo,
    wukClassifier);
  // The kinds a chat message may carry.
  TWebUIAttachmentKind = wukImage..wukAudio;

const
  // The name of each kind in a chat entry's catalogue "attachments" and in
  // GET /api/chat/defaults/<id>.
  csWebUIAttachmentKindNames: array[TWebUIAttachmentKind] of string =
    ('image', 'audio');

type

  // A refused upload: Message is the sentence for the user, Code its error.code.
  EWebUIUploadRefused = class(Exception)
  public
    Code: string;
    Status: integer;   // the HTTP status of the refusal (400 by default)
    constructor Create(const ACode, AMessage: string; AStatus: integer = 400);
  end;

  // The stored file of an upload could not be written; Message says where.
  EWebUIUploadSaveError = class(Exception);

  // The sound of a checked WAV file.
  TWebUIWavInfo = record
    SampleRate, ChannelCount: integer;
    FrameCount: int64;          // samples per channel
  end;

  // The facts ffprobe read from a video upload; Width and Height as shown
  // (after its rotation).
  TWebUIVideoInfo = record
    Width, Height: integer;
    FrameRateNum, FrameRateDen: integer;   // r_frame_rate, kept exactly
    FrameCount: integer;
    DurationSeconds: double;
    Rotation: integer;                     // degrees, 0 when none
    HasAudio: boolean;
    VideoCodec: string;                    // ffprobe's codec_name
    AudioCodec: string;                    // the same; '' without sound
    // From the start of the file's timeline to that of the sound.
    SoundDelaySeconds: double;
    // ffprobe's stream indexes of the picture and of the sound; -1: none.
    VideoStreamIndex, AudioStreamIndex: integer;
    SampleAspectNum, SampleAspectDen: integer;   // of the upright frames; 1:1 square
  end;

  // One upload the store holds.
  TWebUIUpload = record
    Id: string;
    Kind: TWebUIUploadKind;
    // <uploads folder>/<id> and the extension of its kind, written by the store.
    FileName: string;
    Bytes: int64;               // the size of the file as it was sent
    // wukImage only.
    Width, Height: integer;
    Format: TWebUIImageFormat;  // the format of the file as it was sent
    HasAlpha: boolean;          // a pixel is not fully opaque; the PNG is RGBA
    Audio: TWebUIWavInfo;       // wukAudio only
    Video: TWebUIVideoInfo;     // the video kinds only
    StoredBytes: int64;         // the size of the stored file
  end;
  TWebUIUploadArray = array of TWebUIUpload;

  // An upload a chat conversation holds. Borrows: the replies reading it now;
  // IsRemoved: DELETE came while it was borrowed (the last GiveBack deletes it).
  TWebUIHeldUpload = record
    Upload: TWebUIUpload;
    Borrows: integer;
    LastUse: int64;
    IsRemoved: boolean;
  end;

  // Writes the file of an upload to FileName (TWebUIUploadStore.Keep).
  TWebUIUploadWriter = procedure(const FileName: string) is nested;

  // Reads the facts of a video file (uwebuivideo: ffprobe) and checks them
  // against the limits.
  TWebUIVideoProbe = class(TObject)
  public
    // '' when videos can be read, else the sentence of the refusal.
    function UnavailableText(): string; virtual; abstract;
    // Raises EWebUIUploadRefused with the sentence for the user;
    // EWebUIJobCancelled once StopCheck says so.
    procedure Probe(const FileName: string; out Info: TWebUIVideoInfo;
      StopCheck: TWebUIStopCheck = nil); virtual; abstract;
  end;

  // The uploads below one folder. Any thread; every method takes the lock
  // except the decode and the PNG write of Add.
  TWebUIUploadStore = class(TObject)
  private
    FLock: TCriticalSection;
    FUploadsDir: string;
    FMaxWaiting: integer;
    FWaiting: array of TWebUIUpload;   // oldest first
    FHeld: array of TWebUIHeldUpload;
    FMaxHeld: integer;
    FMaxHeldBytes: int64;
    FUseCount: int64;                  // orders the held uploads by last use
    FPendingIds: TStringList;          // ids whose file is being written
    // Caller holds FLock.
    function IndexOfWaiting(const Id: string): integer;
    procedure RemoveWaitingAt(Index: integer);
    // Caller holds FLock; -1 when not held or removed.
    function IndexOfHeld(const Id: string): integer;
    // Caller holds FLock: deletes held uploads no reply reads, least recently
    // used first, until the held caps are met.
    procedure TrimHeld();
    // Gives Upload an id and FileName, writes the file through WriteUpload
    // (outside the lock), keeps it; raises EWebUIUploadSaveError.
    procedure Keep(var Upload: TWebUIUpload; WriteUpload: TWebUIUploadWriter);
  public
    constructor Create(const AUploadsDir: string;
      AMaxWaiting: integer = csWebUIMaxWaitingUploads;
      AMaxHeld: integer = csWebUIMaxHeldUploads;
      AMaxHeldBytes: int64 = csWebUIMaxHeldUploadBytes);
    destructor Destroy; override;
    // Creates the folder and deletes the files the store writes (<id>.png,
    // <id>.wav and their .tmp) left in it; returns how many. Not through a link.
    function RemoveAllFiles(): integer;
    // Decodes Data within the limits (each at most the store's ceiling), writes
    // <id>.png and keeps it; raises EWebUIUploadRefused, EWebUIUploadSaveError.
    function AddImage(Data: TMemoryStream; MaxSide, MaxPixels: integer): TWebUIUpload;
    // CheckUploadedWav on Data, then writes its bytes to <id>.wav and keeps
    // it; raises EWebUIUploadRefused, EWebUIUploadSaveError.
    function AddAudio(Data: TMemoryStream; MaxSeconds: integer): TWebUIUpload;
    // CheckUploadedVideo on Data, then writes <id>.mp4, probes it with Prober
    // and keeps it as Kind; raises EWebUIUploadRefused, EWebUIUploadSaveError.
    function AddVideo(Data: TMemoryStream; Prober: TWebUIVideoProbe;
      Kind: TWebUIUploadKind = wukVideo): TWebUIUpload;
    // Writes Data, which must start as a ZIP file, to <id>.zip and keeps it
    // unread; raises EWebUIUploadRefused, EWebUIUploadSaveError.
    function AddClassifierFile(Data: TMemoryStream): TWebUIUpload;
    // Hands the upload Id of Kind to the caller, who deletes Upload.FileName
    // when its job ends; false (nothing taken) when no such upload is waiting.
    function Take(const Id: string; Kind: TWebUIUploadKind;
      out Upload: TWebUIUpload): boolean;
    // Deletes a waiting upload and its file; false when Id is not waiting.
    function Discard(const Id: string): boolean;
    // The upload Id, waiting or held, without changing anything; false when
    // there is none.
    function Find(const Id: string; out Upload: TWebUIUpload): boolean;
    // All or nothing: each Ids[i] of Kinds[i], waiting or held, becomes held
    // and borrowed once more (Uploads[i]); false with MissingPos otherwise.
    function Borrow(const Ids: array of string;
      const Kinds: array of TWebUIUploadKind; out Uploads: TWebUIUploadArray;
      out MissingPos: integer): boolean;
    // Ends one borrow per item of Ids (each a borrowed id), then keeps the caps.
    procedure GiveBack(const Ids: array of string);
    // Deletes a waiting or held upload (a borrowed one when its last borrow
    // ends); false when Id is neither.
    function Remove(const Id: string): boolean;
    function WaitingCount(): integer;
    function HeldCount(): integer;
    property UploadsDir: string read FUploadsDir;
  end;

  // The POST /api/uploads routes, one per kind; the store and the probers are
  // not owned.
  TWebUIUploadsFeature = class(TWebUIFeature)
  private
    FStore: TWebUIUploadStore;
    FVideoProbes: array[wukVideo..wukSubtitleVideo] of TWebUIVideoProbe;
    // Per kind, one upload is read and stored at a time; both video kinds share one slot.
    FTransferSlots: array[TWebUIUploadKind] of TWebUIBodySlots;
    FBodyTimeMs: integer;
    // The body of a route of Kind into the store; sends the reply.
    procedure ReceiveUpload(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; Kind: TWebUIUploadKind);
    procedure HandleImageUpload(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleAudioUpload(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleVideoUpload(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleSubtitleVideoUpload(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleClassifierUpload(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
    procedure HandleDelete(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    // A probe that is nil: its route refuses every video.
    constructor Create(AStore: TWebUIUploadStore;
      AVideoProbe: TWebUIVideoProbe = nil;
      ASubtitleVideoProbe: TWebUIVideoProbe = nil);
    destructor Destroy; override;
    procedure RegisterRoutes(); override;
    // Default csWebUIUploadBodyTimeMs; the selftest sets less before AddFeature.
    property BodyTimeMs: integer read FBodyTimeMs write FBodyTimeMs;
  end;

// The body rule of the upload route of Kind: size, time, content types and the sentences; Slots not owned.
function UploadBodyRule(Kind: TWebUIUploadKind; Slots: TWebUIBodySlots;
  BodyTimeMs: integer): TWebUIBodyRule;
// The body bytes of a request on a route of UploadBodyRule; nil after it sent
// 400 upload_empty. The request owns the stream.
function UploadRequestBody(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; Kind: TWebUIUploadKind): TMemoryStream;
// True for an id the store gives: a NewWebUITimeId, '-', 32 random hex digits.
function IsWebUIUploadId(const Id: string): boolean;
// After checking Data, returns nil if TryReservePixels declines the allocation.
// The caller releases its reservation, including on decode failure.
function DecodeUploadedImage(Data: TMemoryStream; MaxSide, MaxPixels: integer;
  out Format: TWebUIImageFormat; TryReservePixels: TWebUITryReserveImagePixels = nil):
  TFPMemoryImage;
// Checks Bytes (a whole file) for a RIFF/WAVE file of 16-bit PCM in the
// limits, every chunk inside it; raises EWebUIUploadRefused.
function CheckUploadedWav(Bytes: PByte; ByteCount: int64;
  MaxSeconds: integer): TWebUIWavInfo;
// Checks Bytes (a whole file) for the box structure of an MP4 or MOV file:
// boxes that fill the file exactly, one "moov"; raises EWebUIUploadRefused.
procedure CheckUploadedVideo(Bytes: PByte; ByteCount: int64);
// Raises EWebUIUploadRefused(Code, Text) with status 400.
procedure RefuseUpload(const Code, Text: string);
// {"side_max", "pixels_max", "upload_bytes_max"}: the picture POST /api/uploads takes.
function UploadedImageLimitsJSON(): TJSONObject;
// UploadedImageLimitsJSON as the "limits" of an entry (RegisterWebUIEntryLimits).
function UploadedImageEntryLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// The limits of a video upload (csWebUIMaxVideo*, the picture limits per
// frame): "video" of an entry's limits.
function UploadedVideoLimitsJSON(): TJSONObject;
// The upload as the routes answer it, per kind (docs/API.md "Uploads").
function UploadJSON(const Upload: TWebUIUpload): TJSONObject;
// 4194304 -> "4,194,304".
function GroupedNumber(Value: int64): string;
// The size of FileName in bytes; 0 when it cannot be read.
function StoredFileBytes(const FileName: string): int64;
// Seconds as "1 minute 5 seconds", "45 seconds", "10 minutes".
function SpokenDuration(Seconds: int64): string;
// Returns the checked pixel count. Raises EWebUIUploadRefused for a size
// beyond the limits or a negative dimension.
function CheckImageSize(Width, Height: int64; MaxSide, MaxPixels: integer): integer;
// Width and height from the PNG header. CheckEnds also checks the byte limit,
// header CRC and final IEND chunk without allocating or inflating pixels.
function ReadPNGSize(const FileName: string; out Width, Height: int64;
  CheckEnds: boolean = false): boolean;
// Checks a JPEG or BMP as for DecodeUploadedImage, without allocating pixels.
function CheckJPEGOrBMPSize(Data: TMemoryStream; out Width, Height: int64):
  TWebUIImageFormat;
// A stream with Bytes, for the caller to free.
function MemoryStreamOf(const Bytes: string): TMemoryStream;
// The size of the JPEG in Bytes, without decoding it; false for no usable one.
function ReadJPEGSize(const Bytes: string; out Width, Height: int64): boolean;

const
  // "name" of an upload source (display only), in characters.
  csWebUISourceMaxNameChars = 255;

type
  // The file a job reads: an upload (deleted when the job ends) or the file of
  // an earlier output (copied, never changed).
  TWebUISourceFile = record
    FileName: string;
    IsUpload: boolean;
  end;

// "name" and "upload" or "output" ({"kind": one of csImageSourceKinds, "id"})
// into Settings.source; takes the upload last. IsCheckOnly: takes and adds nothing.
function CheckImageSourceRequest(RequestObject: TJSONObject;
  Outputs: TWebUIOutputStore; Uploads: TWebUIUploadStore; const ActionWord,
  ButtonName: string; Settings: TJSONObject; out Source: TWebUISourceFile;
  out Width, Height: int64; out Status: integer;
  out ErrorCode, ErrorText: string; IsCheckOnly: boolean = false): boolean;
// "name" and "upload" (an upload of Kind, not wukImage) of a request
// into Settings.source; Upload is the one taken. IsCheckOnly: takes and adds nothing.
function CheckUploadSourceRequest(RequestObject: TJSONObject;
  Uploads: TWebUIUploadStore; Kind: TWebUIUploadKind; const ActionWord,
  ButtonName: string;
  Settings: TJSONObject; out Source: TWebUISourceFile; out Upload: TWebUIUpload;
  out Status: integer; out ErrorCode, ErrorText: string;
  IsCheckOnly: boolean = false): boolean;
// The two sentences of an upload of Kind that is not waiting (any more).
function UploadNotHereText(Kind: TWebUIUploadKind): string;
// A job title's text for Settings.source of CheckImageSourceRequest: the
// upload's name, or what made the output ('enlarged image').
function ImageSourceTitleText(Source: TJSONObject): string;
// The source CheckImageSourceRequest or CheckUploadSourceRequest put into
// Settings, taken out of it.
function TakeSourceFileSettings(Settings: TJSONObject): TWebUISourceFile;
// Deletes the file of an upload source; an output source stays.
procedure DeleteSourceUpload(const Source: TWebUISourceFile);
// CheckImageSourceRequest with a "mask_upload", refused with EmptyText when its
// CentredCrop for UsedWidth x UsedHeight (0: the whole mask) marks nothing.
function CheckMaskedImageSourceRequest(RequestObject: TJSONObject;
  Outputs: TWebUIOutputStore; Uploads: TWebUIUploadStore; const ActionWord,
  ButtonName, EmptyText: string; UsedWidth, UsedHeight: integer;
  Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// The mask CheckMaskedImageSourceRequest put into Settings, taken out of it;
// FileName '': none.
function TakeMaskFileSettings(Settings: TJSONObject): TWebUISourceFile;
// The largest centred part of a SourceWidth x SourceHeight picture with the
// shape of Width x Height.
procedure CentredCrop(SourceWidth, SourceHeight, Width, Height: integer;
  out CropX, CropY, CropWidth, CropHeight: integer);
// Fitted := that part of Mask at Width x Height, Depth channels of 0 or 255:
// white where any pixel it covers is (128 up). False: nothing white.
function FitMaskPart(Mask: TNNetVolume; CropX, CropY, CropWidth,
  CropHeight: integer; Fitted: TNNetVolume; Width, Height,
  Depth: integer): boolean;
// FitMaskPart of Mask's CentredCrop.
function FitMask(Mask, Fitted: TNNetVolume; Width, Height: integer;
  Depth: integer = 3): boolean;
// Reads the source into Image (0..255, alpha kept); the file stays. Raises
// EWebUIOutputError with the sentence for the user.
procedure LoadImageSource(const Source: TWebUISourceFile; Image: TNNetVolume);
// LoadImageSource that leaves the source at InputName
// (an upload moves); raises EWebUIOutputError with the sentence for the user.
procedure ReadImageSource(const Source: TWebUISourceFile; Image: TNNetVolume;
  const InputName: string);
// ReadImageSource split into Color (W, H, 3) and Alpha (W, H, 1) of 0..255;
// HasAlpha: a pixel is not opaque.
procedure ReadSplitImage(const Source: TWebUISourceFile; Color,
  Alpha: TNNetVolume; out HasAlpha: boolean; const InputName: string);
// Image (W, H, 4) of 0..255 becomes RGB (W, H, 3) laid over white, for a
// model whose pictures have no transparency.
procedure LayImageOverWhite(Image: TNNetVolume);
// Color (W, H, 3) laid over white where Alpha (its scratch afterwards) is
// see-through; does nothing without HasAlpha.
procedure LayColorOverWhite(Color, Alpha: TNNetVolume; HasAlpha: boolean);
// Raises a sentence part unless Processor stretches a picture to Side x Side,
// the size the config.json of its model asks for.
procedure RequireStretchingProcessor(const Processor: TClipImageProcessorConfig;
  Side: integer);
// Color (W, H, 3) and, if HasAlpha, Alpha (W, H, 1) of 0..255 into the PNG
// FileName; adds "width", "height" and "has_alpha" to Info.
procedure SaveSplitImage(Color, Alpha: TNNetVolume; HasAlpha: boolean;
  const FileName: string; Info: TJSONObject);

type
  // A job whose input is one file of CheckImageSourceRequest (Image Enlarge,
  // Cut Out, Classify) or CheckUploadSourceRequest (Video Enlarge): the
  // picture input stays with the output, the upload goes when the job ends.
  TWebUIImageSourceJob = class(TWebUIGenerateJob)
  private
    FSource: TWebUISourceFile;
    FCheckpointClass: TWebUIOwningCheckpointClass;
  protected
    // The session of Local's entry on OpenCL's device; raises with the reason.
    // LoadCheckpoint wraps it in the checkpoint class (ReportSessionCompute).
    function CreateSession(const Local: TWebUICheckpointLocal;
      const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession; virtual; abstract;
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    function EngineSettingKinds(): TWebUIEngineSettingSet; override;
    // ReadSplitImage of the job's source, InputName '': the "input" companion.
    procedure ReadSplitImageSource(Color, Alpha: TNNetVolume;
      out HasAlpha: boolean; const InputName: string = '');
    procedure Finished(); override;
    // The file the job reads (an upload or an earlier output).
    property SourceFile: TWebUISourceFile read FSource;
  public
    // ASettings carries the source; the constructor takes its file out.
    // IsInputCompanion false: no input.png beside the output (of AExtension).
    constructor Create(const AKind, ATitle: string;
      ACheckpointClass: TWebUIOwningCheckpointClass;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer;
      IsInputCompanion: boolean = true; const AExtension: string = 'png');
    // The job TWebUIImageSourceFeature.CreateJob makes: each feature's own.
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); virtual; abstract;
    destructor Destroy; override;
  end;
  TWebUIImageSourceJobClass = class of TWebUIImageSourceJob;

  // Makes a new result from the stored "input" companion of an earlier one,
  // without a model; it keeps a copy of that input. Coded by Claude (AI).
  TWebUIStoredInputJob = class(TWebUIOutputJob)
  private
    FInput: TWebUISourceFile;
    FCheckpointId, FCheckpointName: string;
  protected
    // ReadSplitImage of the stored input into the "input" companion.
    procedure ReadStoredInput(Color, Alpha: TNNetVolume; out HasAlpha: boolean);
    function OutputCheckpointId(): string; override;
    function OutputCheckpointName(): string; override;
  public
    // Stored is the earlier result of AKind (its checkpoint and source are
    // kept); the job takes ASettings over.
    constructor Create(const AKind, ATitlePrefix: string;
      AStore: TWebUIOutputStore; Stored, ASettings: TJSONObject;
      AStepDelayMs: integer; const AExtension: string = 'png');
  end;

  // POST <Endpoint> {"upload" | "output", "name"?, "model"?} of Task: the
  // model, CheckOwnFields, the source, then CheckSourceShape; the job titled
  // "<TitlePrefix> · <ImageSourceTitleText>". The stores are not owned.
  TWebUIImageSourceFeature = class(TWebUIGenerateFeature)
  protected
    FUploads: TWebUIUploadStore;
    FJobClass: TWebUIImageSourceJobClass;
    FTask, FModelWord, FActionWord, FButtonName, FTitlePrefix: string;
    // The feature's own request fields, checked after the model and before the
    // source is taken (it may add to Settings); true: accepted.
    function CheckOwnFields(RequestObject: TJSONObject;
      Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): boolean; virtual;
    // A refusal by Entry of a picture size the upload limits allow; true: accepted.
    function CheckSourceShape(Entry: TWebUICheckpointEntry; Width,
      Height: int64; out Status: integer;
      out ErrorCode, ErrorText: string): boolean; virtual;
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    // ModelWord names the model in refusals ('image enlarge model'); ActionWord
    // and ButtonName are the source sentences' ('enlarge', 'Enlarge').
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
      AJobClass: TWebUIImageSourceJobClass; const AEndpoint, ATask, AModelWord,
      AActionWord, AButtonName, ATitlePrefix: string);
  end;

implementation

uses
  Math, paszlib, zbase, zinflate, FPReadPNG, FPReadJPEG, FPReadBMP, FPReadPNM, FPReadPCX,
  FPWritePNG, neuraldatasets, neuralimageresize, uwebuisettings;

type
  // TFPReaderPCX without the leak of its line buffer when the file is bad.
  TWebUIReaderPCX = class(TFPReaderPCX)
  protected
    procedure InternalRead(Stream: TStream; Img: TFPCustomImage); override;
  end;

const
  csPNGSignature: array[0..7] of byte = ($89, $50, $4E, $47, $0D, $0A, $1A, $0A);
  csReaderClasses: array[TWebUIImageFormat] of TFPCustomImageReaderClass =
    (TFPReaderPNG, TFPReaderJPEG, TFPReaderBMP, TFPReaderPNM, TWebUIReaderPCX);
  csNotAnImageText = 'This file is not an image this program can read.' +
    ' Choose a PNG, JPEG or BMP image.';
  csDamagedText = 'This image file is damaged or incomplete, so this program' +
    ' cannot read it. Choose another file, or save this image again.';
  // The file of each upload kind in the store.
  csUploadExtensions: array[TWebUIUploadKind] of string = ('.png', '.wav',
    '.mp4', '.mp4', '.zip');
  csUploadNouns: array[TWebUIUploadKind] of string = ('image', 'sound',
    'video', 'video', 'file');
  // The largest file of each kind a route reads.
  csUploadMaxBytes: array[TWebUIUploadKind] of int64 = (csWebUIMaxUploadBytes,
    csWebUIMaxUploadAudioBytes, csWebUIMaxUploadVideoBytes,
    csWebUIMaxUploadVideoBytes, csWebUIMaxUploadClassifierBytes);
  // The route that gives the id of an upload of each kind.
  csUploadPaths: array[TWebUIUploadKind] of string = (csWebUIUploadsPath,
    csWebUIAudioUploadsPath, csWebUIVideoUploadsPath,
    csWebUISubtitleVideoUploadsPath, csWebUIClassifierUploadsPath);
  // Most top-level boxes a video upload may have: a fragmented MP4 has two
  // per fragment (moof, mdat), a few hundred for a long clip.
  csMaxVideoBoxes = 100000;
  csVideoDamagedText = 'This video file is damaged or incomplete, so this' +
    ' program cannot read it. Choose another file, or save this video again.';
  csNotAVideoText = 'This file is not an MP4 or MOV video, the kinds this' +
    ' program reads. Choose an MP4 video (phones and cameras make them), or' +
    ' save this one as MP4 first.';
  // Most chunks a WAV upload may hold: the usual files have 2 to 5.
  csMaxWavChunks = 16;
  csAudioDamagedText = 'This sound file is damaged or incomplete, so this' +
    ' program cannot read it. Choose another file, or save this one again.';

type
  // A TFPMemoryImage whose SetSize refuses sizes beyond MaxSide or MaxPixels
  // before it allocates pixels: every accepted reader calls it first.
  TWebUIBoundedImage = class(TFPMemoryImage)
  public
    MaxSide, MaxPixels: integer;
    procedure SetSize(AWidth, AHeight: integer); override;
  end;

constructor EWebUIUploadRefused.Create(const ACode, AMessage: string;
  AStatus: integer);
begin
  inherited Create(AMessage);
  Code := ACode;
  Status := AStatus;
end;

procedure RefuseUpload(const Code, Text: string);
begin
  raise EWebUIUploadRefused.Create(Code, Text);
end;

procedure RefuseDamaged();
begin
  RefuseUpload('image_damaged', csDamagedText);
end;

// The two sentences of a format this program does not read; Kind names it
// ("GIF images", "This kind of BMP image").
procedure RefuseFormat(const Kind: string);
begin
  RefuseUpload('image_format_not_accepted', Kind + ' cannot be read by this' +
    ' program. Save the image as PNG or JPEG, then choose it again.');
end;

function GroupedNumber(Value: int64): string;
var
  DigitPos: integer;
begin
  Result := IntToStr(Value);
  DigitPos := Length(Result) - 3;
  while DigitPos > 0 do
  begin
    Insert(',', Result, DigitPos + 1);
    Dec(DigitPos, 3);
  end;
end;

function CheckImageSize(Width, Height: int64; MaxSide, MaxPixels: integer): integer;
var
  SquareSide: integer;
  LimitText: string;
begin
  if (Width < 0) or (Height < 0) then RefuseDamaged();
  if (Width > MaxSide) or (Height > MaxSide) then
    RefuseUpload('too_many_pixels', Format('This image is %s × %s pixels; a' +
      ' side may be at most %s pixels. Choose a smaller image, or make this' +
      ' one smaller first.', [GroupedNumber(Width), GroupedNumber(Height),
      GroupedNumber(MaxSide)]));
  if Width * Height > MaxPixels then
  begin
    LimitText := GroupedNumber(MaxPixels) + ' pixels';
    SquareSide := Trunc(Sqrt(MaxPixels));
    if SquareSide * SquareSide = MaxPixels then
      LimitText := LimitText + Format(' (%d × %d)', [SquareSide, SquareSide]);
    RefuseUpload('too_many_pixels', Format('This image is %s × %s pixels, more' +
      ' than the %s this program takes. Choose a smaller image, or make this' +
      ' one smaller first.', [GroupedNumber(Width), GroupedNumber(Height),
      LimitText]));
  end;
  Result := Width * Height;
end;

procedure TWebUIReaderPCX.InternalRead(Stream: TStream; Img: TFPCustomImage);
begin
  FScanLine := nil;
  try
    inherited InternalRead(Stream, Img);
  except
    FreeMem(FScanLine);
    FScanLine := nil;
    raise;
  end;
  // Freed by the inherited code.
  FScanLine := nil;
end;

procedure TWebUIBoundedImage.SetSize(AWidth, AHeight: integer);
begin
  CheckImageSize(AWidth, AHeight, MaxSide, MaxPixels);
  inherited SetSize(AWidth, AHeight);
end;

function ReadBE16(Bytes: PByte; Pos: int64): longword;
begin
  Result := (longword(Bytes[Pos]) shl 8) or Bytes[Pos + 1];
end;

function ReadBE32(Bytes: PByte; Pos: int64): longword;
begin
  Result := (longword(Bytes[Pos]) shl 24) or (longword(Bytes[Pos + 1]) shl 16) or
    (longword(Bytes[Pos + 2]) shl 8) or Bytes[Pos + 3];
end;

function ReadPNGSize(const FileName: string; out Width, Height: int64;
  CheckEnds: boolean): boolean;
const
  csEndChunk: array[0..11] of byte =
    (0, 0, 0, 0, $49, $45, $4E, $44, $AE, $42, $60, $82);
var
  Stream: TFileStream;
  Bytes: array[0..32] of byte;
  LastChunk: array[0..11] of byte;
  ByteCount: int64;
  ChunkType: string;
begin
  Width := 0;
  Height := 0;
  Result := false;
  try
    Stream := TFileStream.Create(FileName, fmOpenRead or fmShareDenyWrite);
    try
      if CheckEnds then
      begin
        ByteCount := Stream.Size;
        if (ByteCount < SizeOf(Bytes) + 13 + SizeOf(LastChunk)) or
          (ByteCount > csWebUIMaxUploadBytes) or
          (Stream.Read(Bytes, SizeOf(Bytes)) <> SizeOf(Bytes)) or
          (paszlib.crc32(0, @Bytes[12], 17) <> ReadBE32(@Bytes[0], 29)) then exit;
        Stream.Seek(-SizeOf(LastChunk), soEnd);
        if (Stream.Read(LastChunk, SizeOf(LastChunk)) <> SizeOf(LastChunk)) or
          not CompareMem(@LastChunk, @csEndChunk, SizeOf(LastChunk)) then exit;
      end
      else if Stream.Read(Bytes, 24) <> 24 then exit;
    finally
      Stream.Free;
    end;
  except
    exit;
  end;
  if not CompareMem(@Bytes[0], @csPNGSignature[0], Length(csPNGSignature)) then
    exit;
  SetString(ChunkType, PChar(@Bytes[12]), 4);
  if (ReadBE32(@Bytes[0], 8) <> 13) or (ChunkType <> 'IHDR') then exit;
  Width := ReadBE32(@Bytes[0], 16);
  Height := ReadBE32(@Bytes[0], 20);
  Result := true;
end;

function ReadLE16(Bytes: PByte; Pos: int64): longword;
begin
  Result := Bytes[Pos] or (longword(Bytes[Pos + 1]) shl 8);
end;

function ReadLE32(Bytes: PByte; Pos: int64): longword;
begin
  Result := Bytes[Pos] or (longword(Bytes[Pos + 1]) shl 8) or
    (longword(Bytes[Pos + 2]) shl 16) or (longword(Bytes[Pos + 3]) shl 24);
end;

function HasBytesAt(Bytes: PByte; ByteCount, Pos: int64;
  const Expected: string): boolean;
begin
  Result := (Pos + Length(Expected) <= ByteCount) and
    CompareMem(Bytes + Pos, PChar(Expected), Length(Expected));
end;

// The bytes the zlib data of the IDAT chunks must inflate to: per Adam7 pass
// (or the whole image), rows x (1 filter byte + the row's bytes).
function PNGRawBytes(Width, Height: int64; BitsPerPixel: integer;
  IsInterlaced: boolean): int64;
const
  csPasses: array[0..6, 0..3] of integer = ((0, 0, 8, 8), (4, 0, 8, 8),
    (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2));
var
  PassPos: integer;
  PassWidth, PassHeight: int64;
begin
  if not IsInterlaced then
    Exit(Height * (1 + (Width * BitsPerPixel + 7) div 8));
  Result := 0;
  for PassPos := 0 to 6 do
  begin
    PassWidth := (Width - csPasses[PassPos, 0] + csPasses[PassPos, 2] - 1) div
      csPasses[PassPos, 2];
    PassHeight := (Height - csPasses[PassPos, 1] + csPasses[PassPos, 3] - 1) div
      csPasses[PassPos, 3];
    if (PassWidth > 0) and (PassHeight > 0) then
      Inc(Result, PassHeight * (1 + (PassWidth * BitsPerPixel + 7) div 8));
  end;
end;

// Chunks inside the file in the order of the specification, one IHDR, PLTE
// and tRNS each, and zlib data that inflates to exactly the image's rows.
function CheckPNG(Bytes: PByte; ByteCount: int64; MaxSide, MaxPixels: integer): integer;
const
  csChannels: array[0..6] of integer = (1, 0, 3, 1, 2, 0, 4);
  // libpng writes 8 KiB IDAT chunks: 4,096 for 32 MiB. TFPReaderPNG grows its
  // data stream by each chunk, so a file of tiny chunks costs much time.
  csMaxChunks = 100000;
var
  Pos, ChunkLength, DataPos, RawBytes, OutBytes: int64;
  ChunkType: string;
  BitDepth, ColorType: byte;
  PaletteLength: int64;
  ChunkCount, Status: integer;
  IsFirst, HasEnd, HasAlphaChunk, HasData: boolean;
  Stream: z_stream;
  Scratch: array[0..65535] of byte;

  // Inflates one IDAT chunk's data into Scratch, counting the bytes; stops
  // one byte past RawBytes (enough to see data that goes on).
  procedure InflateData(DataStart, DataLength: int64);
  var
    OutSpace: int64;
  begin
    Stream.next_in := Bytes + DataStart;
    Stream.avail_in := DataLength;
    while (Status = Z_OK) and (Stream.avail_in > 0) and (OutBytes <= RawBytes) do
    begin
      OutSpace := Min(int64(SizeOf(Scratch)), RawBytes + 1 - OutBytes);
      Stream.next_out := @Scratch[0];
      Stream.avail_out := OutSpace;
      Status := inflate(Stream, Z_NO_FLUSH);
      Inc(OutBytes, OutSpace - Stream.avail_out);
      if Status = Z_BUF_ERROR then Status := Z_OK;
    end;
  end;

begin
  Pos := Length(csPNGSignature);
  IsFirst := true;
  HasEnd := false;
  HasAlphaChunk := false;
  HasData := false;
  PaletteLength := -1;
  ColorType := 0;
  RawBytes := 0;
  OutBytes := 0;
  ChunkCount := 0;
  Status := Z_OK;
  Stream := Default(z_stream);
  if inflateInit(Stream) <> Z_OK then RefuseDamaged();
  try
    repeat
      Inc(ChunkCount);
      if (Pos + 12 > ByteCount) or (ChunkCount > csMaxChunks) then
        RefuseDamaged();
      ChunkLength := ReadBE32(Bytes, Pos);
      if ChunkLength > ByteCount - Pos - 12 then RefuseDamaged();
      SetString(ChunkType, PChar(Bytes) + Pos + 4, 4);
      DataPos := Pos + 8;
      if IsFirst then
      begin
        if (ChunkType <> 'IHDR') or (ChunkLength <> 13) then RefuseDamaged();
        BitDepth := Bytes[DataPos + 8];
        ColorType := Bytes[DataPos + 9];
        // The combinations of the PNG specification; the reader has no
        // conversion for the others.
        case ColorType of
          0: if not (BitDepth in [1, 2, 4, 8, 16]) then RefuseDamaged();
          3: if not (BitDepth in [1, 2, 4, 8]) then RefuseDamaged();
          2, 4, 6: if not (BitDepth in [8, 16]) then RefuseDamaged();
        else
          RefuseDamaged();
        end;
        if (Bytes[DataPos + 10] <> 0) or (Bytes[DataPos + 11] <> 0) or
          (Bytes[DataPos + 12] > 1) then RefuseDamaged();
        if (ReadBE32(Bytes, DataPos) = 0) or (ReadBE32(Bytes, DataPos + 4) = 0) then
          RefuseDamaged();
        Result := CheckImageSize(ReadBE32(Bytes, DataPos),
          ReadBE32(Bytes, DataPos + 4), MaxSide, MaxPixels);
        RawBytes := PNGRawBytes(ReadBE32(Bytes, DataPos), ReadBE32(Bytes,
          DataPos + 4), csChannels[ColorType] * BitDepth, Bytes[DataPos + 12] = 1);
      end
      else if ChunkType = 'IHDR' then RefuseDamaged()
      else if ChunkType = 'PLTE' then
      begin
        // The reader makes a palette for each PLTE and frees only the last.
        if (PaletteLength >= 0) or HasData or HasAlphaChunk or
          (ChunkLength = 0) or (ChunkLength mod 3 <> 0) or (ChunkLength > 768) then
          RefuseDamaged();
        PaletteLength := ChunkLength div 3;
      end
      else if ChunkType = 'tRNS' then
      begin
        if HasAlphaChunk or HasData then RefuseDamaged();
        HasAlphaChunk := true;
        // TFPReaderPNG reads 2 (grey) or 6 (colour) bytes without a check.
        case ColorType of
          0: if ChunkLength <> 2 then RefuseDamaged();
          2: if ChunkLength <> 6 then RefuseDamaged();
          3: if (PaletteLength < 0) or (ChunkLength > PaletteLength) then
               RefuseDamaged();
        end;
      end
      else if ChunkType = 'IDAT' then
      begin
        if (ColorType = 3) and (PaletteLength < 0) then RefuseDamaged();
        HasData := true;
        InflateData(DataPos, ChunkLength);
      end
      else if ChunkType = 'IEND' then HasEnd := true;
      Pos := DataPos + ChunkLength + 4;
      IsFirst := false;
    until HasEnd;
  finally
    inflateEnd(Stream);
  end;
  // A stream that ends early leaves the reader's line buffers unset.
  if not HasData or (Status <> Z_STREAM_END) or (OutBytes <> RawBytes) then
    RefuseDamaged();
end;

// One baseline, extended or progressive frame of 8-bit samples, scans that
// name its components once each, at most csWebUIMaxJPEGScans scans, an EOI.
function CheckJPEG(Bytes: PByte; ByteCount: int64; MaxSide, MaxPixels: integer;
  out FrameWidth, FrameHeight: int64): integer;
const
  csJPEGKindText = 'This kind of JPEG image (lossless, arithmetic-coded or' +
    ' hierarchical)';
var
  Pos, SegmentLength: int64;
  Marker, ComponentCount, ScanComponentCount: byte;
  ComponentPos, OtherPos: integer;
  HasFrame: boolean;
  ScanCount: integer;
  FrameIds: array[0..3] of byte = (0, 0, 0, 0);
  ScanIds: array[0..3] of byte;
  IsKnownId: boolean;
begin
  Result := 0;
  Pos := 2;
  HasFrame := false;
  ScanCount := 0;
  ComponentCount := 0;
  while true do
  begin
    // pasjpeg's next_marker skips other bytes up to the next 0xFF.
    while (Pos < ByteCount) and (Bytes[Pos] <> $FF) do Inc(Pos);
    while (Pos < ByteCount) and (Bytes[Pos] = $FF) do Inc(Pos);
    if Pos >= ByteCount then RefuseDamaged();
    Marker := Bytes[Pos];
    Inc(Pos);
    case Marker of
      $D9: break;
      $00, $01, $D0..$D7: continue;
      $D8: RefuseDamaged();
      // pasjpeg reads only Huffman-coded frames; DHP starts a hierarchical file.
      $C3, $C5..$C7, $C9..$CB, $CD..$CF, $DE: RefuseFormat(csJPEGKindText);
    end;
    if Pos + 2 > ByteCount then RefuseDamaged();
    SegmentLength := ReadBE16(Bytes, Pos);
    if (SegmentLength < 2) or (Pos + SegmentLength > ByteCount) then
      RefuseDamaged();
    if Marker in [$C0..$C2] then
    begin
      if HasFrame or (SegmentLength < 8) then RefuseDamaged();
      if Bytes[Pos + 2] <> 8 then
        RefuseFormat('JPEG images with more than 8 bits per colour');
      FrameHeight := ReadBE16(Bytes, Pos + 3);
      FrameWidth := ReadBE16(Bytes, Pos + 5);
      ComponentCount := Bytes[Pos + 7];
      if not (ComponentCount in [1, 3, 4]) or (FrameWidth = 0) or
        (FrameHeight = 0) or (SegmentLength < 8 + 3 * ComponentCount) then
        RefuseDamaged();
      // A scan names components by these ids: each must be unique.
      for ComponentPos := 0 to ComponentCount - 1 do
      begin
        FrameIds[ComponentPos] := Bytes[Pos + 8 + 3 * ComponentPos];
        for OtherPos := 0 to ComponentPos - 1 do
          if FrameIds[OtherPos] = FrameIds[ComponentPos] then RefuseDamaged();
      end;
      Result := CheckImageSize(FrameWidth, FrameHeight, MaxSide, MaxPixels);
      HasFrame := true;
    end;
    if Marker = $DA then
    begin
      if not HasFrame or (SegmentLength < 3) then RefuseDamaged();
      // pasjpeg's get_sos does not check the ids: a component named twice or
      // not at all leaves rows of the image unwritten.
      ScanComponentCount := Bytes[Pos + 2];
      if (ScanComponentCount < 1) or (ScanComponentCount > ComponentCount) or
        (SegmentLength <> 6 + 2 * ScanComponentCount) then RefuseDamaged();
      for ComponentPos := 0 to ScanComponentCount - 1 do
      begin
        ScanIds[ComponentPos] := Bytes[Pos + 3 + 2 * ComponentPos];
        IsKnownId := false;
        for OtherPos := 0 to ComponentCount - 1 do
          if FrameIds[OtherPos] = ScanIds[ComponentPos] then IsKnownId := true;
        if not IsKnownId then RefuseDamaged();
        for OtherPos := 0 to ComponentPos - 1 do
          if ScanIds[OtherPos] = ScanIds[ComponentPos] then RefuseDamaged();
      end;
    end;
    Inc(Pos, SegmentLength);
    if Marker = $DA then
    begin
      Inc(ScanCount);
      if ScanCount > csWebUIMaxJPEGScans then RefuseDamaged();
      // Entropy-coded data: 0xFF is followed by 0x00 (a data byte), a restart
      // marker or more 0xFF fill bytes; anything else starts the next marker.
      while true do
      begin
        if Pos + 1 >= ByteCount then RefuseDamaged();
        if (Bytes[Pos] = $FF) and not (Bytes[Pos + 1] in [$00, $D0..$D7, $FF]) then
          break;
        Inc(Pos);
      end;
    end;
  end;
  if ScanCount = 0 then RefuseDamaged();
end;

// Uncompressed 16, 24 and 32 bits per pixel, a header of at least 40 bytes,
// and all pixels present where TFPReaderBMP reads them.
function CheckBMP(Bytes: PByte; ByteCount: int64; MaxSide, MaxPixels: integer;
  out Width, Height: int64): integer;
const
  csBMPKindText = 'This kind of BMP image (with a palette, compression or' +
    ' an old header)';
var
  HeaderBytes, PixelStart, RowBytes, ColourCount: int64;
  BitCount: longword;
  Compression: longword;
begin
  if ByteCount < 14 + 40 then RefuseDamaged();
  HeaderBytes := longint(ReadLE32(Bytes, 14));
  Width := longint(ReadLE32(Bytes, 18));
  Height := Abs(int64(longint(ReadLE32(Bytes, 22))));
  BitCount := ReadLE16(Bytes, 28);
  Compression := ReadLE32(Bytes, 30);
  ColourCount := ReadLE32(Bytes, 46);
  if (HeaderBytes < 40) or (BitCount <= 8) or
    ((Compression <> 0) and (Compression <> 3)) then RefuseFormat(csBMPKindText);
  if ((BitCount <> 16) and (BitCount <> 24) and (BitCount <> 32)) or
    ((Compression = 3) and (BitCount = 24)) then RefuseDamaged();
  // Masks inside a longer header: the reader looks for them after it.
  if (Compression = 3) and (HeaderBytes <> 40) then RefuseFormat(csBMPKindText);
  if (Width <= 0) or (Height = 0) then RefuseDamaged();
  Result := CheckImageSize(Width, Height, MaxSide, MaxPixels);
  PixelStart := 14 + HeaderBytes;
  if Compression = 3 then Inc(PixelStart, 12)
  else Inc(PixelStart, ColourCount * 4);
  if ReadLE32(Bytes, 10) <> PixelStart then RefuseFormat(csBMPKindText);
  RowBytes := ((Width * BitCount + 31) div 32) * 4;
  if PixelStart + RowBytes * Height > ByteCount then RefuseDamaged();
end;

function MemoryStreamOf(const Bytes: string): TMemoryStream;
begin
  Result := TMemoryStream.Create;
  Result.Write(PChar(Bytes)^, Length(Bytes));
end;

function ReadJPEGSize(const Bytes: string; out Width, Height: int64): boolean;
var
  Data: TMemoryStream;
begin
  Width := 0;
  Height := 0;
  Data := MemoryStreamOf(Bytes);
  try
    try
      Result := CheckJPEGOrBMPSize(Data, Width, Height) = wifJPEG;
    except
      on E: EWebUIUploadRefused do Result := false;
    end;
  finally
    Data.Free;
  end;
end;

function CheckJPEGOrBMPSize(Data: TMemoryStream; out Width, Height: int64):
  TWebUIImageFormat;
begin
  if HasBytesAt(Data.Memory, Data.Size, 0, #$FF#$D8#$FF) then
  begin
    CheckJPEG(Data.Memory, Data.Size, csWebUIMaxUploadSide,
      csWebUIMaxUploadPixels, Width, Height);
    Exit(wifJPEG);
  end;
  if not HasBytesAt(Data.Memory, Data.Size, 0, 'BM') then RefuseDamaged();
  CheckBMP(Data.Memory, Data.Size, csWebUIMaxUploadSide,
    csWebUIMaxUploadPixels, Width, Height);
  Result := wifBMP;
end;

// P1 to P3 (text) with every number at most 6 characters long; P4 to P6
// (binary) are refused.
function CheckPNM(Bytes: PByte; ByteCount: int64; MaxSide, MaxPixels: integer): integer;
const
  csWhiteSpace = [9, 10, 13, 32];
var
  Pos: int64;
  Width, Height: int64;

  // The next number as ReadInteger reads it ('' at the end), and the white
  // space character after it.
  function NextToken(): string;
  var
    Start: int64;
  begin
    // DropWhiteSpaces: white space, and a '#' comment up to a line feed.
    while Pos < ByteCount do
    begin
      if Bytes[Pos] in csWhiteSpace then Inc(Pos)
      else if Bytes[Pos] = Ord('#') then
      begin
        while (Pos < ByteCount) and (Bytes[Pos] <> 10) do Inc(Pos);
      end
      else break;
    end;
    Start := Pos;
    while (Pos < ByteCount) and not (Bytes[Pos] in csWhiteSpace) do Inc(Pos);
    if Pos - Start > 6 then RefuseDamaged();
    SetString(Result, PChar(Bytes) + Start, Pos - Start);
    if Pos < ByteCount then Inc(Pos);
  end;

  function NextHeaderNumber(): int64;
  var
    Token: string;
  begin
    Token := NextToken();
    if not IsDecimalDigits(Token, 6) or (Pos >= ByteCount) then RefuseDamaged();
    Result := StrToInt64(Token);
    if Result = 0 then RefuseDamaged();
  end;

begin
  if Bytes[1] in [Ord('4')..Ord('6')] then
    RefuseFormat('Binary PNM images (PBM, PGM and PPM)');
  Pos := 2;
  Width := NextHeaderNumber();
  Height := NextHeaderNumber();
  Result := CheckImageSize(Width, Height, MaxSide, MaxPixels);
  if Bytes[1] <> Ord('1') then NextHeaderNumber();
  while Pos < ByteCount do NextToken();
end;

// 1 bit in 1 or 4 planes, 8 bits in 1 plane (palette at the end) or 3 planes,
// lines long enough for the width, and uncompressed pixels all present.
function CheckPCX(Bytes: PByte; ByteCount: int64; MaxSide, MaxPixels: integer): integer;
var
  BitsPerPixel, Planes, Encoding: byte;
  PaletteType, LineBytes: longword;
  Width, Height, NeededLineBytes, PixelBytes: int64;
begin
  if ByteCount < 128 then RefuseUpload('not_an_image', csNotAnImageText);
  Encoding := Bytes[2];
  BitsPerPixel := Bytes[3];
  Planes := Bytes[65];
  LineBytes := ReadLE16(Bytes, 66);
  PaletteType := ReadLE16(Bytes, 68);
  // The header test of TFPReaderPCX.InternalCheck.
  if not (Bytes[1] in [0, 2, 3, 5]) or not (Planes in [1, 3, 4]) or
    ((PaletteType <> 1) and (PaletteType <> 2)) then
    RefuseUpload('not_an_image', csNotAnImageText);
  if not (Encoding in [0, 1]) then RefuseDamaged();
  if not (((BitsPerPixel = 1) and (Planes in [1, 4])) or
    ((BitsPerPixel = 8) and (Planes = 1)) or
    ((BitsPerPixel = 8) and (Planes = 3) and (PaletteType = 1))) then
    RefuseFormat('This kind of PCX image');
  Width := int64(ReadLE16(Bytes, 8)) - ReadLE16(Bytes, 4) + 1;
  Height := int64(ReadLE16(Bytes, 10)) - ReadLE16(Bytes, 6) + 1;
  if (Width <= 0) or (Height <= 0) then RefuseDamaged();
  Result := CheckImageSize(Width, Height, MaxSide, MaxPixels);
  NeededLineBytes := (Width * BitsPerPixel + 7) div 8;
  if (LineBytes < NeededLineBytes) or (LineBytes > NeededLineBytes + 4) then
    RefuseDamaged();
  PixelBytes := ByteCount - 128;
  if (BitsPerPixel = 8) and (Planes = 1) then
  begin
    if (ByteCount < 128 + 769) or (Bytes[ByteCount - 769] <> $0C) then
      RefuseDamaged();
    Dec(PixelBytes, 769);
  end;
  if (Encoding = 0) and (int64(LineBytes) * Planes * Height > PixelBytes) then
    RefuseDamaged();
end;

// The format of a file this program does not read, named for the refusal;
// '' when the content matches none of them.
function RefusedFormatName(Bytes: PByte; ByteCount: int64): string;
begin
  Result := '';
  if HasBytesAt(Bytes, ByteCount, 0, 'GIF8') then Result := 'GIF images'
  else if HasBytesAt(Bytes, ByteCount, 0, 'II*'#0) or
    HasBytesAt(Bytes, ByteCount, 0, 'MM'#0'*') then Result := 'TIFF images'
  else if HasBytesAt(Bytes, ByteCount, 0, '8BPS') then Result := 'Photoshop images'
  else if HasBytesAt(Bytes, ByteCount, 0, 'RIFF') and
    HasBytesAt(Bytes, ByteCount, 8, 'WEBP') then Result := 'WebP images'
  else if HasBytesAt(Bytes, ByteCount, 4, 'ftypavi') then Result := 'AVIF images'
  else if HasBytesAt(Bytes, ByteCount, 4, 'ftyphei') or
    HasBytesAt(Bytes, ByteCount, 4, 'ftyphev') or
    HasBytesAt(Bytes, ByteCount, 4, 'ftypmif1') or
    HasBytesAt(Bytes, ByteCount, 4, 'ftypmsf1') then Result := 'HEIC images'
  else if HasBytesAt(Bytes, ByteCount, 0, #$FF#$0A) or
    HasBytesAt(Bytes, ByteCount, 0, #0#0#0#$0C'JXL ') then Result := 'JPEG XL images'
  else if HasBytesAt(Bytes, ByteCount, 0, '/* XPM */') then Result := 'XPM images'
  else if HasBytesAt(Bytes, ByteCount, 0, 'P7') then Result := 'PAM images';
end;

// The format of Bytes after its structure check; raises EWebUIUploadRefused.
function CheckImageStructure(Bytes: PByte; ByteCount: int64;
  MaxSide, MaxPixels: integer; out PixelCount: integer): TWebUIImageFormat;
var
  RefusedName: string;
  Width, Height: int64;
begin
  if (ByteCount >= Length(csPNGSignature)) and
    CompareMem(Bytes, @csPNGSignature[0], Length(csPNGSignature)) then
  begin
    PixelCount := CheckPNG(Bytes, ByteCount, MaxSide, MaxPixels);
    Exit(wifPNG);
  end;
  if HasBytesAt(Bytes, ByteCount, 0, #$FF#$D8#$FF) then
  begin
    PixelCount := CheckJPEG(Bytes, ByteCount, MaxSide, MaxPixels, Width, Height);
    Exit(wifJPEG);
  end;
  if HasBytesAt(Bytes, ByteCount, 0, 'BM') then
  begin
    PixelCount := CheckBMP(Bytes, ByteCount, MaxSide, MaxPixels, Width, Height);
    Exit(wifBMP);
  end;
  if (ByteCount >= 3) and (Bytes[0] = Ord('P')) and
    (Bytes[1] in [Ord('1')..Ord('6')]) and (Bytes[2] in [9, 10, 13, 32]) then
  begin
    PixelCount := CheckPNM(Bytes, ByteCount, MaxSide, MaxPixels);
    Exit(wifPNM);
  end;
  if (ByteCount >= 1) and (Bytes[0] = $0A) then
  begin
    PixelCount := CheckPCX(Bytes, ByteCount, MaxSide, MaxPixels);
    Exit(wifPCX);
  end;
  RefusedName := RefusedFormatName(Bytes, ByteCount);
  if RefusedName <> '' then RefuseFormat(RefusedName);
  RefuseUpload('not_an_image', csNotAnImageText);
  Result := wifPNG;  // not reached
end;

function SpokenDuration(Seconds: int64): string;

  function Counted(Count: int64; const UnitName: string): string;
  begin
    Result := IntToStr(Count) + ' ' + UnitName;
    if Count <> 1 then Result := Result + 's';
  end;

begin
  if Seconds < 60 then Exit(Counted(Seconds, 'second'));
  Result := Counted(Seconds div 60, 'minute');
  if Seconds mod 60 <> 0 then
    Result := Result + ' ' + Counted(Seconds mod 60, 'second');
end;

procedure RefuseAudioDamaged();
begin
  RefuseUpload('audio_damaged', csAudioDamagedText);
end;

// The two sentences of a sound file this program does not read; Kind names it.
procedure RefuseAudioFormat(const Kind: string);
begin
  RefuseUpload('audio_format_not_accepted', Format('%s cannot be read by this' +
    ' program. Send the sound as a WAV file of 16-bit PCM, mono or stereo,' +
    ' %s to %s samples per second.', [Kind,
    GroupedNumber(csWebUIMinUploadSampleRate),
    GroupedNumber(csWebUIMaxUploadSampleRate)]));
end;

// The name of a sound format other than WAV, for the refusal; '' when the
// content matches none of them.
function RefusedAudioFormatName(Bytes: PByte; ByteCount: int64): string;
begin
  Result := '';
  if HasBytesAt(Bytes, ByteCount, 0, 'ID3') or ((ByteCount >= 2) and
    (Bytes[0] = $FF) and ((Bytes[1] and $E0) = $E0)) then
    Result := 'MP3 sound files'
  else if HasBytesAt(Bytes, ByteCount, 0, 'OggS') then Result := 'Ogg sound files'
  else if HasBytesAt(Bytes, ByteCount, 0, 'fLaC') then Result := 'FLAC sound files'
  else if HasBytesAt(Bytes, ByteCount, 4, 'ftyp') then Result := 'M4A and MP4 files'
  else if HasBytesAt(Bytes, ByteCount, 0, #$1A#$45#$DF#$A3) then
    Result := 'WebM and Matroska files'
  else if HasBytesAt(Bytes, ByteCount, 0, 'FORM') and
    (HasBytesAt(Bytes, ByteCount, 8, 'AIFF') or
    HasBytesAt(Bytes, ByteCount, 8, 'AIFC')) then Result := 'AIFF sound files';
end;

function CheckUploadedWav(Bytes: PByte; ByteCount: int64;
  MaxSeconds: integer): TWebUIWavInfo;
var
  Pos, ChunkSize, DataBytes: int64;
  ChunkId: string;
  FormatTag, ChannelCount, SampleRate, BitsPerSample, BlockAlign: longword;
  ChunkCount: integer;
  HasFormat, HasData: boolean;
  RefusedName: string;
begin
  Result := Default(TWebUIWavInfo);
  if not (HasBytesAt(Bytes, ByteCount, 0, 'RIFF') and
    HasBytesAt(Bytes, ByteCount, 8, 'WAVE')) then
  begin
    RefusedName := RefusedAudioFormatName(Bytes, ByteCount);
    if RefusedName <> '' then RefuseAudioFormat(RefusedName);
    RefuseUpload('not_audio', 'This file is not a WAV sound file. Send the' +
      ' sound as a WAV file of 16-bit PCM, mono or stereo.');
  end;
  // The RIFF size counts every byte after its field, so a cut file shows.
  if ReadLE32(Bytes, 4) <> ByteCount - 8 then RefuseAudioDamaged();
  Pos := 12;
  HasFormat := false;
  HasData := false;
  DataBytes := 0;
  BlockAlign := 0;
  ChunkCount := 0;
  // Every chunk lies inside the file (with its pad byte); one "fmt " (16, 18
  // or 40 bytes, the sizes the format defines), then one "data".
  while Pos < ByteCount do
  begin
    Inc(ChunkCount);
    if (ChunkCount > csMaxWavChunks) or (Pos + 8 > ByteCount) then
      RefuseAudioDamaged();
    SetString(ChunkId, PChar(Bytes) + Pos, 4);
    ChunkSize := ReadLE32(Bytes, Pos + 4);
    if Pos + 8 + ChunkSize + (ChunkSize and 1) > ByteCount then
      RefuseAudioDamaged();
    if ChunkId = 'fmt ' then
    begin
      if HasFormat or HasData or not ((ChunkSize = 16) or (ChunkSize = 18) or
        (ChunkSize = 40)) then RefuseAudioDamaged();
      // Read as longwords and checked before any is stored in an integer.
      FormatTag := ReadLE16(Bytes, Pos + 8);
      ChannelCount := ReadLE16(Bytes, Pos + 10);
      SampleRate := ReadLE32(Bytes, Pos + 12);
      BlockAlign := ReadLE16(Bytes, Pos + 20);
      BitsPerSample := ReadLE16(Bytes, Pos + 22);
      if FormatTag <> 1 then
        RefuseAudioFormat('This kind of WAV file (compressed, floating point' +
          ' or extensible)');
      if BitsPerSample <> 16 then
        RefuseAudioFormat(Format('WAV files of %d bits per sample',
          [BitsPerSample]));
      if ChannelCount = 0 then RefuseAudioDamaged();
      if ChannelCount > csWebUIMaxUploadChannels then
        RefuseAudioFormat(Format('WAV files of %d channels', [ChannelCount]));
      if (SampleRate < csWebUIMinUploadSampleRate) or
        (SampleRate > csWebUIMaxUploadSampleRate) then
        RefuseAudioFormat(Format('WAV files of %s samples per second',
          [GroupedNumber(SampleRate)]));
      if (BlockAlign <> 2 * ChannelCount) or
        (ReadLE32(Bytes, Pos + 16) <> SampleRate * BlockAlign) then
        RefuseAudioDamaged();
      Result.ChannelCount := ChannelCount;
      Result.SampleRate := SampleRate;
      HasFormat := true;
    end
    else if ChunkId = 'data' then
    begin
      if not HasFormat or HasData or (ChunkSize mod BlockAlign <> 0) then
        RefuseAudioDamaged();
      DataBytes := ChunkSize;
      HasData := true;
    end;
    Pos := Pos + 8 + ChunkSize + (ChunkSize and 1);
  end;
  if not HasData then RefuseAudioDamaged();
  Result.FrameCount := DataBytes div BlockAlign;
  // Below a tenth of a second the resampling to 16 kHz may leave no sample.
  if Result.FrameCount < Result.SampleRate div 10 then
    RefuseUpload('audio_empty', 'This sound file holds no sound, or less than' +
      ' a tenth of a second. Choose another file.');
  if Result.FrameCount > int64(MaxSeconds) * Result.SampleRate then
    RefuseUpload('audio_too_long', Format('This recording is %s long; this' +
      ' program takes at most %s. Choose a shorter recording, or cut this one' +
      ' first.', [SpokenDuration((Result.FrameCount + Result.SampleRate - 1) div
      Result.SampleRate), SpokenDuration(MaxSeconds)]));
end;

procedure CheckUploadedVideo(Bytes: PByte; ByteCount: int64);
const
  // The boxes a QuickTime or MP4 file may start with (old QuickTime files
  // have no "ftyp").
  csFirstBoxTypes: array[0..6] of string = ('ftyp', 'moov', 'mdat', 'free',
    'skip', 'wide', 'pnot');
var
  BoxPos, BoxBytes, HeaderBytes: int64;
  BoxType: string;
  BoxCount, CharPos: integer;
  HasMovie: boolean;
begin
  BoxType := '';
  if ByteCount >= 8 then SetString(BoxType, PChar(Bytes + 4), 4);
  if not IsStringInList(BoxType, csFirstBoxTypes) then
    RefuseUpload('video_format_not_accepted', csNotAVideoText);
  BoxPos := 0;
  BoxCount := 0;
  HasMovie := false;
  while BoxPos < ByteCount do
  begin
    Inc(BoxCount);
    if (ByteCount - BoxPos < 8) or (BoxCount > csMaxVideoBoxes) then
      RefuseUpload('video_damaged', csVideoDamagedText);
    SetString(BoxType, PChar(Bytes + BoxPos + 4), 4);
    for CharPos := 1 to 4 do
      if not (BoxType[CharPos] in [#32..#126]) then
        RefuseUpload('video_damaged', csVideoDamagedText);
    BoxBytes := ReadBE32(Bytes, BoxPos);
    HeaderBytes := 8;
    if BoxBytes = 1 then
    begin
      // A 64-bit size follows the type.
      if ByteCount - BoxPos < 16 then
        RefuseUpload('video_damaged', csVideoDamagedText);
      BoxBytes := (int64(ReadBE32(Bytes, BoxPos + 8)) shl 32) or
        ReadBE32(Bytes, BoxPos + 12);
      HeaderBytes := 16;
    end
    else if BoxBytes = 0 then
      BoxBytes := ByteCount - BoxPos;   // the last box, to the end of the file
    if (BoxBytes < HeaderBytes) or (BoxBytes > ByteCount - BoxPos) then
      RefuseUpload('video_damaged', csVideoDamagedText);
    if BoxType = 'moov' then
    begin
      if HasMovie then RefuseUpload('video_damaged', csVideoDamagedText);
      HasMovie := true;
    end;
    Inc(BoxPos, BoxBytes);
  end;
  if not HasMovie then RefuseUpload('video_damaged', csVideoDamagedText);
end;

function DecodeUploadedImage(Data: TMemoryStream; MaxSide, MaxPixels: integer;
  out Format: TWebUIImageFormat; TryReservePixels: TWebUITryReserveImagePixels):
  TFPMemoryImage;
var
  Reader: TFPCustomImageReader;
  Image: TWebUIBoundedImage;
  PixelCount: integer;
begin
  Format := CheckImageStructure(PByte(Data.Memory), Data.Size, MaxSide,
    MaxPixels, PixelCount);
  if Assigned(TryReservePixels) then
  begin
    if not TryReservePixels(PixelCount) then Exit(nil);
    MaxPixels := PixelCount;
  end;
  Reader := nil;
  Image := TWebUIBoundedImage.Create(0, 0);
  try
    Image.MaxSide := MaxSide;
    Image.MaxPixels := MaxPixels;
    Reader := csReaderClasses[Format].Create;
    try
      Data.Position := 0;
      // ImageRead runs the reader's own content test, then InternalRead.
      Reader.ImageRead(Data, Image);
      if (Image.Width = 0) or (Image.Height = 0) then RefuseDamaged();
    except
      on E: EWebUIUploadRefused do raise;
      on E: Exception do
      begin
        WriteLn(SysUtils.Format('Upload: the %s reader refused the file: %s: %s',
          [csWebUIImageFormatNames[Format], E.ClassName, E.Message]));
        RefuseDamaged();
      end;
    end;
  except
    Image.Free;
    Reader.Free;
    raise;
  end;
  Reader.Free;
  Result := Image;
end;

// True when a pixel of Image is not fully opaque.
function HasTransparentPixel(Image: TFPCustomImage): boolean;
var
  X, Y: integer;
begin
  for Y := 0 to Image.Height - 1 do
    for X := 0 to Image.Width - 1 do
      if Image.Colors[X, Y].Alpha <> alphaOpaque then Exit(true);
  Result := false;
end;

function UploadedImageEntryLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
begin
  Result := UploadedImageLimitsJSON();
end;

function UploadedVideoLimitsJSON(): TJSONObject;
begin
  Result := TJSONObject.Create(['upload_bytes_max', csWebUIMaxUploadVideoBytes,
    'seconds_max', csWebUIMaxVideoSeconds,
    'frames_max', csWebUIMaxVideoFrames,
    'frame_rate_min', csWebUIMinVideoFrameRate,
    'frame_rate_max', csWebUIMaxVideoFrameRate,
    'pixels_max', csWebUIMaxUploadPixels,
    'side_max', csWebUIMaxUploadSide]);
end;

function UploadedImageLimitsJSON(): TJSONObject;
begin
  Result := TJSONObject.Create(['side_max', csWebUIMaxUploadSide,
    'pixels_max', csWebUIMaxUploadPixels,
    'upload_bytes_max', csWebUIMaxUploadBytes]);
end;

function UploadJSON(const Upload: TWebUIUpload): TJSONObject;
begin
  if Upload.Kind = wukClassifier then
    Exit(TJSONObject.Create(['id', Upload.Id, 'bytes', Upload.Bytes, 'format',
      'zip']));
  if Upload.Kind in [wukVideo, wukSubtitleVideo] then
  begin
    Result := TJSONObject.Create([
      'id', Upload.Id,
      'bytes', Upload.Bytes,
      'format', 'mp4',
      'width', Upload.Video.Width,
      'height', Upload.Video.Height,
      'frame_rate', IntToStr(Upload.Video.FrameRateNum) + '/' +
        IntToStr(Upload.Video.FrameRateDen),
      'frame_count', Upload.Video.FrameCount,
      'rotation', Upload.Video.Rotation,
      'has_audio', Upload.Video.HasAudio,
      'audio_codec', Upload.Video.AudioCodec]);
    Result.Add('frame_rate_value', RoundedNumberJSON(Upload.Video.FrameRateNum /
      Upload.Video.FrameRateDen, 3));
    Result.Add('duration_seconds', RoundedNumberJSON(
      Upload.Video.DurationSeconds, 3));
    exit;
  end;
  if Upload.Kind = wukAudio then
    Exit(TJSONObject.Create([
      'id', Upload.Id,
      'bytes', Upload.Bytes,
      'format', 'wav',
      'sample_rate', Upload.Audio.SampleRate,
      'channels', Upload.Audio.ChannelCount,
      'duration_seconds', Upload.Audio.FrameCount / Upload.Audio.SampleRate]));
  Result := TJSONObject.Create([
    'id', Upload.Id,
    'width', Upload.Width,
    'height', Upload.Height,
    'bytes', Upload.Bytes,
    'format', csWebUIImageFormatNames[Upload.Format],
    'has_alpha', Upload.HasAlpha]);
end;

{ TWebUIUploadStore }

const
  csUploadIdRandomDigits = 32;

function IsWebUIUploadId(const Id: string): boolean;
var
  CharPos, StemLength: integer;
  Stem: string;
begin
  StemLength := Length(Id) - csUploadIdRandomDigits - 1;
  if StemLength <= 0 then Exit(false);
  Stem := System.Copy(Id, 1, StemLength);
  Result := (Id[StemLength + 1] = '-') and IsWebUITimeId(Stem);
  if not Result then exit;
  for CharPos := StemLength + 2 to Length(Id) do
    if not (Id[CharPos] in ['0'..'9', 'a'..'f']) then Exit(false);
end;

// A held or chat-named id stays valid for long, so it must not be guessable:
// CreateGUID draws its 122 random bits from the system's random source.
function NewUploadId(IsTaken: TWebUIIsIdTaken): string;
var
  Guid: TGUID;
begin
  CreateGUID(Guid);
  Result := NewWebUITimeId(IsTaken) + '-' + LowerCase(StringReplace(
    System.Copy(GUIDToString(Guid), 2, 36), '-', '', [rfReplaceAll]));
end;

function StoredFileBytes(const FileName: string): int64;
var
  Info: TSearchRec;
begin
  Result := 0;
  if FindFirst(FileName, faAnyFile, Info) = 0 then Result := Info.Size;
  FindClose(Info);
end;

constructor TWebUIUploadStore.Create(const AUploadsDir: string;
  AMaxWaiting: integer; AMaxHeld: integer; AMaxHeldBytes: int64);
begin
  inherited Create;
  FLock := TCriticalSection.Create;
  FUploadsDir := IncludeTrailingPathDelimiter(AUploadsDir);
  FMaxWaiting := AMaxWaiting;
  FMaxHeld := AMaxHeld;
  FMaxHeldBytes := AMaxHeldBytes;
  FPendingIds := TStringList.Create;
end;

destructor TWebUIUploadStore.Destroy;
begin
  FPendingIds.Free;
  FLock.Free;
  inherited Destroy;
end;

function TWebUIUploadStore.IndexOfWaiting(const Id: string): integer;
begin
  for Result := 0 to High(FWaiting) do
    if FWaiting[Result].Id = Id then exit;
  Result := -1;
end;

procedure TWebUIUploadStore.RemoveWaitingAt(Index: integer);
begin
  Delete(FWaiting, Index, 1);
end;

function TWebUIUploadStore.IndexOfHeld(const Id: string): integer;
begin
  for Result := 0 to High(FHeld) do
    if (FHeld[Result].Upload.Id = Id) and not FHeld[Result].IsRemoved then exit;
  Result := -1;
end;

procedure TWebUIUploadStore.TrimHeld();
var
  HeldBytes: int64;
  Index, OldestIndex: integer;
begin
  repeat
    HeldBytes := 0;
    OldestIndex := -1;
    for Index := 0 to High(FHeld) do
    begin
      Inc(HeldBytes, FHeld[Index].Upload.StoredBytes);
      if (FHeld[Index].Borrows = 0) and ((OldestIndex < 0) or
        (FHeld[Index].LastUse < FHeld[OldestIndex].LastUse)) then
        OldestIndex := Index;
    end;
    if ((Length(FHeld) <= FMaxHeld) and (HeldBytes <= FMaxHeldBytes)) or
      (OldestIndex < 0) then exit;
    SysUtils.DeleteFile(FHeld[OldestIndex].Upload.FileName);
    Delete(FHeld, OldestIndex, 1);
  until false;
end;

// True for <id>, the extension of a kind and their .tmp with an id the store gives (or
// gave before ids had a random part: a bare NewWebUITimeId).
function IsStoreFileName(const FileName: string): boolean;
var
  Stem: string;
begin
  Stem := FileName;
  if ExtractFileExt(Stem) = '.tmp' then Stem := ChangeFileExt(Stem, '');
  Result := IsStringInList(ExtractFileExt(Stem), csUploadExtensions) and
    (IsWebUIUploadId(ChangeFileExt(Stem, '')) or
    IsWebUITimeId(ChangeFileExt(Stem, '')));
end;

function TWebUIUploadStore.RemoveAllFiles(): integer;
var
  Info: TSearchRec;
  Names: TStringList;
  NamePos: integer;
begin
  Result := 0;
  Names := TStringList.Create;
  FLock.Enter;
  try
    SetLength(FWaiting, 0);
    SetLength(FHeld, 0);
    ForceDirectories(FUploadsDir);
    // A linked folder may hold anything: nothing is deleted through it.
    if IsSymbolicLink(ExcludeTrailingPathDelimiter(FUploadsDir)) then exit;
    if FindFirst(FUploadsDir + '*', faAnyFile, Info) = 0 then
    try
      repeat
        if ((Info.Attr and faDirectory) = 0) and IsStoreFileName(Info.Name) and
          not IsSymbolicLink(FUploadsDir + Info.Name) then Names.Add(Info.Name);
      until FindNext(Info) <> 0;
    finally
      FindClose(Info);
    end;
    for NamePos := 0 to Names.Count - 1 do
      if SysUtils.DeleteFile(FUploadsDir + Names[NamePos]) then Inc(Result);
  finally
    FLock.Leave;
    Names.Free;
  end;
end;

procedure TWebUIUploadStore.Keep(var Upload: TWebUIUpload;
  WriteUpload: TWebUIUploadWriter);
var
  TempName: string;
  IsWritten: boolean;
  KindCount, Index, KindMax: integer;
  Refusal: EWebUIUploadRefused;

  function IsIdTaken(const Id: string): boolean;
  var
    Kind: TWebUIUploadKind;
  begin
    Result := (IndexOfWaiting(Id) >= 0) or (FPendingIds.IndexOf(Id) >= 0);
    for Kind := Low(Kind) to High(Kind) do
      Result := Result or FileExists(FUploadsDir + Id + csUploadExtensions[Kind]);
  end;

begin
  FLock.Enter;
  try
    Upload.Id := NewUploadId(@IsIdTaken);
    FPendingIds.Add(Upload.Id);
  finally
    FLock.Leave;
  end;
  Upload.FileName := FUploadsDir + Upload.Id + csUploadExtensions[Upload.Kind];
  TempName := Upload.FileName + '.tmp';
  Refusal := nil;
  try
    ForceDirectories(FUploadsDir);
    // A writer may refuse what it wrote (a video ffprobe cannot read).
    WriteUpload(TempName);
    IsWritten := ReplaceFileWith(TempName, Upload.FileName);
    Upload.StoredBytes := StoredFileBytes(Upload.FileName);
  except
    on E: EWebUIUploadRefused do
    begin
      IsWritten := false;
      Refusal := EWebUIUploadRefused.Create(E.Code, E.Message, E.Status);
    end
    else IsWritten := false;
  end;
  FLock.Enter;
  try
    FPendingIds.Delete(FPendingIds.IndexOf(Upload.Id));
    if IsWritten then
    begin
      Insert(Upload, FWaiting, Length(FWaiting));
      // The cap counts this kind only, so sounds never push out an image.
      KindMax := FMaxWaiting;
      if Upload.Kind in [wukVideo, wukSubtitleVideo, wukClassifier] then
        KindMax := Min(KindMax, csWebUIMaxWaitingVideoUploads);
      KindCount := 0;
      for Index := 0 to High(FWaiting) do
        if FWaiting[Index].Kind = Upload.Kind then Inc(KindCount);
      Index := 0;
      while KindCount > KindMax do
      begin
        if FWaiting[Index].Kind = Upload.Kind then
        begin
          SysUtils.DeleteFile(FWaiting[Index].FileName);
          RemoveWaitingAt(Index);
          Dec(KindCount);
        end
        else Inc(Index);
      end;
    end;
  finally
    FLock.Leave;
  end;
  if not IsWritten then
  begin
    SysUtils.DeleteFile(TempName);
    if Refusal <> nil then raise Refusal;
    raise EWebUIUploadSaveError.Create('The ' + csUploadNouns[Upload.Kind] +
      ' could not be saved in ' + ExcludeTrailingPathDelimiter(FUploadsDir) +
      '. Free some disk space or check the folder''s rights, then send the ' +
      csUploadNouns[Upload.Kind] + ' again.');
  end;
end;

function TWebUIUploadStore.AddImage(Data: TMemoryStream; MaxSide,
  MaxPixels: integer): TWebUIUpload;
var
  Image: TFPMemoryImage;
  HasAlpha: boolean;

  procedure WritePNG(const FileName: string);
  var
    Writer: TFPWriterPNG;
  begin
    Writer := TFPWriterPNG.Create;
    try
      Writer.UseAlpha := HasAlpha;
      Writer.WordSized := false;
      Writer.Indexed := false;
      Writer.GrayScale := false;
      Image.SaveToFile(FileName, Writer);
    finally
      Writer.Free;
    end;
  end;

begin
  Result := Default(TWebUIUpload);
  Result.Kind := wukImage;
  Image := DecodeUploadedImage(Data, Min(MaxSide, csWebUIMaxUploadSide),
    Min(MaxPixels, csWebUIMaxUploadPixels), Result.Format);
  try
    Result.Width := Image.Width;
    Result.Height := Image.Height;
    Result.Bytes := Data.Size;
    HasAlpha := (Result.Format = wifPNG) and HasTransparentPixel(Image);
    Result.HasAlpha := HasAlpha;
    Keep(Result, @WritePNG);
  finally
    Image.Free;
  end;
end;

function TWebUIUploadStore.AddAudio(Data: TMemoryStream;
  MaxSeconds: integer): TWebUIUpload;

  procedure WriteBytes(const FileName: string);
  begin
    Data.SaveToFile(FileName);
  end;

begin
  Result := Default(TWebUIUpload);
  Result.Kind := wukAudio;
  Result.Audio := CheckUploadedWav(PByte(Data.Memory), Data.Size,
    Min(MaxSeconds, csWebUIMaxUploadAudioSeconds));
  Result.Bytes := Data.Size;
  Keep(Result, @WriteBytes);
end;

function TWebUIUploadStore.AddVideo(Data: TMemoryStream;
  Prober: TWebUIVideoProbe; Kind: TWebUIUploadKind): TWebUIUpload;

  procedure WriteAndProbe(const FileName: string);
  begin
    Data.SaveToFile(FileName);
    Prober.Probe(FileName, Result.Video);
  end;

begin
  Result := Default(TWebUIUpload);
  Result.Kind := Kind;
  CheckUploadedVideo(PByte(Data.Memory), Data.Size);
  Result.Bytes := Data.Size;
  Keep(Result, @WriteAndProbe);
end;

function TWebUIUploadStore.AddClassifierFile(Data: TMemoryStream): TWebUIUpload;
const
  csZipStart = 'PK'#3#4;
var
  Start: string;

  procedure WriteBytes(const FileName: string);
  begin
    Data.SaveToFile(FileName);
  end;

begin
  SetString(Start, PChar(Data.Memory), Min(Data.Size, Length(csZipStart)));
  if Start <> csZipStart then
    RefuseUpload('classifier_file_not_zip', 'This file is not a classifier' +
      ' saved by this program, which is a ZIP file. Choose another file.');
  Result := Default(TWebUIUpload);
  Result.Kind := wukClassifier;
  Result.Bytes := Data.Size;
  Keep(Result, @WriteBytes);
end;

function TWebUIUploadStore.Take(const Id: string; Kind: TWebUIUploadKind;
  out Upload: TWebUIUpload): boolean;
var
  Index: integer;
begin
  Upload := Default(TWebUIUpload);
  FLock.Enter;
  try
    Index := IndexOfWaiting(Id);
    Result := (Index >= 0) and (FWaiting[Index].Kind = Kind);
    if not Result then exit;
    Upload := FWaiting[Index];
    RemoveWaitingAt(Index);
  finally
    FLock.Leave;
  end;
end;

function TWebUIUploadStore.Discard(const Id: string): boolean;
var
  Index: integer;
  FileName: string;
begin
  FLock.Enter;
  try
    Index := IndexOfWaiting(Id);
    Result := Index >= 0;
    if not Result then exit;
    FileName := FWaiting[Index].FileName;
    RemoveWaitingAt(Index);
  finally
    FLock.Leave;
  end;
  SysUtils.DeleteFile(FileName);
end;

function TWebUIUploadStore.Find(const Id: string;
  out Upload: TWebUIUpload): boolean;
var
  Index: integer;
begin
  Upload := Default(TWebUIUpload);
  FLock.Enter;
  try
    Index := IndexOfHeld(Id);
    if Index >= 0 then Upload := FHeld[Index].Upload
    else
    begin
      Index := IndexOfWaiting(Id);
      if Index >= 0 then Upload := FWaiting[Index];
    end;
    Result := Index >= 0;
  finally
    FLock.Leave;
  end;
end;

function TWebUIUploadStore.Borrow(const Ids: array of string;
  const Kinds: array of TWebUIUploadKind; out Uploads: TWebUIUploadArray;
  out MissingPos: integer): boolean;
var
  IdPos, Index: integer;
  Held: TWebUIHeldUpload;
begin
  Uploads := nil;
  MissingPos := -1;
  FLock.Enter;
  try
    for IdPos := 0 to High(Ids) do
    begin
      Index := IndexOfHeld(Ids[IdPos]);
      if Index >= 0 then Result := FHeld[Index].Upload.Kind = Kinds[IdPos]
      else
      begin
        Index := IndexOfWaiting(Ids[IdPos]);
        Result := (Index >= 0) and (FWaiting[Index].Kind = Kinds[IdPos]);
      end;
      if not Result then
      begin
        MissingPos := IdPos;
        exit;
      end;
    end;
    SetLength(Uploads, Length(Ids));
    for IdPos := 0 to High(Ids) do
    begin
      Index := IndexOfHeld(Ids[IdPos]);
      if Index < 0 then
      begin
        Held := Default(TWebUIHeldUpload);
        Index := IndexOfWaiting(Ids[IdPos]);
        Held.Upload := FWaiting[Index];
        RemoveWaitingAt(Index);
        Insert(Held, FHeld, Length(FHeld));
        Index := High(FHeld);
      end;
      Inc(FHeld[Index].Borrows);
      Inc(FUseCount);
      FHeld[Index].LastUse := FUseCount;
      Uploads[IdPos] := FHeld[Index].Upload;
    end;
    TrimHeld();
    Result := true;
  finally
    FLock.Leave;
  end;
end;

procedure TWebUIUploadStore.GiveBack(const Ids: array of string);
var
  IdPos, Index: integer;
begin
  FLock.Enter;
  try
    for IdPos := 0 to High(Ids) do
      // A removed upload is no longer found by IndexOfHeld: search all.
      for Index := 0 to High(FHeld) do
        if (FHeld[Index].Upload.Id = Ids[IdPos]) and
          (FHeld[Index].Borrows > 0) then
        begin
          Dec(FHeld[Index].Borrows);
          if FHeld[Index].IsRemoved and (FHeld[Index].Borrows = 0) then
          begin
            SysUtils.DeleteFile(FHeld[Index].Upload.FileName);
            Delete(FHeld, Index, 1);
          end;
          break;
        end;
    TrimHeld();
  finally
    FLock.Leave;
  end;
end;

function TWebUIUploadStore.Remove(const Id: string): boolean;
var
  Index: integer;
begin
  if Discard(Id) then Exit(true);
  FLock.Enter;
  try
    Index := IndexOfHeld(Id);
    Result := Index >= 0;
    if not Result then exit;
    if FHeld[Index].Borrows > 0 then FHeld[Index].IsRemoved := true
    else
    begin
      SysUtils.DeleteFile(FHeld[Index].Upload.FileName);
      Delete(FHeld, Index, 1);
    end;
  finally
    FLock.Leave;
  end;
end;

function TWebUIUploadStore.HeldCount(): integer;
begin
  FLock.Enter;
  try
    Result := Length(FHeld);
  finally
    FLock.Leave;
  end;
end;

function TWebUIUploadStore.WaitingCount(): integer;
begin
  FLock.Enter;
  try
    Result := Length(FWaiting);
  finally
    FLock.Leave;
  end;
end;

{ TWebUIUploadsFeature }

constructor TWebUIUploadsFeature.Create(AStore: TWebUIUploadStore;
  AVideoProbe, ASubtitleVideoProbe: TWebUIVideoProbe);
var
  Kind: TWebUIUploadKind;
begin
  inherited Create;
  FStore := AStore;
  FVideoProbes[wukVideo] := AVideoProbe;
  FVideoProbes[wukSubtitleVideo] := ASubtitleVideoProbe;
  for Kind := Low(Kind) to wukVideo do
    FTransferSlots[Kind] := TWebUIBodySlots.Create(1);
  FTransferSlots[wukSubtitleVideo] := FTransferSlots[wukVideo];
  FTransferSlots[wukClassifier] := TWebUIBodySlots.Create(1);
  FBodyTimeMs := csWebUIUploadBodyTimeMs;
end;

destructor TWebUIUploadsFeature.Destroy;
var
  Kind: TWebUIUploadKind;
begin
  for Kind := Low(Kind) to wukVideo do FTransferSlots[Kind].Free;
  FTransferSlots[wukClassifier].Free;
  inherited Destroy;
end;

function UploadBodyRule(Kind: TWebUIUploadKind; Slots: TWebUIBodySlots;
  BodyTimeMs: integer): TWebUIBodyRule;
const
  // Per kind: the Content-Type prefix besides application/octet-stream, how
  // to send less ("a smaller image"), and the advice of the size refusal.
  csTypePrefixes: array[TWebUIUploadKind] of string = ('image/', 'audio/',
    'video/', 'video/', 'application/zip');
  csSmallerTexts: array[TWebUIUploadKind] of string = ('a smaller image',
    'a shorter recording', 'a shorter video', 'a shorter video',
    'a smaller file');
  csTooLargeAdvice: array[TWebUIUploadKind] of string = ('Choose a smaller' +
    ' image, for example one saved as JPEG.', 'Choose a shorter recording.',
    'Choose a shorter video, or cut this one first.',
    'Choose a shorter video, or cut this one first.', 'A classifier saved by' +
    ' this program is smaller. Choose another file.');
var
  Noun, TimeText: string;
begin
  if BodyTimeMs >= 60 * 1000 then
    TimeText := IntToStr(BodyTimeMs div (60 * 1000)) + ' minutes'
  else
    TimeText := IntToStr(Max(1, BodyTimeMs div 1000)) + ' seconds';
  Noun := csUploadNouns[Kind];
  Result := Default(TWebUIBodyRule);
  Result.MaxBodyBytes := csUploadMaxBytes[Kind];
  Result.MaxBodyMs := BodyTimeMs;
  // Neither is a type a form or a request without a CORS preflight can send.
  Result.ContentTypePrefixes := ['application/octet-stream', csTypePrefixes[Kind]];
  Result.ContentTypeText := 'application/octet-stream or an ' +
    csTypePrefixes[Kind] + ' type';
  Result.WrongTypeText := 'The ' + Noun + ' was sent in a form this program' +
    ' does not take. Reload the page, then send the ' + Noun + ' again.';
  Result.IsBinary := true;
  Result.Slots := Slots;
  Result.IncompleteText := 'The ' + Noun + ' did not arrive completely. Check' +
    ' the connection, then send the ' + Noun + ' again.';
  Result.TooSlowText := 'The ' + Noun + ' took longer than ' + TimeText +
    ' to arrive. Choose ' + csSmallerTexts[Kind] + ', or check the' +
    ' connection, then send it again.';
  Result.TooLargeText := SysUtils.Format('This file is larger than %d MB. %s',
    [csUploadMaxBytes[Kind] div (1024 * 1024), csTooLargeAdvice[Kind]]);
  Result.BusyText := 'Another ' + Noun + ' is being received. Wait until it' +
    ' has arrived, then send this one again.';
end;

function UploadRequestBody(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; Kind: TWebUIUploadKind): TMemoryStream;
const
  csNoVideoText = 'The request held no video. Choose a video file, then send' +
    ' it again.';
  csEmptyTexts: array[TWebUIUploadKind] of string = ('The request held no' +
    ' image. Choose an image file, then send it again.', 'The request held no' +
    ' sound. Choose a sound file, then send it again.', csNoVideoText,
    csNoVideoText, 'The request held no file. Choose a file, then send it' +
    ' again.');
begin
  Result := nil;
  if ARequest is TWebUIConnectionRequest then
    Result := TWebUIConnectionRequest(ARequest).Body;
  if (Result <> nil) and (Result.Size > 0) then exit;
  Result := nil;
  SendError(AResponse, 400, csEmptyTexts[Kind], 'upload_empty');
end;

procedure TWebUIUploadsFeature.RegisterRoutes();
var
  Kind: TWebUIUploadKind;
  Handlers: array[TWebUIUploadKind] of TWebUIRouteHandler;
  KindBodyTimeMs: integer;
  Rule: TWebUIBodyRule;
begin
  Handlers[wukImage] := @HandleImageUpload;
  Handlers[wukAudio] := @HandleAudioUpload;
  Handlers[wukVideo] := @HandleVideoUpload;
  Handlers[wukSubtitleVideo] := @HandleSubtitleVideoUpload;
  Handlers[wukClassifier] := @HandleClassifierUpload;
  for Kind := Low(Kind) to High(Kind) do
  begin
    KindBodyTimeMs := FBodyTimeMs;
    if Kind in [wukVideo, wukSubtitleVideo] then
      KindBodyTimeMs := csWebUIVideoUploadBodyTimeMs;
    Rule := UploadBodyRule(Kind, FTransferSlots[Kind], KindBodyTimeMs);
    // Without ffmpeg (found once at start) no video is read in at all.
    if Kind in [wukVideo, wukSubtitleVideo] then
    begin
      Rule.OffStatus := 409;
      Rule.OffCode := 'ffmpeg_missing';
      if FVideoProbes[Kind] = nil then
        Rule.OffText := 'This program was started without a way to read videos.'
      else
        Rule.OffText := FVideoProbes[Kind].UnavailableText();
    end;
    Handler.AddRoute('POST', csUploadPaths[Kind], Handlers[Kind], Rule);
  end;
  Handler.AddRoute('DELETE', csWebUIUploadsPath + '/', @HandleDelete);
end;

procedure TWebUIUploadsFeature.ReceiveUpload(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; Kind: TWebUIUploadKind);
var
  Body: TMemoryStream;
  Upload: TWebUIUpload;
begin
  Body := UploadRequestBody(ARequest, AResponse, Kind);
  if Body = nil then exit;
  try
    try
      case Kind of
        wukAudio: Upload := FStore.AddAudio(Body, csWebUIMaxUploadAudioSeconds);
        // The route's body rule refused every video while ffmpeg is missing.
        wukVideo, wukSubtitleVideo:
          Upload := FStore.AddVideo(Body, FVideoProbes[Kind], Kind);
        wukClassifier: Upload := FStore.AddClassifierFile(Body);
        else
          Upload := FStore.AddImage(Body, csWebUIMaxUploadSide, csWebUIMaxUploadPixels);
      end;
    finally
      // Before the reply: the page may send its next picture at once (else 429).
      (ARequest as TWebUIConnectionRequest).ReleaseBody();
    end;
  except
    on E: EWebUIUploadRefused do
    begin
      SendError(AResponse, E.Status, E.Message, E.Code);
      exit;
    end;
    on E: EWebUIUploadSaveError do
    begin
      SendError(AResponse, 500, E.Message, 'upload_not_saved');
      exit;
    end;
  end;
  SendJSONWithTime(AResponse, 200, 'upload', UploadJSON(Upload));
end;

procedure TWebUIUploadsFeature.HandleImageUpload(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  ReceiveUpload(ARequest, AResponse, wukImage);
end;

procedure TWebUIUploadsFeature.HandleAudioUpload(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  ReceiveUpload(ARequest, AResponse, wukAudio);
end;

procedure TWebUIUploadsFeature.HandleVideoUpload(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  ReceiveUpload(ARequest, AResponse, wukVideo);
end;

procedure TWebUIUploadsFeature.HandleSubtitleVideoUpload(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  ReceiveUpload(ARequest, AResponse, wukSubtitleVideo);
end;

procedure TWebUIUploadsFeature.HandleClassifierUpload(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
begin
  ReceiveUpload(ARequest, AResponse, wukClassifier);
end;

// DELETE /api/uploads/<id>: the page no longer needs that picture or sound.
procedure TWebUIUploadsFeature.HandleDelete(ARequest: TFPHTTPConnectionRequest;
  AResponse: TFPHTTPConnectionResponse; const PathRest: string);
begin
  if not (IsWebUIUploadId(PathRest) or IsWebUITimeId(PathRest)) then
  begin
    SendError(AResponse, 404, 'No such address: DELETE ' +
      RequestPath(ARequest) + '. Name an upload: /api/uploads/<id>.');
    exit;
  end;
  SendJSON(AResponse, 200, TJSONObject.Create(['now_ms', WebUIUnixMs(),
    'id', PathRest, 'deleted', FStore.Remove(PathRest)]));
end;

const
  // What a request's source is called, per upload kind.
  csSourceNouns: array[TWebUIUploadKind] of string = ('image', 'sound file',
    'video', 'video', 'file');
  csOutputDeletedText = 'This image was deleted. Choose another image.';
  csSourceFileField = '_source_file';
  csSourceIsUploadField = '_source_is_upload';
  csMaskFileField = '_mask_file';
  csMaskGoneText = 'The marking is no longer on the server. Mark the part' +
    ' again.';
  csImageSourceKinds: array[0..6] of string = ('image', 'upscale', 'cutout',
    'colorize', 'blur', 'detect', 'erase');

// image_too_large for a Width x Height beyond the upload limits; true when it fits.
function CheckImageSourceSize(Width, Height: int64; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  try
    CheckImageSize(Width, Height, csWebUIMaxUploadSide, csWebUIMaxUploadPixels);
  except
    on E: EWebUIUploadRefused do
      Exit(WebUIRefuse(400, 'image_too_large', E.Message, Status, ErrorCode,
        ErrorText));
  end;
  Result := true;
end;

function UploadNotHereText(Kind: TWebUIUploadKind): string;
begin
  Result := Format('This %s is no longer on the server. Choose the %s' +
    ' again.', [csSourceNouns[Kind], csSourceNouns[Kind]]);
end;

// The optional "name" of a request's source; false with name_invalid.
function CheckSourceName(RequestObject: TJSONObject; Kind: TWebUIUploadKind;
  out NameNode: TJSONData; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  NameNode := FindRequestValue(RequestObject, 'name');
  if (NameNode <> nil) and not ((NameNode is TJSONString) and
    IsWebUIDisplayText(NameNode.AsString, csWebUISourceMaxNameChars)) then
    Exit(WebUIRefuse(400, 'name_invalid', Format('"name" must be the name of' +
      ' the %s: 1 to %d characters, with no line breaks, control characters' +
      ' or text-direction marks. Choose the %s again.', [csSourceNouns[Kind],
      csWebUISourceMaxNameChars, csSourceNouns[Kind]]), Status, ErrorCode,
      ErrorText));
  Result := true;
end;

// Takes the upload of Kind that UploadNode names (IsCheckOnly: finds it); false
// with source_invalid or upload_unknown. A caller who took it owns its file.
function TakeSourceUpload(UploadNode: TJSONData; Uploads: TWebUIUploadStore;
  Kind: TWebUIUploadKind; out Upload: TWebUIUpload; out Status: integer;
  out ErrorCode, ErrorText: string; IsCheckOnly: boolean = false): boolean;
var
  IsThere: boolean;
begin
  Upload := Default(TWebUIUpload);
  if not (UploadNode is TJSONString) then
    Exit(WebUIRefuse(400, 'source_invalid', Format('"upload" must be the id' +
      ' that POST %s gave. Choose the %s again.', [csUploadPaths[Kind],
      csSourceNouns[Kind]]), Status, ErrorCode, ErrorText));
  if IsCheckOnly then
    IsThere := Uploads.Find(UploadNode.AsString, Upload) and (Upload.Kind = Kind)
  else IsThere := Uploads.Take(UploadNode.AsString, Kind, Upload);
  if not IsThere then
    Exit(WebUIRefuse(404, 'upload_unknown', UploadNotHereText(Kind), Status,
      ErrorCode, ErrorText));
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Result := true;
end;

// Settings.source and the fields TakeSourceFileSettings takes out again.
procedure AddSourceSettings(Settings, SourceObject: TJSONObject;
  const Source: TWebUISourceFile);
begin
  Settings.Add('source', SourceObject);
  Settings.Add(csSourceFileField, Source.FileName);
  Settings.Add(csSourceIsUploadField, Source.IsUpload);
end;

function CheckImageSourceRequest(RequestObject: TJSONObject;
  Outputs: TWebUIOutputStore; Uploads: TWebUIUploadStore; const ActionWord,
  ButtonName: string; Settings: TJSONObject; out Source: TWebUISourceFile;
  out Width, Height: int64; out Status: integer;
  out ErrorCode, ErrorText: string; IsCheckOnly: boolean): boolean;
var
  UploadNode, OutputNode, NameNode, KindNode, IdNode: TJSONData;
  Item, SourceObject: TJSONObject;
  Upload: TWebUIUpload;
  Kind, Id: string;
begin
  Source := Default(TWebUISourceFile);
  Width := 0;
  Height := 0;
  if not CheckSourceName(RequestObject, wukImage, NameNode, Status, ErrorCode,
    ErrorText) then Exit(false);
  UploadNode := FindRequestValue(RequestObject, 'upload');
  OutputNode := FindRequestValue(RequestObject, 'output');
  if (UploadNode = nil) = (OutputNode = nil) then
    Exit(WebUIRefuse(400, 'source_missing', Format('Give the image to %s:' +
      ' either "upload" (an image you sent) or "output" (an image made here),' +
      ' not both. Choose an image, then press %s.', [ActionWord, ButtonName]),
      Status, ErrorCode, ErrorText));
  if OutputNode <> nil then
  begin
    KindNode := nil;
    IdNode := nil;
    if OutputNode is TJSONObject then
    begin
      KindNode := TJSONObject(OutputNode).Find('kind');
      IdNode := TJSONObject(OutputNode).Find('id');
    end;
    if not ((KindNode is TJSONString) and (IdNode is TJSONString) and
      IsStringInList(KindNode.AsString, csImageSourceKinds) and
      IsWebUIOutputId(IdNode.AsString)) then
      Exit(WebUIRefuse(400, 'source_invalid', '"output" must be {"kind": ' +
        WebUIListText(csImageSourceKinds, true, ' or ') + ', "id": "<output' +
        ' id>"}. Choose the image again.', Status, ErrorCode, ErrorText));
    Kind := KindNode.AsString;
    Id := IdNode.AsString;
    Item := Outputs.ItemJSON(Kind, Id);
    if Item = nil then
      Exit(WebUIRefuse(404, 'source_unknown', csOutputDeletedText, Status,
        ErrorCode, ErrorText));
    try
      Source.FileName := Outputs.KindDir(Kind) + Item.Get('file', '');
    finally
      Item.Free;
    end;
    if not ReadPNGSize(Source.FileName, Width, Height) then
      Exit(WebUIRefuse(404, 'source_unknown', csOutputDeletedText, Status,
        ErrorCode, ErrorText));
    if not CheckImageSourceSize(Width, Height, Status, ErrorCode, ErrorText) then
      Exit(false);
    if IsCheckOnly then Exit(true);
    SourceObject := TJSONObject.Create(['kind', Kind, 'id', Id]);
  end
  else
  begin
    // Last: from here the request owns the upload and deletes it on refusal.
    if not TakeSourceUpload(UploadNode, Uploads, wukImage, Upload, Status,
      ErrorCode, ErrorText, IsCheckOnly) then Exit(false);
    Source.FileName := Upload.FileName;
    Source.IsUpload := not IsCheckOnly;
    Width := Upload.Width;
    Height := Upload.Height;
    if not CheckImageSourceSize(Width, Height, Status, ErrorCode, ErrorText) then
    begin
      DeleteSourceUpload(Source);
      Exit(false);
    end;
    if IsCheckOnly then Exit(true);
    SourceObject := TJSONObject.Create(['kind', 'upload']);
    if NameNode <> nil then SourceObject.Add('name', Trim(NameNode.AsString));
  end;
  AddSourceSettings(Settings, SourceObject, Source);
  Result := true;
end;

procedure CentredCrop(SourceWidth, SourceHeight, Width, Height: integer;
  out CropX, CropY, CropWidth, CropHeight: integer);
begin
  CropWidth := EnsureRange(Round(SourceHeight * Width / Height), 1, SourceWidth);
  CropHeight := EnsureRange(Round(SourceWidth * Height / Width), 1,
    SourceHeight);
  CropX := (SourceWidth - CropWidth) div 2;
  CropY := (SourceHeight - CropHeight) div 2;
end;

function FitMaskPart(Mask: TNNetVolume; CropX, CropY, CropWidth,
  CropHeight: integer; Fitted: TNNetVolume; Width, Height,
  Depth: integer): boolean;
var
  X, Y, MaxX, MaxY, Channel, MaxChannel, SourceY, LastSourceY, PixelPos,
    LastPixelPos, FittedPos: integer;
  IsMarked: boolean;
begin
  Fitted.ReSize(Width, Height, Depth);
  Result := false;
  FittedPos := 0;
  MaxX := Width - 1;
  MaxY := Height - 1;
  MaxChannel := Depth - 1;
  for Y := 0 to MaxY do
    for X := 0 to MaxX do
    begin
      IsMarked := false;
      SourceY := CropY + Y * CropHeight div Height;
      LastSourceY := CropY + ((Y + 1) * CropHeight - 1) div Height;
      while (SourceY <= LastSourceY) and not IsMarked do
      begin
        PixelPos := SourceY * Mask.SizeX + CropX + X * CropWidth div Width;
        LastPixelPos := SourceY * Mask.SizeX + CropX +
          ((X + 1) * CropWidth - 1) div Width;
        while (PixelPos <= LastPixelPos) and not IsMarked do
        begin
          IsMarked := MaskPixelLuma(Mask, PixelPos) >= 128;
          Inc(PixelPos);
        end;
        Inc(SourceY);
      end;
      for Channel := 0 to MaxChannel do
        Fitted.FData[FittedPos + Channel] := 255 * Ord(IsMarked);
      Inc(FittedPos, Depth);
      if IsMarked then Result := true;
    end;
end;

function FitMask(Mask, Fitted: TNNetVolume; Width, Height,
  Depth: integer): boolean;
var
  CropX, CropY, CropWidth, CropHeight: integer;
begin
  CentredCrop(Mask.SizeX, Mask.SizeY, Width, Height, CropX, CropY, CropWidth,
    CropHeight);
  Result := FitMaskPart(Mask, CropX, CropY, CropWidth, CropHeight, Fitted,
    Width, Height, Depth);
end;

// "mask_upload" for a source of SourceWidth x SourceHeight, without taking it;
// EmptyText, UsedWidth, UsedHeight: see CheckMaskedImageSourceRequest.
function CheckMaskUpload(RequestObject: TJSONObject; Uploads: TWebUIUploadStore;
  const EmptyText: string; SourceWidth, SourceHeight: int64; UsedWidth,
  UsedHeight: integer; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  MaskNode, SourceNode: TJSONData;
  Upload: TWebUIUpload;
  MaskFile: TWebUISourceFile;
  Mask, Fitted: TNNetVolume;
  IsMarked: boolean;
begin
  MaskNode := FindRequestValue(RequestObject, 'mask_upload');
  SourceNode := FindRequestValue(RequestObject, 'upload');
  if MaskNode = nil then
    Exit(WebUIRefuse(400, 'mask_empty', EmptyText, Status, ErrorCode, ErrorText));
  if not (MaskNode is TJSONString) or ((SourceNode is TJSONString) and
    (SourceNode.AsString = MaskNode.AsString)) then
    Exit(WebUIRefuse(400, 'mask_invalid', '"mask_upload" must be the id that' +
      ' POST /api/uploads gave for the marking, not that of the image. Mark' +
      ' the part again.', Status, ErrorCode, ErrorText));
  if not Uploads.Find(MaskNode.AsString, Upload) or (Upload.Kind <> wukImage)
  then
    Exit(WebUIRefuse(404, 'mask_unknown', csMaskGoneText, Status, ErrorCode,
      ErrorText));
  if (Upload.Width <> SourceWidth) or (Upload.Height <> SourceHeight) then
    Exit(WebUIRefuse(400, 'mask_size_mismatch', Format('The marking is %d × %d' +
      ' pixels and the image is %d × %d. Mark the part again.', [Upload.Width,
      Upload.Height, SourceWidth, SourceHeight]), Status, ErrorCode, ErrorText));
  if UsedWidth = 0 then
  begin
    UsedWidth := SourceWidth;
    UsedHeight := SourceHeight;
  end;
  MaskFile := Default(TWebUISourceFile);
  MaskFile.FileName := Upload.FileName;
  Mask := TNNetVolume.Create();
  Fitted := TNNetVolume.Create();
  try
    try
      LoadImageSource(MaskFile, Mask);
    except
      // The upload went away since Find (DELETE, or ten newer ones).
      on E: EWebUIOutputError do
        Exit(WebUIRefuse(404, 'mask_unknown', csMaskGoneText, Status, ErrorCode,
          ErrorText));
    end;
    IsMarked := FitMask(Mask, Fitted, UsedWidth, UsedHeight, 1);
  finally
    Fitted.Free;
    Mask.Free;
  end;
  if not IsMarked then
    Exit(WebUIRefuse(400, 'mask_empty', EmptyText, Status, ErrorCode, ErrorText));
  Result := true;
end;

function CheckMaskedImageSourceRequest(RequestObject: TJSONObject;
  Outputs: TWebUIOutputStore; Uploads: TWebUIUploadStore; const ActionWord,
  ButtonName, EmptyText: string; UsedWidth, UsedHeight: integer;
  Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Source: TWebUISourceFile;
  Mask: TWebUIUpload;
  Width, Height: int64;

  function CheckSource(IsCheckOnly: boolean): boolean;
  begin
    Result := CheckImageSourceRequest(RequestObject, Outputs, Uploads,
      ActionWord, ButtonName, Settings, Source, Width, Height, Status,
      ErrorCode, ErrorText, IsCheckOnly);
  end;

begin
  // Every check before the first take.
  Result := CheckSource({IsCheckOnly=}true) and CheckMaskUpload(RequestObject,
    Uploads, EmptyText, Width, Height, UsedWidth, UsedHeight, Status, ErrorCode,
    ErrorText) and CheckSource({IsCheckOnly=}false);
  if not Result then exit;
  if Uploads.Take(RequestObject.Get('mask_upload', ''), wukImage, Mask) then
    Settings.Add(csMaskFileField, Mask.FileName)
  else
  begin
    DeleteSourceUpload(Source);
    Result := WebUIRefuse(404, 'mask_unknown', csMaskGoneText, Status,
      ErrorCode, ErrorText);
  end;
end;

function TakeMaskFileSettings(Settings: TJSONObject): TWebUISourceFile;
begin
  Result := Default(TWebUISourceFile);
  if Settings = nil then exit;
  Result.FileName := Settings.Get(csMaskFileField, '');
  Result.IsUpload := true;
  Settings.Delete(csMaskFileField);
end;

function CheckUploadSourceRequest(RequestObject: TJSONObject;
  Uploads: TWebUIUploadStore; Kind: TWebUIUploadKind; const ActionWord,
  ButtonName: string; Settings: TJSONObject; out Source: TWebUISourceFile;
  out Upload: TWebUIUpload; out Status: integer;
  out ErrorCode, ErrorText: string; IsCheckOnly: boolean): boolean;
var
  UploadNode, NameNode: TJSONData;
  SourceObject: TJSONObject;
begin
  Source := Default(TWebUISourceFile);
  Upload := Default(TWebUIUpload);
  if not CheckSourceName(RequestObject, Kind, NameNode, Status, ErrorCode,
    ErrorText) then Exit(false);
  UploadNode := FindRequestValue(RequestObject, 'upload');
  if UploadNode = nil then
    Exit(WebUIRefuse(400, 'source_missing', Format('Give the %s to %s as' +
      ' "upload" (the id that POST %s gave). Choose a %s, then press %s.',
      [csSourceNouns[Kind], ActionWord, csUploadPaths[Kind],
      csSourceNouns[Kind], ButtonName]), Status, ErrorCode, ErrorText));
  if not TakeSourceUpload(UploadNode, Uploads, Kind, Upload, Status,
    ErrorCode, ErrorText, IsCheckOnly) then Exit(false);
  if IsCheckOnly then Exit(true);
  Source.FileName := Upload.FileName;
  Source.IsUpload := true;
  SourceObject := TJSONObject.Create(['kind', 'upload']);
  if NameNode <> nil then SourceObject.Add('name', Trim(NameNode.AsString));
  AddSourceSettings(Settings, SourceObject, Source);
  Result := true;
end;

function ImageSourceTitleText(Source: TJSONObject): string;
var
  Kind: string;
begin
  Kind := Source.Get('kind', '');
  if Kind = 'upload' then Result := Source.Get('name', 'image')
  else if Kind = 'image' then Result := 'image from Image'
  else if Kind = 'cutout' then Result := 'cut-out image'
  else if Kind = 'colorize' then Result := 'colorized image'
  else if Kind = 'blur' then Result := 'blurred image'
  else if Kind = 'detect' then Result := 'image from Find Objects'
  else if Kind = 'erase' then Result := 'image with an erased part'
  else Result := 'enlarged image';
end;

function TakeSourceFileSettings(Settings: TJSONObject): TWebUISourceFile;
begin
  Result := Default(TWebUISourceFile);
  if Settings = nil then exit;
  Result.FileName := Settings.Get(csSourceFileField, '');
  Result.IsUpload := Settings.Get(csSourceIsUploadField, false);
  Settings.Delete(csSourceFileField);
  Settings.Delete(csSourceIsUploadField);
end;

procedure DeleteSourceUpload(const Source: TWebUISourceFile);
begin
  if Source.IsUpload and (Source.FileName <> '') and FileExists(Source.FileName)
  then
    DeleteFile(Source.FileName);
end;

// Raises the "image is gone" sentence of an upload or of an output.
procedure RaiseImageSourceGone(const Source: TWebUISourceFile);
begin
  if Source.IsUpload then
    raise EWebUIOutputError.Create(UploadNotHereText(wukImage));
  raise EWebUIOutputError.Create(csOutputDeletedText);
end;

// Copies Source to Dest (both closed), replacing Dest.
procedure CopyWholeFile(const Source, Dest: string);
var
  SourceStream, DestStream: TFileStream;
begin
  SourceStream := TFileStream.Create(Source, fmOpenRead or fmShareDenyWrite);
  try
    DestStream := TFileStream.Create(Dest, fmCreate);
    try
      DestStream.CopyFrom(SourceStream, 0);
    finally
      DestStream.Free;
    end;
  finally
    SourceStream.Free;
  end;
end;

procedure LoadImageSource(const Source: TWebUISourceFile; Image: TNNetVolume);
var
  IsRead: boolean;
begin
  if not FileExists(Source.FileName) then RaiseImageSourceGone(Source);
  try
    IsRead := LoadImageFromFileIntoVolume(Source.FileName, Image, true);
  except
    on E: EOutOfMemory do raise;
    on E: Exception do IsRead := false;
  end;
  if not IsRead then
  begin
    if not FileExists(Source.FileName) then RaiseImageSourceGone(Source);
    raise EWebUIOutputError.Create('This image could not be read. Choose' +
      ' another image, or save this one again as PNG or JPEG.');
  end;
end;

procedure ReadImageSource(const Source: TWebUISourceFile; Image: TNNetVolume;
  const InputName: string);
begin
  // A server-written PNG (the upload store's or an output's), read before
  // it moves to a .tmp name the readers do not know.
  LoadImageSource(Source, Image);
  // The input stays beside the output: the upload moves, an output is copied.
  if not (Source.IsUpload and RenameFile(Source.FileName, InputName)) then
    try
      CopyWholeFile(Source.FileName, InputName);
    except
      on E: EFOpenError do RaiseImageSourceGone(Source);
    end;
  try
    CheckImageSize(Image.SizeX, Image.SizeY, csWebUIMaxUploadSide,
      csWebUIMaxUploadPixels);
  except
    on E: EWebUIUploadRefused do raise EWebUIOutputError.Create(E.Message);
  end;
end;

procedure ReadSplitImage(const Source: TWebUISourceFile; Color,
  Alpha: TNNetVolume; out HasAlpha: boolean; const InputName: string);
var
  Image: TNNetVolume;
begin
  Image := TNNetVolume.Create;
  try
    ReadImageSource(Source, Image, InputName);
    SplitColorAndAlpha(Image, Color, Alpha);
  finally
    Image.Free;
  end;
  HasAlpha := Alpha.GetMin() < 255;
end;

procedure LayImageOverWhite(Image: TNNetVolume);
var
  Color, Alpha: TNNetVolume;
  PixelPos, ChannelPos: integer;
  Opacity: TNeuralFloat;
begin
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  try
    SplitColorAndAlpha(Image, Color, Alpha);
    for PixelPos := 0 to Alpha.Size - 1 do
    begin
      Opacity := Alpha.FData[PixelPos] / 255;
      for ChannelPos := 0 to Color.Depth - 1 do
        Color.FData[PixelPos * Color.Depth + ChannelPos] := Opacity *
          Color.FData[PixelPos * Color.Depth + ChannelPos] +
          (1 - Opacity) * 255;
    end;
    Image.Copy(Color);
  finally
    Color.Free;
    Alpha.Free;
  end;
end;

procedure LayColorOverWhite(Color, Alpha: TNNetVolume; HasAlpha: boolean);
begin
  if not HasAlpha then exit;
  MergeColorAndResizedAlpha(Color, Alpha, Alpha);
  LayImageOverWhite(Alpha);
  Color.Copy(Alpha);
end;

procedure RequireStretchingProcessor(const Processor: TClipImageProcessorConfig;
  Side: integer);
begin
  if Processor.ResizeKeepsAspect or not Processor.DoResize or
    (Processor.ResizeWidth <> Side) or (Processor.ResizeHeight <> Side) or
    (Processor.CropWidth <> Side) or (Processor.CropHeight <> Side) then
    raise Exception.Create(Format('its preprocessor_config.json does not' +
      ' stretch a picture to %d × %d pixels, the size its config.json asks for',
      [Side, Side]));
end;

procedure SaveSplitImage(Color, Alpha: TNNetVolume; HasAlpha: boolean;
  const FileName: string; Info: TJSONObject);
var
  Merged: TNNetVolume;
begin
  if HasAlpha then
  begin
    Merged := TNNetVolume.Create;
    try
      MergeColorAndResizedAlpha(Color, Alpha, Merged);
      SaveImageFromVolumeIntoPNGFile(Merged, FileName);
    finally
      Merged.Free;
    end;
  end
  else SaveImageFromVolumeIntoPNGFile(Color, FileName);
  Info.Add('width', Color.SizeX);
  Info.Add('height', Color.SizeY);
  Info.Add('has_alpha', HasAlpha);
end;

{ TWebUIImageSourceJob }

constructor TWebUIImageSourceJob.Create(const AKind, ATitle: string;
  ACheckpointClass: TWebUIOwningCheckpointClass;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer; IsInputCompanion: boolean;
  const AExtension: string);
begin
  FSource := TakeSourceFileSettings(ASettings);
  FCheckpointClass := ACheckpointClass;
  inherited Create(AKind, ATitle, ACatalogue, ASlot, AStore, AEntry,
    ASettings, AExtension, AStepDelayMs);
  if IsInputCompanion then AddCompanion('input', 'input.png');
end;

destructor TWebUIImageSourceJob.Destroy;
begin
  // A job freed without running (the job system was stopping).
  DeleteSourceUpload(FSource);
  inherited Destroy;
end;

procedure TWebUIImageSourceJob.Finished();
begin
  DeleteSourceUpload(FSource);
end;

function TWebUIImageSourceJob.LoadCheckpoint(
  const Local: TWebUICheckpointLocal): TWebUILoadedCheckpoint;
var
  Session: TWebUIOpenCLSession;
  Loaded: TWebUIOwningCheckpoint;
begin
  AddPhase('Reading the model');
  Session := CreateSession(Local, OpenCLChoice());
  // RVM (Cut Out) arms its net at the first Build and reports then.
  ReportSessionCompute(Session);
  try
    Loaded := FCheckpointClass.Create(Local.Entry.Id, Local.Entry.Name);
  except
    Session.Free;
    raise;
  end;
  Loaded.AdoptSession(Session);
  Result := Loaded;
end;

function TWebUIImageSourceJob.EngineSettingKinds(): TWebUIEngineSettingSet;
begin
  Result := csWebUIOpenCLEngineSettings;
end;

procedure TWebUIImageSourceJob.ReadSplitImageSource(Color, Alpha: TNNetVolume;
  out HasAlpha: boolean; const InputName: string);
begin
  if InputName = '' then
    ReadSplitImage(FSource, Color, Alpha, HasAlpha,
      CompanionTempName('input.png'))
  else ReadSplitImage(FSource, Color, Alpha, HasAlpha, InputName);
end;

{ TWebUIStoredInputJob }

constructor TWebUIStoredInputJob.Create(const AKind, ATitlePrefix: string;
  AStore: TWebUIOutputStore; Stored, ASettings: TJSONObject;
  AStepDelayMs: integer; const AExtension: string);
var
  Source, Checkpoint: TJSONObject;
begin
  Source := Stored.Objects['settings'].Objects['source'];
  inherited Create(AKind, WebUIJobTitle(ATitlePrefix,
    ImageSourceTitleText(Source)), AStore, ASettings, AExtension, AStepDelayMs);
  Settings.Add('source', Source.Clone());
  FInput.FileName := AStore.ItemFileName(AKind, Stored.Get('id', ''),
    'input.png');
  Checkpoint := Stored.Get('checkpoint', TJSONObject(nil));
  if Checkpoint <> nil then
  begin
    FCheckpointId := Checkpoint.Get('id', '');
    FCheckpointName := Checkpoint.Get('name', '');
  end;
  AddCompanion('input', 'input.png');
end;

procedure TWebUIStoredInputJob.ReadStoredInput(Color, Alpha: TNNetVolume;
  out HasAlpha: boolean);
begin
  ReadSplitImage(FInput, Color, Alpha, HasAlpha, CompanionTempName('input.png'));
end;

function TWebUIStoredInputJob.OutputCheckpointId(): string;
begin
  Result := FCheckpointId;
end;

function TWebUIStoredInputJob.OutputCheckpointName(): string;
begin
  Result := FCheckpointName;
end;

{ TWebUIImageSourceFeature }

constructor TWebUIImageSourceFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
  AJobClass: TWebUIImageSourceJobClass; const AEndpoint, ATask, AModelWord,
  AActionWord, AButtonName, ATitlePrefix: string);
begin
  inherited Create(ACatalogue, AStore, AEndpoint);
  FUploads := AUploads;
  FJobClass := AJobClass;
  FTask := ATask;
  FModelWord := AModelWord;
  FActionWord := AActionWord;
  FButtonName := AButtonName;
  FTitlePrefix := ATitlePrefix;
end;

function TWebUIImageSourceFeature.CheckOwnFields(RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Result := true;
end;

function TWebUIImageSourceFeature.CheckSourceShape(Entry: TWebUICheckpointEntry;
  Width, Height: int64; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Result := true;
end;

function TWebUIImageSourceFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Source: TWebUISourceFile;
  Width, Height: int64;
begin
  Settings := nil;
  if not FindGenerateEntry(FCatalogue, RequestObject, FTask, FModelWord, Entry,
    Status, ErrorCode, ErrorText) then
    Exit(false);
  Settings := TJSONObject.Create;
  if not CheckOwnFields(RequestObject, Entry, Settings, Status, ErrorCode,
    ErrorText) then
  begin
    FreeAndNil(Settings);
    Exit(false);
  end;
  // Last: it takes the upload.
  Result := CheckImageSourceRequest(RequestObject, FStore, FUploads,
    FActionWord, FButtonName, Settings, Source, Width, Height, Status,
    ErrorCode, ErrorText);
  if Result and not CheckSourceShape(Entry, Width, Height, Status,
    ErrorCode, ErrorText) then
  begin
    DeleteSourceUpload(Source);
    Result := false;
  end;
  if not Result then FreeAndNil(Settings);
end;

function TWebUIImageSourceFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
begin
  Result := FJobClass.CreateForSource(WebUIJobTitle(FTitlePrefix,
    ImageSourceTitleText(TJSONObject(Settings.Objects['source']))), FCatalogue,
    Handler.JobSystem.CheckpointSlot, FStore, Entry, Settings,
    Handler.Options.TestStepDelayMs);
end;

end.
