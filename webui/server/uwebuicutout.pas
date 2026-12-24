unit uwebuicutout;

(*
uwebuicutout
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

// uwebuicutout -- the Cut Out feature of WebUIServer:
//   POST /api/cutout  {"upload": "<id>", "name"?, "model"?}
//                  or {"output": {"kind": "image"|"upscale"|"cutout"|
//                      "colorize"|"blur", "id"}, "model"?}
// The HTTP thread checks the request and takes the upload; a TWebUICutoutJob
// (a TWebUIGenerateJob of kind "cutout") loads the catalogue entry of task
// "cutout" (family "rvm") into a kept TWebUIRVMMatter when needed, runs Robust
// Video Matting once on the picture (examples/VideoMatting with one frame: the
// recurrent state starts empty) and writes an RGBA PNG of the picture's size:
// RVM's foreground colours with its alpha. The input stays beside it
// (<id>.input.png, "input_url"); the upload is deleted when the job ends
// (TWebUIImageSourceJob). Videos (uwebuivideo, TWebUIVideoCutoutJob) call
// TWebUIRVMMatter.CutOut per frame with the recurrent state carried, and
// ComposeOverBackground for the MP4 over one of csWebUICutoutBackgrounds.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralsafetensors,
  neuralpretrained, uwebuioptions, uwebuijobs, uwebuicheckpoints,
  uwebuioutputs, uwebuiuploads;

const
  csWebUICutoutPath = '/api/cutout';

type
  // A plain colour a cut-out video is put over (MP4 has no transparency).
  TWebUICutoutBackground = record
    Name: string;          // the request's "background"
    Red, Green, Blue: byte;
  end;

const
  // The first is the default: the green of chroma keying.
  csWebUICutoutBackgrounds: array[0..4] of TWebUICutoutBackground = (
    (Name: 'green'; Red: 0; Green: 177; Blue: 64),
    (Name: 'blue'; Red: 0; Green: 71; Blue: 187),
    (Name: 'white'; Red: 255; Green: 255; Blue: 255),
    (Name: 'black'; Red: 0; Green: 0; Blue: 0),
    (Name: 'grey'; Red: 128; Green: 128; Blue: 128));

type
  // An open RVM checkpoint (reader and config) and, after a picture whose
  // longest side is at most 512 px, the net built for that picture's size.
  TWebUIRVMMatter = class(TWebUIOpenCLSession)
  private
    FReader: TNNetSafeTensorsReader;
    FConfig: TRVMConfig;          // the frame size and ratio are set per build
    FMatting: TRVMMatting;        // nil: no net kept
  public
    // Opens FileName (an RVM .pth or .safetensors) and reads its tensor shapes;
    // nets run on OpenCL's device. Raises when it is not an RVM checkpoint.
    constructor Create(const FileName: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    function NeedsBuild(Width, Height: integer): boolean;
    // Builds the net for Width x Height with RVMDefaultDownsampleRatio.
    procedure Build(Width, Height: integer);
    // Empties the recurrent state: before a picture or a video's first frame.
    procedure ResetState();
    // Color (W, H, 3 of 0..255, the built size; scaled to [0, 1] in place) ->
    // CutoutImage (W, H, 4 of 0..255): foreground RGB and alpha; state carried.
    procedure CutOut(Color, CutoutImage: TNNetVolume);
    // After the last frame: frees the net of a large frame size, else the
    // outputs that share memory.
    procedure ReleaseOutputs();
    function Variant(): string;
    function DownsampleRatio(): double;
  end;

  // A loaded Cut Out checkpoint: owns its matter.
  TWebUIRVMCheckpoint = specialize TWebUISessionCheckpoint<TWebUIRVMMatter>;

  // Cuts the subject of the source picture out into an RGBA PNG.
  TWebUICutoutJob = class(TWebUIImageSourceJob)
  protected
    function CreateSession(const Local: TWebUICheckpointLocal;
      const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); override;
  end;

  // POST /api/cutout. The catalogue and the stores are not owned.
  TWebUICutoutFeature = class(TWebUIImageSourceFeature)
  protected
    // image_shape_not_supported when IsRVMFrameTooNarrow.
    function CheckSourceShape(Width, Height: int64; out Status: integer;
      out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

// True when RVMDefaultDownsampleRatio leaves a side of Width x Height at 0 px.
function IsRVMFrameTooNarrow(Width, Height: integer): boolean;
// '' or the refusal of a Noun ('image', 'video') of Width x Height that is too
// narrow to cut out at CutWidth x CutHeight (a side of 0 included).
function CutoutShapeText(const Noun: string; Width, Height, CutWidth,
  CutHeight: int64): string;
// The position of Name in csWebUICutoutBackgrounds; -1 when it is none.
function CutoutBackgroundIndex(const Name: string): integer;
// CutoutImage (W, H, 4 of 0..255) over the plain colour Background into
// Output (W, H, 3 of 0..255): foreground x alpha + colour x (1 - alpha).
procedure ComposeOverBackground(CutoutImage: TNNetVolume;
  const Background: TWebUICutoutBackground; Output: TNNetVolume);
// "limits" of a cutout entry: the picture limits, "video" (videos' limits)
// and "backgrounds" ([{"name", "color": "#rrggbb"}]).
function CutoutLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// The session of a TWebUIRVMCheckpoint for Local's entry (Cut Out of a
// picture and of a video): its one file opened; raises with the reason.
function CreateRVMSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;

implementation

uses
  neuraldatasets;

function CutoutShapeText(const Noun: string; Width, Height, CutWidth,
  CutHeight: int64): string;
begin
  Result := '';
  if (CutWidth < 1) or (CutHeight < 1) or IsRVMFrameTooNarrow(integer(CutWidth),
    integer(CutHeight)) then
    Result := Format('This %s is %d × %d pixels, too narrow to cut out. Choose' +
      ' a less narrow %s, or crop this one first.', [Noun, Width, Height, Noun]);
end;

function CutoutBackgroundIndex(const Name: string): integer;
var
  BackgroundPos: integer;
begin
  for BackgroundPos := 0 to High(csWebUICutoutBackgrounds) do
    if csWebUICutoutBackgrounds[BackgroundPos].Name = Name then
      Exit(BackgroundPos);
  Result := -1;
end;

procedure ComposeOverBackground(CutoutImage: TNNetVolume;
  const Background: TWebUICutoutBackground; Output: TNNetVolume);
var
  PixelPos, MaxPixelPos: integer;
  Alpha: TNeuralFloat;
  Colors: array[0..2] of TNeuralFloat;
begin
  Colors[0] := Background.Red;
  Colors[1] := Background.Green;
  Colors[2] := Background.Blue;
  Output.ReSize(CutoutImage.SizeX, CutoutImage.SizeY, 3);
  MaxPixelPos := CutoutImage.SizeX * CutoutImage.SizeY - 1;
  for PixelPos := 0 to MaxPixelPos do
  begin
    Alpha := CutoutImage.FData[PixelPos * 4 + 3] / 255;
    Output.FData[PixelPos * 3] := CutoutImage.FData[PixelPos * 4] * Alpha +
      Colors[0] * (1 - Alpha);
    Output.FData[PixelPos * 3 + 1] := CutoutImage.FData[PixelPos * 4 + 1] *
      Alpha + Colors[1] * (1 - Alpha);
    Output.FData[PixelPos * 3 + 2] := CutoutImage.FData[PixelPos * 4 + 2] *
      Alpha + Colors[2] * (1 - Alpha);
  end;
end;

function CutoutLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
var
  Backgrounds: TJSONArray;
  BackgroundPos: integer;
begin
  Result := UploadedImageLimitsJSON();
  Result.Add('video', UploadedVideoLimitsJSON());
  Backgrounds := TJSONArray.Create;
  Result.Add('backgrounds', Backgrounds);
  for BackgroundPos := 0 to High(csWebUICutoutBackgrounds) do
    with csWebUICutoutBackgrounds[BackgroundPos] do
      Backgrounds.Add(TJSONObject.Create(['name', Name, 'color',
        LowerCase('#' + IntToHex(Red, 2) + IntToHex(Green, 2) +
        IntToHex(Blue, 2))]));
end;

function IsRVMFrameTooNarrow(Width, Height: integer): boolean;
var
  LowWidth, LowHeight: integer;
begin
  RVMDownsampledSize(Width, Height, RVMDefaultDownsampleRatio(Width, Height),
    LowWidth, LowHeight);
  Result := (LowWidth < 1) or (LowHeight < 1);
end;

{ TWebUIRVMMatter }

constructor TWebUIRVMMatter.Create(const FileName: string;
  const OpenCL: TWebUIOpenCLChoice);
begin
  inherited Create(OpenCL);
  FReader := CreatePretrainedTensorReader(FileName);
  // Any valid size: the widths read here do not depend on it.
  FConfig := InferRVMConfigFromTensors(FReader, 1, 1, 1);
  FConfig.SegmentationPass := false;
end;

destructor TWebUIRVMMatter.Destroy;
begin
  FMatting.Free;
  FReader.Free;
  inherited Destroy;
end;

function TWebUIRVMMatter.NeedsBuild(Width, Height: integer): boolean;
begin
  Result := (FMatting = nil) or (Width <> FConfig.FrameWidth) or
    (Height <> FConfig.FrameHeight);
end;

procedure TWebUIRVMMatter.Build(Width, Height: integer);
begin
  FreeAndNil(FMatting);
  FConfig.FrameWidth := Width;
  FConfig.FrameHeight := Height;
  FConfig.DownsampleRatio := RVMDefaultDownsampleRatio(Width, Height);
  FMatting := TRVMMatting.Create(BuildRVM(FReader, FConfig,
    {pTrainable=}false));
  FMatting.Net.ShareHostOutputsByLiveness := true;
  EnableOpenCLOn(FMatting.Net);
end;

procedure TWebUIRVMMatter.ResetState();
begin
  FMatting.ResetState();
end;

procedure TWebUIRVMMatter.CutOut(Color, CutoutImage: TNNetVolume);
begin
  Color.Mul(1 / 255);
  FMatting.Step(Color, CutoutImage);
  CutoutImage.Mul(255);
end;

procedure TWebUIRVMMatter.ReleaseOutputs();
begin
  if FMatting = nil then exit;
  // The refiner's full-size outputs do not share memory: a net of a large
  // picture goes; a small one is kept without the outputs that share.
  if FConfig.DownsampleRatio < 1 then FreeAndNil(FMatting)
  else FMatting.Net.ReleaseHostOutputs();
end;

function TWebUIRVMMatter.Variant(): string;
begin
  Result := FConfig.Variant;
end;

function TWebUIRVMMatter.DownsampleRatio(): double;
begin
  Result := FConfig.DownsampleRatio;
end;

{ TWebUICutoutJob }

constructor TWebUICutoutJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('cutout', ATitle, TWebUIRVMCheckpoint, ACatalogue, ASlot,
    AStore, AEntry, ASettings, AStepDelayMs);
  FDoingText := 'cutting out the image';
  FSmallerText := 'Choose a smaller image.';
end;

function TWebUICutoutJob.CreateSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := CreateRVMSession(Local, OpenCL);
end;

function CreateRVMSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  if (Length(Local.Entry.Sources) <> 1) or
    (Length(Local.Entry.Sources[0].FileNames) <> 1) then
    raise Exception.Create('a cutout entry needs one source with one file');
  Result := TWebUIRVMMatter.Create(IncludeTrailingPathDelimiter(
    Local.SourceDirs[0]) + Local.Entry.Sources[0].FileNames[0], OpenCL);
end;

procedure TWebUICutoutJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Matter: TWebUIRVMMatter;
  Color, InputAlpha, CutoutImage: TNNetVolume;
  PixelPos, MaxPixelPos: integer;
  HasInputAlpha: boolean;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  Matter := (Loaded as TWebUIRVMCheckpoint).Session;
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  Color := TNNetVolume.Create;
  InputAlpha := TNNetVolume.Create;
  CutoutImage := TNNetVolume.Create;
  try
    ReadSplitImageSource(Color, InputAlpha, HasInputAlpha);
    if Matter.NeedsBuild(Color.SizeX, Color.SizeY) then
      BuildModelForSize(@Matter.Build, Color.SizeX, Color.SizeY);
    ReportSessionCompute(Matter);
    // One pass of the net: no parts to count, so no fraction until it ends.
    RestartGeneratingClock();
    ReportStep(-1, 0, 1, 'Cutting out');
    Matter.ResetState();
    try
      Matter.CutOut(Color, CutoutImage);
    finally
      Matter.ReleaseOutputs();
    end;
    FreeAndNil(Color);
    AddPhase('Saving the image');
    ReportProgress(1, 1, 1, 'Saving the image');
    // RVM's foreground colours (examples/VideoMatting's _rgba.png); an input
    // alpha multiplies RVM's.
    if HasInputAlpha then
    begin
      MaxPixelPos := InputAlpha.Size - 1;
      for PixelPos := 0 to MaxPixelPos do
        CutoutImage.FData[PixelPos * 4 + 3] :=
          CutoutImage.FData[PixelPos * 4 + 3] * InputAlpha.FData[PixelPos] / 255;
    end;
    SaveImageFromVolumeIntoPNGFile(CutoutImage, FileName);
    Info.Add('width', CutoutImage.SizeX);
    Info.Add('height', CutoutImage.SizeY);
    Info.Add('has_alpha', true);
    Info.Add('input_has_alpha', HasInputAlpha);
    Info.Add('variant', Matter.Variant());
    Info.Add('downsample_ratio', Matter.DownsampleRatio());
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    CutoutImage.Free;
    InputAlpha.Free;
    Color.Free;
  end;
end;

function TWebUICutoutJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The image could not be cut out (' + Reason + '). Choose another' +
    ' image and try again.';
end;

{ TWebUICutoutFeature }

constructor TWebUICutoutFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, AUploads, TWebUICutoutJob,
    csWebUICutoutPath, 'cutout', 'cut out model', 'cut out', 'Cut Out',
    'Cut Out');
end;

function TWebUICutoutFeature.CheckSourceShape(Width, Height: int64;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Result := true;
  Status := 200;
  ErrorCode := '';
  // The upload limits keep both sides within integer.
  ErrorText := CutoutShapeText('image', Width, Height, Width, Height);
  if ErrorText <> '' then
  begin
    Status := 400;
    ErrorCode := 'image_shape_not_supported';
    Result := false;
  end;
end;

initialization
  RegisterWebUIEntryLimits(csWebUIRVMFamily, @CutoutLimitsJSON);
end.
