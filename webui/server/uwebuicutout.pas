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
//                  or {"output": {"kind": "image"|"upscale"|"cutout", "id"},
//                      "model"?}
// The HTTP thread checks the request and takes the upload; a TWebUICutoutJob
// (a TWebUIGenerateJob of kind "cutout") loads the catalogue entry of task
// "cutout" (family "rvm") into a kept TWebUIRVMMatter when needed, runs Robust
// Video Matting once on the picture (examples/VideoMatting with one frame: the
// recurrent state starts empty) and writes an RGBA PNG of the picture's size:
// RVM's foreground colours with its alpha. The input stays beside it
// (<id>.input.png, "input_url"); the upload is deleted when the job ends
// (TWebUIImageSourceJob).

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralsafetensors,
  neuralpretrained, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

const
  csWebUICutoutPath = '/api/cutout';

type
  // An open RVM checkpoint (reader and config) and, after a picture whose
  // longest side is at most 512 px, the net built for that picture's size.
  TWebUIRVMMatter = class(TObject)
  private
    FReader: TNNetSafeTensorsReader;
    FConfig: TRVMConfig;          // the frame size and ratio are set per build
    FMatting: TRVMMatting;        // nil: no net kept
  public
    // Opens FileName (an RVM .pth or .safetensors) and reads its tensor
    // shapes; raises with the reason when it is not an RVM checkpoint.
    constructor Create(const FileName: string);
    destructor Destroy; override;
    function NeedsBuild(Width, Height: integer): boolean;
    // Builds the net for Width x Height with RVMDefaultDownsampleRatio.
    procedure Build(Width, Height: integer);
    // Frame (W, H, 3) RGB in [0, 1] of the built size -> Output (W, H, 4):
    // foreground RGB and alpha in [0, 1], from an empty recurrent state.
    procedure ComputeMatte(Frame, Output: TNNetVolume);
    function Variant(): string;
    function DownsampleRatio(): double;
  end;

  // A loaded Cut Out checkpoint: owns its matter.
  TWebUIRVMCheckpoint = specialize TWebUISessionCheckpoint<TWebUIRVMMatter>;

  // Cuts the subject of the source picture out into an RGBA PNG.
  TWebUICutoutJob = class(TWebUIImageSourceJob)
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
      ASettings: TJSONObject; AStepDelayMs: integer);
  end;

  // POST /api/cutout. The catalogue and the stores are not owned.
  TWebUICutoutFeature = class(TWebUIImageSourceFeature)
  protected
    // image_shape_not_supported when IsRVMFrameTooNarrow.
    function CheckSourceShape(Width, Height: int64; out Status: integer;
      out ErrorCode, ErrorText: string): boolean; override;
    function CreateSourceJob(const Title: string; Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

// {"side_max", "pixels_max", "upload_bytes_max"} of a cutout entry: the
// upload store's picture limits.
function CutoutLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// True when RVMDefaultDownsampleRatio leaves a side of Width x Height at 0 px.
function IsRVMFrameTooNarrow(Width, Height: integer): boolean;

implementation

uses
  neuraldatasets;

function CutoutLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
begin
  Result := UploadedImageLimitsJSON();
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

constructor TWebUIRVMMatter.Create(const FileName: string);
begin
  inherited Create;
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
end;

procedure TWebUIRVMMatter.ComputeMatte(Frame, Output: TNNetVolume);
begin
  FMatting.ResetState();
  try
    FMatting.Step(Frame, Output);
  finally
    // The refiner's full-size outputs do not share memory: a net of a large
    // picture goes; a small one is kept without the outputs that share.
    if FConfig.DownsampleRatio < 1 then FreeAndNil(FMatting)
    else FMatting.Net.ReleaseHostOutputs();
  end;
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

constructor TWebUICutoutJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('cutout', ATitle, ACatalogue, ASlot, AStore, AEntry,
    ASettings, AStepDelayMs);
  FDoingText := 'cutting out the image';
  FSmallerText := 'Choose a smaller image.';
end;

function TWebUICutoutJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
var
  Matter: TWebUIRVMMatter;
  Loaded: TWebUIRVMCheckpoint;
begin
  AddPhase('Reading the model');
  if (Length(Local.Entry.Sources) <> 1) or
    (Length(Local.Entry.Sources[0].FileNames) <> 1) then
    raise Exception.Create('a cutout entry needs one source with one file');
  Matter := TWebUIRVMMatter.Create(IncludeTrailingPathDelimiter(
    Local.SourceDirs[0]) + Local.Entry.Sources[0].FileNames[0]);
  AddPhase('Running on CPU');
  try
    Loaded := TWebUIRVMCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  except
    Matter.Free;
    raise;
  end;
  Loaded.Session := Matter;
  Result := Loaded;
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
    begin
      AddPhase('Preparing the model for this size');
      ReportStep(-1, 0, 0, 'Preparing the model for this size');
      FIsReadingWeights := true;
      Matter.Build(Color.SizeX, Color.SizeY);
      FIsReadingWeights := false;
    end;
    // One pass of the net: no parts to count, so no fraction until it ends.
    RestartGeneratingClock();
    ReportStep(-1, 0, 1, 'Cutting out');
    Color.Mul(1 / 255);
    Matter.ComputeMatte(Color, CutoutImage);
    FreeAndNil(Color);
    AddPhase('Saving the image');
    ReportProgress(1, 1, 1, 'Saving the image');
    // RVM's foreground colours (examples/VideoMatting's _rgba.png); an input
    // alpha multiplies RVM's.
    CutoutImage.Mul(255);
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
  inherited Create(ACatalogue, AStore, AUploads, csWebUICutoutPath, 'cutout',
    'cut out model', 'cut out', 'Cut Out', 'Cut Out');
end;

function TWebUICutoutFeature.CheckSourceShape(Width, Height: int64;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Result := true;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  // The upload limits keep both sides within integer.
  if IsRVMFrameTooNarrow(integer(Width), integer(Height)) then
    Result := WebUIRefuse(400, 'image_shape_not_supported', Format('This' +
      ' image is %d × %d pixels, too narrow to cut out. Choose a less narrow' +
      ' image, or crop this one first.', [Width, Height]), Status, ErrorCode,
      ErrorText);
end;

function TWebUICutoutFeature.CreateSourceJob(const Title: string;
  Entry: TWebUICheckpointEntry; Settings: TJSONObject): TWebUIGenerateJob;
begin
  Result := TWebUICutoutJob.Create(Title, FCatalogue,
    Handler.JobSystem.CheckpointSlot, FStore, Entry, Settings,
    Handler.Options.TestStepDelayMs);
end;

initialization
  RegisterWebUIEntryLimits(csWebUIRVMFamily, @CutoutLimitsJSON);
end.
