unit uwebuiblur;

(*
uwebuiblur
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

// uwebuiblur -- the Blur Background feature of WebUIServer:
//   POST /api/blur  {"upload": "<id>", "name"?, "model"?, "strength"?, "focus"?}
//                or {"output": {"kind": "image"|"upscale"|"cutout"|
//                    "colorize"|"blur"|"detect"|"erase", "id"}, "model"?, "strength"?, "focus"?}
//   POST /api/blur/adjust  {"id", "strength", "focus"?}
// The HTTP thread checks the request and takes the upload; a TWebUIBlurJob (a
// TWebUIGenerateJob of kind "blur") loads the catalogue entry of task "blur"
// (family "depth_anything_v2") into a kept TWebUIDepthEstimator when needed,
// estimates how near each part of the picture is and blurs what is not at the
// depth in focus (BlurByDepth) into a PNG of the picture's size with its own
// alpha. The input and the depth stay beside it (<id>.input.png, "input_url";
// <id>.depth.png, "depth_url"); the upload is deleted when the job ends.
// A TWebUIBlurAdjustJob blurs the stored input of a result again from its stored
// depth into a new result: no model is loaded and the slot stays as it is.
// Moving 3D Photo (uwebuimovingphoto) shares the model and the two depth jobs.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralsafetensors,
  neuralpretrained, uwebuioptions, uwebuijobs, uwebuicheckpoints,
  uwebuioutputs, uwebuiuploads;

const
  csWebUIBlurPath = '/api/blur';
  csWebUIBlurAdjustPath = '/api/blur/adjust';
  csWebUIBlurMinStrength = 1;
  csWebUIBlurMaxStrength = 100;
  csWebUIBlurDefaultStrength = 50;
  // The largest Gaussian sigma at strength 100, as a part of the long side.
  csWebUIBlurMaxSigmaPart = 0.03;
  // Depths (0 far .. 1 near) this close to the focus stay sharp.
  csWebUIBlurSharpBand = 0.06;
  // Without a focus point the depth that this part of the depth map does not
  // exceed is in focus, and all that is nearer stays sharp too.
  csWebUIBlurAutomaticFocusRank = 0.9;
  // The input of the depth net in patches: 504 x 280 pixels at patch size 14.
  // Its memory grows with the square of their number.
  csWebUIDepthMaxPatches = 720;
  csWebUIDepthMaxSidePatches = 37;
  csWebUIDepthMinSidePatches = 2;
  // The files of a depth_anything_v2 entry (its one source).
  csWebUIDepthConfigFile = 'config.json';
  csWebUIDepthPreprocessorFile = 'preprocessor_config.json';
  csWebUIDepthWeightsFile = 'model.safetensors';

type
  // An open Depth Anything V2 checkpoint (reader and configs) and, after a
  // picture, the net built for that picture's input size.
  // Coded by Claude (AI).
  TWebUIDepthEstimator = class(TWebUIOpenCLSession)
  private
    FReader: TNNetSafeTensorsReader;
    FConfig: TDPTConfig;                   // the input size is set per build
    FProcessor: TDPTImageProcessorConfig;  // the resize size is set per build
    FNet: TNNet;                           // nil: no net built
  public
    // Reads the configs and opens the weights of Folder; raises when they are
    // something else.
    constructor Create(const Folder: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    // The net's input size for a Width x Height picture (DepthInputSize).
    procedure InputSizeFor(Width, Height: integer; out InputWidth,
      InputHeight: integer);
    function NeedsBuild(InputWidth, InputHeight: integer): boolean;
    procedure Build(InputWidth, InputHeight: integer);
    // Color (W, H, 3 of 0..255) -> Depth (the built input size, 1): whole
    // numbers from 0 (far) to 255 (near); all 0 when every depth is the same.
    procedure EstimateDepth(Color, Depth: TNNetVolume);
  end;

  // A loaded Blur Background checkpoint: owns its depth estimator.
  TWebUIDepthCheckpoint = specialize TWebUISessionCheckpoint<TWebUIDepthEstimator>;

  // A job that estimates the depth of its source picture and keeps it as the
  // "depth" companion. Coded by Claude (AI).
  TWebUIDepthSourceJob = class(TWebUIImageSourceJob)
  protected
    function CreateSession(const Local: TWebUICheckpointLocal;
      const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession; override;
    // The source as ReadSplitImage gives it and its EstimateDepth, saved.
    procedure ReadSourceAndDepth(Loaded: TWebUILoadedCheckpoint; Color, Alpha,
      Depth: TNNetVolume; out HasAlpha: boolean);
  public
    constructor Create(const AKind, ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer;
      const AExtension: string = 'png');
  end;

  // A TWebUIStoredInputJob that also reads and copies the "depth" companion.
  // Coded by Claude (AI).
  TWebUIStoredDepthJob = class(TWebUIStoredInputJob)
  private
    FDepth: TWebUISourceFile;
  protected
    procedure ReadStoredInputAndDepth(Color, Alpha, Depth: TNNetVolume;
      out HasAlpha: boolean);
  public
    constructor Create(const AKind, ATitlePrefix: string;
      AStore: TWebUIOutputStore; Stored, ASettings: TJSONObject;
      AStepDelayMs: integer; const AExtension: string = 'png');
  end;

  // Blurs the source picture by its estimated depth into a PNG.
  // Coded by Claude (AI).
  TWebUIBlurJob = class(TWebUIDepthSourceJob)
  protected
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); override;
  end;

  // Blurs the input of an earlier result with its depth and other settings into
  // a new result, which keeps copies of both files.
  // Coded by Claude (AI).
  TWebUIBlurAdjustJob = class(TWebUIStoredDepthJob)
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // Blurred is the earlier result (its checkpoint and source are kept);
    // ASettings, which the job takes over, holds strength and focus.
    constructor Create(AStore: TWebUIOutputStore; Blurred, ASettings: TJSONObject;
      AStepDelayMs: integer);
  end;

  // POST /api/blur/adjust. The store is not owned.
  // Coded by Claude (AI).
  TWebUIBlurAdjustFeature = class(TWebUIOutputFeature)
  protected
    function AcceptRequest(RequestObject: TJSONObject; out Job: TWebUIOutputJob;
      out Status: integer; out ErrorCode, ErrorText: string;
      out Details: TJSONObject): boolean; override;
  public
    constructor Create(AStore: TWebUIOutputStore);
  end;

  // POST /api/blur. The catalogue and the stores are not owned.
  // Coded by Claude (AI).
  TWebUIBlurFeature = class(TWebUIImageSourceFeature)
  protected
    function CheckOwnFields(RequestObject: TJSONObject;
      Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

// "strength" of a request, csWebUIBlurMinStrength to csWebUIBlurMaxStrength,
// into Settings; false with strength_invalid.
function CheckStrengthField(RequestObject, Settings: TJSONObject;
  IsRequired: boolean; out Status: integer; out ErrorCode, ErrorText: string): boolean;
// The result of Kind that "id" names, for the caller to free; false (Stored nil)
// with unknown_output or depth_missing, which ends with AgainText.
function FindStoredDepthResult(RequestObject: TJSONObject;
  Store: TWebUIOutputStore; const Kind, AgainText: string;
  out Stored: TJSONObject; out Status: integer; out ErrorCode, ErrorText: string): boolean;
// The input size of a depth net for an ImageWidth x ImageHeight picture: its
// aspect ratio in multiples of PatchSide within the csWebUIDepth* patch limits.
procedure DepthInputSize(ImageWidth, ImageHeight, PatchSide: integer;
  out InputWidth, InputHeight: integer);
// The depth in focus of Depth (W, H, 1 of 0..255) without a focus point: the
// value that csWebUIBlurAutomaticFocusRank of its values do not exceed.
function AutomaticFocusDepth(Depth: TNNetVolume): integer;
// Blurs Color (W, H, 3 of 0..255) in place, up to MaxSigma, where Depth (any
// size, 1 of 0..255) is not FocusDepth (nor nearer if IsNearerSharp). Alpha (W, H, 1).
procedure BlurByDepth(Color, Alpha, Depth: TNNetVolume; MaxSigma,
  FocusDepth: TNeuralFloat; IsNearerSharp: boolean);

implementation

uses
  Math, neuraldatasets, neuralhostmemory, neuralimageresize;

const
  csBlurTitlePrefix = 'Blur Background';
  csDepthExtension = 'depth.png';
  csBlurFailureFormat = 'The image could not be blurred (%s). Choose another' +
    ' image and try again.';

procedure DepthInputSize(ImageWidth, ImageHeight, PatchSide: integer;
  out InputWidth, InputHeight: integer);
var
  Scale: double;
  GridX, GridY: integer;
begin
  Scale := Min(csWebUIDepthMaxSidePatches / Max(ImageWidth, ImageHeight),
    Sqrt(csWebUIDepthMaxPatches / (double(ImageWidth) * ImageHeight)));
  GridX := Round(ImageWidth * Scale);
  GridY := Round(ImageHeight * Scale);
  if GridX * GridY > csWebUIDepthMaxPatches then
  begin
    GridX := Trunc(ImageWidth * Scale);
    GridY := Trunc(ImageHeight * Scale);
  end;
  GridX := Max(csWebUIDepthMinSidePatches, GridX);
  GridY := Max(csWebUIDepthMinSidePatches, GridY);
  InputWidth := GridX * PatchSide;
  InputHeight := GridY * PatchSide;
end;

function AutomaticFocusDepth(Depth: TNNetVolume): integer;
var
  Counts: array[0..255] of integer;
  ValuePos, NotAbove: integer;
begin
  FillChar(Counts, SizeOf(Counts), 0);
  for ValuePos := 0 to Depth.Size - 1 do
    Inc(Counts[EnsureRange(Round(Depth.FData[ValuePos]), 0, 255)]);
  Result := 0;
  NotAbove := Counts[0];
  while (Result < 255) and
    (NotAbove < csWebUIBlurAutomaticFocusRank * Depth.Size) do
  begin
    Inc(Result);
    Inc(NotAbove, Counts[Result]);
  end;
end;

procedure BlurByDepth(Color, Alpha, Depth: TNNetVolume; MaxSigma,
  FocusDepth: TNeuralFloat; IsNearerSharp: boolean);
const
  csMaxLevelPos = 3;
  // The blur runs on a picture halved until its sigma is at most this.
  csMaxReducedSigma = 2.5;
type
  // Where a full-size column or row reads a level: Low and High with HighPart.
  TLevelTap = record
    Low, High: integer;
    HighPart: TNeuralFloat;
  end;
  // The picture blurred at Sigma: colour x weight and weight (4 channels).
  TBlurLevel = record
    Sigma: TNeuralFloat;
    Image: TNNetVolume;
    TapsX, TapsY: array of TLevelTap;
  end;
  TPixelColor = array[0..2] of TNeuralFloat;
var
  Levels: array[0..csMaxLevelPos] of TBlurLevel;
  Amounts, Reduced: TNNetVolume;
  X, Y, MaxX, MaxY, PixelPos, MaxPixelPos, LevelPos, ChannelPos: integer;
  Weight, MaxAmount, Variance, LowVariance, HighVariance,
    HighPart: TNeuralFloat;
  LowColor, HighColor: TPixelColor;

  // 0 (sharp) .. 1 (MaxSigma) for a depth.
  function AmountOf(PixelDepth: TNeuralFloat): TNeuralFloat;
  begin
    Result := (FocusDepth - PixelDepth) / 255;
    if not IsNearerSharp then Result := Abs(Result);
    Result := Max(0, (Result - csWebUIBlurSharpBand) /
      (1 - csWebUIBlurSharpBand));
  end;

  // Amounts of the size of Depth. A pixel between a nearer and a farther
  // neighbour that both blur is an edge, not a part in focus: it blurs too.
  procedure BuildAmounts();
  var
    DepthX, DepthY, NeighbourX, NeighbourY: integer;
    Nearest, Farthest: TNeuralFloat;
  begin
    Amounts.ReSize(Depth);
    for DepthY := 0 to Depth.SizeY - 1 do
      for DepthX := 0 to Depth.SizeX - 1 do
      begin
        Nearest := Depth[DepthX, DepthY, 0];
        Farthest := Nearest;
        for NeighbourY := Max(0, DepthY - 1) to Min(Depth.SizeY - 1, DepthY + 1) do
          for NeighbourX := Max(0, DepthX - 1) to Min(Depth.SizeX - 1, DepthX + 1) do
          begin
            Nearest := Max(Nearest, Depth[NeighbourX, NeighbourY, 0]);
            Farthest := Min(Farthest, Depth[NeighbourX, NeighbourY, 0]);
          end;
        Amounts[DepthX, DepthY, 0] := AmountOf(Depth[DepthX, DepthY, 0]);
        if (Nearest > FocusDepth) and (Farthest < FocusDepth) then
          Amounts[DepthX, DepthY, 0] := Max(Amounts[DepthX, DepthY, 0],
            Min(AmountOf(Nearest), AmountOf(Farthest)));
      end;
  end;

  // The pyramid level of LevelPos: Reduced, halved while the blur allows it.
  procedure BuildLevel();
  var
    Scale: TNeuralFloat;

    procedure BuildTaps(var Taps: array of TLevelTap; ReducedSide: integer);
    var
      Pos: integer;
      Source: TNeuralFloat;
    begin
      for Pos := 0 to High(Taps) do
      begin
        Source := EnsureRange((Pos + 0.5) * ReducedSide / Length(Taps) - 0.5, 0,
          ReducedSide - 1);
        Taps[Pos].Low := Trunc(Source);
        Taps[Pos].High := Min(Taps[Pos].Low + 1, ReducedSide - 1);
        Taps[Pos].HighPart := Source - Taps[Pos].Low;
      end;
    end;

  begin
    repeat
      Scale := Max(Color.SizeX, Color.SizeY) / Max(Reduced.SizeX, Reduced.SizeY);
      if Levels[LevelPos].Sigma / Scale <= csMaxReducedSigma then break;
      ResizeImagePIL(Reduced, Reduced, (Reduced.SizeX + 1) div 2,
        (Reduced.SizeY + 1) div 2, irfBox);
    until false;
    Levels[LevelPos].Image := TNNetVolume.Create;
    GaussianBlurImage(Reduced, Levels[LevelPos].Image,
      Levels[LevelPos].Sigma / Scale);
    SetLength(Levels[LevelPos].TapsX, Color.SizeX);
    SetLength(Levels[LevelPos].TapsY, Color.SizeY);
    BuildTaps(Levels[LevelPos].TapsX, Reduced.SizeX);
    BuildTaps(Levels[LevelPos].TapsY, Reduced.SizeY);
  end;

  // The colour of (X, Y) in a level; the pixel's own when no blurred pixel
  // is near it.
  procedure ReadLevel(const Level: TBlurLevel; out Value: TPixelColor);
  var
    TopLeft, TopRight, BottomLeft, BottomRight, Channel: integer;
    PartX, PartY: TNeuralFloat;

    function Sample(Offset: integer): TNeuralFloat;
    var
      Top, Bottom: TNeuralFloat;
    begin
      Top := Level.Image.FData[TopLeft + Offset];
      Top := Top + (Level.Image.FData[TopRight + Offset] - Top) * PartX;
      Bottom := Level.Image.FData[BottomLeft + Offset];
      Bottom := Bottom + (Level.Image.FData[BottomRight + Offset] - Bottom) * PartX;
      Result := Top + (Bottom - Top) * PartY;
    end;

  var
    LocalWeight: TNeuralFloat;
  begin
    TopLeft := Level.TapsY[Y].Low * Level.Image.SizeX * 4;
    BottomLeft := Level.TapsY[Y].High * Level.Image.SizeX * 4;
    TopRight := TopLeft + Level.TapsX[X].High * 4;
    BottomRight := BottomLeft + Level.TapsX[X].High * 4;
    Inc(TopLeft, Level.TapsX[X].Low * 4);
    Inc(BottomLeft, Level.TapsX[X].Low * 4);
    PartX := Level.TapsX[X].HighPart;
    PartY := Level.TapsY[Y].HighPart;
    LocalWeight := Sample(3);
    for Channel := 0 to 2 do
      if LocalWeight > 1e-6 then Value[Channel] := Sample(Channel) / LocalWeight
      else Value[Channel] := Color.FData[PixelPos * 3 + Channel];
  end;

begin
  for LevelPos := 0 to csMaxLevelPos do Levels[LevelPos].Image := nil;
  Amounts := TNNetVolume.Create;
  Reduced := TNNetVolume.Create;
  try
    // Resized amounts, not amounts of a resized depth: that depth would pass
    // the focus on each edge from near to far and leave a sharp rim.
    BuildAmounts();
    ResizeImagePIL(Amounts, Amounts, Color.SizeX, Color.SizeY, irfBilinear);
    MaxPixelPos := Amounts.Size - 1;
    MaxAmount := Amounts.GetMax();
    if (MaxAmount <= 0) or (MaxSigma <= 0) then exit;
    // Sharp pixels weigh nothing, so their colours do not bleed into the blur.
    Reduced.ReSize(Color.SizeX, Color.SizeY, 4);
    for PixelPos := 0 to MaxPixelPos do
    begin
      Weight := Amounts.FData[PixelPos] * Alpha.FData[PixelPos] / 255;
      for ChannelPos := 0 to 2 do
        Reduced.FData[PixelPos * 4 + ChannelPos] :=
          Color.FData[PixelPos * 3 + ChannelPos] * Weight;
      Reduced.FData[PixelPos * 4 + 3] := Weight;
    end;
    for LevelPos := 0 to csMaxLevelPos do
    begin
      Levels[LevelPos].Sigma := MaxSigma * MaxAmount /
        (1 shl (csMaxLevelPos - LevelPos));
      BuildLevel();
    end;
    FreeAndNil(Reduced);
    MaxX := Color.SizeX - 1;
    MaxY := Color.SizeY - 1;
    PixelPos := 0;
    for Y := 0 to MaxY do
      for X := 0 to MaxX do
      begin
        if Amounts.FData[PixelPos] > 0 then
        begin
          // Mixing two levels mixes their variances.
          Variance := Sqr(Amounts.FData[PixelPos] * MaxSigma);
          LevelPos := 0;
          while (LevelPos < csMaxLevelPos) and
            (Variance > Sqr(Levels[LevelPos].Sigma)) do Inc(LevelPos);
          HighVariance := Sqr(Levels[LevelPos].Sigma);
          LowVariance := 0;
          if LevelPos > 0 then
          begin
            LowVariance := Sqr(Levels[LevelPos - 1].Sigma);
            ReadLevel(Levels[LevelPos - 1], LowColor);
          end
          else
            for ChannelPos := 0 to 2 do
              LowColor[ChannelPos] := Color.FData[PixelPos * 3 + ChannelPos];
          ReadLevel(Levels[LevelPos], HighColor);
          HighPart := Min(1, (Variance - LowVariance) /
            (HighVariance - LowVariance));
          for ChannelPos := 0 to 2 do
            Color.FData[PixelPos * 3 + ChannelPos] := LowColor[ChannelPos]
              + (HighColor[ChannelPos] - LowColor[ChannelPos]) * HighPart;
        end;
        Inc(PixelPos);
      end;
  finally
    for LevelPos := 0 to csMaxLevelPos do Levels[LevelPos].Image.Free;
    Reduced.Free;
    Amounts.Free;
  end;
end;

function CheckStrengthField(RequestObject, Settings: TJSONObject;
  IsRequired: boolean; out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  StrengthNode: TJSONData;
  Strength: integer;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Strength := csWebUIBlurDefaultStrength;
  StrengthNode := FindRequestValue(RequestObject, 'strength');
  if IsRequired or (StrengthNode <> nil) then
  begin
    if not IsWebUINumberIn(StrengthNode, csWebUIBlurMinStrength,
      csWebUIBlurMaxStrength, true) then
      Exit(WebUIRefuse(400, 'strength_invalid', Format('"strength" must be a' +
        ' whole number from %d to %d.', [csWebUIBlurMinStrength,
        csWebUIBlurMaxStrength]), Status, ErrorCode, ErrorText));
    Strength := Round(StrengthNode.AsFloat);
  end;
  Settings.Add('strength', Strength);
  Result := true;
end;

function FindStoredDepthResult(RequestObject: TJSONObject;
  Store: TWebUIOutputStore; const Kind, AgainText: string;
  out Stored: TJSONObject; out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  IdNode: TJSONData;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Stored := nil;
  IdNode := FindRequestValue(RequestObject, 'id');
  if IdNode is TJSONString then
    Stored := Store.ItemJSON(Kind, IdNode.AsString);
  if Stored = nil then
    Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  if (Stored.Find('input_url') = nil) or (Stored.Find('depth_url') = nil) then
  begin
    FreeAndNil(Stored);
    Exit(WebUIRefuse(409, 'depth_missing', 'The depth of this result is' +
      ' missing. ' + AgainText, Status, ErrorCode, ErrorText));
  end;
  Result := true;
end;

// "strength" and "focus" of a request into Settings; without "focus" none is
// added. False with strength_invalid or focus_invalid.
function CheckBlurFields(RequestObject, Settings: TJSONObject;
  IsStrengthRequired: boolean; out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  FocusNode, FocusX, FocusY: TJSONData;
begin
  Result := CheckStrengthField(RequestObject, Settings, IsStrengthRequired,
    Status, ErrorCode, ErrorText);
  if not Result then exit;
  FocusNode := FindRequestValue(RequestObject, 'focus');
  if FocusNode = nil then exit;
  FocusX := nil;
  FocusY := nil;
  if FocusNode is TJSONObject then
  begin
    FocusX := TJSONObject(FocusNode).Find('x');
    FocusY := TJSONObject(FocusNode).Find('y');
  end;
  if not IsWebUINumberIn(FocusX, 0, 1, false) or
    not IsWebUINumberIn(FocusY, 0, 1, false) then
    Exit(WebUIRefuse(400, 'focus_invalid', '"focus" must hold x and y from 0' +
      ' to 1.', Status, ErrorCode, ErrorText));
  Settings.Add('focus', TJSONObject.Create(['x', FocusX.AsFloat, 'y',
    FocusY.AsFloat]));
end;

// Job's last phases: BlurByDepth with the strength and focus of Settings, then
// the PNG FileName; Info gets the depth in focus (0 far .. 1 near), size, alpha.
procedure BlurAndSave(Job: TWebUIJob; Color, Alpha, Depth: TNNetVolume;
  HasAlpha: boolean; Settings: TJSONObject; const FileName: string;
  Info: TJSONObject);
var
  Focus: TJSONObject;
  FocusDepth: TNeuralFloat;
begin
  Job.AddPhase('Blurring');
  Job.ReportProgress(-1, 0, 1, 'Blurring');
  Job.CheckCancelled();
  Focus := Settings.Get('focus', TJSONObject(nil));
  if Focus = nil then FocusDepth := AutomaticFocusDepth(Depth)
  else
    FocusDepth := Depth[
      Min(Trunc(Focus.Get('x', 0.0) * Depth.SizeX), Depth.SizeX - 1),
      Min(Trunc(Focus.Get('y', 0.0) * Depth.SizeY), Depth.SizeY - 1), 0];
  Info.Add('focus_depth', FocusDepth / 255);
  BlurByDepth(Color, Alpha, Depth, Settings.Get('strength', 0) /
    csWebUIBlurMaxStrength * csWebUIBlurMaxSigmaPart *
    Max(Color.SizeX, Color.SizeY), FocusDepth, {IsNearerSharp=}Focus = nil);
  Job.AddPhase('Saving the image');
  Job.ReportProgress(1, 1, 1, 'Saving the image');
  Job.CheckCancelled();
  SaveSplitImage(Color, Alpha, HasAlpha, FileName, Info);
end;

{ TWebUIDepthEstimator }

constructor TWebUIDepthEstimator.Create(const Folder: string;
  const OpenCL: TWebUIOpenCLChoice);
begin
  inherited Create(OpenCL);
  FConfig := ReadDPTConfigFromJSONFile(Folder + csWebUIDepthConfigFile);
  FProcessor := ReadDPTImageProcessorConfig(Folder +
    csWebUIDepthPreprocessorFile);
  if FProcessor.EnsureMultipleOf mod FConfig.PatchSize <> 0 then
    raise Exception.CreateFmt('ensure_multiple_of %d is no multiple of' +
      ' patch_size %d', [FProcessor.EnsureMultipleOf, FConfig.PatchSize]);
  // The size is this class's own (DepthInputSize).
  FProcessor.Clip.DoResize := true;
  FProcessor.KeepAspectRatio := false;
  FReader := CreatePretrainedTensorReader(Folder + csWebUIDepthWeightsFile);
end;

destructor TWebUIDepthEstimator.Destroy;
begin
  FNet.Free;
  FReader.Free;
  ReturnFreedHostMemory();
  inherited Destroy;
end;

procedure TWebUIDepthEstimator.InputSizeFor(Width, Height: integer;
  out InputWidth, InputHeight: integer);
begin
  DepthInputSize(Width, Height, FProcessor.EnsureMultipleOf, InputWidth,
    InputHeight);
end;

function TWebUIDepthEstimator.NeedsBuild(InputWidth,
  InputHeight: integer): boolean;
begin
  Result := (FNet = nil) or (InputWidth <> FConfig.InputWidth) or
    (InputHeight <> FConfig.InputHeight);
end;

procedure TWebUIDepthEstimator.Build(InputWidth, InputHeight: integer);
begin
  if FNet <> nil then
  begin
    FreeAndNil(FNet);
    ReturnFreedHostMemory();
  end;
  FConfig.InputWidth := InputWidth;
  FConfig.InputHeight := InputHeight;
  FProcessor.Clip.ResizeWidth := InputWidth;
  FProcessor.Clip.ResizeHeight := InputHeight;
  FNet := BuildDepthAnythingV2FromSafeTensors(FReader, FConfig,
    {pTrainable=}false);
  FNet.ShareHostOutputsByLiveness := true;
  EnableOpenCLOn(FNet);
end;

procedure TWebUIDepthEstimator.EstimateDepth(Color, Depth: TNNetVolume);
var
  Input: TNNetVolume;
  MinDepth, DepthRange, DepthSum: TNeuralFloat;
  ValuePos: integer;
begin
  Input := TNNetVolume.Create;
  try
    DPTPreprocessImage(Color, Input, FProcessor);
    FNet.Compute(Input);
    FNet.GetOutput(Depth);
  finally
    FNet.ReleaseHostOutputs();
    Input.Free;
    ReturnFreedHostMemory();
  end;
  DepthSum := Depth.GetSum();
  if IsNan(DepthSum) or IsInfinite(DepthSum) then
    raise Exception.Create('the model answers with numbers that are not valid');
  MinDepth := Depth.GetMin();
  DepthRange := Depth.GetMax() - MinDepth;
  if DepthRange <= 1e-6 then Depth.Fill(0)
  else
    for ValuePos := 0 to Depth.Size - 1 do
      Depth.FData[ValuePos] := Round((Depth.FData[ValuePos] - MinDepth) /
        DepthRange * 255);
end;

{ TWebUIDepthSourceJob }

constructor TWebUIDepthSourceJob.Create(const AKind, ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer; const AExtension: string);
begin
  inherited Create(AKind, ATitle, TWebUIDepthCheckpoint, ACatalogue, ASlot,
    AStore, AEntry, ASettings, AStepDelayMs, {IsInputCompanion=}true, AExtension);
  AddCompanion('depth', csDepthExtension);
end;

function TWebUIDepthSourceJob.CreateSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := TWebUIDepthEstimator.Create(IncludeTrailingPathDelimiter(
    Local.SourceDirs[0]), OpenCL);
end;

procedure TWebUIDepthSourceJob.ReadSourceAndDepth(
  Loaded: TWebUILoadedCheckpoint; Color, Alpha, Depth: TNNetVolume;
  out HasAlpha: boolean);
var
  Estimator: TWebUIDepthEstimator;
  InputWidth, InputHeight: integer;
begin
  Estimator := (Loaded as TWebUIDepthCheckpoint).Session;
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  ReadSplitImageSource(Color, Alpha, HasAlpha);
  Estimator.InputSizeFor(Color.SizeX, Color.SizeY, InputWidth, InputHeight);
  if Estimator.NeedsBuild(InputWidth, InputHeight) then
    BuildModelForSize(@Estimator.Build, InputWidth, InputHeight);
  ReportSessionCompute(Estimator);
  // One pass of the net: no parts to count, so no fraction until it ends.
  RestartGeneratingClock();
  ReportStep(-1, 0, 1, 'Estimating the depth');
  Estimator.EstimateDepth(Color, Depth);
  SaveImageFromVolumeIntoPNGFile(Depth, CompanionTempName(csDepthExtension));
end;

{ TWebUIStoredDepthJob }

constructor TWebUIStoredDepthJob.Create(const AKind, ATitlePrefix: string;
  AStore: TWebUIOutputStore; Stored, ASettings: TJSONObject;
  AStepDelayMs: integer; const AExtension: string);
begin
  inherited Create(AKind, ATitlePrefix, AStore, Stored, ASettings,
    AStepDelayMs, AExtension);
  FDepth.FileName := AStore.ItemFileName(AKind, Stored.Get('id', ''),
    csDepthExtension);
  AddCompanion('depth', csDepthExtension);
end;

procedure TWebUIStoredDepthJob.ReadStoredInputAndDepth(Color, Alpha,
  Depth: TNNetVolume; out HasAlpha: boolean);
var
  StoredDepth: TNNetVolume;
begin
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  ReadStoredInput(Color, Alpha, HasAlpha);
  StoredDepth := TNNetVolume.Create;
  try
    // The grey PNG is read as four channels.
    ReadImageSource(FDepth, StoredDepth, CompanionTempName(csDepthExtension));
    Depth.CopyChannels(StoredDepth, [0]);
  finally
    StoredDepth.Free;
  end;
end;

{ TWebUIBlurJob }

constructor TWebUIBlurJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('blur', ATitle, ACatalogue, ASlot, AStore, AEntry,
    ASettings, AStepDelayMs);
  FDoingText := 'blurring the image';
  FSmallerText := 'Choose a smaller image.';
end;

procedure TWebUIBlurJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Color, Alpha, Depth: TNNetVolume;
  HasAlpha: boolean;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  Depth := TNNetVolume.Create;
  try
    ReadSourceAndDepth(Loaded, Color, Alpha, Depth, HasAlpha);
    BlurAndSave(Self, Color, Alpha, Depth, HasAlpha, Settings, FileName, Info);
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    Depth.Free;
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIBlurJob.GenerateFailureText(const Reason: string): string;
begin
  Result := Format(csBlurFailureFormat, [Reason]);
end;

{ TWebUIBlurAdjustJob }

constructor TWebUIBlurAdjustJob.Create(AStore: TWebUIOutputStore; Blurred,
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('blur', csBlurTitlePrefix, AStore, Blurred, ASettings,
    AStepDelayMs);
  FDoingText := 'blurring the image';
  FSmallerText := 'Choose a smaller image.';
end;

procedure TWebUIBlurAdjustJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Color, Alpha, Depth: TNNetVolume;
  HasAlpha: boolean;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  Depth := TNNetVolume.Create;
  try
    ReadStoredInputAndDepth(Color, Alpha, Depth, HasAlpha);
    BlurAndSave(Self, Color, Alpha, Depth, HasAlpha, Settings, FileName, Info);
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    Depth.Free;
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIBlurAdjustJob.GenerateFailureText(const Reason: string): string;
begin
  Result := Format(csBlurFailureFormat, [Reason]);
end;

{ TWebUIBlurAdjustFeature }

constructor TWebUIBlurAdjustFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIBlurAdjustPath);
end;

function TWebUIBlurAdjustFeature.AcceptRequest(RequestObject: TJSONObject;
  out Job: TWebUIOutputJob; out Status: integer; out ErrorCode,
  ErrorText: string; out Details: TJSONObject): boolean;
var
  Settings, Blurred: TJSONObject;
begin
  Job := nil;
  Details := nil;
  Blurred := nil;
  Settings := TJSONObject.Create;
  try
    if not CheckBlurFields(RequestObject, Settings, {IsStrengthRequired=}true,
      Status, ErrorCode, ErrorText) then Exit(false);
    if not FindStoredDepthResult(RequestObject, FStore, 'blur', 'Blur the' +
      ' original image again.', Blurred, Status, ErrorCode, ErrorText) then
      Exit(false);
    Job := TWebUIBlurAdjustJob.Create(FStore, Blurred, Settings,
      Handler.Options.TestStepDelayMs);
    Settings := nil;
    Result := true;
  finally
    Blurred.Free;
    Settings.Free;
  end;
end;

{ TWebUIBlurFeature }

constructor TWebUIBlurFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, AUploads, TWebUIBlurJob,
    csWebUIBlurPath, 'blur', 'blur model', 'blur', 'Blur background',
    csBlurTitlePrefix);
end;

function TWebUIBlurFeature.CheckOwnFields(RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := CheckBlurFields(RequestObject, Settings,
    {IsStrengthRequired=}false, Status, ErrorCode, ErrorText);
end;

initialization
  RegisterWebUIEntryLimits(csWebUIDepthAnythingV2Family,
    @UploadedImageEntryLimitsJSON);
end.
