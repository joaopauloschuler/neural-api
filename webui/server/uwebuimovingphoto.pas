unit uwebuimovingphoto;

(*
uwebuimovingphoto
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

// uwebuimovingphoto -- the Moving 3D Photo feature of WebUIServer:
//   POST /api/moving-photo  {"upload" | "output", "name"?, "model"?,
//                            "movement"?, "strength"?, "still"?, "side_max"?}
//   POST /api/moving-photo/adjust  {"id", the same four last fields}
// A TWebUIMovingPhotoJob estimates the depth of a picture with the model of Blur
// Background and writes a GIF in which near parts move more than far ones
// (WarpByDepth). The picture at rest, the input and the depth stay beside it
// ("poster_url", "input_url", "depth_url"). A TWebUIMovingPhotoAdjustJob makes
// another GIF from the stored input and depth, without a model.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, uwebuioptions, uwebuijobs,
  uwebuicheckpoints, uwebuioutputs, uwebuiuploads, uwebuiblur;

const
  csWebUIMovingPhotoPath = '/api/moving-photo';
  csWebUIMovingPhotoAdjustPath = '/api/moving-photo/adjust';
  csWebUIMovingPhotoKind = 'moving_photo';
  csWebUIMovingPhotoFrameCount = 30;
  csWebUIMovingPhotoFrameMs = 70;
  // The largest shift at strength 100, as a part of the shorter side.
  csWebUIMovingPhotoMaxShiftPart = 0.05;
  csWebUIMovingPhotoMinSourceSide = 64;      // in pixels
  // "side_max": the longer side of the GIF in pixels.
  csWebUIMovingPhotoSides: array[0..2] of integer = (320, 480, 640);
  csWebUIMovingPhotoDefaultSide = 480;

type
  // Estimates the depth of the source picture and makes the GIF.
  // Coded by Claude (AI).
  TWebUIMovingPhotoJob = class(TWebUIDepthSourceJob)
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

  // Makes another GIF from the input and the depth of an earlier result.
  // Coded by Claude (AI).
  TWebUIMovingPhotoAdjustJob = class(TWebUIStoredDepthJob)
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // Moving is the earlier result; the job takes ASettings over.
    constructor Create(AStore: TWebUIOutputStore; Moving, ASettings: TJSONObject;
      AStepDelayMs: integer);
  end;

  // POST /api/moving-photo. The catalogue and the stores are not owned.
  // Coded by Claude (AI).
  TWebUIMovingPhotoFeature = class(TWebUIImageSourceFeature)
  protected
    function CheckOwnFields(RequestObject: TJSONObject;
      Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): boolean; override;
    function CheckSourceShape(Entry: TWebUICheckpointEntry; Width,
      Height: int64; out Status: integer;
      out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

  // POST /api/moving-photo/adjust. The store is not owned.
  // Coded by Claude (AI).
  TWebUIMovingPhotoAdjustFeature = class(TWebUIOutputFeature)
  protected
    function AcceptRequest(RequestObject: TJSONObject; out Job: TWebUIOutputJob;
      out Status: integer; out ErrorCode, ErrorText: string;
      out Details: TJSONObject): boolean; override;
  public
    constructor Create(AStore: TWebUIOutputStore);
  end;

// The depth (0 far .. 1 near) that stays still for "still", in a Depth of 0..255.
function StillDepth(const Still: string; Depth: TNNetVolume): TNeuralFloat;
// The largest shift in pixels for "strength" in a Width x Height GIF.
function MaxShiftOf(Width, Height, Strength: integer): TNeuralFloat;
// Depth (any size, 1 of 0..255) becomes the Width x Height depth of 0..1 that
// WarpByDepth takes: near parts widened, so that an outline moves with its subject.
procedure PrepareWarpDepth(Depth: TNNetVolume; Width, Height: integer);
// Frame := Color (W, H, 3) with each pixel moved by (its Depth - Pivot) x Offset,
// enlarged so that a shift up to MaxShift shows no border.
procedure WarpByDepth(Color, Depth, Frame: TNNetVolume; Pivot, MaxShift,
  OffsetX, OffsetY: TNeuralFloat);

implementation

uses
  Math, neuraldatasets, neuralgif, neuralimageresize, uwebuihttp;

type
  // TWebUIOutputJob.ReportStep.
  TWebUIStepReport = procedure(Fraction: double; StepIndex, StepCount: integer;
    const Detail: string) of object;

const
  csMovingPhotoTitlePrefix = 'Moving 3D Photo';
  csPosterExtension = 'poster.png';
  csDoingText = 'making the moving photo';
  csSmallerText = 'Choose a smaller image.';
  csFailureFormat = 'The moving photo was not made (%s). Choose another image' +
    ' and try again.';

function StillDepth(const Still: string; Depth: TNNetVolume): TNeuralFloat;
begin
  if Still = 'near' then Result := AutomaticFocusDepth(Depth) / 255
  else if Still = 'far' then Result := 0
  else Result := 0.5;
end;

function MaxShiftOf(Width, Height, Strength: integer): TNeuralFloat;
begin
  Result := csWebUIMovingPhotoMaxShiftPart * Min(Width, Height) * Strength /
    csWebUIBlurMaxStrength;
end;

procedure PrepareWarpDepth(Depth: TNNetVolume; Width, Height: integer);
var
  Source: TNNetVolume;
  X, Y, NeighbourX, NeighbourY, MaxX, MaxY: integer;
  Nearest: TNeuralFloat;
begin
  Source := TNNetVolume.Create;
  try
    Source.Copy(Depth);
    MaxX := Source.SizeX - 1;
    MaxY := Source.SizeY - 1;
    for Y := 0 to MaxY do
      for X := 0 to MaxX do
      begin
        Nearest := 0;
        for NeighbourY := Max(0, Y - 1) to Min(MaxY, Y + 1) do
          for NeighbourX := Max(0, X - 1) to Min(MaxX, X + 1) do
            Nearest := Max(Nearest, Source[NeighbourX, NeighbourY, 0]);
        Depth[X, Y, 0] := Nearest / 255;
      end;
  finally
    Source.Free;
  end;
  ResizeImagePIL(Depth, Depth, Width, Height, irfBilinear);
end;

procedure WarpByDepth(Color, Depth, Frame: TNNetVolume; Pivot, MaxShift,
  OffsetX, OffsetY: TNeuralFloat);
var
  // Per step: its depth, and the depth map's row that the steps of row Y read.
  StepDepths: array of TNeuralFloat;
  StepRows: TNNetVolume;
  X, Y, MaxX, MaxY, StepPos, StepCount, RowPos: integer;
  Zoom, CropX, CropY, PixelX, PixelY, SourceDepth, Gap,
    LastGap: TNeuralFloat;

  // StepRows row RowPos := the depths at the height SourceY.
  procedure ReadDepthRow(SourceY: TNeuralFloat);
  var
    Top: integer;
    LowPart: TNeuralFloat;
  begin
    SourceY := EnsureRange(SourceY, 0, MaxY);
    Top := Trunc(SourceY);
    LowPart := SourceY - Top;
    Move(Depth.GetRawPtr(0, Top, 0)^, StepRows.GetRawPtr(0, RowPos, 0)^,
      (MaxX + 1) * SizeOf(TNeuralFloat));
    TNNetVolume.MulMulAdd(StepRows.GetRawPtr(0, RowPos, 0),
      Depth.GetRawPtr(0, Min(Top + 1, MaxY), 0), 1 - LowPart, LowPart, MaxX + 1);
  end;

  // The depth found by step StepPos for the pixel at PixelX, minus its own.
  function StepGap(): TNeuralFloat;
  var
    Row: TNeuralFloatArrPtr;
    SourceX: TNeuralFloat;
    Left: integer;
  begin
    Row := StepRows.GetRawPtr(0, Min(StepPos, StepRows.SizeY - 1), 0);
    SourceX := PixelX - (StepDepths[StepPos] - Pivot) * OffsetX;
    if SourceX <= 0 then Exit(Row^[0] - StepDepths[StepPos]);
    if SourceX >= MaxX then Exit(Row^[MaxX] - StepDepths[StepPos]);
    Left := Trunc(SourceX);
    Result := Row^[Left] + (Row^[Left + 1] - Row^[Left]) * (SourceX - Left) -
      StepDepths[StepPos];
  end;

begin
  Frame.ReSize(Color.SizeX, Color.SizeY, 3);
  MaxX := Color.SizeX - 1;
  MaxY := Color.SizeY - 1;
  // One factor for both axes keeps the shape.
  Zoom := 1 - 2 * MaxShift * Max(Pivot, 1 - Pivot) / Max(1, Min(MaxX, MaxY));
  CropX := MaxX * (1 - Zoom) / 2;
  CropY := MaxY * (1 - Zoom) / 2;
  // A step moves the source by at most one pixel.
  StepCount := Max(1, Ceil(Sqrt(Sqr(OffsetX) + Sqr(OffsetY))));
  SetLength(StepDepths, StepCount + 1);
  for StepPos := 0 to StepCount do
    StepDepths[StepPos] := 1 - StepPos / StepCount;
  StepRows := TNNetVolume.Create;
  try
    if OffsetY = 0 then StepRows.ReSize(Color.SizeX, 1, 1)
    else StepRows.ReSize(Color.SizeX, StepCount + 1, 1);
    for Y := 0 to MaxY do
    begin
      PixelY := CropY + Y * Zoom;
      for RowPos := 0 to StepRows.SizeY - 1 do
        ReadDepthRow(PixelY - (StepDepths[RowPos] - Pivot) * OffsetY);
      for X := 0 to MaxX do
      begin
        PixelX := CropX + X * Zoom;
        // From near to far: the first depth found hides what is behind it.
        StepPos := 0;
        Gap := StepGap();
        LastGap := Gap;
        while (Gap < 0) and (StepPos < StepCount) do
        begin
          Inc(StepPos);
          LastGap := Gap;
          Gap := StepGap();
        end;
        SourceDepth := StepDepths[StepPos];
        if (Gap > 0) and (LastGap < 0) then
          SourceDepth := SourceDepth + (StepDepths[StepPos - 1] - SourceDepth) *
            Gap / (Gap - LastGap);
        NeuralBilinearGatherColumn(Color, Frame.GetRawPtr(X, Y, 0),
          PixelX - (SourceDepth - Pivot) * OffsetX,
          PixelY - (SourceDepth - Pivot) * OffsetY,
          Color.SizeX, Color.SizeY, 3, {BorderPad=}true);
      end;
    end;
  finally
    StepRows.Free;
  end;
end;

// "movement", "strength", "still" and "side_max" of a request into Settings, a
// missing one with its default; false with <field>_invalid.
function CheckMovingFields(RequestObject, Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  SideNode: TJSONData;
  Side, OfferedSide: integer;
  IsOffered: boolean;

  // One of Choices, the default DefaultChoice.
  function ReadChoice(const Name, DefaultChoice: string;
    const Choices: array of string): boolean;
  var
    Node: TJSONData;
    Choice: string;
  begin
    Choice := DefaultChoice;
    Node := FindRequestValue(RequestObject, Name);
    if Node <> nil then
    begin
      if Node is TJSONString then Choice := Node.AsString
      else Choice := '';
      if not IsStringInList(Choice, Choices) then
        Exit(WebUIRefuse(400, Name + '_invalid', Format('"%s" must be %s.',
          [Name, WebUIListText(Choices, true, ' or ')]), Status, ErrorCode,
          ErrorText));
    end;
    Settings.Add(Name, Choice);
    Result := true;
  end;

begin
  if not ReadChoice('movement', 'side', ['side', 'circle']) or
    not CheckStrengthField(RequestObject, Settings, {IsRequired=}false, Status,
    ErrorCode, ErrorText) or
    not ReadChoice('still', 'middle', ['near', 'middle', 'far']) then
    Exit(false);
  Side := csWebUIMovingPhotoDefaultSide;
  SideNode := FindRequestValue(RequestObject, 'side_max');
  if SideNode <> nil then
  begin
    IsOffered := false;
    if IsWebUINumberIn(SideNode, csWebUIMovingPhotoSides[0],
      csWebUIMovingPhotoSides[High(csWebUIMovingPhotoSides)], true) then
    begin
      Side := Round(SideNode.AsFloat);
      for OfferedSide in csWebUIMovingPhotoSides do
        IsOffered := IsOffered or (Side = OfferedSide);
    end;
    if not IsOffered then
      Exit(WebUIRefuse(400, 'side_max_invalid', '"side_max" must be 320, 480' +
        ' or 640.', Status, ErrorCode, ErrorText));
  end;
  Settings.Add('side_max', Side);
  Result := true;
end;

// The GIF FileName and its poster, the picture at rest, from Color, Alpha and
// Depth (their scratch afterwards) with Settings; Info gets the size and the time.
procedure MakeMovingPhoto(ReportStep: TWebUIStepReport; Color, Alpha,
  Depth: TNNetVolume; HasAlpha: boolean; Settings: TJSONObject; const FileName,
  PosterFileName: string; Info: TJSONObject);
var
  Frame: TNNetVolume;
  Stream: TFileStream;
  Writer: TNNetAnimatedGIFWriter;
  FramePos: integer;
  Scale, Angle: double;
  Pivot, MaxShift, OffsetX, OffsetY: TNeuralFloat;
begin
  if Depth.GetMax() <= Depth.GetMin() then
    raise EWebUIOutputError.Create('This picture has no near and far parts, so' +
      ' nothing would move. Choose another picture.');
  LayColorOverWhite(Color, Alpha, HasAlpha);
  Scale := Min(1, Settings.Get('side_max', 0) / Max(Color.SizeX, Color.SizeY));
  if Scale < 1 then
    ResizeImagePIL(Color, Color, Max(1, Round(Color.SizeX * Scale)),
      Max(1, Round(Color.SizeY * Scale)), irfLanczos, {RoundToBytes=}true);
  Pivot := StillDepth(Settings.Get('still', ''), Depth);
  MaxShift := MaxShiftOf(Color.SizeX, Color.SizeY, Settings.Get('strength', 0));
  PrepareWarpDepth(Depth, Color.SizeX, Color.SizeY);
  Writer := nil;
  Frame := TNNetVolume.Create;
  try
    WarpByDepth(Color, Depth, Frame, Pivot, MaxShift, 0, 0);
    SaveImageFromVolumeIntoPNGFile(Frame, PosterFileName, {pByteSamples=}true);
    // The job's own stream: it also closes when the writer cannot end the file.
    Stream := TFileStream.Create(FileName, fmCreate);
    try
      Writer := TNNetAnimatedGIFWriter.CreateOnStream(Stream, Color.SizeX,
        Color.SizeY, csWebUIMovingPhotoFrameMs div 10, gpColorCube,
        {pLoopCount=}0);
      Writer.Dither := true;
      for FramePos := 0 to csWebUIMovingPhotoFrameCount - 1 do
      begin
        ReportStep(FramePos / csWebUIMovingPhotoFrameCount, FramePos + 1,
          csWebUIMovingPhotoFrameCount, Format('Frame %d of %d', [FramePos + 1,
          csWebUIMovingPhotoFrameCount]));
        Angle := 2 * Pi * FramePos / csWebUIMovingPhotoFrameCount;
        OffsetX := MaxShift * Sin(Angle);
        OffsetY := 0;
        if Settings.Get('movement', '') = 'circle' then
        begin
          OffsetX := MaxShift * Cos(Angle);
          OffsetY := MaxShift / 2 * Sin(Angle);
        end;
        WarpByDepth(Color, Depth, Frame, Pivot, MaxShift, OffsetX, OffsetY);
        Writer.AddFrame(Frame);
      end;
      Writer.Finish();
    finally
      try
        Writer.Free;
      finally
        Stream.Free;
      end;
    end;
  finally
    Frame.Free;
  end;
  Info.Add('width', Color.SizeX);
  Info.Add('height', Color.SizeY);
  Info.Add('frame_count', csWebUIMovingPhotoFrameCount);
  Info.Add('duration_seconds', RoundedNumberJSON(csWebUIMovingPhotoFrameCount *
    csWebUIMovingPhotoFrameMs / 1000, 2));
end;

{ TWebUIMovingPhotoJob }

constructor TWebUIMovingPhotoJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(csWebUIMovingPhotoKind, ATitle, ACatalogue, ASlot, AStore,
    AEntry, ASettings, AStepDelayMs, 'gif');
  AddCompanion('poster', csPosterExtension);
  FDoingText := csDoingText;
  FSmallerText := csSmallerText;
end;

procedure TWebUIMovingPhotoJob.Generate(Loaded: TWebUILoadedCheckpoint;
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
    AddPhase('Making the frames');
    RestartGeneratingClock();
    MakeMovingPhoto(@ReportStep, Color, Alpha, Depth, HasAlpha, Settings,
      FileName, CompanionTempName(csPosterExtension), Info);
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    Depth.Free;
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIMovingPhotoJob.GenerateFailureText(const Reason: string): string;
begin
  Result := Format(csFailureFormat, [Reason]);
end;

{ TWebUIMovingPhotoAdjustJob }

constructor TWebUIMovingPhotoAdjustJob.Create(AStore: TWebUIOutputStore; Moving,
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(csWebUIMovingPhotoKind, csMovingPhotoTitlePrefix, AStore,
    Moving, ASettings, AStepDelayMs, 'gif');
  AddCompanion('poster', csPosterExtension);
  FDoingText := csDoingText;
  FSmallerText := csSmallerText;
end;

procedure TWebUIMovingPhotoAdjustJob.WriteOutput(const FileName: string;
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
    AddPhase('Making the frames');
    MakeMovingPhoto(@ReportStep, Color, Alpha, Depth, HasAlpha, Settings,
      FileName, CompanionTempName(csPosterExtension), Info);
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    Depth.Free;
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIMovingPhotoAdjustJob.GenerateFailureText(
  const Reason: string): string;
begin
  Result := Format(csFailureFormat, [Reason]);
end;

{ TWebUIMovingPhotoFeature }

constructor TWebUIMovingPhotoFeature.Create(
  ACatalogue: TWebUICheckpointCatalogue; AStore: TWebUIOutputStore;
  AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, AUploads, TWebUIMovingPhotoJob,
    csWebUIMovingPhotoPath, 'blur', 'depth model', 'move', 'Make moving photo',
    csMovingPhotoTitlePrefix);
end;

function TWebUIMovingPhotoFeature.CheckOwnFields(RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := CheckMovingFields(RequestObject, Settings, Status, ErrorCode,
    ErrorText);
end;

function TWebUIMovingPhotoFeature.CheckSourceShape(Entry: TWebUICheckpointEntry;
  Width, Height: int64; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := inherited CheckSourceShape(Entry, Width, Height, Status, ErrorCode,
    ErrorText);
  if Min(Width, Height) < csWebUIMovingPhotoMinSourceSide then
    Result := WebUIRefuse(400, 'image_too_small', Format('This image is too' +
      ' small. Choose one with at least %d pixels on each side.',
      [csWebUIMovingPhotoMinSourceSide]), Status, ErrorCode, ErrorText);
end;

{ TWebUIMovingPhotoAdjustFeature }

constructor TWebUIMovingPhotoAdjustFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIMovingPhotoAdjustPath);
end;

function TWebUIMovingPhotoAdjustFeature.AcceptRequest(
  RequestObject: TJSONObject; out Job: TWebUIOutputJob; out Status: integer;
  out ErrorCode, ErrorText: string; out Details: TJSONObject): boolean;
var
  Settings, Moving: TJSONObject;
begin
  Job := nil;
  Details := nil;
  Moving := nil;
  Settings := TJSONObject.Create;
  try
    if not CheckMovingFields(RequestObject, Settings, Status, ErrorCode,
      ErrorText) or not FindStoredDepthResult(RequestObject, FStore,
      csWebUIMovingPhotoKind, 'Use the original image again.', Moving, Status,
      ErrorCode, ErrorText) then Exit(false);
    Job := TWebUIMovingPhotoAdjustJob.Create(FStore, Moving, Settings,
      Handler.Options.TestStepDelayMs);
    Settings := nil;
    Result := true;
  finally
    Moving.Free;
    Settings.Free;
  end;
end;

end.
