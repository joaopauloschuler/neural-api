unit uwebuidetect;

(*
uwebuidetect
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

// uwebuidetect -- the Find Objects feature of WebUIServer:
//   POST /api/detect  {"upload": "<id>", "name"?, "model"?, "min_confidence"?}
//                  or {"output": {"kind": "image"|"upscale"|"cutout"|
//                      "colorize"|"blur"|"detect"|"erase", "id"}, "model"?,
//                      "min_confidence"?}
//   POST /api/detect/hide  {"id", "objects": [0, 3], "style"?}
// The HTTP thread checks the request and takes the upload; a TWebUIDetectJob
// (a TWebUIGenerateJob of kind "detect") loads the catalogue entry of task
// "detect" (family "rt_detr") into a kept TWebUIRtDetrDetector when needed and
// writes a PNG of the picture with a labelled box around each object found; the
// objects are also "detections" of the output's "info". The input stays beside
// it (<id>.input.png, "input_url"); the upload is deleted when the job ends.
// A TWebUIDetectHideJob covers chosen objects of a result in its stored input,
// into a new result: no model is loaded and the slot stays as it is.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralpretrained,
  uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

const
  csWebUIDetectPath = '/api/detect';
  csWebUIDetectHidePath = '/api/detect/hide';
  // The side of the square the net sees (RTDetrImageProcessor's size).
  csWebUIDetectNetSide = 640;
  // The files of a rt_detr entry (its one source).
  csWebUIRtDetrConfigFile = 'config.json';
  csWebUIRtDetrWeightsFile = 'model.safetensors';
  // "min_confidence" of a request, in percent.
  csWebUIDetectMinConfidence = 1;
  csWebUIDetectMaxConfidence = 99;
  csWebUIDetectDefaultConfidence = 50;
  // The most objects of one picture, the surest first.
  csWebUIDetectMaxObjects = 100;
  // "style" of a hide request: a black area (the default) or coarse pixels.
  csWebUIDetectSolidStyle = 'solid';
  csWebUIDetectPixelsStyle = 'pixels';

type
  // An object found, as whole pixels of the picture, inside it.
  TWebUIFoundObject = record
    ClassId: integer;
    ClassLabel: string;
    Score: TNeuralFloat;
    X, Y, Width, Height: integer;
  end;
  TWebUIFoundObjects = array of TWebUIFoundObject;

  // A loaded RT-DETR net of csWebUIDetectNetSide, for pictures of any size.
  TWebUIRtDetrDetector = class(TWebUIOpenCLSession)
  private
    FNet: TNNet;
    FConfig: TRtDetrConfig;
  public
    // Loads the RT-DETR files of Folder; raises when they are something else.
    constructor Create(const Folder: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    // The objects of Color (W, H, 3 of 0..255) with a score above MinScore,
    // best first.
    function FindObjects(Color: TNNetVolume;
      MinScore: TNeuralFloat): TWebUIFoundObjects;
  end;

  // A loaded Find Objects checkpoint: owns its detector.
  TWebUIRtDetrCheckpoint = specialize TWebUISessionCheckpoint<TWebUIRtDetrDetector>;

  // Marks the objects of the source picture in a PNG.
  TWebUIDetectJob = class(TWebUIImageSourceJob)
  protected
    function CreateSession(const Local: TWebUICheckpointLocal;
      const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // ASettings, which the job takes over, holds min_confidence.
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); override;
  end;

  // POST /api/detect. The catalogue and the stores are not owned.
  TWebUIDetectFeature = class(TWebUIImageSourceFeature)
  protected
    function CheckOwnFields(RequestObject: TJSONObject;
      Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

  // Covers objects of an earlier result in its stored input, without drawn
  // boxes; the new result is always opaque. Coded by Claude (AI).
  TWebUIDetectHideJob = class(TWebUIStoredInputJob)
  private
    FHidden: TJSONArray;     // owned: the chosen items of "detections"
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // Takes ASettings (its "style") and AHidden over.
    constructor Create(AStore: TWebUIOutputStore; Marked, ASettings: TJSONObject;
      AHidden: TJSONArray; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // POST /api/detect/hide. The store is not owned. Coded by Claude (AI).
  TWebUIDetectHideFeature = class(TWebUIOutputFeature)
  protected
    function AcceptRequest(RequestObject: TJSONObject; out Job: TWebUIOutputJob;
      out Status: integer; out ErrorCode, ErrorText: string;
      out Details: TJSONObject): boolean; override;
  public
    constructor Create(AStore: TWebUIOutputStore);
  end;

implementation

uses
  Math, neuralimageresize;

const
  csDetectTitlePrefix = 'Find Objects';

{ TWebUIRtDetrDetector }

constructor TWebUIRtDetrDetector.Create(const Folder: string;
  const OpenCL: TWebUIOpenCLChoice);
begin
  inherited Create(OpenCL);
  FNet := BuildRtDetrFromSafeTensors(Folder + csWebUIRtDetrWeightsFile,
    FConfig, {pTrainable=}false, Folder + csWebUIRtDetrConfigFile,
    csWebUIDetectNetSide, csWebUIDetectNetSide);
  FNet.ShareHostOutputsByLiveness := true;
  EnableOpenCLOn(FNet);
end;

destructor TWebUIRtDetrDetector.Destroy;
begin
  FNet.Free;
  inherited Destroy;
end;

// The pixels [First, First + Count) of a Size wide axis that the span from
// Low to High (0..1) covers: at least one, inside the picture.
procedure SpanToPixels(Low, High: TNeuralFloat; Size: integer;
  out First, Count: integer);
begin
  First := EnsureRange(Round(Low * Size), 0, Size - 1);
  Count := Max(1, EnsureRange(Round(High * Size), 0, Size) - First);
end;

function TWebUIRtDetrDetector.FindObjects(Color: TNNetVolume;
  MinScore: TNeuralFloat): TWebUIFoundObjects;
var
  NetInput, NetOutput: TNNetVolume;
  Detections: TDetrDetectionArray;
  ValuePos, MaxValuePos, ObjectPos, MaxObjectPos: integer;
begin
  Result := nil;
  NetInput := TNNetVolume.Create;
  try
    ResizeImagePIL(Color, NetInput, csWebUIDetectNetSide, csWebUIDetectNetSide,
      irfBilinear, true);
    NetInput.Mul(1 / 255);
    FNet.Compute(NetInput);
    NetOutput := FNet.GetLastLayer().Output;
    MaxValuePos := NetOutput.Size - 1;
    for ValuePos := 0 to MaxValuePos do
      if IsNan(NetOutput.FData[ValuePos]) or
        IsInfinite(NetOutput.FData[ValuePos]) then
        raise EWebUIOutputError.Create('the model gave numbers that are not' +
          ' finite');
    Detections := DecodeRtDetrDetections(NetOutput, FConfig.NumLabels, MinScore,
      csWebUIDetectMaxObjects);
  finally
    FNet.ReleaseHostOutputs();
    NetInput.Free;
  end;
  SetLength(Result, Length(Detections));
  MaxObjectPos := High(Detections);
  for ObjectPos := 0 to MaxObjectPos do
    with Detections[ObjectPos] do
    begin
      Result[ObjectPos].ClassId := ClassId;
      Result[ObjectPos].ClassLabel := FConfig.ClassNames[ClassId];
      if Result[ObjectPos].ClassLabel = '' then
        Result[ObjectPos].ClassLabel := 'class ' + IntToStr(ClassId);
      Result[ObjectPos].Score := Score;
      SpanToPixels(Cx - 0.5 * W, Cx + 0.5 * W, Color.SizeX,
        Result[ObjectPos].X, Result[ObjectPos].Width);
      SpanToPixels(Cy - 0.5 * H, Cy + 0.5 * H, Color.SizeY,
        Result[ObjectPos].Y, Result[ObjectPos].Height);
    end;
end;

// FoundObjects drawn on Color, the surest last (on top), a colour per class.
procedure DrawFoundObjects(Color: TNNetVolume;
  const FoundObjects: TWebUIFoundObjects);
var
  ObjectPos, PixelSize: integer;
begin
  PixelSize := Max(1, Min(Color.SizeX, Color.SizeY) div 240);
  for ObjectPos := High(FoundObjects) downto 0 do
    with FoundObjects[ObjectPos] do
      DrawLabelledBox(Color, X, Y, X + Width - 1, Y + Height - 1,
        Format('%s %d%%', [ClassLabel, Round(Score * 100)]), ClassId, PixelSize);
end;

// "detections" of the output's info.
function FoundObjectsJSON(const FoundObjects: TWebUIFoundObjects): TJSONArray;
var
  ObjectPos, MaxObjectPos: integer;
begin
  Result := TJSONArray.Create;
  MaxObjectPos := High(FoundObjects);
  for ObjectPos := 0 to MaxObjectPos do
    with FoundObjects[ObjectPos] do
      Result.Add(TJSONObject.Create(['label', ClassLabel,
        'score', Round(Score * 10000) / 10000, 'x', X, 'y', Y,
        'width', Width, 'height', Height]));
end;

// Color laid over white where Alpha (its scratch afterwards) is see-through:
// a box or a cover on a see-through part would not be visible.
procedure LayColorOverWhite(Color, Alpha: TNNetVolume; HasAlpha: boolean);
begin
  if not HasAlpha then exit;
  MergeColorAndResizedAlpha(Color, Alpha, Alpha);
  LayImageOverWhite(Alpha);
  Color.Copy(Alpha);
end;

// Stored items of "detections" as boxes of a Width x Height picture; raises
// EWebUIOutputError for a box outside it (the record can be edited by hand).
function ReadStoredBoxes(Stored: TJSONArray; Width,
  Height: integer): TWebUIFoundObjects;
var
  ObjectPos, MaxObjectPos: integer;
  Item: TJSONObject;

  function ReadNumber(const Name: string; Low, High: integer): integer;
  begin
    if (Item = nil) or not IsWebUINumberIn(Item.Find(Name), Low, High, true) then
      raise EWebUIOutputError.Create('The record of this result is damaged.' +
        ' Find the objects in the original image again.');
    Result := Round(Item.Find(Name).AsFloat);
  end;

begin
  Result := nil;
  SetLength(Result, Stored.Count);
  MaxObjectPos := High(Result);
  for ObjectPos := 0 to MaxObjectPos do
  begin
    Item := nil;
    if Stored[ObjectPos] is TJSONObject then Item := Stored.Objects[ObjectPos];
    Result[ObjectPos].X := ReadNumber('x', 0, Width - 1);
    Result[ObjectPos].Y := ReadNumber('y', 0, Height - 1);
    Result[ObjectPos].Width := ReadNumber('width', 1, Width - Result[ObjectPos].X);
    Result[ObjectPos].Height := ReadNumber('height', 1,
      Height - Result[ObjectPos].Y);
  end;
end;

// Covers each of Boxes, grown by 5% (at least 2 pixels) on every side, in Color
// (W, H, 3): black, or with IsPixelated in coarse pixels.
procedure HideObjects(Color: TNNetVolume; const Boxes: TWebUIFoundObjects;
  IsPixelated: boolean);
const
  csMaxCells = 6;
  // Smaller cells would leave a small object as it is.
  csMinCellSide = 4;
var
  Area: TNNetVolume;
  BoxPos, MaxBoxPos, Left, Top, AreaWidth, AreaHeight, CellSide, Row,
    MaxRow: integer;

  // A box side of the picture side Size, grown and clamped.
  procedure GrowSpan(Start, Count, Size: integer; out First, Grown: integer);
  var
    Margin: integer;
  begin
    Margin := Max(2, (Count + 19) div 20);
    First := Max(0, Start - Margin);
    Grown := Min(Size, Start + Count + Margin) - First;
  end;

begin
  Area := TNNetVolume.Create;
  try
    MaxBoxPos := High(Boxes);
    for BoxPos := 0 to MaxBoxPos do
    begin
      GrowSpan(Boxes[BoxPos].X, Boxes[BoxPos].Width, Color.SizeX, Left, AreaWidth);
      GrowSpan(Boxes[BoxPos].Y, Boxes[BoxPos].Height, Color.SizeY, Top, AreaHeight);
      if IsPixelated then
      begin
        Area.CopyCropping(Color, Left, Top, AreaWidth, AreaHeight);
        CellSide := Max(csMinCellSide,
          Ceil(Max(AreaWidth, AreaHeight) / csMaxCells));
        ResizeImagePIL(Area, Area, Max(1, AreaWidth div CellSide),
          Max(1, AreaHeight div CellSide), irfBox, true);
        ResizeImagePIL(Area, Area, AreaWidth, AreaHeight, irfNearest);
      end
      else
      begin
        Area.ReSize(AreaWidth, AreaHeight, Color.Depth);
        Area.Fill(0);
      end;
      MaxRow := AreaHeight - 1;
      for Row := 0 to MaxRow do
        Move(Area.FData[Area.GetRawPos(0, Row)],
          Color.FData[Color.GetRawPos(Left, Top + Row)],
          AreaWidth * Color.Depth * SizeOf(TNeuralFloat));
    end;
  finally
    Area.Free;
  end;
end;

{ TWebUIDetectJob }

constructor TWebUIDetectJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('detect', ATitle, TWebUIRtDetrCheckpoint, ACatalogue,
    ASlot, AStore, AEntry, ASettings, AStepDelayMs);
  FDoingText := 'finding objects';
  FSmallerText := 'Choose a smaller image.';
end;

function TWebUIDetectJob.CreateSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := TWebUIRtDetrDetector.Create(IncludeTrailingPathDelimiter(
    Local.SourceDirs[0]), OpenCL);
end;

procedure TWebUIDetectJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Detector: TWebUIRtDetrDetector;
  Color, Alpha: TNNetVolume;
  HasAlpha: boolean;
  FoundObjects: TWebUIFoundObjects;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  Detector := (Loaded as TWebUIRtDetrCheckpoint).Session;
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  try
    ReadSplitImageSource(Color, Alpha, HasAlpha);
    LayColorOverWhite(Color, Alpha, HasAlpha);
    // One pass of the net: no parts to count, so no fraction until it ends.
    AddPhase('Finding objects');
    RestartGeneratingClock();
    ReportStep(-1, 0, 1, 'Finding objects');
    FoundObjects := Detector.FindObjects(Color, Settings.Get('min_confidence',
      csWebUIDetectDefaultConfidence) / 100);
    AddPhase('Saving the image');
    ReportProgress(1, 1, 1, 'Saving the image');
    DrawFoundObjects(Color, FoundObjects);
    SaveSplitImage(Color, nil, {HasAlpha=}false, FileName, Info);
    Info.Add('detections', FoundObjectsJSON(FoundObjects));
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIDetectJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The objects could not be found (' + Reason + '). Choose' +
    ' another image and try again.';
end;

{ TWebUIDetectFeature }

constructor TWebUIDetectFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, AUploads, TWebUIDetectJob,
    csWebUIDetectPath, 'detect', 'object detection model', 'search',
    'Find objects', csDetectTitlePrefix);
end;

function TWebUIDetectFeature.CheckOwnFields(RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  ConfidenceNode: TJSONData;
  MinConfidence: integer;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  MinConfidence := csWebUIDetectDefaultConfidence;
  ConfidenceNode := FindRequestValue(RequestObject, 'min_confidence');
  if ConfidenceNode <> nil then
  begin
    if not IsWebUINumberIn(ConfidenceNode, csWebUIDetectMinConfidence,
      csWebUIDetectMaxConfidence, true) then
      Exit(WebUIRefuse(400, 'min_confidence_invalid', Format(
        '"min_confidence" must be a whole number from %d to %d.',
        [csWebUIDetectMinConfidence, csWebUIDetectMaxConfidence]), Status,
        ErrorCode, ErrorText));
    MinConfidence := Round(ConfidenceNode.AsFloat);
  end;
  Settings.Add('min_confidence', MinConfidence);
  Result := true;
end;

{ TWebUIDetectHideJob }

constructor TWebUIDetectHideJob.Create(AStore: TWebUIOutputStore; Marked,
  ASettings: TJSONObject; AHidden: TJSONArray; AStepDelayMs: integer);
begin
  FHidden := AHidden;
  inherited Create('detect', csDetectTitlePrefix, AStore, Marked, ASettings,
    AStepDelayMs);
  FDoingText := 'hiding the objects';
  FSmallerText := 'Choose a smaller image.';
end;

destructor TWebUIDetectHideJob.Destroy;
begin
  FHidden.Free;
  inherited Destroy;
end;

procedure TWebUIDetectHideJob.WriteOutput(const FileName: string;
  Info: TJSONObject);
var
  Color, Alpha: TNNetVolume;
  HasAlpha: boolean;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  try
    ReadStoredInput(Color, Alpha, HasAlpha);
    LayColorOverWhite(Color, Alpha, HasAlpha);
    AddPhase('Hiding the objects');
    ReportStep(-1, 0, 1, 'Hiding the objects');
    HideObjects(Color, ReadStoredBoxes(FHidden, Color.SizeX, Color.SizeY),
      Settings.Get('style', '') = csWebUIDetectPixelsStyle);
    AddPhase('Saving the image');
    ReportProgress(1, 1, 1, 'Saving the image');
    SaveSplitImage(Color, nil, {HasAlpha=}false, FileName, Info);
    Info.Add('hidden', FHidden.Clone());
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIDetectHideJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The objects could not be hidden (' + Reason + '). Find the' +
    ' objects in the original image again.';
end;

{ TWebUIDetectHideFeature }

constructor TWebUIDetectHideFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIDetectHidePath);
end;

// Copies of the items of Detections at the positions of Node (whole numbers,
// 1 to csWebUIDetectMaxObjects of them, no repeats); nil when Node is not that.
function ChosenDetections(Node: TJSONData; Detections: TJSONArray): TJSONArray;
var
  Positions: TJSONArray;
  IsChosen: array of boolean;
  ChosenPos, MaxChosenPos, DetectionPos: integer;
begin
  Result := nil;
  if not (Node is TJSONArray) then exit;
  Positions := TJSONArray(Node);
  if (Positions.Count < 1) or (Positions.Count > csWebUIDetectMaxObjects) then
    exit;
  IsChosen := nil;
  SetLength(IsChosen, Detections.Count);
  Result := TJSONArray.Create;
  MaxChosenPos := Positions.Count - 1;
  for ChosenPos := 0 to MaxChosenPos do
  begin
    DetectionPos := -1;
    if IsWebUINumberIn(Positions[ChosenPos], 0, Detections.Count - 1, true) then
      DetectionPos := Round(Positions[ChosenPos].AsFloat);
    if (DetectionPos < 0) or IsChosen[DetectionPos] then
    begin
      FreeAndNil(Result);
      exit;
    end;
    IsChosen[DetectionPos] := true;
    Result.Add(Detections[DetectionPos].Clone());
  end;
end;

function TWebUIDetectHideFeature.AcceptRequest(RequestObject: TJSONObject;
  out Job: TWebUIOutputJob; out Status: integer; out ErrorCode,
  ErrorText: string; out Details: TJSONObject): boolean;
var
  IdNode, StyleNode: TJSONData;
  Style: string;
  Marked, Info: TJSONObject;
  Detections, Hidden: TJSONArray;
begin
  Job := nil;
  Details := nil;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Style := csWebUIDetectSolidStyle;
  StyleNode := FindRequestValue(RequestObject, 'style');
  if StyleNode <> nil then
  begin
    Style := '';
    if StyleNode is TJSONString then Style := StyleNode.AsString;
    if (Style <> csWebUIDetectSolidStyle) and
      (Style <> csWebUIDetectPixelsStyle) then
      Exit(WebUIRefuse(400, 'style_invalid', '"style" must be "solid" or' +
        ' "pixels".', Status, ErrorCode, ErrorText));
  end;
  Marked := nil;
  IdNode := FindRequestValue(RequestObject, 'id');
  if IdNode is TJSONString then
    Marked := FStore.ItemJSON('detect', IdNode.AsString);
  if Marked = nil then Exit(RefuseUnknownOutput(Status, ErrorCode, ErrorText));
  try
    Detections := nil;
    Info := Marked.Get('info', TJSONObject(nil));
    if Info <> nil then Detections := Info.Get('detections', TJSONArray(nil));
    if (Marked.Find('input_url') = nil) or (Detections = nil) or
      (Detections.Count = 0) then
      Exit(WebUIRefuse(409, 'input_missing', 'This result has no original' +
        ' image with objects to hide. Find the objects in the original image' +
        ' again.', Status, ErrorCode, ErrorText));
    Hidden := ChosenDetections(FindRequestValue(RequestObject, 'objects'),
      Detections);
    if Hidden = nil then
      Exit(WebUIRefuse(400, 'objects_invalid', Format('"objects" must hold 1' +
        ' to %d different positions in "detections" of this result.',
        [csWebUIDetectMaxObjects]), Status, ErrorCode, ErrorText));
    Job := TWebUIDetectHideJob.Create(FStore, Marked,
      TJSONObject.Create(['style', Style]), Hidden,
      Handler.Options.TestStepDelayMs);
    Result := true;
  finally
    Marked.Free;
  end;
end;

initialization
  RegisterWebUIEntryLimits(csWebUIRtDetrFamily, @UploadedImageEntryLimitsJSON);
end.
