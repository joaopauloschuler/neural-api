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
// The HTTP thread checks the request and takes the upload; a TWebUIDetectJob
// (a TWebUIGenerateJob of kind "detect") loads the catalogue entry of task
// "detect" (family "rt_detr") into a kept TWebUIRtDetrDetector when needed and
// writes a PNG of the picture with a labelled box around each object found; the
// objects are also "detections" of the output's "info". The input stays beside
// it (<id>.input.png, "input_url"); the upload is deleted when the job ends.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralpretrained,
  uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

const
  csWebUIDetectPath = '/api/detect';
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

implementation

uses
  Math, neuralimageresize;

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
    if HasAlpha then
    begin
      // A box on a see-through part would not be visible.
      MergeColorAndResizedAlpha(Color, Alpha, Alpha);
      LayImageOverWhite(Alpha);
      Color.Copy(Alpha);
    end;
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
    'Find objects', 'Find Objects');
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

initialization
  RegisterWebUIEntryLimits(csWebUIRtDetrFamily, @UploadedImageEntryLimitsJSON);
end.
