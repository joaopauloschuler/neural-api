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
//   POST /api/detect  {"upload": "<id>", "name"?, "model"?, "min_confidence"?,
//                      "words"?}
//                  or {"output": {"kind": "image"|"upscale"|"cutout"|
//                      "colorize"|"blur"|"detect"|"erase", "id"}, "model"?,
//                      "min_confidence"?, "words"?}
//   POST /api/detect/hide  {"id", "objects": [0, 3], "style"?}
// The HTTP thread checks the request and takes the upload; a TWebUIDetectJob
// (a TWebUIGenerateJob of kind "detect") loads the catalogue entry of task
// "detect" into a kept TWebUIObjectDetector of its family when needed and
// writes a PNG of the picture with a labelled box around each object found; the
// objects are also "detections" of the output's "info". The input stays beside
// it (<id>.input.png, "input_url"); the upload is deleted when the job ends.
//   "rt_detr"  TWebUIRtDetrDetector: RT-DETR, the classes it was trained on;
//   "owlvit"   TWebUIOwlViTDetector: OWL-ViT (examples/OpenVocabDetection),
//              what the request's "words" (this family only) name;
//   "retinaface"  TWebUIRetinaFaceDetector: RetinaFace, faces.
// A TWebUIDetectHideJob covers chosen objects of a result in its stored input,
// into a new result: no model is loaded and the slot stays as it is.
// uwebuivideo hides the faces of a video with FacesToCover and HideAreas.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralpretrained,
  neuralhftokenizer, uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

const
  csWebUIDetectPath = '/api/detect';
  csWebUIDetectHidePath = '/api/detect/hide';
  // The side of the square the net sees (RTDetrImageProcessor's size).
  csWebUIDetectNetSide = 640;
  // The files of a rt_detr entry (its one source).
  csWebUIRtDetrConfigFile = 'config.json';
  csWebUIRtDetrWeightsFile = 'model.safetensors';
  // The file of a retinaface entry (its one source).
  csWebUIRetinaFaceWeightsFile = 'detection_mobilenet0.25_Final.pth';
  // The sides of RetinaFace's two squares: the first finds the largest faces,
  // the second small ones in a picture that is larger than the first.
  csWebUIRetinaFaceSmallSide = 640;
  csWebUIRetinaFaceLargeSide = 1280;
  // The large square can find only a part of a face with a side over this many of
  // its pixels, so the small square's box of the same face replaces that box.
  csWebUIRetinaFaceWholeFaceLimit = 256;
  // Of two face boxes that overlap more (IoU), the surer stays (facexlib's value).
  csWebUIRetinaFaceOverlapLimit = 0.4;
  csWebUIFaceLabel = 'face';
  // "min_confidence" of a request, in percent.
  csWebUIDetectMinConfidence = 1;
  csWebUIDetectMaxConfidence = 99;
  // The default of RT-DETR and RetinaFace; OWL-ViT's scores are much lower.
  csWebUIDetectDefaultConfidence = 50;
  csWebUIOwlViTDefaultConfidence = 10;
  // "min_confidence" of an entry's "limits": the steps of the page's slider.
  csWebUIDetectSliderStep = 5;
  csWebUIDetectSliderMax = 90;
  csWebUIDetectSliderMin = 10;
  csWebUIOwlViTSliderMin = 5;
  // The most names in the "words" of a request.
  csWebUIDetectMaxNames = 10;
  // OWL-ViT finds a named thing more surely as a caption than as a bare word.
  csWebUIOwlViTCaptionStart = 'a photo of a ';
  // Of two OWL-ViT boxes of one name that overlap more (IoU), the surer stays.
  csWebUIOwlViTOverlapLimit = 0.3;
  // The most objects of one picture, the surest first; RetinaFace has its own.
  csWebUIDetectMaxObjects = 100;
  csWebUIDetectMaxFaces = 1000;
  // How far a hidden object of a picture is covered beyond its box, a side.
  csWebUIHideMarginPercent = 5;
  // The same for a face of a video, whose box can lag behind the face, and the
  // most that is added where a frame has no face near one of a nearby frame.
  csWebUIVideoFaceMarginPercent = 15;
  csWebUIVideoFaceGapMarginPercent = 75;
  // Boxes of nearby frames that overlap more (IoU) follow one moving face.
  csWebUIVideoFaceSameLimit = 0.3;
  // The overlap limit (IoU) when faces are hidden: a box above it reaches at most
  // 1 / 0.87 - 1 = 15% beyond the surer one, so csWebUIVideoFaceMarginPercent covers it.
  csWebUIRetinaFaceHideOverlapLimit = 0.87;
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
  // One item per frame of a video.
  TWebUIFramesObjects = array of TWebUIFoundObjects;

  // A loaded model that finds objects in pictures of any size.
  TWebUIObjectDetector = class(TWebUIOpenCLSession)
  public
    // True: the last FindObjects found more objects than it gave.
    HasMoreObjects: boolean;
    // True: RetinaFace also gives the faces that overlap a surer one or lie partly
    // outside the picture, several boxes for one face, and any number of them.
    IsForHiding: boolean;
    // What the next FindObjects looks for (an IsWebUIWordsEntry; this class
    // knows its classes and does nothing); may raise EWebUIOutputError.
    procedure SetWords(const Words: string); virtual;
    // The objects of Color (W, H, 3 of 0..255) with at least the score MinScore,
    // best first, up to the family's limit unless IsForHiding; sets HasMoreObjects.
    function FindObjects(Color: TNNetVolume;
      MinScore: TNeuralFloat): TWebUIFoundObjects; virtual; abstract;
  end;

  // A loaded RT-DETR net of csWebUIDetectNetSide.
  TWebUIRtDetrDetector = class(TWebUIObjectDetector)
  private
    FNet: TNNet;
    FConfig: TRtDetrConfig;
  public
    // Loads the RT-DETR files of Folder; raises when they are something else.
    constructor Create(const Folder: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    function FindObjects(Color: TNNetVolume;
      MinScore: TNeuralFloat): TWebUIFoundObjects; override;
  end;

  // The two OWL-ViT nets and their tokenizer. The small text net always runs on
  // the CPU, because OwlViTQueryEmbedding reads its output in RAM.
  TWebUIOwlViTDetector = class(TWebUIObjectDetector)
  private
    FConfig: TOwlViTConfig;
    FProcessor: TClipImageProcessorConfig;
    FTokenizer: TNeuralHFTokenizer;
    FTextNet, FVisionNet: TNNet;
    FNames: TStringArray;
    FQueryEmbeds: TNNetVolume;    // (names, 1, ProjectionDim) of FNames
  public
    // Reads the model.safetensors, config.json, vocab.json, merges.txt and
    // preprocessor_config.json of Folder; raises when one is not OWL-ViT's.
    constructor Create(const Folder: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    // Words: names separated by commas; raises EWebUIOutputError with a sentence
    // when one has more tokens than the model reads.
    procedure SetWords(const Words: string); override;
    function FindObjects(Color: TNNetVolume;
      MinScore: TNeuralFloat): TWebUIFoundObjects; override;
  end;

  // RetinaFace at csWebUIRetinaFaceSmallSide and, from the first picture that
  // needs it, also at csWebUIRetinaFaceLargeSide. Coded by Claude (AI).
  TWebUIRetinaFaceDetector = class(TWebUIObjectDetector)
  private
    FWeightsFile: string;
    FSmallNet, FLargeNet: TNNet;   // FLargeNet: nil until it is needed
    FSmallConfig, FLargeConfig: TRetinaFaceConfig;
    procedure BuildNet(Side: integer; out Net: TNNet;
      out Config: TRetinaFaceConfig);
    function OverlapLimit(): TNeuralFloat;
    // Adds the faces Net finds in Color, fitted into its square, to Faces.
    // FLargeNet never enlarges Color, nor (unless IsForHiding) adds a large box
    // mostly in one of Faces.
    procedure AddFaces(Color: TNNetVolume; Net: TNNet;
      const Config: TRetinaFaceConfig; MinScore: TNeuralFloat;
      var Faces: TDetrDetectionArray);
  public
    // Loads the RetinaFace file of Folder; raises when it is something else.
    constructor Create(const Folder: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    function FindObjects(Color: TNNetVolume;
      MinScore: TNeuralFloat): TWebUIFoundObjects; override;
  end;

  // A loaded Find Objects checkpoint of any family: owns its detector.
  TWebUIDetectCheckpoint = specialize TWebUISessionCheckpoint<TWebUIObjectDetector>;

  // Marks the objects of the source picture in a PNG.
  TWebUIDetectJob = class(TWebUIImageSourceJob)
  protected
    function CreateSession(const Local: TWebUICheckpointLocal;
      const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // ASettings, which the job takes over, holds min_confidence and words.
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); override;
  end;

  // POST /api/detect. The catalogue and the stores are not owned.
  TWebUIDetectFeature = class(TWebUIImageSourceFeature)
  protected
    // "min_confidence", and "words", which an IsWebUIWordsEntry needs.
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
    FHasMoreDetections: boolean;
  protected
    procedure WriteOutput(const FileName: string; Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    // Takes ASettings (its "style") and AHidden over. AHasMoreDetections: the
    // model found more objects than Marked lists.
    constructor Create(AStore: TWebUIOutputStore; Marked, ASettings: TJSONObject;
      AHidden: TJSONArray; AHasMoreDetections: boolean; AStepDelayMs: integer);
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

// The names in Words, which commas separate: trimmed, without empty ones and
// repeats (letter case aside).
function SplitObjectNames(const Words: string): TStringArray;
// "limits" of a detect entry: the picture limits, "video" (IsWebUIVideoEntry)
// and "min_confidence" ({"min", "max", "step", "default"}, in percent).
function DetectLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// The detector of Local's family with its files loaded.
function CreateDetectorSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIObjectDetector;
// "style" of a hide request (absent: csWebUIDetectSolidStyle) into Style; false
// with the refusal for another value.
function CheckHideStyle(RequestObject: TJSONObject; out Style: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
// Box grown by Percent of its sides (at least 2 pixels) on every side, inside a
// Width x Height picture.
function GrownBox(const Box: TWebUIFoundObject; Percent, Width,
  Height: integer): TWebUIFoundObject;
// Covers Areas, which lie inside Color (W, H, 3): black, or with IsPixelated in
// coarse pixels.
procedure HideAreas(Color: TNNetVolume; const Areas: TWebUIFoundObjects;
  IsPixelated: boolean);
// Faces, surest first, where a box inside the area that covers an earlier one is
// joined to that one: few boxes, whose areas still hold every box of Faces.
function JoinedFaces(const Faces: TWebUIFoundObjects; Width,
  Height: integer): TWebUIFoundObjects;
// The number of Faces, surest first, without boxes that are mostly a counted one.
function DistinctFaceCount(const Faces: TWebUIFoundObjects): integer;
// The areas to cover in frame FramePos of a Width x Height video: every face of
// FramesFaces from WindowFrames before it to WindowFrames after it lies in one.
function FacesToCover(const FramesFaces: TWebUIFramesObjects; FramePos,
  WindowFrames, Width, Height: integer): TWebUIFoundObjects;

implementation

uses
  Math, neuralimageresize;

const
  csDetectTitlePrefix = 'Find Objects';

function SplitObjectNames(const Words: string): TStringArray;
var
  Part, ObjectName, KnownName: string;
  IsKnown: boolean;
begin
  Result := nil;
  for Part in Words.Split(',') do
  begin
    ObjectName := Trim(Part);
    IsKnown := ObjectName = '';
    for KnownName in Result do
      IsKnown := IsKnown or SameText(KnownName, ObjectName);
    if IsKnown then continue;
    SetLength(Result, Length(Result) + 1);
    Result[High(Result)] := ObjectName;
  end;
end;

// The percentage of a request of Entry without "min_confidence".
function DefaultConfidence(Entry: TWebUICheckpointEntry): integer;
begin
  if Entry.Family = csWebUIOwlViTFamily then
    Result := csWebUIOwlViTDefaultConfidence
  else Result := csWebUIDetectDefaultConfidence;
end;

function DetectLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
var
  SliderMin: integer;
begin
  SliderMin := csWebUIDetectSliderMin;
  if Entry.Family = csWebUIOwlViTFamily then SliderMin := csWebUIOwlViTSliderMin;
  Result := UploadedImageLimitsJSON();
  if IsWebUIVideoEntry(Entry) then
    Result.Add('video', UploadedVideoLimitsJSON());
  Result.Add('min_confidence', TJSONObject.Create(['min', SliderMin, 'max',
    csWebUIDetectSliderMax, 'step', csWebUIDetectSliderStep, 'default',
    DefaultConfidence(Entry)]));
end;

// Raises EWebUIOutputError when Output holds a NaN or an infinity.
procedure CheckFiniteOutput(Output: TNNetVolume);
var
  ValuePos, MaxValuePos: integer;
begin
  MaxValuePos := Output.Size - 1;
  for ValuePos := 0 to MaxValuePos do
    if IsNan(Output.FData[ValuePos]) or IsInfinite(Output.FData[ValuePos]) then
      raise EWebUIOutputError.Create('the model gave numbers that are not' +
        ' finite');
end;

{ TWebUIObjectDetector }

procedure TWebUIObjectDetector.SetWords(const Words: string);
begin
end;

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

// Sets the box of FoundObject in a Width x Height picture from its centre and
// size as parts (0..1) of the picture's sides.
procedure SetPixelBox(var FoundObject: TWebUIFoundObject; Cx, Cy, W,
  H: TNeuralFloat; Width, Height: integer);
begin
  SpanToPixels(Cx - 0.5 * W, Cx + 0.5 * W, Width, FoundObject.X,
    FoundObject.Width);
  SpanToPixels(Cy - 0.5 * H, Cy + 0.5 * H, Height, FoundObject.Y,
    FoundObject.Height);
end;

// Detections without the ones a surer one of the same class overlaps by more than
// OverlapLimit, best first, at most MaxObjects (0: all; HasMore: some were left
// out), named by Labels, in a Width x Height picture.
function ObjectsWithoutOverlaps(const Detections: TDetrDetectionArray;
  OverlapLimit: TNeuralFloat; const Labels: TStringArray; Width, Height,
  MaxObjects: integer; out HasMore: boolean): TWebUIFoundObjects;
var
  Left, Top, Right, Bottom, Scores: array of TNeuralFloat;
  ClassIds: array of integer;
  KeptPositions: TNeuralIntegerArray;
  DetectionPos, MaxDetectionPos, ObjectPos, MaxObjectPos: integer;
begin
  Result := nil;
  Left := nil;
  Top := nil;
  Right := nil;
  Bottom := nil;
  Scores := nil;
  ClassIds := nil;
  SetLength(Left, Length(Detections));
  SetLength(Top, Length(Detections));
  SetLength(Right, Length(Detections));
  SetLength(Bottom, Length(Detections));
  SetLength(Scores, Length(Detections));
  SetLength(ClassIds, Length(Detections));
  MaxDetectionPos := High(Detections);
  for DetectionPos := 0 to MaxDetectionPos do
    with Detections[DetectionPos] do
    begin
      Left[DetectionPos] := Cx - 0.5 * W;
      Right[DetectionPos] := Cx + 0.5 * W;
      Top[DetectionPos] := Cy - 0.5 * H;
      Bottom[DetectionPos] := Cy + 0.5 * H;
      Scores[DetectionPos] := Score;
      ClassIds[DetectionPos] := ClassId;
    end;
  KeptPositions := NeuralGreedyNMS(Left, Top, Right, Bottom, Scores,
    ClassIds, Length(Detections), OverlapLimit);
  SetLength(Result, Length(KeptPositions));
  HasMore := (MaxObjects > 0) and (Length(Result) > MaxObjects);
  if HasMore then SetLength(Result, MaxObjects);
  MaxObjectPos := High(Result);
  for ObjectPos := 0 to MaxObjectPos do
    with Detections[KeptPositions[ObjectPos]] do
    begin
      Result[ObjectPos].ClassId := ClassId;
      Result[ObjectPos].ClassLabel := Labels[ClassId];
      Result[ObjectPos].Score := Score;
      SetPixelBox(Result[ObjectPos], Cx, Cy, W, H, Width, Height);
    end;
end;

function TWebUIRtDetrDetector.FindObjects(Color: TNNetVolume;
  MinScore: TNeuralFloat): TWebUIFoundObjects;
var
  NetInput: TNNetVolume;
  Detections: TDetrDetectionArray;
  ObjectPos, MaxObjectPos: integer;
begin
  Result := nil;
  NetInput := TNNetVolume.Create;
  try
    ResizeImagePIL(Color, NetInput, csWebUIDetectNetSide, csWebUIDetectNetSide,
      irfBilinear, true);
    NetInput.Mul(1 / 255);
    FNet.Compute(NetInput);
    CheckFiniteOutput(FNet.GetLastLayer().Output);
    Detections := DecodeRtDetrDetections(FNet.GetLastLayer().Output,
      FConfig.NumLabels, MinScore, csWebUIDetectMaxObjects + 1);
  finally
    FNet.ReleaseHostOutputs();
    NetInput.Free;
  end;
  HasMoreObjects := Length(Detections) > csWebUIDetectMaxObjects;
  if HasMoreObjects then SetLength(Detections, csWebUIDetectMaxObjects);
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
      SetPixelBox(Result[ObjectPos], Cx, Cy, W, H, Color.SizeX, Color.SizeY);
    end;
end;

{ TWebUIOwlViTDetector }

constructor TWebUIOwlViTDetector.Create(const Folder: string;
  const OpenCL: TWebUIOpenCLChoice);
begin
  inherited Create(OpenCL);
  FQueryEmbeds := TNNetVolume.Create;
  FTokenizer := TNeuralHFTokenizer.Create;
  FConfig := ReadOwlViTConfigFromJSONFile(Folder + 'config.json');
  // OWLv2 has other tensor names and pads a picture instead of stretching it.
  if FConfig.ModelType <> csWebUIOwlViTFamily then
    raise Exception.Create('it is a model of the type "' + FConfig.ModelType +
      '", and Find Objects can only use "' + csWebUIOwlViTFamily + '"');
  FProcessor := ReadClipImageProcessorConfig(Folder +
    'preprocessor_config.json');
  RequireStretchingProcessor(FProcessor, FConfig.ImageSize);
  FTokenizer.LoadCLIPVocabAndMerges(Folder + 'vocab.json', Folder +
    'merges.txt');
  // The text net has the config's full length: SetWords fills up to it.
  BuildOwlViTFromSafeTensorsWithConfig(Folder + 'model.safetensors', FConfig,
    FTextNet, FVisionNet, {TextSeqLen=}0, {pTrainable=}false);
  FVisionNet.ShareHostOutputsByLiveness := true;
  EnableOpenCLOn(FVisionNet);
end;

destructor TWebUIOwlViTDetector.Destroy;
begin
  FVisionNet.Free;
  FTextNet.Free;
  FTokenizer.Free;
  FQueryEmbeds.Free;
  inherited Destroy;
end;

procedure TWebUIOwlViTDetector.SetWords(const Words: string);
var
  TokenIds, QueryEmbed: TNNetVolume;
  NamePos, MaxNamePos: integer;
begin
  FNames := SplitObjectNames(Words);
  MaxNamePos := High(FNames);
  FQueryEmbeds.ReSize(Length(FNames), 1, FConfig.ProjectionDim);
  TokenIds := TNNetVolume.Create;
  QueryEmbed := TNNetVolume.Create;
  try
    for NamePos := 0 to MaxNamePos do
    begin
      if not EncodeRequestWords(FTokenizer, csWebUIOwlViTCaptionStart +
        FNames[NamePos], TokenIds, FConfig.TextMaxPositions) then
        raise EWebUIOutputError.Create('"' + FNames[NamePos] + '" has too many' +
          ' words for this model. Use fewer words.');
      FTextNet.Compute(TokenIds);
      OwlViTQueryEmbedding(FTextNet, TokenIds, QueryEmbed);
      Move(QueryEmbed.FData[0], FQueryEmbeds.FData[FQueryEmbeds.GetRawPos(
        NamePos, 0)], FConfig.ProjectionDim * SizeOf(TNeuralFloat));
    end;
  finally
    QueryEmbed.Free;
    TokenIds.Free;
  end;
  CheckFiniteOutput(FQueryEmbeds);
end;

function TWebUIOwlViTDetector.FindObjects(Color: TNNetVolume;
  MinScore: TNeuralFloat): TWebUIFoundObjects;
var
  NetInput: TNNetVolume;
  Detections: TOwlViTDetectionArray;
  Boxes: TDetrDetectionArray;
  DetectionPos, MaxDetectionPos: integer;
begin
  Result := nil;
  NetInput := TNNetVolume.Create;
  try
    ClipPreprocessImage(Color, NetInput, FProcessor);
    FVisionNet.Compute(NetInput);
    CheckFiniteOutput(FVisionNet.GetLastLayer().Output);
    Detections := DecodeOwlViTDetections(FVisionNet.GetLastLayer().Output,
      FQueryEmbeds, FConfig.ProjectionDim, FConfig.GridH, FConfig.GridW,
      MinScore);
  finally
    FVisionNet.ReleaseHostOutputs();
    NetInput.Free;
  end;
  Boxes := nil;
  SetLength(Boxes, Length(Detections));
  MaxDetectionPos := High(Detections);
  for DetectionPos := 0 to MaxDetectionPos do
  begin
    Boxes[DetectionPos].ClassId := Detections[DetectionPos].QueryIndex;
    Boxes[DetectionPos].Score := Detections[DetectionPos].Score;
    Boxes[DetectionPos].Cx := Detections[DetectionPos].Cx;
    Boxes[DetectionPos].Cy := Detections[DetectionPos].Cy;
    Boxes[DetectionPos].W := Detections[DetectionPos].W;
    Boxes[DetectionPos].H := Detections[DetectionPos].H;
  end;
  Result := ObjectsWithoutOverlaps(Boxes, csWebUIOwlViTOverlapLimit, FNames,
    Color.SizeX, Color.SizeY, csWebUIDetectMaxObjects, HasMoreObjects);
end;

{ TWebUIRetinaFaceDetector }

constructor TWebUIRetinaFaceDetector.Create(const Folder: string;
  const OpenCL: TWebUIOpenCLChoice);
begin
  inherited Create(OpenCL);
  FWeightsFile := Folder + csWebUIRetinaFaceWeightsFile;
  BuildNet(csWebUIRetinaFaceSmallSide, FSmallNet, FSmallConfig);
  EnableOpenCLOn(FSmallNet);
end;

destructor TWebUIRetinaFaceDetector.Destroy;
begin
  FLargeNet.Free;
  FSmallNet.Free;
  inherited Destroy;
end;

procedure TWebUIRetinaFaceDetector.BuildNet(Side: integer; out Net: TNNet;
  out Config: TRetinaFaceConfig);
begin
  Net := nil;
  Net := BuildRetinaFaceFromSafeTensors(FWeightsFile, Side, Side, Config,
    {pTrainable=}false);
  Net.ShareHostOutputsByLiveness := true;
end;

// True when more than half of Part lies in one of the first Count of Faces.
function LiesMostlyInFace(const Part: TDetrDetection;
  const Faces: TDetrDetectionArray; Count: integer): boolean;
var
  FacePos, MaxFacePos: integer;
  SharedWidth, SharedHeight: TNeuralFloat;
begin
  Result := false;
  MaxFacePos := Count - 1;
  for FacePos := 0 to MaxFacePos do
    with Faces[FacePos] do
    begin
      SharedWidth := Min(Cx + 0.5 * W, Part.Cx + 0.5 * Part.W) -
        Max(Cx - 0.5 * W, Part.Cx - 0.5 * Part.W);
      SharedHeight := Min(Cy + 0.5 * H, Part.Cy + 0.5 * Part.H) -
        Max(Cy - 0.5 * H, Part.Cy - 0.5 * Part.H);
      if (SharedWidth > 0) and (SharedHeight > 0) and
        (SharedWidth * SharedHeight > 0.5 * Part.W * Part.H) then Exit(true);
    end;
end;

function TWebUIRetinaFaceDetector.OverlapLimit(): TNeuralFloat;
begin
  if IsForHiding then Result := csWebUIRetinaFaceHideOverlapLimit
  else Result := csWebUIRetinaFaceOverlapLimit;
end;

// True when a part of Face lies in the picture.
function IsPartlyInPicture(const Face: TDetrDetection): boolean;
begin
  Result := (Face.Cx + 0.5 * Face.W > 0) and (Face.Cx - 0.5 * Face.W < 1) and
    (Face.Cy + 0.5 * Face.H > 0) and (Face.Cy - 0.5 * Face.H < 1);
end;

procedure TWebUIRetinaFaceDetector.AddFaces(Color: TNNetVolume; Net: TNNet;
  const Config: TRetinaFaceConfig; MinScore: TNeuralFloat;
  var Faces: TDetrDetectionArray);
const
  // RetinaFacePrepareInput makes this colour 0.
  csPaddingColour: array[0..2] of TNeuralFloat = (123, 117, 104);
var
  Fitted, Square, NetInput: TNNetVolume;
  Found: TRetinaFaceDetectionArray;
  Face: TDetrDetection;
  Scale: TNeuralFloat;
  FittedWidth, FittedHeight, ValuePos, MaxValuePos, Row, MaxRow, FacePos,
    MaxFacePos, EarlierFaceCount, FaceCount: integer;
begin
  Fitted := TNNetVolume.Create;
  Square := TNNetVolume.Create;
  NetInput := TNNetVolume.Create;
  try
    Scale := Config.ImageWidth / Max(Color.SizeX, Color.SizeY);
    if Net = FLargeNet then Scale := Min(1, Scale);
    FittedWidth := EnsureRange(Round(Color.SizeX * Scale), 1, Config.ImageWidth);
    FittedHeight := EnsureRange(Round(Color.SizeY * Scale), 1,
      Config.ImageHeight);
    ResizeImagePIL(Color, Fitted, FittedWidth, FittedHeight, irfBilinear, true);
    Square.ReSize(Config.ImageWidth, Config.ImageHeight, 3);
    MaxValuePos := Square.Size - 1;
    for ValuePos := 0 to MaxValuePos do
      Square.FData[ValuePos] := csPaddingColour[ValuePos mod 3];
    MaxRow := FittedHeight - 1;
    for Row := 0 to MaxRow do
      Move(Fitted.FData[Fitted.GetRawPos(0, Row)],
        Square.FData[Square.GetRawPos(0, Row)],
        FittedWidth * 3 * SizeOf(TNeuralFloat));
    RetinaFacePrepareInput(Square, Config, NetInput);
    Net.Compute(NetInput);
    CheckFiniteOutput(Net.GetLastLayer().Output);
    Found := DecodeRetinaFaceDetections(Net.GetLastLayer().Output, Config,
      MinScore, OverlapLimit(), {MaxFaces=}0,
      FittedWidth / Color.SizeX, FittedHeight / Color.SizeY);
  finally
    Net.ReleaseHostOutputs();
    NetInput.Free;
    Square.Free;
    Fitted.Free;
  end;
  EarlierFaceCount := Length(Faces);
  FaceCount := EarlierFaceCount;
  SetLength(Faces, FaceCount + Length(Found));
  MaxFacePos := High(Found);
  Face.ClassId := 0;
  for FacePos := 0 to MaxFacePos do
    with Found[FacePos] do
    begin
      Face.Score := Score;
      Face.Cx := 0.5 * (X1 + X2) / Color.SizeX;
      Face.Cy := 0.5 * (Y1 + Y2) / Color.SizeY;
      Face.W := (X2 - X1) / Color.SizeX;
      Face.H := (Y2 - Y1) / Color.SizeY;
      if IsForHiding then
      begin
        if not IsPartlyInPicture(Face) then continue;
      end
      // A centre in the padding is no face of the picture.
      else if not InRange(Face.Cx, 0, 1) or not InRange(Face.Cy, 0, 1) or
        ((Net = FLargeNet) and (Max(Face.W * FittedWidth, Face.H *
        FittedHeight) > csWebUIRetinaFaceWholeFaceLimit) and LiesMostlyInFace(Face,
        Faces, EarlierFaceCount)) then continue;
      Faces[FaceCount] := Face;
      Inc(FaceCount);
    end;
  SetLength(Faces, FaceCount);
end;

function TWebUIRetinaFaceDetector.FindObjects(Color: TNNetVolume;
  MinScore: TNeuralFloat): TWebUIFoundObjects;
var
  Faces: TDetrDetectionArray;
  MaxObjects: integer;
begin
  Faces := nil;
  AddFaces(Color, FSmallNet, FSmallConfig, MinScore, Faces);
  if Max(Color.SizeX, Color.SizeY) > csWebUIRetinaFaceSmallSide then
  begin
    if FLargeNet = nil then
    begin
      BuildNet(csWebUIRetinaFaceLargeSide, FLargeNet, FLargeConfig);
      EnableOpenCLOn(FLargeNet, FSmallNet);
    end;
    AddFaces(Color, FLargeNet, FLargeConfig, MinScore, Faces);
  end;
  MaxObjects := csWebUIDetectMaxFaces;
  if IsForHiding then MaxObjects := 0;
  Result := ObjectsWithoutOverlaps(Faces, OverlapLimit(),
    TStringArray.Create(csWebUIFaceLabel), Color.SizeX, Color.SizeY, MaxObjects,
    HasMoreObjects);
end;

// ClassLabel as the box shows it: at most csMaxDrawnChars characters.
function DrawnLabel(const ClassLabel: string): string;
const
  csMaxDrawnChars = 24;
var
  CharPos, BytePos: integer;
begin
  if CodePointCount(ClassLabel) <= csMaxDrawnChars then Exit(ClassLabel);
  BytePos := 1;
  for CharPos := 4 to csMaxDrawnChars do NextCodePoint(ClassLabel, BytePos);
  Result := Copy(ClassLabel, 1, BytePos - 1) + '...';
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
        Format('%s %d%%', [DrawnLabel(ClassLabel), Round(Score * 100)]), ClassId,
        PixelSize);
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

function GrownBox(const Box: TWebUIFoundObject; Percent, Width,
  Height: integer): TWebUIFoundObject;

  // A box side of the picture side Size, grown and clamped.
  procedure GrowSpan(Start, Count, Size: integer; out First, Grown: integer);
  var
    Margin: integer;
  begin
    Margin := Max(2, (Count * Percent + 99) div 100);
    First := Max(0, Start - Margin);
    Grown := Min(Size, Start + Count + Margin) - First;
  end;

begin
  Result := Box;
  GrowSpan(Box.X, Box.Width, Width, Result.X, Result.Width);
  GrowSpan(Box.Y, Box.Height, Height, Result.Y, Result.Height);
end;

procedure HideAreas(Color: TNNetVolume; const Areas: TWebUIFoundObjects;
  IsPixelated: boolean);
const
  csMaxCells = 6;
  // Smaller cells would leave a small object as it is.
  csMinCellSide = 4;
var
  Pixels: TNNetVolume;
  AreaPos, MaxAreaPos, CellSide, Row, MaxRow: integer;
begin
  Pixels := TNNetVolume.Create;
  try
    MaxAreaPos := High(Areas);
    for AreaPos := 0 to MaxAreaPos do
      with Areas[AreaPos] do
      begin
        if IsPixelated then
        begin
          Pixels.CopyCropping(Color, X, Y, Width, Height);
          CellSide := Max(csMinCellSide, Ceil(Max(Width, Height) / csMaxCells));
          ResizeImagePIL(Pixels, Pixels, Max(1, Width div CellSide),
            Max(1, Height div CellSide), irfBox, true);
          ResizeImagePIL(Pixels, Pixels, Width, Height, irfNearest);
        end
        else
        begin
          Pixels.ReSize(Width, Height, Color.Depth);
          Pixels.Fill(0);
        end;
        MaxRow := Height - 1;
        for Row := 0 to MaxRow do
          Move(Pixels.FData[Pixels.GetRawPos(0, Row)],
            Color.FData[Color.GetRawPos(X, Y + Row)],
            Width * Color.Depth * SizeOf(TNeuralFloat));
      end;
  finally
    Pixels.Free;
  end;
end;

// The pixels two boxes share.
function SharedPixelCount(const BoxA, BoxB: TWebUIFoundObject): int64;
var
  SharedWidth, SharedHeight: integer;
begin
  SharedWidth := Min(BoxA.X + BoxA.Width, BoxB.X + BoxB.Width) -
    Max(BoxA.X, BoxB.X);
  SharedHeight := Min(BoxA.Y + BoxA.Height, BoxB.Y + BoxB.Height) -
    Max(BoxA.Y, BoxB.Y);
  Result := 0;
  if (SharedWidth > 0) and (SharedHeight > 0) then
    Result := int64(SharedWidth) * SharedHeight;
end;

function PixelCount(const Box: TWebUIFoundObject): int64;
begin
  Result := int64(Box.Width) * Box.Height;
end;

// True when BoxA and BoxB overlap by more than Limit (IoU).
function OverlapsMoreThan(const BoxA, BoxB: TWebUIFoundObject;
  Limit: TNeuralFloat): boolean;
var
  SharedCount: int64;
begin
  SharedCount := SharedPixelCount(BoxA, BoxB);
  Result := SharedCount > Limit * (PixelCount(BoxA) + PixelCount(BoxB) -
    SharedCount);
end;

function JoinedFaces(const Faces: TWebUIFoundObjects; Width,
  Height: integer): TWebUIFoundObjects;
var
  // The area of the first box of each item of Result; joining does not widen it.
  Areas: TWebUIFoundObjects;
  FacePos, MaxFacePos, JoinedPos, JoinedCount, Right, Bottom: integer;
begin
  Result := nil;
  Areas := nil;
  SetLength(Result, Length(Faces));
  SetLength(Areas, Length(Faces));
  JoinedCount := 0;
  MaxFacePos := High(Faces);
  for FacePos := 0 to MaxFacePos do
  begin
    JoinedPos := 0;
    while (JoinedPos < JoinedCount) and (SharedPixelCount(Faces[FacePos],
      Areas[JoinedPos]) < PixelCount(Faces[FacePos])) do Inc(JoinedPos);
    if JoinedPos = JoinedCount then
    begin
      Result[JoinedPos] := Faces[FacePos];
      Areas[JoinedPos] := GrownBox(Faces[FacePos],
        csWebUIVideoFaceMarginPercent, Width, Height);
      Inc(JoinedCount);
      continue;
    end;
    with Result[JoinedPos] do
    begin
      Right := Max(X + Width, Faces[FacePos].X + Faces[FacePos].Width);
      Bottom := Max(Y + Height, Faces[FacePos].Y + Faces[FacePos].Height);
      X := Min(X, Faces[FacePos].X);
      Y := Min(Y, Faces[FacePos].Y);
      Width := Right - X;
      Height := Bottom - Y;
    end;
  end;
  SetLength(Result, JoinedCount);
end;

function DistinctFaceCount(const Faces: TWebUIFoundObjects): integer;
var
  Counted: TWebUIFoundObjects;
  FacePos, MaxFacePos, CountedPos: integer;
begin
  Counted := nil;
  SetLength(Counted, Length(Faces));
  Result := 0;
  MaxFacePos := High(Faces);
  for FacePos := 0 to MaxFacePos do
  begin
    CountedPos := 0;
    while (CountedPos < Result) and not OverlapsMoreThan(Faces[FacePos],
      Counted[CountedPos], csWebUIRetinaFaceOverlapLimit) and
      (2 * SharedPixelCount(Faces[FacePos], Counted[CountedPos]) <=
      PixelCount(Faces[FacePos])) do Inc(CountedPos);
    if CountedPos < Result then continue;
    Counted[Result] := Faces[FacePos];
    Inc(Result);
  end;
end;

function FacesToCover(const FramesFaces: TWebUIFramesObjects; FramePos,
  WindowFrames, Width, Height: integer): TWebUIFoundObjects;
var
  // The faces behind the areas of Result.
  Covered: TWebUIFoundObjects;
  AreaCount, Distance: integer;

  procedure CoverFacesOf(NearFramePos: integer);
  var
    FacePos, AreaPos, NearerAreaCount, Margin: integer;
    FacePixelCount: int64;
    IsCovered, HasNearerFace: boolean;
  begin
    if (NearFramePos < 0) or (NearFramePos > High(FramesFaces)) then exit;
    NearerAreaCount := AreaCount;
    for FacePos := 0 to High(FramesFaces[NearFramePos]) do
    begin
      FacePixelCount := PixelCount(FramesFaces[NearFramePos][FacePos]);
      IsCovered := false;
      HasNearerFace := false;
      for AreaPos := 0 to AreaCount - 1 do
      begin
        // Overlapping an area is not enough: it can be another face's, or the
        // face can have moved half out of it.
        IsCovered := SharedPixelCount(FramesFaces[NearFramePos][FacePos],
          Result[AreaPos]) = FacePixelCount;
        if IsCovered then break;
        HasNearerFace := HasNearerFace or ((AreaPos < NearerAreaCount) and
          OverlapsMoreThan(FramesFaces[NearFramePos][FacePos],
          Covered[AreaPos], csWebUIVideoFaceSameLimit));
      end;
      if IsCovered then continue;
      Margin := csWebUIVideoFaceMarginPercent;
      // A gap: the face can be anywhere near, the farther the longer the gap.
      if not HasNearerFace then
        Inc(Margin, csWebUIVideoFaceGapMarginPercent * Distance div
          Max(1, WindowFrames));
      if AreaCount = Length(Result) then
      begin
        SetLength(Result, 2 * AreaCount + 8);
        SetLength(Covered, Length(Result));
      end;
      Covered[AreaCount] := FramesFaces[NearFramePos][FacePos];
      Result[AreaCount] := GrownBox(Covered[AreaCount], Margin, Width, Height);
      Inc(AreaCount);
    end;
  end;

begin
  Result := nil;
  Covered := nil;
  AreaCount := 0;
  Distance := 0;
  CoverFacesOf(FramePos);
  for Distance := 1 to WindowFrames do
  begin
    CoverFacesOf(FramePos - Distance);
    CoverFacesOf(FramePos + Distance);
  end;
  SetLength(Result, AreaCount);
end;

function CreateDetectorSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIObjectDetector;
var
  Folder: string;
begin
  Folder := IncludeTrailingPathDelimiter(Local.SourceDirs[0]);
  if Local.Entry.Family = csWebUIOwlViTFamily then
    Result := TWebUIOwlViTDetector.Create(Folder, OpenCL)
  else if Local.Entry.Family = csWebUIRetinaFaceFamily then
    Result := TWebUIRetinaFaceDetector.Create(Folder, OpenCL)
  else if Local.Entry.Family = csWebUIRtDetrFamily then
    Result := TWebUIRtDetrDetector.Create(Folder, OpenCL)
  else raise Exception.Create('Find Objects does not know the family "' +
    Local.Entry.Family + '"');
end;

{ TWebUIDetectJob }

constructor TWebUIDetectJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('detect', ATitle, TWebUIDetectCheckpoint, ACatalogue,
    ASlot, AStore, AEntry, ASettings, AStepDelayMs);
  FDoingText := 'finding objects';
  FSmallerText := 'Choose a smaller image.';
end;

function TWebUIDetectJob.CreateSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := CreateDetectorSession(Local, OpenCL);
end;

procedure TWebUIDetectJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Detector: TWebUIObjectDetector;
  Color, Alpha: TNNetVolume;
  HasAlpha: boolean;
  FoundObjects: TWebUIFoundObjects;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  Detector := (Loaded as TWebUIDetectCheckpoint).Session;
  Detector.SetWords(Settings.Get('words', ''));
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  try
    ReadSplitImageSource(Color, Alpha, HasAlpha);
    LayColorOverWhite(Color, Alpha, HasAlpha);
    // One or two passes of a net: no parts to count, so no fraction until it ends.
    AddPhase('Finding objects');
    RestartGeneratingClock();
    ReportStep(-1, 0, 1, 'Finding objects');
    FoundObjects := Detector.FindObjects(Color, Settings.Integers[
      'min_confidence'] / 100);
    AddPhase('Saving the image');
    ReportProgress(1, 1, 1, 'Saving the image');
    DrawFoundObjects(Color, FoundObjects);
    SaveSplitImage(Color, nil, {HasAlpha=}false, FileName, Info);
    Info.Add('detections', FoundObjectsJSON(FoundObjects));
    Info.Add('has_more_detections', Detector.HasMoreObjects);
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
  Words: string;
  Names: TStringArray;
begin
  if not CheckRequestWords(RequestObject, Entry, 'find', Words, Status,
    ErrorCode, ErrorText) then Exit(false);
  if Words <> '' then
  begin
    Names := SplitObjectNames(Words);
    if Names = nil then
      Exit(WebUIRefuse(400, 'words_missing', 'Type what to find.', Status,
        ErrorCode, ErrorText));
    if Length(Names) > csWebUIDetectMaxNames then
      Exit(WebUIRefuse(400, 'words_invalid', Format('The words name %d things;' +
        ' the limit is %d. Name fewer things.', [Length(Names),
        csWebUIDetectMaxNames]), Status, ErrorCode, ErrorText));
    Settings.Add('words', string.Join(', ', Names));
  end;
  MinConfidence := DefaultConfidence(Entry);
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
  ASettings: TJSONObject; AHidden: TJSONArray; AHasMoreDetections: boolean;
  AStepDelayMs: integer);
begin
  FHidden := AHidden;
  FHasMoreDetections := AHasMoreDetections;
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
  Areas: TWebUIFoundObjects;
  BoxPos, MaxBoxPos: integer;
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
    Areas := ReadStoredBoxes(FHidden, Color.SizeX, Color.SizeY);
    MaxBoxPos := High(Areas);
    for BoxPos := 0 to MaxBoxPos do
      Areas[BoxPos] := GrownBox(Areas[BoxPos], csWebUIHideMarginPercent,
        Color.SizeX, Color.SizeY);
    HideAreas(Color, Areas, Settings.Get('style', '') = csWebUIDetectPixelsStyle);
    AddPhase('Saving the image');
    ReportProgress(1, 1, 1, 'Saving the image');
    SaveSplitImage(Color, nil, {HasAlpha=}false, FileName, Info);
    Info.Add('hidden', FHidden.Clone());
    Info.Add('has_more_detections', FHasMoreDetections);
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

function CheckHideStyle(RequestObject: TJSONObject; out Style: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  StyleNode: TJSONData;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Style := csWebUIDetectSolidStyle;
  StyleNode := FindRequestValue(RequestObject, 'style');
  if StyleNode = nil then Exit(true);
  Style := '';
  if StyleNode is TJSONString then Style := StyleNode.AsString;
  Result := (Style = csWebUIDetectSolidStyle) or
    (Style = csWebUIDetectPixelsStyle);
  if not Result then
    WebUIRefuse(400, 'style_invalid', '"style" must be "solid" or "pixels".',
      Status, ErrorCode, ErrorText);
end;

{ TWebUIDetectHideFeature }

constructor TWebUIDetectHideFeature.Create(AStore: TWebUIOutputStore);
begin
  inherited Create(AStore, csWebUIDetectHidePath);
end;

// Copies of the items of Detections at the positions of Node (whole numbers,
// at least one, no repeats); nil when Node is not that.
function ChosenDetections(Node: TJSONData; Detections: TJSONArray): TJSONArray;
var
  Positions: TJSONArray;
  IsChosen: array of boolean;
  ChosenPos, MaxChosenPos, DetectionPos: integer;
begin
  Result := nil;
  if not (Node is TJSONArray) then exit;
  Positions := TJSONArray(Node);
  if (Positions.Count < 1) or (Positions.Count > Detections.Count) then exit;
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

// Whether the model found more than Detections of Info. A record without the
// field was made when every model stopped at csWebUIDetectMaxObjects.
function HasMoreDetections(Info: TJSONObject; Detections: TJSONArray): boolean;
begin
  Result := Info.Get('has_more_detections', Detections.Count =
    csWebUIDetectMaxObjects);
end;

function TWebUIDetectHideFeature.AcceptRequest(RequestObject: TJSONObject;
  out Job: TWebUIOutputJob; out Status: integer; out ErrorCode,
  ErrorText: string; out Details: TJSONObject): boolean;
var
  IdNode: TJSONData;
  Style: string;
  Marked, Info: TJSONObject;
  Detections, Hidden: TJSONArray;
begin
  Job := nil;
  Details := nil;
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  if not CheckHideStyle(RequestObject, Style, Status, ErrorCode, ErrorText) then
    Exit(false);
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
        [Detections.Count]), Status, ErrorCode, ErrorText));
    Job := TWebUIDetectHideJob.Create(FStore, Marked,
      TJSONObject.Create(['style', Style]), Hidden,
      HasMoreDetections(Info, Detections), Handler.Options.TestStepDelayMs);
    Result := true;
  finally
    Marked.Free;
  end;
end;

initialization
  RegisterWebUIEntryLimits(csWebUIRtDetrFamily, @DetectLimitsJSON);
  RegisterWebUIEntryLimits(csWebUIOwlViTFamily, @DetectLimitsJSON);
  RegisterWebUIEntryLimits(csWebUIRetinaFaceFamily, @DetectLimitsJSON);
end.
