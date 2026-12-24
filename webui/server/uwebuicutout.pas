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
//   POST /api/cutout  {"upload": "<id>", "name"?, "model"?, "words"?}
//                  or {"output": {"kind": "image"|"upscale"|"cutout"|
//                      "colorize"|"blur"|"detect"|"erase", "id"}, "model"?, "words"?}
// The HTTP thread checks the request and takes the upload; a TWebUICutoutJob
// (a TWebUIGenerateJob of kind "cutout") loads the catalogue entry of task
// "cutout" into a kept TWebUIMatter of its family when needed, runs it once on
// the picture and writes an RGBA PNG of the picture's size:
//   "rvm"       TWebUIRVMMatter: Robust Video Matting (examples/VideoMatting
//               with one frame), its foreground colours with its alpha;
//   "birefnet"  TWebUIBiRefNetMatter: BiRefNet at 512 x 512
//               (examples/BackgroundRemoval), the picture's own colours with
//               the net's mask as alpha;
//   "clipseg"   TWebUIWordsMatter: CLIPSeg (examples/CLIPSegPrompt), the
//               picture's own colours, opaque where the picture shows what the
//               request's "words" (this family only) name.
// The input stays beside it (<id>.input.png, "input_url"); the upload is
// deleted when the job ends (TWebUIImageSourceJob). Videos (uwebuivideo,
// TWebUIVideoCutoutJob; "rvm" only) call TWebUIMatter.CutOut per frame with the
// recurrent state carried, and ComposeOverBackground for the MP4 over one of
// csWebUICutoutBackgrounds.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralsafetensors,
  neuralpretrained, neuralhftokenizer, uwebuioptions, uwebuijobs, uwebuicheckpoints,
  uwebuioutputs, uwebuiuploads;

const
  csWebUICutoutPath = '/api/cutout';
  // The sides of BiRefNet's input: 1024, its training size, needs about 4 times
  // the memory and the time.
  csWebUIBiRefNetInputSize = 512;
  // The most characters of a request's "words".
  csWebUICutoutMaxWordsChars = 200;
  // CLIPSeg's probability per pixel becomes alpha: 0 up to the first, 1 from
  // the second, a straight line between them.
  csWebUIWordsTransparentUpTo = 0.3;
  csWebUIWordsOpaqueFrom = 0.5;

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
  // A loaded model that cuts the subject out of a picture. This class builds
  // for no size and carries no state: a net with a fixed input needs neither.
  TWebUIMatter = class(TWebUIOpenCLSession)
  public
    function NeedsBuild(Width, Height: integer): boolean; virtual;
    // Builds the net for Width x Height, when NeedsBuild.
    procedure Build(Width, Height: integer); virtual;
    // Empties a recurrent state: before a picture or a video's first frame.
    procedure ResetState(); virtual;
    // Color (W, H, 3 of 0..255; it may be changed) -> CutoutImage (W, H, 4 of
    // 0..255): RGB and alpha.
    procedure CutOut(Color, CutoutImage: TNNetVolume); virtual; abstract;
    // After a picture or a video's last frame: frees what is not kept.
    procedure ReleaseOutputs(); virtual; abstract;
    // Adds what the model says of itself to an output's "info".
    procedure AddInfo(Info: TJSONObject); virtual; abstract;
  end;

  // An open RVM checkpoint (reader and config) and, after a picture whose
  // longest side is at most 512 px, the net built for that picture's size.
  TWebUIRVMMatter = class(TWebUIMatter)
  private
    FReader: TNNetSafeTensorsReader;
    FConfig: TRVMConfig;          // the frame size and ratio are set per build
    FMatting: TRVMMatting;        // nil: no net kept
  public
    // Opens FileName (an RVM .pth or .safetensors) and reads its tensor shapes;
    // nets run on OpenCL's device. Raises when it is not an RVM checkpoint.
    constructor Create(const FileName: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    function NeedsBuild(Width, Height: integer): boolean; override;
    // Builds the net for Width x Height with RVMDefaultDownsampleRatio.
    procedure Build(Width, Height: integer); override;
    procedure ResetState(); override;
    // Color has the built size and is scaled to [0, 1] in place; RGB is the
    // foreground RVM estimates. The state is carried to the next call.
    procedure CutOut(Color, CutoutImage: TNNetVolume); override;
    // Frees the net of a large frame size, else the outputs that share memory.
    procedure ReleaseOutputs(); override;
    // "variant" (the backbone) and "downsample_ratio".
    procedure AddInfo(Info: TJSONObject); override;
  end;

  // A BiRefNet net of csWebUIBiRefNetInputSize, which cuts out pictures of any
  // size and shape.
  TWebUIBiRefNetMatter = class(TWebUIMatter)
  private
    FConfig: TBiRefNetConfig;
    FNet: TNNet;
  public
    // Builds the net from FileName (a BiRefNet model.safetensors), on OpenCL's
    // device. Raises when it is not a BiRefNet checkpoint.
    constructor Create(const FileName: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    // Color is kept: its RGB with BiRefNet's mask as alpha.
    procedure CutOut(Color, CutoutImage: TNNetVolume); override;
    // Frees the outputs that share memory.
    procedure ReleaseOutputs(); override;
    // "variant": the backbone.
    procedure AddInfo(Info: TJSONObject); override;
  end;

  // The three CLIPSeg nets and their tokenizer: cuts out what SetWords names,
  // from pictures of any size and shape. Always on the CPU.
  TWebUIWordsMatter = class(TWebUIMatter)
  private
    FConfig: TCLIPSegConfig;
    FProcessor: TClipImageProcessorConfig;
    FTokenizer: TNeuralHFTokenizer;
    FVisionNet, FTextNet, FDecoderNet: TNNet;
    FTokenIds: TNNetVolume;
  public
    // Reads the model.safetensors, config.json, vocab.json, merges.txt and
    // preprocessor_config.json of Folder; raises when one is not CLIPSeg's.
    constructor Create(const Folder: string);
    destructor Destroy; override;
    // What the next CutOut looks for; raises EWebUIOutputError with a sentence
    // when Words has more tokens than the model reads.
    procedure SetWords(const Words: string);
    // Color is kept: its RGB with the words' mask as alpha.
    procedure CutOut(Color, CutoutImage: TNNetVolume); override;
    procedure ReleaseOutputs(); override;
    procedure AddInfo(Info: TJSONObject); override;
  end;

  // A loaded Cut Out checkpoint of any family: owns its matter.
  TWebUICutoutCheckpoint = specialize TWebUISessionCheckpoint<TWebUIMatter>;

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
    // "words": needed by an IsWebUIWordsEntry, refused with any other entry.
    function CheckOwnFields(RequestObject: TJSONObject;
      Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
      out ErrorCode, ErrorText: string): boolean; override;
    // image_shape_not_supported when IsRVMFrameTooNarrow for an RVM entry.
    function CheckSourceShape(Entry: TWebUICheckpointEntry; Width,
      Height: int64; out Status: integer;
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
// "limits" of a cutout entry: the picture limits, "video" (videos' limits, only
// with IsWebUIVideoEntry) and "backgrounds" ([{"name", "color": "#rrggbb"}]).
function CutoutLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
// The TWebUIMatter of Local's entry by its family, for a TWebUICutoutCheckpoint
// (Cut Out of a picture and of a video); raises with the reason.
function CreateMatterSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;

implementation

uses
  Math, neuraldatasets, neuralimageresize;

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
  if IsWebUIVideoEntry(Entry) then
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

{ TWebUIMatter }

function TWebUIMatter.NeedsBuild(Width, Height: integer): boolean;
begin
  Result := false;
end;

procedure TWebUIMatter.Build(Width, Height: integer);
begin
end;

procedure TWebUIMatter.ResetState();
begin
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

procedure TWebUIRVMMatter.AddInfo(Info: TJSONObject);
begin
  Info.Add('variant', FConfig.Variant);
  Info.Add('downsample_ratio', FConfig.DownsampleRatio);
end;

{ TWebUIBiRefNetMatter }

constructor TWebUIBiRefNetMatter.Create(const FileName: string;
  const OpenCL: TWebUIOpenCLChoice);
begin
  inherited Create(OpenCL);
  FNet := BuildBiRefNetFromSafeTensors(FileName, FConfig, {pTrainable=}false,
    '', csWebUIBiRefNetInputSize, {pShareHostOutputs=}true);
  EnableOpenCLOn(FNet);
end;

destructor TWebUIBiRefNetMatter.Destroy;
begin
  FNet.Free;
  inherited Destroy;
end;

procedure TWebUIBiRefNetMatter.CutOut(Color, CutoutImage: TNNetVolume);
var
  Mask: TNNetVolume;
begin
  Mask := TNNetVolume.Create;
  try
    BiRefNetRemoveBackground(FNet, FConfig, Color, Mask);
    BiRefNetComposeRGBA(Color, Mask, CutoutImage);
  finally
    Mask.Free;
  end;
end;

procedure TWebUIBiRefNetMatter.ReleaseOutputs();
begin
  FNet.ReleaseHostOutputs();
end;

procedure TWebUIBiRefNetMatter.AddInfo(Info: TJSONObject);
begin
  Info.Add('variant', FConfig.Backbone);
end;

{ TWebUIWordsMatter }

constructor TWebUIWordsMatter.Create(const Folder: string);
begin
  // RunCLIPSeg reads the nets' outputs in RAM, so no net is armed for OpenCL.
  inherited Create(Default(TWebUIOpenCLChoice));
  // Not reported: a report from the CPU would mark the graphics card unusable.
  IsComputeReported := true;
  FTokenIds := TNNetVolume.Create;
  FTokenizer := TNeuralHFTokenizer.Create;
  FTokenizer.LoadCLIPVocabAndMerges(Folder + 'vocab.json', Folder +
    'merges.txt');
  FProcessor := ReadClipImageProcessorConfig(Folder +
    'preprocessor_config.json');
  // The text net has the config's full length: SetWords fills up to it.
  BuildCLIPSegFromSafeTensors(Folder + 'model.safetensors', FVisionNet,
    FTextNet, FDecoderNet, FConfig, {TextSeqLen=}0, {pTrainable=}false, '',
    {pImageSize=}FProcessor.CropWidth);
end;

destructor TWebUIWordsMatter.Destroy;
begin
  FDecoderNet.Free;
  FTextNet.Free;
  FVisionNet.Free;
  FTokenizer.Free;
  FTokenIds.Free;
  inherited Destroy;
end;

procedure TWebUIWordsMatter.SetWords(const Words: string);
begin
  // Split, so that a typed "<|endoftext|>" is text and not the end token.
  if FTokenizer.EncodeCLIPText(StringReplace(Words, '<|', '< |',
    [rfReplaceAll]), FTokenIds, FConfig.TextMaxPositions) >
    FConfig.TextMaxPositions then
    raise EWebUIOutputError.Create('There are too many words for this model.' +
      ' Name what to cut out in fewer words.');
end;

procedure TWebUIWordsMatter.CutOut(Color, CutoutImage: TNNetVolume);
var
  Pixels, Logits, Mask: TNNetVolume;
  PixelPos, MaxPixelPos: integer;
begin
  Pixels := TNNetVolume.Create;
  Logits := TNNetVolume.Create;
  Mask := TNNetVolume.Create;
  try
    ClipPreprocessImage(Color, Pixels, FProcessor);
    RunCLIPSeg(FVisionNet, FTextNet, FDecoderNet, FConfig, Pixels, FTokenIds,
      Logits);
    TNNetVolume.Sigmoid(Logits.DataPtr, Logits.DataPtr, Logits.Size);
    ResizeImagePIL(Logits, Mask, Color.SizeX, Color.SizeY, irfBilinear);
    MaxPixelPos := Mask.Size - 1;
    for PixelPos := 0 to MaxPixelPos do
      Mask.FData[PixelPos] := 255 * EnsureRange((Mask.FData[PixelPos] -
        csWebUIWordsTransparentUpTo) / (csWebUIWordsOpaqueFrom -
        csWebUIWordsTransparentUpTo), 0, 1);
    BiRefNetComposeRGBA(Color, Mask, CutoutImage);
  finally
    Mask.Free;
    Logits.Free;
    Pixels.Free;
  end;
end;

procedure TWebUIWordsMatter.ReleaseOutputs();
begin
  // The decoder reads outputs from inside the vision net, so none are shared.
end;

procedure TWebUIWordsMatter.AddInfo(Info: TJSONObject);
begin
end;

{ TWebUICutoutJob }

constructor TWebUICutoutJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('cutout', ATitle, TWebUICutoutCheckpoint, ACatalogue, ASlot,
    AStore, AEntry, ASettings, AStepDelayMs);
  FDoingText := 'cutting out the image';
  // The size of the image hardly changes what a net of a fixed input needs.
  if AEntry.Family = csWebUIRVMFamily then
    FSmallerText := 'Choose a smaller image.'
  else FSmallerText := 'Choose a smaller model.';
end;

function TWebUICutoutJob.CreateSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := CreateMatterSession(Local, OpenCL);
  if Result is TWebUIWordsMatter then
    AddPhase('Running on ' + Result.ComputeDescription);
end;

function CreateMatterSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
var
  Folder, FileName: string;
begin
  if Length(Local.Entry.Sources) <> 1 then
    raise Exception.Create('a cutout entry needs one source');
  Folder := IncludeTrailingPathDelimiter(Local.SourceDirs[0]);
  if Local.Entry.Family = csWebUICLIPSegFamily then
    Exit(TWebUIWordsMatter.Create(Folder));
  if Length(Local.Entry.Sources[0].FileNames) <> 1 then
    raise Exception.Create('this cutout entry needs a source with one file');
  FileName := Folder + Local.Entry.Sources[0].FileNames[0];
  if Local.Entry.Family = csWebUIBiRefNetFamily then
    Result := TWebUIBiRefNetMatter.Create(FileName, OpenCL)
  else Result := TWebUIRVMMatter.Create(FileName, OpenCL);
end;

procedure TWebUICutoutJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Matter: TWebUIMatter;
  Color, InputAlpha, CutoutImage: TNNetVolume;
  PixelPos, MaxPixelPos: integer;
  HasInputAlpha: boolean;
  StartTick: QWord;
  Words: string;

  // True when a pixel is at least half opaque and visible in the source.
  function HasFoundWords(): boolean;
  var
    FoundPos, MaxFoundPos: integer;
  begin
    MaxFoundPos := InputAlpha.Size - 1;
    for FoundPos := 0 to MaxFoundPos do
      if (CutoutImage.FData[FoundPos * 4 + 3] >= 127.5) and
        (InputAlpha.FData[FoundPos] > 0) then Exit(true);
    Result := false;
  end;

begin
  StartTick := GetTickCount64();
  Matter := (Loaded as TWebUICutoutCheckpoint).Session;
  Words := Settings.Get('words', '');
  if Matter is TWebUIWordsMatter then TWebUIWordsMatter(Matter).SetWords(Words);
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
    if (Matter is TWebUIWordsMatter) and not HasFoundWords() then
      raise EWebUIOutputError.Create('Nothing in this image matches "' + Words +
        '". Try other words.');
    AddPhase('Saving the image');
    ReportProgress(1, 1, 1, 'Saving the image');
    // An input alpha multiplies the model's.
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
    Matter.AddInfo(Info);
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

function TWebUICutoutFeature.CheckOwnFields(RequestObject: TJSONObject;
  Entry: TWebUICheckpointEntry; Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  WordsNode: TJSONData;
  Words: string;
begin
  Status := 200;
  ErrorCode := '';
  ErrorText := '';
  Result := true;
  WordsNode := FindRequestValue(RequestObject, 'words');
  if not IsWebUIWordsEntry(Entry) then
  begin
    if WordsNode <> nil then
      Result := WebUIRefuse(400, 'words_not_supported', Entry.Name + ' does' +
        ' not take words. Leave out "words", or choose a model that cuts out' +
        ' what you name.', Status, ErrorCode, ErrorText);
    exit;
  end;
  if (WordsNode <> nil) and not (WordsNode is TJSONString) then
    Exit(WebUIRefuse(400, 'words_invalid', '"words" must be a text.', Status,
      ErrorCode, ErrorText));
  Words := '';
  if WordsNode <> nil then Words := Trim(WordsNode.AsString);
  if Words = '' then
    Exit(WebUIRefuse(400, 'words_missing', 'Type what to cut out.', Status,
      ErrorCode, ErrorText));
  if CodePointCount(Words) > csWebUICutoutMaxWordsChars then
    Exit(WebUIRefuse(400, 'words_invalid', Format('The words have %d' +
      ' characters; the limit is %d. Name what to cut out in fewer words.',
      [CodePointCount(Words), csWebUICutoutMaxWordsChars]), Status, ErrorCode,
      ErrorText));
  Settings.Add('words', Words);
end;

function TWebUICutoutFeature.CheckSourceShape(Entry: TWebUICheckpointEntry;
  Width, Height: int64; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := inherited CheckSourceShape(Entry, Width, Height, Status, ErrorCode,
    ErrorText);
  if Entry.Family <> csWebUIRVMFamily then exit;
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
  RegisterWebUIEntryLimits(csWebUIBiRefNetFamily, @CutoutLimitsJSON);
  RegisterWebUIEntryLimits(csWebUICLIPSegFamily, @CutoutLimitsJSON);
end.
