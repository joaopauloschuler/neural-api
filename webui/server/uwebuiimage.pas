unit uwebuiimage;

(*
uwebuiimage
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

// uwebuiimage -- the Image feature of WebUIServer (text to image, and editing):
//   POST /api/image  {"prompt", "model"?, "negative_prompt"?, "size"? |
//                     "width"? + "height"?, "steps"?, "guidance"?, "seed"?,
//                     "sampler"?, "karras_sigmas"?}  -> the job
//   POST /api/image-edit  {"upload": "<id>", "name"? | "output": {"kind",
//                     "id"}, "prompt", "model"?, "negative_prompt"?,
//                     "steps"?, "guidance"?, "seed"?}  -> the job
// The HTTP thread checks the request; a TWebUIImageJob (a TWebUIGenerateJob
// of kind "image") loads the catalogue entry into the image pipeline of its
// family when needed and writes a PNG into the output store. The families
// differ only in a TWebUIImagePipeline subclass: Stable Diffusion keeps its
// three networks between images (a new size rebuilds them from the weights in
// memory), Qwen-Image 2.1 reads each part per image. A TWebUIImageEditJob
// changes a source image (an upload or an output) by the prompt into an
// "image" output with the input beside it (<id>.input.png, "input_url").

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralpretrained, neuraldiffusion,
  {$IFDEF OpenCL}neuralopencl,{$ENDIF}
  uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

type
  // What a pipeline is doing, in the words of the job. wisBuildImageNetwork:
  // the image network and decoder rebuilt for a new size, nothing read.
  // wisReadVisionEncoder..wisEncodeImage: the source image of an edit.
  TWebUIImageStage = (wisReadTextEncoder, wisReadImageNetwork, wisReadDecoder,
    wisReadVisionEncoder, wisReadImageEncoder, wisEncodePrompt, wisEncodeImage,
    wisBuildImageNetwork, wisDecode);
  TWebUIImageStageEvent = procedure(Stage: TWebUIImageStage) of object;
  // After denoising step StepIndex (0-based) of the StepCount the pipeline runs.
  TWebUIImageStepEvent = procedure(StepIndex, StepCount: integer) of object;

  // The per-family part of the Image feature: one pipeline object.
  TWebUIImagePipeline = class(TObject)
  private
    FOnStage: TWebUIImageStageEvent;
    FOnStep: TWebUIImageStepEvent;
    FComputeDescription: string;
  protected
    {$IFDEF OpenCL}
    FOpenCLDevices: TEasyOpenCL;     // the selected device; nil on the CPU
    FOpenCLPlatform, FOpenCLDevice: integer;
    {$ENDIF}
    FAppliedGuidance: double;
    FWeightFormat: string;
    procedure DoStage(Stage: TWebUIImageStage);
    // The OnStep of both library pipelines.
    procedure PipelineStep(StepIndex, StepCount: integer; Timestep: double;
      Latents: TNNetVolume);
  public
    // Selects the OpenCL device when Options ask; a subclass then reads the
    // checkpoint's configs (no weights) from Folder.
    constructor Create(const Folder: string;
      const Options: TWebUIOpenCLChoice); virtual;
    destructor Destroy; override;
    // Reads the weights the pipeline keeps between images, built for the
    // first request's Width x Height.
    procedure Load(Width, Height: integer); virtual; abstract;
    // Image becomes (Width, Height, 3 or 4) in [0, 1]. The negative prompt
    // acts only with Guidance above 1.
    procedure Generate(const Prompt, NegativePrompt: string; Width, Height,
      StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume);
      virtual; abstract;
    // Source (W, H, 3|4) of 0..255 changed by Prompt into Image in [0, 1], its
    // aspect at TargetArea pixels. Base: raises (the family cannot edit).
    procedure GenerateEdit(const Prompt, NegativePrompt: string;
      Source: TNNetVolume; TargetArea: double; StepCount: integer;
      Guidance: double; Seed: cardinal; Image: TNNetVolume); virtual;
    // The guidance scale the last Generate or GenerateEdit ran (1: none).
    property AppliedGuidance: double read FAppliedGuidance;
    // The scheduler the checkpoint configures; '' when the pipeline names none.
    function SchedulerName(): string; virtual;
    // The sampler of the next Generate: a csNNetSamplerOptions position (-1:
    // the model's own); KarrasChoice 0 or 1, -1 the model's own. Base: none.
    procedure SelectSampler(SamplerPos, KarrasChoice: integer); virtual;
    // The sampler the next Generate runs (-1: the family has no choice) and
    // whether it samples at Karras sigmas.
    function CurrentSamplerPos(): integer; virtual;
    function IsKarrasSampling(): boolean; virtual;
    // True when Create selected an OpenCL device.
    function IsOnOpenCL(): boolean;
    property ComputeDescription: string read FComputeDescription;
    // The weight format of each part, set by the family's subclass.
    property WeightFormat: string read FWeightFormat;
    property OnStage: TWebUIImageStageEvent read FOnStage write FOnStage;
    property OnStep: TWebUIImageStepEvent read FOnStep write FOnStep;
  end;

  // Stable Diffusion 1.x/2.x: int8 text encoder and UNet, FP32 VAE decoder, all
  // kept loaded; a new size rebuilds the UNet and the VAE decoder from the weights.
  TWebUIStableDiffusionPipeline = class(TWebUIImagePipeline)
  private
    FPipeline: TStableDiffusionPipeline;
    FIsLoaded: boolean;
    // The scheduler config's choice, which SelectSampler(-1, -1) restores.
    FModelSampler: TNNetSamplerMethod;
    FModelAlgorithm: TNNetDPMSolverAlgorithm;
    FIsModelKarras: boolean;
    procedure PipelinePhase(Phase: TStableDiffusionPipelinePhase);
  public
    constructor Create(const Folder: string;
      const Options: TWebUIOpenCLChoice); override;
    destructor Destroy; override;
    procedure Load(Width, Height: integer); override;
    procedure Generate(const Prompt, NegativePrompt: string; Width, Height,
      StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume);
      override;
    function SchedulerName(): string; override;
    // Sets the pipeline's Sampler and KarrasSigmas; no file is read.
    procedure SelectSampler(SamplerPos, KarrasChoice: integer); override;
    function CurrentSamplerPos(): integer; override;
    function IsKarrasSampling(): boolean; override;
  end;

  // Qwen-Image 2.1 as its README measures it: int4 transformer, int8 text
  // encoder, each part read for its stage and freed after it.
  TWebUIQwenImagePipeline = class(TWebUIImagePipeline)
  private
    FPipeline: TQwenImage21Pipeline;
    FFolder: string;
    procedure PipelinePhase(Phase: TQwenImage21PipelinePhase);
    // Above guidance 1 the negative prompt in the template of ImageCount
    // condition images (0: none). Unlike examples/QwenImage and diffusers,
    // which guide only when a negative prompt is given, the web UI guides
    // against an empty negative prompt on purpose: Guidance alone decides.
    procedure SetGuidance(const NegativePrompt: string; Guidance: double;
      ImageCount: integer);
  public
    constructor Create(const Folder: string;
      const Options: TWebUIOpenCLChoice); override;
    destructor Destroy; override;
    procedure Load(Width, Height: integer); override;
    procedure Generate(const Prompt, NegativePrompt: string; Width, Height,
      StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume);
      override;
    // As examples/QwenImage --image: one condition image, the output at its
    // aspect; the vision tower and the VAE encoder are read and freed here.
    procedure GenerateEdit(const Prompt, NegativePrompt: string;
      Source: TNNetVolume; TargetArea: double; StepCount: integer;
      Guidance: double; Seed: cardinal; Image: TNNetVolume); override;
  end;

  // A loaded image checkpoint: owns its pipeline.
  TWebUIImageCheckpoint = specialize TWebUISessionCheckpoint<TWebUIImagePipeline>;

  // Draws Settings.prompt at Settings.width x Settings.height into a PNG.
  TWebUIImageJob = class(TWebUIGenerateJob)
  private
    FStepCount: integer;       // the denoising steps asked
    FRunStepCount: integer;    // the pipeline's steps (PNDM: one more)
    FHasStepped: boolean;
    FIsLoading: boolean;       // inside LoadCheckpoint
    FHasBuildPhase: boolean;   // this image's rebuild line is in the log
    procedure PipelineStage(Stage: TWebUIImageStage);
    procedure PipelineStep(StepIndex, StepCount: integer);
  protected
    // The steps of a request without "steps".
    function DefaultStepCount(): integer; virtual;
    // Runs Pipeline for Settings into Image in [0, 1]; Info may get fields.
    procedure RunPipeline(Pipeline: TWebUIImagePipeline; StepCount: integer;
      Guidance: double; Seed: cardinal; Image: TNNetVolume;
      Info: TJSONObject); virtual;
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
    function EngineSettingKinds(): TWebUIEngineSettingSet; override;
  public
    // The OpenCL choice is the engine settings' (EngineSettings).
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
  end;

  // Changes the source image of Settings by Settings.prompt into a PNG with
  // the input beside it; the upload is deleted when the job ends.
  TWebUIImageEditJob = class(TWebUIImageJob)
  private
    FSource: TWebUIImageSource;
  protected
    // The entry's defaults.edit_steps.
    function DefaultStepCount(): integer; override;
    procedure RunPipeline(Pipeline: TWebUIImagePipeline; StepCount: integer;
      Guidance: double; Seed: cardinal; Image: TNNetVolume;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
    procedure Finished(); override;
  public
    // ASettings carries the source (CheckImageSourceRequest); the
    // constructor takes its file out (TakeImageSourceSettings).
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // POST /api/image. The catalogue and the store are not owned.
  TWebUIImageFeature = class(TWebUIGenerateFeature)
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore);
  end;

  // POST /api/image-edit. The catalogue and the stores are not owned.
  TWebUIImageEditFeature = class(TWebUIGenerateFeature)
  private
    FUploads: TWebUIUploadStore;
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

const
  csWebUIImageEditPath = '/api/image-edit';
  // The detail while a pipeline reads or rebuilds a part before the steps.
  csWebUIImagePreparingText = 'Preparing the model for this request';
  csWebUIImageEncodingText = 'Reading the description';
  // The detail while an edit's source image is read and encoded.
  csWebUIImageReadingSourceText = 'Reading the image';
  csWebUIImageEncodingSourceText = 'Reading the image to edit';
  // The phase line and detail of a Stable Diffusion rebuild for a new size.
  csWebUIImageBuildingText = 'Preparing for the new size %d × %d';
  // The detail after the last step (image decoder, PNG write).
  csWebUIImageFinishingText = 'Finishing the image';
  // The phase line of each part a pipeline reads.
  csWebUIImagePartPhases: array[wisReadTextEncoder..wisReadImageEncoder] of
    string = ('Reading the text encoder', 'Reading the image network',
     'Reading the image decoder', 'Reading the vision encoder',
     'Reading the image encoder');

// Checks a POST /api/image body: true with Entry and Settings (prompt, width,
// height and the advanced fields given; caller frees), else the refusal.
function CheckImageRequest(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// True for an image entry whose catalogue "can_edit" is true.
function IsWebUIImageEditEntry(Entry: TWebUICheckpointEntry): boolean;
// The pixels and the steps of an edit by an entry that can edit: its
// defaults.edit_pixels and defaults.edit_steps (the loader requires both).
function ImageEditArea(Entry: TWebUICheckpointEntry): integer;
function ImageEditSteps(Entry: TWebUICheckpointEntry): integer;
// The size of the edited picture of a Width x Height image: its aspect at
// ImageEditArea, sides multiples of 32 (QwenImage21SizeForAspect, as
// diffusers' calculate_dimensions).
procedure ImageEditOutputSize(Entry: TWebUICheckpointEntry; Width,
  Height: int64; out EditWidth, EditHeight: integer);
// False with Reason (the library's words) when the files of Entry on disk
// at Folder cannot edit, e.g. without the vision processor config; reads
// JSON files only.
function HasImageEditFiles(Entry: TWebUICheckpointEntry; const Folder: string;
  out Reason: string): boolean;
// The pipeline of an image Family on the snapshot folder Folder.
function CreateWebUIImagePipeline(const Family, Folder: string;
  const Options: TWebUIOpenCLChoice): TWebUIImagePipeline;

implementation

uses
  Math, neuraldatasets, neuralhftokenizer;

// "prompt" (refused with EmptyText or TooLongFormat) and "negative_prompt" of
// an image request; false with the refusal.
function CheckImagePrompts(RequestObject: TJSONObject; const EmptyText,
  TooLongFormat: string; out Prompt, NegativePrompt: string;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  CharCount: integer;
begin
  NegativePrompt := '';
  if not CheckRequestPrompt(RequestObject, 'prompt', EmptyText, TooLongFormat,
    csWebUIImageMaxPromptChars, Prompt, Status, ErrorCode, ErrorText) then
    Exit(false);
  Node := FindRequestValue(RequestObject, 'negative_prompt');
  if (Node <> nil) and not (Node is TJSONString) then
    Exit(WebUIRefuse(400, 'negative_prompt_invalid', '"negative_prompt" must' +
      ' be text. Change "Leave out of the image" under Advanced.', Status,
      ErrorCode, ErrorText));
  if Node <> nil then NegativePrompt := Node.AsString;
  CharCount := CodePointCount(NegativePrompt);
  if CharCount > csWebUIImageMaxPromptChars then
    Exit(WebUIRefuse(400, 'negative_prompt_too_long', Format('"Leave out of' +
      ' the image" has %d characters; the limit is %d. Shorten it under' +
      ' Advanced.', [CharCount, csWebUIImageMaxPromptChars]), Status,
      ErrorCode, ErrorText));
  Result := true;
end;

// "steps" (from Family.MinSteps), "guidance" and "seed" of an image request
// into Fields when given; false with the refusal.
function CheckImageAdvanced(RequestObject: TJSONObject;
  const Family: TWebUIImageFamilyInfo; Fields: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Node: TJSONData;
  Seed: int64;
begin
  if not CheckAdvancedNumber(RequestObject, 'steps', 'Steps',
    Family.MinSteps, csWebUIImageMaxSteps, true, Node, Status, ErrorCode,
    ErrorText) then
    Exit(false);
  if Node <> nil then Fields.Add('steps', Node.AsInteger);
  if not CheckAdvancedNumber(RequestObject, 'guidance', 'Guidance',
    csWebUIImageMinGuidance, csWebUIImageMaxGuidance, false, Node, Status,
    ErrorCode, ErrorText) then
    Exit(false);
  if Node <> nil then Fields.Add('guidance', Node.AsFloat);
  if not CheckRequestSeed(RequestObject, Seed, Status, ErrorCode,
    ErrorText) then
    Exit(false);
  if Seed >= 0 then Fields.Add('seed', Seed);
  Result := true;
end;

function CheckImageRequest(Catalogue: TWebUICheckpointCatalogue;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node, WidthNode, HeightNode: TJSONData;
  Prompt, NegativePrompt: string;
  Width, Height, Multiple, SizePos, MaxSide, MaxPixels: integer;
  Family: TWebUIImageFamilyInfo;
  Facts: TWebUIImageConfigFacts;
  Fields: TJSONObject;

  // "sampler" and "karras_sigmas", copied into Fields when given.
  function CheckSampler(Fields: TJSONObject): boolean;
  var
    SamplerNode, KarrasNode: TJSONData;
    SamplerPos, KarrasChoice: integer;
    SamplerName: string;
  begin
    SamplerNode := FindRequestValue(RequestObject, 'sampler');
    KarrasNode := FindRequestValue(RequestObject, 'karras_sigmas');
    if (SamplerNode = nil) and (KarrasNode = nil) then Exit(true);
    if not Family.HasSamplers then
      Exit(WebUIRefuse(400, 'sampler_not_offered', Format('%s has no sampler' +
        ' choice. Leave "sampler" and "karras_sigmas" out for this model.',
        [Entry.Name]), Status, ErrorCode, ErrorText));
    if SamplerNode <> nil then
    begin
      if not (SamplerNode is TJSONString) or
        (FindWebUIImageSampler(SamplerNode.AsString) = -2) then
        Exit(WebUIRefuse(400, 'sampler_unknown', '"sampler" must be ' +
          WebUIImageSamplerListText(false, false) + '. Choose a sampler under' +
          ' Advanced.', Status, ErrorCode, ErrorText));
      Fields.Add('sampler', SamplerNode.AsString);
    end;
    if KarrasNode <> nil then
    begin
      if not (KarrasNode is TJSONBoolean) then
        Exit(WebUIRefuse(400, 'karras_sigmas_invalid', '"karras_sigmas" must' +
          ' be true or false. Change "Karras schedule" under Advanced.', Status,
          ErrorCode, ErrorText));
      Fields.Add('karras_sigmas', KarrasNode.AsBoolean);
    end;
    ImageSamplerChoice(Entry, Fields, SamplerPos, KarrasChoice);
    if (KarrasNode <> nil) and (KarrasChoice = 1) and
      not ImageSamplerUsesKarras(Facts, SamplerPos) then
    begin
      if SamplerPos >= 0 then SamplerName := csNNetSamplerOptions[SamplerPos].Name
      else SamplerName := 'The model''s own sampler';
      Exit(WebUIRefuse(400, 'karras_sigmas_unused', Format('%s does not use' +
        ' the Karras schedule. Turn "Karras schedule" off, or choose %s under' +
        ' Advanced.', [SamplerName, WebUIImageSamplerListText(true, true)]),
        Status, ErrorCode, ErrorText));
    end;
    Result := true;
  end;

  function RefuseSize(): boolean;
  begin
    Result := WebUIRefuse(400, 'size_invalid', Format('The width and height' +
      ' must be multiples of %d from %d to %d pixels. Choose one of the sizes' +
      ' shown.', [Multiple, Multiple, MaxSide]), Status, ErrorCode,
      ErrorText);
  end;

begin
  Settings := nil;
  if not FindGenerateEntry(Catalogue, RequestObject, 'image', 'image model',
    Entry, Status, ErrorCode, ErrorText) then
    Exit(false);
  FindWebUIImageFamily(Entry.Family, Family);
  if not CheckImagePrompts(RequestObject, DescriptionEmptyText('image'),
    DescriptionTooLongFormat(), Prompt, NegativePrompt, Status, ErrorCode,
    ErrorText) then
    Exit(false);
  // Size: a preset name, else width and height, else the first preset.
  Facts := ImageConfigFacts(Entry);
  Multiple := Facts.Multiple;
  ImageMaxSize(Entry, Facts, MaxSide, MaxPixels);
  ImageDefaultSize(Entry, Width, Height);
  Node := FindRequestValue(RequestObject, 'size');
  WidthNode := FindRequestValue(RequestObject, 'width');
  HeightNode := FindRequestValue(RequestObject, 'height');
  if Node <> nil then
  begin
    if (WidthNode <> nil) or (HeightNode <> nil) or
      not (Node is TJSONString) or (Entry.Sizes = nil) then
      Exit(RefuseSize());
    SizePos := Entry.Sizes.Count - 1;
    while (SizePos >= 0) and (CompareText(Entry.Sizes.Objects[SizePos].Get(
      'name', ''), Node.AsString) <> 0) do
      Dec(SizePos);
    if SizePos < 0 then Exit(RefuseSize());
    Width := Entry.Sizes.Objects[SizePos].Get('width', Width);
    Height := Entry.Sizes.Objects[SizePos].Get('height', Height);
  end
  else if (WidthNode <> nil) or (HeightNode <> nil) then
  begin
    if not IsWebUINumberIn(WidthNode, Multiple, MaxSide, true) or
      not IsWebUINumberIn(HeightNode, Multiple, MaxSide, true) then
      Exit(RefuseSize());
    Width := WidthNode.AsInteger;
    Height := HeightNode.AsInteger;
  end;
  if (Width mod Multiple <> 0) or (Height mod Multiple <> 0) or
    (Width > MaxSide) or (Height > MaxSide) then
    Exit(RefuseSize());
  if Width * Height > MaxPixels then
    Exit(WebUIRefuse(400, 'size_too_large', Format('%d × %d pixels is more' +
      ' than this model makes well (at most %d pixels in all, twice its' +
      ' native size). Choose one of the sizes shown.', [Width, Height,
      MaxPixels]), Status, ErrorCode, ErrorText));
  Fields := TJSONObject.Create(['prompt', Prompt, 'width', Width,
    'height', Height]);
  try
    if Trim(NegativePrompt) <> '' then
      Fields.Add('negative_prompt', NegativePrompt);
    if not CheckImageAdvanced(RequestObject, Family, Fields, Status, ErrorCode,
      ErrorText) then
      Exit(false);
    if not CheckSampler(Fields) then Exit(false);
    Settings := Fields;
    Fields := nil;
    Result := true;
  finally
    Fields.Free;
  end;
end;

function IsWebUIImageEditEntry(Entry: TWebUICheckpointEntry): boolean;
begin
  Result := IsWebUIImageEntry(Entry) and Entry.CanEdit;
end;

function ImageEditArea(Entry: TWebUICheckpointEntry): integer;
begin
  Result := Entry.Defaults.Get('edit_pixels', 0);
end;

function ImageEditSteps(Entry: TWebUICheckpointEntry): integer;
begin
  Result := Entry.Defaults.Get('edit_steps', 0);
end;

procedure ImageEditOutputSize(Entry: TWebUICheckpointEntry; Width,
  Height: int64; out EditWidth, EditHeight: integer);
begin
  QwenImage21SizeForAspect(ImageEditArea(Entry), Width / Height, EditWidth,
    EditHeight);
end;

function HasImageEditFiles(Entry: TWebUICheckpointEntry; const Folder: string;
  out Reason: string): boolean;
var
  Pipeline: TQwenImage21Pipeline;
begin
  Reason := '';
  if Entry.Family <> csWebUIQwenImageFamily then
  begin
    Reason := 'family ' + Entry.Family + ' does not edit pictures';
    Exit(false);
  end;
  Pipeline := nil;
  try
    try
      // Its constructor and CheckEditSupport read JSON files only.
      Pipeline := TQwenImage21Pipeline.Create(Folder);
      Pipeline.CheckEditSupport();
      Result := true;
    except
      on E: Exception do
      begin
        Reason := E.Message;
        Result := false;
      end;
    end;
  finally
    Pipeline.Free;
  end;
end;

// "limits"."edit" of an entry that can edit (RegisterWebUIEntryLimitsAddition):
// the input as the upload store takes it, the output at area_pixels with the
// image's aspect.
procedure AddImageEditLimits(Entry: TWebUICheckpointEntry;
  Limits: TJSONObject);
var
  MaxSide, MaxPixels: integer;
begin
  if not Entry.CanEdit then exit;
  ImageMaxSize(Entry, ImageConfigFacts(Entry), MaxSide, MaxPixels);
  Limits.Add('edit', TJSONObject.Create(['area_pixels', ImageEditArea(Entry),
    'size_multiple', csQwenImage21ImageSideMultiple, 'side_max', MaxSide,
    'input_pixels_max', csWebUIMaxUploadPixels,
    'input_side_max', csWebUIMaxUploadSide,
    'upload_bytes_max', csWebUIMaxUploadBytes]));
end;

function CreateWebUIImagePipeline(const Family, Folder: string;
  const Options: TWebUIOpenCLChoice): TWebUIImagePipeline;
begin
  if Family = csWebUIStableDiffusionFamily then
    Result := TWebUIStableDiffusionPipeline.Create(Folder, Options)
  else if Family = csWebUIQwenImageFamily then
    Result := TWebUIQwenImagePipeline.Create(Folder, Options)
  else
    raise Exception.CreateFmt('"%s" is not an image model family', [Family]);
end;

{ TWebUIImagePipeline }

constructor TWebUIImagePipeline.Create(const Folder: string;
  const Options: TWebUIOpenCLChoice);
{$IFDEF OpenCL}
var
  Problem: string;
{$ENDIF}
begin
  inherited Create;
  FComputeDescription := 'CPU';
  FAppliedGuidance := 1;
  {$IFDEF OpenCL}
  if not Options.IsEnabled then exit;
  FOpenCLPlatform := Options.PlatformIndex;
  FOpenCLDevice := Options.DeviceIndex;
  FOpenCLDevices := TEasyOpenCL.Create();
  if FOpenCLDevices.SelectPlatformAndDevice(FOpenCLPlatform, FOpenCLDevice,
    Problem) then
    FComputeDescription := 'OpenCL on ' +
      FOpenCLDevices.PlatformNames[FOpenCLPlatform] + ' / ' +
      FOpenCLDevices.DeviceNames[FOpenCLDevice] + ' with the CPU'
  else
  begin
    FreeAndNil(FOpenCLDevices);
    FComputeDescription := 'CPU (' + Problem + ')';
  end;
  {$ELSE}
  if Options.IsEnabled then FComputeDescription := 'CPU (built without OpenCL)';
  {$ENDIF}
end;

destructor TWebUIImagePipeline.Destroy;
begin
  {$IFDEF OpenCL}
  FOpenCLDevices.Free;
  {$ENDIF}
  inherited Destroy;
end;

procedure TWebUIImagePipeline.DoStage(Stage: TWebUIImageStage);
begin
  if Assigned(FOnStage) then FOnStage(Stage);
end;

procedure TWebUIImagePipeline.PipelineStep(StepIndex, StepCount: integer;
  Timestep: double; Latents: TNNetVolume);
begin
  if Assigned(FOnStep) then FOnStep(StepIndex, StepCount);
end;

procedure TWebUIImagePipeline.GenerateEdit(const Prompt,
  NegativePrompt: string; Source: TNNetVolume; TargetArea: double;
  StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume);
begin
  raise Exception.Create('this model family cannot edit images');
end;

function TWebUIImagePipeline.SchedulerName(): string;
begin
  Result := '';
end;

procedure TWebUIImagePipeline.SelectSampler(SamplerPos, KarrasChoice: integer);
begin
end;

function TWebUIImagePipeline.CurrentSamplerPos(): integer;
begin
  Result := -1;
end;

function TWebUIImagePipeline.IsKarrasSampling(): boolean;
begin
  Result := false;
end;

function TWebUIImagePipeline.IsOnOpenCL(): boolean;
begin
  Result := {$IFDEF OpenCL}FOpenCLDevices <> nil{$ELSE}false{$ENDIF};
end;

{ TWebUIStableDiffusionPipeline }

constructor TWebUIStableDiffusionPipeline.Create(const Folder: string;
  const Options: TWebUIOpenCLChoice);
begin
  inherited Create(Folder, Options);
  FPipeline := TStableDiffusionPipeline.Create(Folder);
  // int8 UNet and text encoder; the image decoder (VAE) runs fp32.
  FPipeline.UNetInt8 := true;
  FPipeline.TextEncoderInt8 := true;
  FWeightFormat := 'int8 UNet and text encoder, fp32 image decoder';
  FPipeline.OnPhase := @PipelinePhase;
  FPipeline.OnStep := @PipelineStep;
  FModelSampler := FPipeline.Sampler;
  FModelAlgorithm := FPipeline.Scheduler.DPMSolverAlgorithm;
  FIsModelKarras := FPipeline.KarrasSigmas;
  {$IFDEF OpenCL}
  if FOpenCLDevices <> nil then
    FPipeline.EnableOpenCL(FOpenCLDevices.PlatformIds[FOpenCLPlatform],
      FOpenCLDevices.Devices[FOpenCLDevice]);
  {$ENDIF}
end;

destructor TWebUIStableDiffusionPipeline.Destroy;
begin
  FPipeline.Free;
  inherited Destroy;
end;

procedure TWebUIStableDiffusionPipeline.PipelinePhase(
  Phase: TStableDiffusionPipelinePhase);
begin
  // After Load the UNet and the VAE decoder borrow the kept weights
  // (WeightFileLoadCount stays); a longer prompt reads the text encoder again.
  case Phase of
    sdphLoadTextEncoder: DoStage(wisReadTextEncoder);
    sdphEncodePrompt: DoStage(wisEncodePrompt);
    sdphLoadUNet:
      if FIsLoaded then DoStage(wisBuildImageNetwork)
      else DoStage(wisReadImageNetwork);
    sdphLoadVae:
      if FIsLoaded then DoStage(wisBuildImageNetwork)
      else DoStage(wisReadDecoder);
    sdphDecode: DoStage(wisDecode);
  end;
end;

procedure TWebUIStableDiffusionPipeline.Load(Width, Height: integer);
begin
  FPipeline.LoadComponents(Width, Height);
  FIsLoaded := true;
end;

procedure TWebUIStableDiffusionPipeline.Generate(const Prompt,
  NegativePrompt: string; Width, Height, StepCount: integer; Guidance: double;
  Seed: cardinal; Image: TNNetVolume);
begin
  FPipeline.GuidanceScale := Guidance;
  FPipeline.NegativePrompt := NegativePrompt;
  // As examples/StableDiffusion: the samplers that add noise each step (Euler
  // a, DPM++ 2M SDE, LCM) draw it from the global RNG, the latents from Seed.
  RandSeed := Seed xor $9E3779B9;
  FPipeline.Generate(Prompt, Width, Height, StepCount, Seed, Image);
  // CFG runs when the scale is above 1 (an LCM UNet: never).
  FAppliedGuidance := Max(1, FPipeline.CFGGuidanceScale);
end;

function TWebUIStableDiffusionPipeline.SchedulerName(): string;
begin
  Result := FPipeline.SchedulerClassName;
end;

procedure TWebUIStableDiffusionPipeline.SelectSampler(SamplerPos,
  KarrasChoice: integer);
begin
  // As examples/StableDiffusion: SelectSampler, then KarrasSigmas.
  if SamplerPos < 0 then FPipeline.SelectSampler(FModelSampler, FModelAlgorithm)
  else
    FPipeline.SelectSampler(csNNetSamplerOptions[SamplerPos].Method,
      csNNetSamplerOptions[SamplerPos].Algorithm);
  if KarrasChoice < 0 then FPipeline.KarrasSigmas := FIsModelKarras
  else FPipeline.KarrasSigmas := KarrasChoice = 1;
end;

function TWebUIStableDiffusionPipeline.CurrentSamplerPos(): integer;
begin
  Result := NNetSamplerOptionOf(FPipeline.Sampler,
    FPipeline.Scheduler.DPMSolverAlgorithm);
end;

function TWebUIStableDiffusionPipeline.IsKarrasSampling(): boolean;
begin
  Result := FPipeline.KarrasSigmas and
    (FPipeline.Sampler in csNNetKarrasSamplerMethods);
end;

{ TWebUIQwenImagePipeline }

constructor TWebUIQwenImagePipeline.Create(const Folder: string;
  const Options: TWebUIOpenCLChoice);
begin
  inherited Create(Folder, Options);
  FFolder := IncludeTrailingPathDelimiter(Folder);
  FPipeline := TQwenImage21Pipeline.Create(Folder);
  FPipeline.TransformerFormat := qiwInt4;
  FPipeline.TextEncoderInt8 := true;
  FWeightFormat := 'int4 transformer, int8 text encoder, fp32 image decoder';
  FPipeline.OnPhase := @PipelinePhase;
  FPipeline.OnStep := @PipelineStep;
  {$IFDEF OpenCL}
  if FOpenCLDevices <> nil then
    FPipeline.EnableOpenCL(FOpenCLDevices.PlatformIds[FOpenCLPlatform],
      FOpenCLDevices.Devices[FOpenCLDevice]);
  {$ENDIF}
end;

destructor TWebUIQwenImagePipeline.Destroy;
begin
  FPipeline.Free;
  inherited Destroy;
end;

procedure TWebUIQwenImagePipeline.PipelinePhase(
  Phase: TQwenImage21PipelinePhase);
begin
  case Phase of
    qppLoadVisionTower: DoStage(wisReadVisionEncoder);
    qppLoadVaeEncoder: DoStage(wisReadImageEncoder);
    qppEncodeVision, qppEncodeImage: DoStage(wisEncodeImage);
    qppLoadTextEncoder: DoStage(wisReadTextEncoder);
    qppEncodePrompt: DoStage(wisEncodePrompt);
    qppLoadTransformer: DoStage(wisReadImageNetwork);
    qppLoadVae: DoStage(wisReadDecoder);
    qppDecode: DoStage(wisDecode);
  end;
end;

procedure TWebUIQwenImagePipeline.Load(Width, Height: integer);
var
  TokenizerFile: string;
begin
  // The parts are read per image; the word list is checked here so a
  // missing file fails the load, not the first image.
  TokenizerFile := FFolder + 'processor' + PathDelim + 'tokenizer.json';
  if not FileExists(TokenizerFile) then
    raise Exception.Create(TokenizerFile + ' is missing');
end;

procedure TWebUIQwenImagePipeline.SetGuidance(const NegativePrompt: string;
  Guidance: double; ImageCount: integer);
var
  TokenIds, TextLengths: TNeuralIntegerArray;
  DropCount: integer;
  NegativeEmbeds: TNNetVolume;
begin
  FPipeline.GuidanceScale := Guidance;
  FPipeline.ClearNegativePrompt();
  FAppliedGuidance := 1;
  // Guidance (true_cfg_scale) above 1 runs both prompts each step.
  if Guidance <= 1 then exit;
  FAppliedGuidance := Guidance;
  TextLengths := nil;
  NegativeEmbeds := TNNetVolume.Create();
  try
    if ImageCount > 0 then
    begin
      TokenIds := FPipeline.TokenizeEditPrompt(NegativePrompt, ImageCount,
        DropCount);
      FPipeline.EncodeEditTokenIds(TokenIds, DropCount, NegativeEmbeds,
        TextLengths);
    end
    else
    begin
      TokenIds := FPipeline.TokenizePrompt(NegativePrompt, DropCount);
      FPipeline.EncodeTokenIds(TokenIds, DropCount, NegativeEmbeds);
    end;
    FPipeline.SetNegativePromptEmbeds(NegativeEmbeds, TextLengths);
  finally
    NegativeEmbeds.Free;
  end;
end;

procedure TWebUIQwenImagePipeline.Generate(const Prompt,
  NegativePrompt: string; Width, Height, StepCount: integer; Guidance: double;
  Seed: cardinal; Image: TNNetVolume);
begin
  try
    SetGuidance(NegativePrompt, Guidance, 0);
    FPipeline.Generate(Prompt, Width, Height, StepCount, Seed, Image);
  finally
    FPipeline.ClearNegativePrompt();
  end;
end;

procedure TWebUIQwenImagePipeline.GenerateEdit(const Prompt,
  NegativePrompt: string; Source: TNNetVolume; TargetArea: double;
  StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume);
var
  PromptEmbeds: TNNetVolume;
  TextLengths: TNeuralIntegerArray;
begin
  // Reads JSON only: a checkpoint without its image processor config fails
  // here, before any part is read.
  FPipeline.CheckEditSupport();
  PromptEmbeds := TNNetVolume.Create();
  try
    // TQwenImage21Pipeline.GenerateEdit's order, the negative prompt after
    // the images (its template holds them).
    FPipeline.EncodeConditionImages([Source], TargetArea);
    SetGuidance(NegativePrompt, Guidance, 1);
    FPipeline.EncodeEditPrompt(Prompt, PromptEmbeds, TextLengths);
    FPipeline.GenerateEditFromEmbeds(PromptEmbeds, TextLengths,
      FPipeline.ConditionOutputWidth, FPipeline.ConditionOutputHeight,
      StepCount, Seed, Image);
  finally
    PromptEmbeds.Free;
    FPipeline.ClearNegativePrompt();
    FPipeline.ClearConditionImages();
  end;
end;

{ TWebUIImageJob }

constructor TWebUIImageJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('image', ATitle, ACatalogue, ASlot, AStore, AEntry,
    ASettings, 'png', AStepDelayMs);
  FDoingText := 'making the image';
  FSmallerText := 'Choose a smaller size or a smaller model.';
end;

procedure TWebUIImageJob.PipelineStage(Stage: TWebUIImageStage);
var
  Detail: string;
begin
  FIsReadingWeights := Stage in [wisReadTextEncoder..wisReadImageEncoder];
  if FIsReadingWeights then AddPhase(csWebUIImagePartPhases[Stage]);
  Detail := csWebUIImagePreparingText;
  if (Stage = wisBuildImageNetwork) and not FHasBuildPhase then
  begin
    Detail := Format(csWebUIImageBuildingText, [Settings.Get('width', 0),
      Settings.Get('height', 0)]);
    AddPhase(Detail);
    FHasBuildPhase := true;
  end;
  if FIsLoading then
  begin
    CheckCancelled();
    exit;
  end;
  if (Stage = wisDecode) or (FHasStepped and FIsReadingWeights) then
    ReportStep(1, FStepCount, FStepCount, csWebUIImageFinishingText)
  else if Stage = wisEncodePrompt then
    ReportStep(-1, 0, 0, csWebUIImageEncodingText)
  else if Stage = wisEncodeImage then
    ReportStep(-1, 0, 0, csWebUIImageEncodingSourceText)
  else if FIsReadingWeights or (Stage = wisBuildImageNetwork) then
    ReportStep(-1, 0, 0, Detail);
end;

procedure TWebUIImageJob.PipelineStep(StepIndex, StepCount: integer);
var
  ShownStep: integer;
begin
  FIsReadingWeights := false;
  // The ETA counts denoising steps only, not the parts read before them.
  if not FHasStepped then RestartGeneratingClock();
  FHasStepped := true;
  FRunStepCount := StepCount;
  // PNDM runs one step more than asked; the user sees the steps asked.
  ShownStep := Max(1, Min(FStepCount, Round((StepIndex + 1) * FStepCount /
    StepCount)));
  ReportStep((StepIndex + 1) / StepCount, ShownStep, FStepCount,
    Format('Step %d of %d', [ShownStep, FStepCount]));
end;

function TWebUIImageJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
var
  Pipeline: TWebUIImagePipeline;
  Loaded: TWebUIImageCheckpoint;
  OpenCL: TWebUIOpenCLChoice;
begin
  Pipeline := nil;
  FIsLoading := true;
  try
    AddPhase('Reading the settings');
    OpenCL := OpenCLChoice();
    Pipeline := CreateWebUIImagePipeline(Local.Entry.Family,
      Local.SourceDirs[0], OpenCL);
    AddPhase('Running on ' + Pipeline.ComputeDescription);
    AddPhase('Weights: ' + Pipeline.WeightFormat);
    if OpenCL.IsEnabled then
      NoteOpenCLOutcome(Pipeline.IsOnOpenCL(), Pipeline.ComputeDescription);
    Pipeline.OnStage := @PipelineStage;
    Pipeline.Load(Settings.Get('width', 0), Settings.Get('height', 0));
    Pipeline.OnStage := nil;
  except
    FIsLoading := false;
    Pipeline.Free;
    raise;
  end;
  FIsLoading := false;
  Loaded := TWebUIImageCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  Loaded.Session := Pipeline;
  Result := Loaded;
end;

procedure TWebUIImageJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Pipeline: TWebUIImagePipeline;
  Image: TNNetVolume;
  SamplerPos, KarrasChoice: integer;
  Guidance: double;
  Seed: int64;
  StartTick: QWord;
begin
  Pipeline := (Loaded as TWebUIImageCheckpoint).Session;
  FStepCount := Settings.Get('steps', DefaultStepCount());
  Guidance := Settings.Get('guidance', ImageDefaultGuidance(Entry));
  Seed := Settings.Get('seed', int64(-1));
  if Seed < 0 then Seed := PickWebUISeed();
  ImageSamplerChoice(Entry, Settings, SamplerPos, KarrasChoice);
  Pipeline.SelectSampler(SamplerPos, KarrasChoice);
  FRunStepCount := 0;
  FHasStepped := false;
  FHasBuildPhase := false;
  StartTick := GetTickCount64();
  Image := TNNetVolume.Create();
  try
    // Stop arrives through ReportStep in these events.
    Pipeline.OnStage := @PipelineStage;
    Pipeline.OnStep := @PipelineStep;
    RunPipeline(Pipeline, FStepCount, Guidance, cardinal(Seed), Image, Info);
    FIsReadingWeights := false;
    Image.Mul(255);
    SaveImageFromVolumeIntoPNGFile(Image, FileName);
    ReportProgress(1, FStepCount, FStepCount, csWebUIImageFinishingText);
    Info.Add('width', Image.SizeX);
    Info.Add('height', Image.SizeY);
  finally
    Pipeline.OnStage := nil;
    Pipeline.OnStep := nil;
    Image.Free;
  end;
  Info.Add('steps', FStepCount);
  Info.Add('step_count', FRunStepCount);
  Info.Add('guidance', WebUISettingNumber(Pipeline.AppliedGuidance));
  Info.Add('seed', Seed);
  if Pipeline.SchedulerName() <> '' then
    Info.Add('scheduler', Pipeline.SchedulerName());
  SamplerPos := Pipeline.CurrentSamplerPos();
  if SamplerPos >= 0 then
  begin
    Info.Add('sampler', csNNetSamplerOptions[SamplerPos].Id);
    Info.Add('sampler_name', csNNetSamplerOptions[SamplerPos].Name);
    Info.Add('karras_sigmas', Pipeline.IsKarrasSampling());
  end;
  Info.Add('elapsed_seconds', WebUISettingNumber(
    (GetTickCount64() - StartTick) / 1000));
end;

function TWebUIImageJob.DefaultStepCount(): integer;
begin
  Result := ImageDefaultSteps(Entry);
end;

procedure TWebUIImageJob.RunPipeline(Pipeline: TWebUIImagePipeline;
  StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume;
  Info: TJSONObject);
begin
  Pipeline.Generate(Settings.Get('prompt', ''),
    Settings.Get('negative_prompt', ''), Settings.Get('width', 0),
    Settings.Get('height', 0), StepCount, Guidance, Seed, Image);
end;

function TWebUIImageJob.EngineSettingKinds(): TWebUIEngineSettingSet;
begin
  Result := csWebUIOpenCLEngineSettings;
end;

function TWebUIImageJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The image could not be made (' + Reason + '). Change the' +
    ' description or choose a smaller size, then press Generate again.';
end;

{ TWebUIImageFeature }

constructor TWebUIImageFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore);
begin
  inherited Create(ACatalogue, AStore, '/api/image');
end;

function TWebUIImageFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Result := CheckImageRequest(FCatalogue, RequestObject, Entry, Settings,
    Status, ErrorCode, ErrorText);
end;

function TWebUIImageFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
begin
  Result := TWebUIImageJob.Create(WebUIJobTitle('Image',
    Settings.Get('prompt', '')), FCatalogue, Handler.JobSystem.CheckpointSlot,
    FStore, Entry, Settings, Handler.Options.TestStepDelayMs);
end;

{ TWebUIImageEditJob }

constructor TWebUIImageEditJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  FSource := TakeImageSourceSettings(ASettings);
  inherited Create(ATitle, ACatalogue, ASlot, AStore, AEntry, ASettings,
    AStepDelayMs);
  AddCompanion('input', 'input.png');
  FDoingText := 'editing the image';
  FSmallerText := 'Close other programs, or use a computer with more memory.';
end;

destructor TWebUIImageEditJob.Destroy;
begin
  // A job freed without running (the job system was stopping).
  DeleteImageSourceUpload(FSource);
  inherited Destroy;
end;

procedure TWebUIImageEditJob.Finished();
begin
  DeleteImageSourceUpload(FSource);
end;

function TWebUIImageEditJob.DefaultStepCount(): integer;
begin
  Result := ImageEditSteps(Entry);
end;

procedure TWebUIImageEditJob.RunPipeline(Pipeline: TWebUIImagePipeline;
  StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume;
  Info: TJSONObject);
var
  Source: TNNetVolume;
begin
  ReportStep(-1, 0, 0, csWebUIImageReadingSourceText);
  Source := TNNetVolume.Create();
  try
    ReadImageSource(FSource, Source, CompanionTempName('input.png'));
    Info.Add('input_width', Source.SizeX);
    Info.Add('input_height', Source.SizeY);
    Pipeline.GenerateEdit(Settings.Get('prompt', ''),
      Settings.Get('negative_prompt', ''), Source, ImageEditArea(Entry),
      StepCount, Guidance, Seed, Image);
  finally
    Source.Free;
  end;
end;

function TWebUIImageEditJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The image could not be edited (' + Reason + '). Change the' +
    ' instruction or choose another image, then press Edit again.';
end;

{ TWebUIImageEditFeature }

constructor TWebUIImageEditFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, csWebUIImageEditPath);
  FUploads := AUploads;
end;

function TWebUIImageEditFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Fields: TJSONObject;
  Family: TWebUIImageFamilyInfo;
  Prompt, NegativePrompt: string;
  Source: TWebUIImageSource;
  Width, Height: int64;
  EditWidth, EditHeight, MaxSide, MaxPixels: integer;
  Reason: string;
begin
  Settings := nil;
  if not FindGenerateEntry(FCatalogue, RequestObject, 'image',
    'image editing model', Entry, Status, ErrorCode, ErrorText,
    @IsWebUIImageEditEntry) then
    Exit(false);
  // Before the upload is taken: the model on disk can read images.
  if not HasImageEditFiles(Entry, Entry.SnapshotDir(0), Reason) then
    Exit(WebUIRefuse(409, 'model_files_incomplete', Format('The files of %s' +
      ' are incomplete, so it cannot edit images (%s). Download it again on' +
      ' the Models screen, then press Edit again.', [Entry.Name, Reason]),
      Status, ErrorCode, ErrorText));
  FindWebUIImageFamily(Entry.Family, Family);
  if not CheckImagePrompts(RequestObject, 'There is no instruction. Say what' +
    ' to change in the image, then press Edit.', 'The instruction has %d' +
    ' characters; the limit is %d. Shorten it and press Edit again.', Prompt,
    NegativePrompt, Status, ErrorCode, ErrorText) then
    Exit(false);
  Fields := TJSONObject.Create(['prompt', Prompt]);
  try
    if Trim(NegativePrompt) <> '' then
      Fields.Add('negative_prompt', NegativePrompt);
    if not CheckImageAdvanced(RequestObject, Family, Fields, Status, ErrorCode,
      ErrorText) then
      Exit(false);
    // Last: it takes the upload.
    if not CheckImageSourceRequest(RequestObject, FStore, FUploads, 'edit',
      'Edit', Fields, Source, Width, Height, Status, ErrorCode, ErrorText) then
      Exit(false);
    ImageEditOutputSize(Entry, Width, Height, EditWidth, EditHeight);
    ImageMaxSize(Entry, ImageConfigFacts(Entry), MaxSide, MaxPixels);
    if (EditWidth > MaxSide) or (EditHeight > MaxSide) then
    begin
      DeleteImageSourceUpload(Source);
      Exit(WebUIRefuse(400, 'image_shape_not_supported', Format('This image is' +
        ' %d × %d pixels; the edited image would be %d × %d pixels, and a side' +
        ' may be at most %d pixels. Choose an image at most %d times as wide' +
        ' as it is tall (or as tall as it is wide), or crop this one first.',
        [Width, Height, EditWidth, EditHeight, MaxSide,
        Trunc(Sqr(double(MaxSide)) / ImageEditArea(Entry))]), Status, ErrorCode,
        ErrorText));
    end;
    Settings := Fields;
    Fields := nil;
    Result := true;
  finally
    Fields.Free;
  end;
end;

function TWebUIImageEditFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
begin
  Result := TWebUIImageEditJob.Create(WebUIJobTitle('Edit',
    Settings.Get('prompt', '')), FCatalogue, Handler.JobSystem.CheckpointSlot,
    FStore, Entry, Settings, Handler.Options.TestStepDelayMs);
end;

initialization
  RegisterWebUIEntryLimitsAddition(csWebUIQwenImageFamily, @AddImageEditLimits);
end.
