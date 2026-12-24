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
//                     "sampler"?, "karras_sigmas"?, "highres_fix"?: {"scale",
//                     "strength"?}, "style"?: {"id", "strength"?}}  -> the job
//                     and to start from a picture: {"upload", "name"? |
//                     "output"}, "strength"?, "mask_upload"?
//   POST /api/image-edit  {"upload": "<id>", "name"? | "output": {"kind",
//                     "id"}, "prompt", "model"?, "negative_prompt"?,
//                     "steps"?, "guidance"?, "seed"?}  -> the job
// The HTTP thread checks the request; a TWebUIImageJob (a TWebUIGenerateJob
// of kind "image") loads the catalogue entry into the image pipeline of its
// family when needed and writes a PNG into the output store. The families
// differ only in a TWebUIImagePipeline subclass: both keep their parts
// between images (Stable Diffusion rebuilds its networks for a new size from
// the weights in memory). A TWebUIImageWithInputJob has a source image (an
// upload or an output) and makes an "image" output with the input beside it
// (<id>.input.png, "input_url"): TWebUIImageEditJob changes the source by the
// prompt, TWebUIImageStartJob starts the denoising from it, or changes only
// the part a mask upload marks (<id>.mask.png, "mask_url").

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralpretrained, neuraldiffusion,
  uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads,
  uwebuiimagestyles;

type
  // What a pipeline is doing, in the words of the job. wisBuildImageNetwork:
  // the image network and decoder rebuilt for a new size, nothing read.
  // wisReadVisionEncoder..wisEncodeImage: the source image of an edit.
  // wisApplyStyle: the text encoder and image network read again for a style.
  TWebUIImageStage = (wisReadTextEncoder, wisReadImageNetwork, wisReadDecoder,
    wisReadVisionEncoder, wisReadImageEncoder, wisApplyStyle, wisEncodePrompt,
    wisEncodeImage,
    wisBuildImageNetwork, wisDecode);
  TWebUIImageStageEvent = procedure(Stage: TWebUIImageStage) of object;
  // After denoising step StepIndex (0-based) of the StepCount the pipeline runs.
  TWebUIImageStepEvent = procedure(StepIndex, StepCount: integer) of object;
  // Where a Generate is: pass PassIndex (0-based; 1: the high res fix's) of
  // PassCount, after the StepOffset steps the earlier passes ran.
  TWebUIImagePass = record
    PassIndex, PassCount, StepOffset: integer;
  end;

  // The per-family part of the Image feature: one pipeline object.
  TWebUIImagePipeline = class(TWebUIOpenCLSession)
  private
    FOnStage: TWebUIImageStageEvent;
    FOnStep: TWebUIImageStepEvent;
  protected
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
    // Generate from Source (Width, Height, 3) of 0..255 noised to Strength
    // (above 0, at most 1). Base: raises (the family cannot).
    procedure GenerateFromImage(const Prompt, NegativePrompt: string;
      Source: TNNetVolume; Strength: double; StepCount: integer;
      Guidance: double; Seed: cardinal; Image: TNNetVolume); virtual;
    // GenerateFromImage redrawing where Mask (Source's size, RGB of 0 or 255)
    // is white; the rest is near Source, not equal to it. Base: raises.
    procedure GenerateInpaint(const Prompt, NegativePrompt: string;
      Source, Mask: TNNetVolume; Strength: double; StepCount: integer;
      Guidance: double; Seed: cardinal; Image: TNNetVolume); virtual;
    // The guidance scale the last image ran (1: none).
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
    // The high res fix of the next Generate (Scale 1: off). Base: raises
    // above 1 (the family has none).
    procedure SelectHighResFix(Scale, Strength: double); virtual;
    // The LoRA file ('': none) of the next images at Strength; loaded weights
    // are then read again for Width x Height. Base: raises unless ''.
    procedure SelectStyle(const FileName: string; Strength: double; Width,
      Height: integer); virtual;
    // During Generate; base: pass 0 of 1.
    function CurrentPass(): TWebUIImagePass; virtual;
    // The step events of a run of StepCount that starts from an image at
    // Strength (also the high res fix's pass), with the selected sampler. Base: 0.
    function Img2ImgStepCount(StepCount: integer; Strength: double): integer;
      virtual;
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
    FIsEncodingImage: boolean;  // GenerateFromImage before its first step
    FIsApplyingStyle: boolean;  // SelectStyle reads the weights again
    FStyleFile: string;         // the selected style; '': none
    FStyleStrength: double;
    // The scheduler config's choice, which SelectSampler(-1, -1) restores.
    FModelSampler: TNNetSamplerMethod;
    FModelAlgorithm: TNNetDPMSolverAlgorithm;
    FIsModelKarras: boolean;
    // Restarts the global RNG at the first denoise: the step noise's seed.
    FStepNoiseSeed: cardinal;
    // Gives Conditioner the image sample noise of FStepNoiseSeed, then sets
    // FStepNoiseSeed to a seed drawn after that noise.
    procedure SetSampleNoise(Conditioner: TStableDiffusionImg2Img; Width,
      Height: integer);
    procedure PipelinePhase(Phase: TStableDiffusionPipelinePhase);
    // Generate at Source's size with Conditioner, given Source and Strength,
    // as the pipeline's Conditioner; the caller frees Conditioner.
    procedure GenerateWithConditioner(Conditioner: TStableDiffusionImg2Img;
      const Prompt, NegativePrompt: string; Source: TNNetVolume;
      Strength: double; StepCount: integer; Guidance: double; Seed: cardinal;
      Image: TNNetVolume);
  public
    constructor Create(const Folder: string;
      const Options: TWebUIOpenCLChoice); override;
    destructor Destroy; override;
    procedure Load(Width, Height: integer); override;
    procedure Generate(const Prompt, NegativePrompt: string; Width, Height,
      StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume);
      override;
    // Generate with a TStableDiffusionImg2Img as the pipeline's Conditioner.
    procedure GenerateFromImage(const Prompt, NegativePrompt: string;
      Source: TNNetVolume; Strength: double; StepCount: integer;
      Guidance: double; Seed: cardinal; Image: TNNetVolume); override;
    // Generate with a TStableDiffusionInpainter as the pipeline's Conditioner.
    procedure GenerateInpaint(const Prompt, NegativePrompt: string;
      Source, Mask: TNNetVolume; Strength: double; StepCount: integer;
      Guidance: double; Seed: cardinal; Image: TNNetVolume); override;
    function SchedulerName(): string; override;
    // Sets the pipeline's Sampler and KarrasSigmas; no file is read.
    procedure SelectSampler(SamplerPos, KarrasChoice: integer); override;
    function CurrentSamplerPos(): integer; override;
    function IsKarrasSampling(): boolean; override;
    // Sets the pipeline's HighResScale and HighResStrength.
    procedure SelectHighResFix(Scale, Strength: double); override;
    // Nothing when unchanged. Raises EPretrainedLoRAMismatch, the loaded
    // weights kept; after any other exception the pipeline cannot be used.
    procedure SelectStyle(const FileName: string; Strength: double; Width,
      Height: integer); override;
    // GeneratePassIndex, GeneratePassCount and GenerateStepOffset.
    function CurrentPass(): TWebUIImagePass; override;
    function Img2ImgStepCount(StepCount: integer; Strength: double): integer;
      override;
  end;

  // Qwen-Image 2.1: int4 transformer, int8 text encoder, fp32 VAE decoder,
  // all kept loaded (LoadComponents); the last prompts' embeds are kept too.
  TWebUIQwenImagePipeline = class(TWebUIImagePipeline)
  private
    FPipeline: TQwenImage21Pipeline;
    FFolder: string;
    // The text-to-image prompt (0) and negative prompt (1) last encoded.
    FKeptPromptTexts: array[0..1] of string;
    FKeptPromptEmbeds: array[0..1] of TNNetVolume;
    procedure PipelinePhase(Phase: TQwenImage21PipelinePhase);
    // Embeds of the text-to-image Text; the text encoder runs only when Text
    // is not the one last encoded in Slot (0: prompt, 1: negative prompt).
    procedure EncodeKeptPrompt(const Text: string; Slot: integer;
      Embeds: TNNetVolume);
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
    FPipeline: TWebUIImagePipeline;  // during Generate
    FStepCount: integer;       // the denoising steps the user sees
    FHighResStepCount: integer;  // the high res fix pass's steps; 0: none
    FHighResWidth, FHighResHeight: integer;
    FRunStepCount: integer;    // the pipeline's steps (PNDM: one more)
    FFraction: double;         // the last step's
    FShownStep: integer;
    FHasStepped: boolean;
    FIsEnlarging: boolean;     // the high res fix's first decode has begun
    FIsLoading: boolean;       // inside LoadCheckpoint
    FBuildPhase: string;       // this image's last rebuild line in the log
    FIsSelectingStyle: boolean;  // a failure leaves the pipeline unusable
    FStyles: TWebUIImageStyleStore;  // of the reservation of FStyleId
    FStyleId: string;          // '': no style reserved
    procedure ReleaseStyle();
    // Settings.style (or none) for Pipeline; a style that does not fit it
    // becomes the user's sentence.
    procedure SelectStyle(Pipeline: TWebUIImagePipeline);
    procedure PipelineStage(Stage: TWebUIImageStage);
    procedure PipelineStep(StepIndex, StepCount: integer);
    // The steps both passes are asked to run, as the user sees them.
    function ShownStepCount(): integer;
    // The advice of the out-of-memory sentences, and the sentence of a failed
    // graphics card call (ENeuralOpenCLFailure).
    function ImageSmallerText(): string;
    function OpenCLFailureText(): string;
    // The size the nets build for: the high res fix's from its first decode on.
    procedure PassSize(out Width, Height: integer);
  protected
    FEncodingSourceText: string;  // the detail of wisEncodeImage
    // The steps of a request without "steps".
    function DefaultStepCount(): integer; virtual;
    // The steps shown of the StepCount asked: all of them.
    function PlannedStepCount(Pipeline: TWebUIImagePipeline;
      StepCount: integer): integer; virtual;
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
    procedure Finished(); override;
  public
    // The OpenCL choice is the engine settings' (EngineSettings).
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
    destructor Destroy; override;
    // Takes over the reservation of Settings.style in Styles; ends with the job.
    procedure TakeStyle(Styles: TWebUIImageStyleStore);
  end;

  // An image job with a source image, kept beside the output as its input;
  // the upload is deleted when the job ends.
  TWebUIImageWithInputJob = class(TWebUIImageJob)
  private
    FSource: TWebUISourceFile;
  protected
    // ReadImageSource into Source and the input; Info gets the size read.
    procedure ReadSource(Source: TNNetVolume; Info: TJSONObject);
    procedure Finished(); override;
  public
    // ASettings carries the source (CheckImageSourceRequest); the
    // constructor takes its file out (TakeSourceFileSettings).
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // Draws Settings.prompt starting from the source image, which Settings.strength
  // changes; the input becomes the picture used: cropped, at the output's size.
  // With a mask only the marked part changes, and the mask is kept beside it.
  TWebUIImageStartJob = class(TWebUIImageWithInputJob)
  private
    FMask: TWebUISourceFile;  // FileName '': the whole picture changes
  protected
    procedure Finished(); override;
    // The steps that Settings.strength leaves.
    function PlannedStepCount(Pipeline: TWebUIImagePipeline;
      StepCount: integer): integer; override;
    procedure RunPipeline(Pipeline: TWebUIImagePipeline; StepCount: integer;
      Guidance: double; Seed: cardinal; Image: TNNetVolume;
      Info: TJSONObject); override;
  public
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
    destructor Destroy; override;
  end;

  // Changes the source image by Settings.prompt.
  TWebUIImageEditJob = class(TWebUIImageWithInputJob)
  protected
    // The entry's defaults.edit_steps.
    function DefaultStepCount(): integer; override;
    procedure RunPipeline(Pipeline: TWebUIImagePipeline; StepCount: integer;
      Guidance: double; Seed: cardinal; Image: TNNetVolume;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
  public
    constructor Create(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer);
  end;

  // POST /api/image. The catalogue and the stores are not owned.
  TWebUIImageFeature = class(TWebUIGenerateFeature)
  private
    FUploads: TWebUIUploadStore;
    FStyles: TWebUIImageStyleStore;
    // "mask_upload" for a source of SourceWidth x SourceHeight and the image
    // size of Settings, without taking it; false with the refusal.
    function CheckMask(RequestObject, Settings: TJSONObject; SourceWidth,
      SourceHeight: int64; out Status: integer;
      out ErrorCode, ErrorText: string): boolean;
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
    function CreateJob(Entry: TWebUICheckpointEntry;
      Settings: TJSONObject): TWebUIGenerateJob; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
      AStyles: TWebUIImageStyleStore);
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
  // The details while a source image is read, and while an edit's is encoded.
  csWebUIImageReadingSourceText = 'Reading the image';
  csWebUIImageEncodingSourceText = 'Reading the image to edit';
  // The phase line and detail of a Stable Diffusion rebuild for a new size.
  csWebUIImageBuildingText = 'Preparing for the new size %d × %d';
  // The phase line and detail while SelectStyle reads the weights again.
  csWebUIImageApplyingStyleText = 'Applying the style';
  // The detail after the last step (image decoder, PNG write).
  csWebUIImageFinishingText = 'Finishing the image';
  // The details of the high res fix: a step of the first pass, the decode and
  // enlargement between the passes, the refining pass's build and its step.
  csWebUIImagePassStepText = 'Pass %d of %d · step %d of %d';
  csWebUIImageEnlargingText = 'Pass %d of %d: enlarging to %d × %d';
  csWebUIImagePreparingPassText = 'Pass %d of %d: preparing for %d × %d';
  csWebUIImageRefiningStepText = 'Pass %d of %d: refining at %d × %d · step' +
    ' %d of %d';
  // The phase line of each part a pipeline reads.
  csWebUIImagePartPhases: array[wisReadTextEncoder..wisReadImageEncoder] of
    string = ('Reading the text encoder', 'Reading the image network',
     'Reading the image decoder', 'Reading the vision encoder',
     'Reading the image encoder');

// Checks a POST /api/image body: true with Entry and Settings (prompt, width,
// height, the fields given, strengths resolved; caller frees). HasSource: it
// names a picture to start from, which CheckImageSourceRequest then takes.
// True with a Settings.style: it is reserved in Styles.
function CheckImageRequest(Catalogue: TWebUICheckpointCatalogue;
  Styles: TWebUIImageStyleStore;
  RequestObject: TJSONObject; out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out HasSource: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
// The size the high res fix at Scale makes of Width x Height: each side as
// TStableDiffusionPipeline.HighResSizeFor rounds it (HighResSide).
procedure ImageHighResSize(Entry: TWebUICheckpointEntry; Width, Height: integer;
  Scale: double; out HighResWidth, HighResHeight: integer);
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
  Math, ncapproval, neuraldatasets, neuralhftokenizer, neuralimageresize
  {$IF DEFINED(LINUX) AND NOT DEFINED(ANDROID)}, dynlibs{$ENDIF};

const
  // The mask's file in the settings of a new TWebUIImageStartJob, which takes
  // it out again (as TakeSourceFileSettings does the source's).
  csMaskFileField = '_mask_file';
  csMaskGoneText = 'The marking is no longer on the server. Mark the part' +
    ' again.';

function RefuseMaskNotOffered(Entry: TWebUICheckpointEntry; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
begin
  Result := WebUIRefuse(400, 'mask_not_offered', Format('%s cannot change only' +
    ' a part of an image here.', [Entry.Name]), Status, ErrorCode, ErrorText);
end;

// The largest centred part of a SourceWidth x SourceHeight picture with the
// shape of Width x Height.
procedure CentredCrop(SourceWidth, SourceHeight, Width, Height: integer;
  out CropX, CropY, CropWidth, CropHeight: integer);
begin
  CropWidth := EnsureRange(Round(SourceHeight * Width / Height), 1, SourceWidth);
  CropHeight := EnsureRange(Round(SourceWidth * Height / Width), 1,
    SourceHeight);
  CropX := (SourceWidth - CropWidth) div 2;
  CropY := (SourceHeight - CropHeight) div 2;
end;

// Fitted := Mask's CentredCrop at Width x Height, RGB of 0 or 255: white where
// any pixel it covers is (128 up), so thin strokes stay. False: nothing white.
function FitMask(Mask, Fitted: TNNetVolume; Width, Height: integer): boolean;
var
  CropX, CropY, CropWidth, CropHeight, X, Y, MaxX, MaxY, SourceY, LastSourceY,
    PixelPos, LastPixelPos, FittedPos: integer;
  IsMarked: boolean;
begin
  CentredCrop(Mask.SizeX, Mask.SizeY, Width, Height, CropX, CropY, CropWidth,
    CropHeight);
  Fitted.ReSize(Width, Height, 3);
  Result := false;
  FittedPos := 0;
  MaxX := Width - 1;
  MaxY := Height - 1;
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
      Fitted.FData[FittedPos] := 255 * Ord(IsMarked);
      Fitted.FData[FittedPos + 1] := Fitted.FData[FittedPos];
      Fitted.FData[FittedPos + 2] := Fitted.FData[FittedPos];
      Inc(FittedPos, 3);
      if IsMarked then Result := true;
    end;
end;

// glibc keeps what the compute thread freed (the read weights, the nets of the
// last size) in its arena; malloc_trim, looked up so musl libc still links.
procedure ReturnFreedHostMemory();
{$IF DEFINED(LINUX) AND NOT DEFINED(ANDROID)}
type
  TMallocTrim = function(Pad: PtrUInt): longint; cdecl;
var
  LibC: TLibHandle;
  MallocTrim: TMallocTrim;
begin
  LibC := LoadLibrary('libc.so.6');
  if LibC = NilHandle then exit;
  MallocTrim := TMallocTrim(GetProcedureAddress(LibC, 'malloc_trim'));
  if Assigned(MallocTrim) then MallocTrim(0);
  UnloadLibrary(LibC);
end;
{$ELSE}
begin
end;
{$ENDIF}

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

// True when a run from an image at Strength (also the high res fix's pass)
// has a step: Img2ImgStartStep raises when none; no pipeline is needed.
function HasImg2ImgStep(StepCount: integer; Strength: double): boolean;
begin
  try
    TNNetDiffusionScheduler.Img2ImgStartStep(StepCount, Strength);
    Result := true;
  except
    on Exception do Result := false;
  end;
end;

procedure ImageHighResSize(Entry: TWebUICheckpointEntry; Width, Height: integer;
  Scale: double; out HighResWidth, HighResHeight: integer);
var
  Multiple: integer;
begin
  // The VAE scale factor once the checkpoint is on disk (ImageConfigFacts).
  Multiple := ImageConfigFacts(Entry).Multiple;
  HighResWidth := HighResSide(Width, Scale, Multiple);
  HighResHeight := HighResSide(Height, Scale, Multiple);
end;

function CheckImageRequest(Catalogue: TWebUICheckpointCatalogue;
  Styles: TWebUIImageStyleStore; RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry;
  out Settings: TJSONObject; out HasSource: boolean; out Status: integer;
  out ErrorCode, ErrorText: string): boolean;
var
  Node, WidthNode, HeightNode: TJSONData;
  Prompt, NegativePrompt: string;
  Width, Height, Multiple, SizePos, MaxSide, MaxPixels: integer;
  Family: TWebUIImageFamilyInfo;
  Facts: TWebUIImageConfigFacts;
  Fields: TJSONObject;
  HasMask: boolean;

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
    if HasMask and (KarrasNode <> nil) and KarrasNode.AsBoolean then
      Exit(WebUIRefuse(400, 'karras_sigmas_unused', 'Changing only a part of' +
        ' an image does not use the Karras schedule. Turn "Karras schedule"' +
        ' off under Advanced, or remove the marking.', Status, ErrorCode,
        ErrorText));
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

  // "highres_fix" into Fields with its strength resolved; the enlarged
  // sides within side_max, at least one refining step.
  function CheckHighResFix(Fields: TJSONObject): boolean;
  var
    HighResNode, ScaleNode, StrengthNode: TJSONData;
    Scale, Strength, DefaultScale: double;
    HighResWidth, HighResHeight, StepCount, FieldCount: integer;
  begin
    HighResNode := FindRequestValue(RequestObject, 'highres_fix');
    if HighResNode = nil then Exit(true);
    if not Family.HasHighResFix then
      Exit(WebUIRefuse(400, 'highres_fix_not_offered', Format('%s has no high' +
        ' res fix. Leave "highres_fix" out for this model.', [Entry.Name]),
        Status, ErrorCode, ErrorText));
    ScaleNode := nil;
    StrengthNode := nil;
    FieldCount := 0;
    if HighResNode is TJSONObject then
    begin
      ScaleNode := TJSONObject(HighResNode).Find('scale');
      StrengthNode := TJSONObject(HighResNode).Find('strength');
      FieldCount := TJSONObject(HighResNode).Count;
    end;
    if (ScaleNode = nil) or (FieldCount > 1 + Ord(StrengthNode <> nil)) then
      Exit(WebUIRefuse(400, 'highres_fix_invalid', '"highres_fix" must be an' +
        ' object with "scale" and, if wanted, "strength". Turn "High res fix"' +
        ' off, or choose its scale again.', Status, ErrorCode, ErrorText));
    // The values are stored and run rounded (WebUISettingNumber): checked so.
    Scale := 0;
    if ScaleNode is TJSONNumber then
      Scale := WebUISettingNumber(ScaleNode.AsFloat);
    if not ((Scale > 1) and (Scale <= csWebUIImageMaxHighResScale)) then
      Exit(WebUIRefuse(400, 'highres_scale_out_of_range', Format('The high res' +
        ' fix scale must be a number above 1 and at most %g. Turn "High res' +
        ' fix" on again to use the scale the page offers.',
        [csWebUIImageMaxHighResScale]), Status, ErrorCode, ErrorText));
    ImageHighResDefaults(Entry, DefaultScale, Strength);
    if (StrengthNode <> nil) and not (StrengthNode is TJSONNull) then
    begin
      Strength := -1;
      if StrengthNode is TJSONNumber then
        Strength := WebUISettingNumber(StrengthNode.AsFloat);
      if not ((Strength > 0) and (Strength <= 1)) then
      begin
        ImageHighResDefaults(Entry, DefaultScale, Strength);
        Exit(WebUIRefuse(400, 'highres_strength_out_of_range', Format('The' +
          ' high res fix strength must be a number above 0 and at most 1.' +
          ' Leave "strength" out for the model''s default (%.6g).', [Strength]),
          Status, ErrorCode, ErrorText));
      end;
    end;
    ImageHighResSize(Entry, Width, Height, Scale, HighResWidth, HighResHeight);
    if (HighResWidth = Width) and (HighResHeight = Height) then
      Exit(WebUIRefuse(400, 'highres_size_unchanged', Format('At %.6g the high' +
        ' res fix leaves %d × %d pixels as they are. Choose a larger scale, or' +
        ' turn "High res fix" off.', [Scale, Width, Height]), Status, ErrorCode,
        ErrorText));
    if (HighResWidth > MaxSide) or (HighResHeight > MaxSide) then
      Exit(WebUIRefuse(400, 'highres_size_too_large', Format('With the high' +
        ' res fix, %d × %d pixels become %d × %d pixels; a side may be at most' +
        ' %d pixels. Choose a smaller size, or turn "High res fix" off.', [Width, Height, HighResWidth, HighResHeight, MaxSide]), Status,
        ErrorCode, ErrorText));
    StepCount := Fields.Get('steps', ImageDefaultSteps(Entry));
    if not HasImg2ImgStep(StepCount, Strength) then
      Exit(WebUIRefuse(400, 'highres_steps_too_few', Format('The high res fix' +
        ' refines with Steps times its strength (%d × %.6g), rounded down, which' +
        ' leaves no step. Raise Steps under Advanced, or turn "High res fix"' +
        ' off.', [StepCount, Strength]), Status, ErrorCode, ErrorText));
    Fields.Add('highres_fix', TJSONObject.Create(['scale', Scale, 'strength',
      Strength]));
    Result := true;
  end;

  // "strength" of a picture to start from into Fields, resolved. The picture
  // itself is checked last, by the caller: that takes the upload.
  function CheckStartImage(Fields: TJSONObject): boolean;
  var
    StrengthNode: TJSONData;
    Strength: double;
    StepCount: integer;
  begin
    StrengthNode := FindRequestValue(RequestObject, 'strength');
    if not HasSource and (StrengthNode = nil) then Exit(true);
    if not Family.HasStartImage then
      Exit(WebUIRefuse(400, 'start_image_not_offered', Format('%s cannot start' +
        ' from an image here. Leave "upload", "output" and "strength" out for' +
        ' this model.', [Entry.Name]), Status, ErrorCode, ErrorText));
    if not HasSource then
      Exit(WebUIRefuse(400, 'strength_without_image', '"strength" says how much' +
        ' to change an image, and no image was given. Choose an image, or leave' +
        ' "strength" out.', Status, ErrorCode, ErrorText));
    Strength := csWebUIImageDefaultStartStrength;
    if StrengthNode <> nil then
    begin
      Strength := -1;
      if StrengthNode is TJSONNumber then
        Strength := WebUISettingNumber(StrengthNode.AsFloat);
    end;
    if not ((Strength > 0) and (Strength <= 1)) then
      Exit(WebUIRefuse(400, 'strength_out_of_range', Format('"strength" must be' +
        ' a number above 0 and at most 1. Leave it out for the default (%.6g),' +
        ' or move "How much to change".', [csWebUIImageDefaultStartStrength]),
        Status, ErrorCode, ErrorText));
    if FindRequestValue(RequestObject, 'highres_fix') <> nil then
      Exit(WebUIRefuse(400, 'start_image_highres_fix', 'The high res fix does' +
        ' not work with an image to start from. Turn "High res fix" off, or' +
        ' remove the image.', Status, ErrorCode, ErrorText));
    StepCount := Fields.Get('steps', ImageDefaultSteps(Entry));
    if not HasImg2ImgStep(StepCount, Strength) then
      Exit(WebUIRefuse(400, 'start_image_steps_too_few', Format('An image to' +
        ' start from runs Steps times how much to change (%d × %.6g), rounded' +
        ' down, which leaves no step. Raise Steps or "How much to change".',
        [StepCount, Strength]), Status, ErrorCode, ErrorText));
    Fields.Add('strength', Strength);
    Result := true;
  end;

  // "style" into Fields with its name and strength; reserves the style.
  function CheckStyle(Fields: TJSONObject): boolean;
  var
    StyleNode, IdNode, StrengthNode: TJSONData;
    Style: TJSONObject;
    Strength: double;
  begin
    StyleNode := FindRequestValue(RequestObject, 'style');
    if StyleNode = nil then Exit(true);
    if not Family.HasStyles then
      Exit(WebUIRefuse(400, 'style_not_offered', Format('%s has no styles.' +
        ' Leave "style" out for this model.', [Entry.Name]), Status, ErrorCode,
        ErrorText));
    IdNode := nil;
    StrengthNode := nil;
    if StyleNode is TJSONObject then
    begin
      IdNode := TJSONObject(StyleNode).Find('id');
      StrengthNode := TJSONObject(StyleNode).Find('strength');
    end;
    if not (IdNode is TJSONString) or (TJSONObject(StyleNode).Count > 1 +
      Ord(StrengthNode <> nil)) then
      Exit(WebUIRefuse(400, 'style_invalid', '"style" must be an object with' +
        ' "id" and, if wanted, "strength". Choose the style again.', Status,
        ErrorCode, ErrorText));
    Strength := csWebUIImageDefaultStyleStrength;
    if (StrengthNode <> nil) and not (StrengthNode is TJSONNull) then
    begin
      Strength := -1;
      if StrengthNode is TJSONNumber then
        Strength := WebUISettingNumber(StrengthNode.AsFloat);
    end;
    if not ((Strength >= csWebUIImageMinStyleStrength) and
      (Strength <= csWebUIImageMaxStyleStrength)) then
      Exit(WebUIRefuse(400, 'style_strength_out_of_range', Format('The style' +
        ' strength must be a number from %g to %g. Move "Style strength".',
        [csWebUIImageMinStyleStrength, csWebUIImageMaxStyleStrength]), Status,
        ErrorCode, ErrorText));
    Style := Styles.Reserve(IdNode.AsString);
    if Style = nil then
      Exit(WebUIRefuse(404, 'style_unknown', csWebUIStyleGoneText, Status,
        ErrorCode, ErrorText));
    Fields.Add('style', TJSONObject.Create(['id', Style.Get('id', ''), 'name',
      Style.Get('name', ''), 'strength', Strength]));
    Style.Free;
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
  HasSource := (FindRequestValue(RequestObject, 'upload') <> nil) or
    (FindRequestValue(RequestObject, 'output') <> nil);
  HasMask := FindRequestValue(RequestObject, 'mask_upload') <> nil;
  if not FindGenerateEntry(Catalogue, RequestObject, 'image', 'image model',
    Entry, Status, ErrorCode, ErrorText) then
    Exit(false);
  FindWebUIImageFamily(Entry.Family, Family);
  if HasMask and not Family.HasStartImage then
    Exit(RefuseMaskNotOffered(Entry, Status, ErrorCode, ErrorText));
  if HasMask and not HasSource then
    Exit(WebUIRefuse(400, 'mask_without_image', 'A marked part needs an image' +
      ' to start from. Choose an image, or remove the marking.', Status,
      ErrorCode, ErrorText));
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
    // TStableDiffusionInpainter refuses continuous sigmas, so a default Karras
    // schedule would be dropped without a word.
    if HasMask then Fields.Booleans['karras_sigmas'] := false;
    if not CheckStartImage(Fields) then Exit(false);
    if not CheckHighResFix(Fields) then Exit(false);
    // Last: it reserves the style.
    if not CheckStyle(Fields) then Exit(false);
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
begin
  inherited Create(Options);
  FAppliedGuidance := 1;
  if IsOnOpenCL() then FComputeDescription := FComputeDescription +
    ' with the CPU';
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

procedure TWebUIImagePipeline.GenerateFromImage(const Prompt,
  NegativePrompt: string; Source: TNNetVolume; Strength: double;
  StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume);
begin
  raise Exception.Create('this model family cannot start from an image');
end;

procedure TWebUIImagePipeline.GenerateInpaint(const Prompt,
  NegativePrompt: string; Source, Mask: TNNetVolume; Strength: double;
  StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume);
begin
  raise Exception.Create('this model family cannot change a part of an image');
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

procedure TWebUIImagePipeline.SelectHighResFix(Scale, Strength: double);
begin
  if Scale <> 1 then
    raise Exception.Create('this model family has no high res fix');
end;

procedure TWebUIImagePipeline.SelectStyle(const FileName: string;
  Strength: double; Width, Height: integer);
begin
  if FileName <> '' then
    raise Exception.Create('this model family has no styles');
end;

function TWebUIImagePipeline.CurrentPass(): TWebUIImagePass;
begin
  Result.PassIndex := 0;
  Result.PassCount := 1;
  Result.StepOffset := 0;
end;

function TWebUIImagePipeline.Img2ImgStepCount(StepCount: integer;
  Strength: double): integer;
begin
  Result := 0;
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
  if IsOnOpenCL() then FPipeline.EnableOpenCL(PlatformId(), DeviceId());
  {$ENDIF}
end;

destructor TWebUIStableDiffusionPipeline.Destroy;
begin
  FPipeline.Free;
  ReturnFreedHostMemory();
  inherited Destroy;
end;

procedure TWebUIStableDiffusionPipeline.PipelinePhase(
  Phase: TStableDiffusionPipelinePhase);
begin
  // After Load the UNet and the VAE decoder borrow the kept weights
  // (WeightFileLoadCount stays); a longer prompt reads the text encoder again.
  if Phase in [sdphLoadUNet, sdphLoadVae] then ReturnFreedHostMemory();
  if FIsApplyingStyle then
  begin
    if Phase <> sdphDone then DoStage(wisApplyStyle);
    exit;
  end;
  case Phase of
    sdphLoadTextEncoder: DoStage(wisReadTextEncoder);
    sdphEncodePrompt: DoStage(wisEncodePrompt);
    sdphDenoise:
      begin
        FIsEncodingImage := false;
        // The tokenizer load and the UNet build before it draw from the global
        // RNG. The library seeds the high res fix's second pass itself.
        if FPipeline.GeneratePassIndex = 0 then RestartRandSeed(FStepNoiseSeed);
      end;
    // A start image is encoded in the load phases, also when no net is rebuilt.
    sdphLoadUNet:
      if FIsEncodingImage then DoStage(wisEncodeImage)
      else if FIsLoaded then DoStage(wisBuildImageNetwork)
      else DoStage(wisReadImageNetwork);
    sdphLoadVae:
      if FIsEncodingImage then DoStage(wisEncodeImage)
      else if FIsLoaded then DoStage(wisBuildImageNetwork)
      else DoStage(wisReadDecoder);
    sdphDecode: DoStage(wisDecode);
  end;
end;

procedure TWebUIStableDiffusionPipeline.Load(Width, Height: integer);
begin
  FPipeline.LoadComponents(Width, Height);
  FIsLoaded := true;
end;

procedure TWebUIStableDiffusionPipeline.SetSampleNoise(
  Conditioner: TStableDiffusionImg2Img; Width, Height: integer);
var
  ImageNoise, MaskedImageNoise: TNNetVolume;
begin
  ImageNoise := TNNetVolume.Create();
  MaskedImageNoise := TNNetVolume.Create();
  try
    // For the latent size only; the draws below replace the values.
    FPipeline.MakeInitialLatents(Width, Height, FStepNoiseSeed, ImageNoise);
    MaskedImageNoise.ReSize(ImageNoise);
    RestartRandSeed(FStepNoiseSeed);
    ImageNoise.RandomizeGaussian(1.0);
    if Conditioner is TStableDiffusionInpainter then
    begin
      MaskedImageNoise.RandomizeGaussian(1.0);
      TStableDiffusionInpainter(Conditioner).SetSampleNoise(ImageNoise,
        MaskedImageNoise);
    end
    else Conditioner.SetSampleNoise(ImageNoise);
    FStepNoiseSeed := cardinal(Random(High(integer)));
  finally
    MaskedImageNoise.Free;
    ImageNoise.Free;
  end;
end;

procedure TWebUIStableDiffusionPipeline.Generate(const Prompt,
  NegativePrompt: string; Width, Height, StepCount: integer; Guidance: double;
  Seed: cardinal; Image: TNNetVolume);
begin
  FPipeline.GuidanceScale := Guidance;
  FPipeline.NegativePrompt := NegativePrompt;
  // As examples/StableDiffusion: the samplers that add noise each step (Euler
  // a, DPM++ 2M SDE, LCM) draw it from the global RNG, the latents from Seed.
  FStepNoiseSeed := Seed xor $9E3779B9;
  if FPipeline.Conditioner is TStableDiffusionImg2Img then
    SetSampleNoise(TStableDiffusionImg2Img(FPipeline.Conditioner), Width,
      Height);
  FPipeline.Generate(Prompt, Width, Height, StepCount, Seed, Image);
  // CFG runs when the scale is above 1 (an LCM UNet: never).
  FAppliedGuidance := Max(1, FPipeline.CFGGuidanceScale);
end;

procedure TWebUIStableDiffusionPipeline.GenerateWithConditioner(
  Conditioner: TStableDiffusionImg2Img; const Prompt, NegativePrompt: string;
  Source: TNNetVolume; Strength: double; StepCount: integer; Guidance: double;
  Seed: cardinal; Image: TNNetVolume);
begin
  try
    Conditioner.SetImage(Source);
    Conditioner.Strength := Strength;
    FPipeline.Conditioner := Conditioner;
    FIsEncodingImage := true;
    Generate(Prompt, NegativePrompt, Source.SizeX, Source.SizeY, StepCount,
      Guidance, Seed, Image);
  finally
    FIsEncodingImage := false;
    FPipeline.Conditioner := nil;
  end;
end;

procedure TWebUIStableDiffusionPipeline.GenerateFromImage(const Prompt,
  NegativePrompt: string; Source: TNNetVolume; Strength: double;
  StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume);
var
  Img2Img: TStableDiffusionImg2Img;
begin
  Img2Img := TStableDiffusionImg2Img.Create();
  try
    GenerateWithConditioner(Img2Img, Prompt, NegativePrompt, Source, Strength,
      StepCount, Guidance, Seed, Image);
  finally
    Img2Img.Free;
  end;
end;

procedure TWebUIStableDiffusionPipeline.GenerateInpaint(const Prompt,
  NegativePrompt: string; Source, Mask: TNNetVolume; Strength: double;
  StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume);
var
  Inpainter: TStableDiffusionInpainter;
  CellMask, WholeCellMask: TNNetVolume;
begin
  // DiffusersMaskToLatentGrid reads only the top-left pixel of a latent cell:
  // a cell with any marked pixel is marked whole.
  CellMask := TNNetVolume.Create();
  WholeCellMask := TNNetVolume.Create();
  Inpainter := TStableDiffusionInpainter.Create();
  try
    FitMask(Mask, CellMask, Mask.SizeX div FPipeline.VaeScaleFactor,
      Mask.SizeY div FPipeline.VaeScaleFactor);
    FitMask(CellMask, WholeCellMask, Mask.SizeX, Mask.SizeY);
    Inpainter.SetMask(WholeCellMask);
    GenerateWithConditioner(Inpainter, Prompt, NegativePrompt, Source, Strength,
      StepCount, Guidance, Seed, Image);
  finally
    Inpainter.Free;
    WholeCellMask.Free;
    CellMask.Free;
  end;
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

procedure TWebUIStableDiffusionPipeline.SelectHighResFix(Scale,
  Strength: double);
begin
  FPipeline.HighResScale := Scale;
  FPipeline.HighResStrength := Strength;
end;

procedure TWebUIStableDiffusionPipeline.SelectStyle(const FileName: string;
  Strength: double; Width, Height: integer);
begin
  if (FileName = FStyleFile) and ((FileName = '') or
    (Strength = FStyleStrength)) then exit;
  // Before anything is freed: a refused style leaves the loaded weights.
  if FileName <> '' then FPipeline.CheckLoRA(FileName);
  FPipeline.ClearLoRAs();
  if FileName <> '' then FPipeline.AddLoRA(FileName, Strength);
  FStyleFile := FileName;
  FStyleStrength := Strength;
  if not FIsLoaded then exit;
  FIsApplyingStyle := true;
  try
    FPipeline.LoadComponents(Width, Height);
  finally
    FIsApplyingStyle := false;
  end;
end;

function TWebUIStableDiffusionPipeline.CurrentPass(): TWebUIImagePass;
begin
  Result.PassIndex := FPipeline.GeneratePassIndex;
  Result.PassCount := FPipeline.GeneratePassCount;
  Result.StepOffset := FPipeline.GenerateStepOffset;
end;

function TWebUIStableDiffusionPipeline.Img2ImgStepCount(StepCount: integer;
  Strength: double): integer;
begin
  Result := FPipeline.Img2ImgStepCount(StepCount, Strength);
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
  if IsOnOpenCL() then FPipeline.EnableOpenCL(PlatformId(), DeviceId());
  {$ENDIF}
end;

destructor TWebUIQwenImagePipeline.Destroy;
begin
  FKeptPromptEmbeds[0].Free;
  FKeptPromptEmbeds[1].Free;
  FPipeline.Free;
  ReturnFreedHostMemory();
  inherited Destroy;
end;

procedure TWebUIQwenImagePipeline.PipelinePhase(
  Phase: TQwenImage21PipelinePhase);
begin
  // qppDecode: the step nets are freed; qppDone: the image's nets before the
  // kept parts wait for the next image.
  if Phase in [qppLoadTransformer, qppLoadVae, qppDecode, qppDone] then
    ReturnFreedHostMemory();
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
  // LoadComponents skips a missing word list; checked so the load names it.
  TokenizerFile := FFolder + 'processor' + PathDelim + 'tokenizer.json';
  if not FileExists(TokenizerFile) then
    raise Exception.Create(TokenizerFile + ' is missing');
  FPipeline.LoadComponents();
end;

procedure TWebUIQwenImagePipeline.EncodeKeptPrompt(const Text: string;
  Slot: integer; Embeds: TNNetVolume);
var
  TokenIds: TNeuralIntegerArray;
  DropCount: integer;
  Encoded: TNNetVolume;
begin
  if (FKeptPromptEmbeds[Slot] = nil) or (FKeptPromptTexts[Slot] <> Text) then
  begin
    Encoded := TNNetVolume.Create();
    try
      TokenIds := FPipeline.TokenizePrompt(Text, DropCount);
      FPipeline.EncodeTokenIds(TokenIds, DropCount, Encoded);
    except
      Encoded.Free;
      raise;
    end;
    FKeptPromptEmbeds[Slot].Free;
    FKeptPromptEmbeds[Slot] := Encoded;
    FKeptPromptTexts[Slot] := Text;
  end;
  Embeds.Copy(FKeptPromptEmbeds[Slot]);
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
    else EncodeKeptPrompt(NegativePrompt, 1, NegativeEmbeds);
    FPipeline.SetNegativePromptEmbeds(NegativeEmbeds, TextLengths);
  finally
    NegativeEmbeds.Free;
  end;
end;

procedure TWebUIQwenImagePipeline.Generate(const Prompt,
  NegativePrompt: string; Width, Height, StepCount: integer; Guidance: double;
  Seed: cardinal; Image: TNNetVolume);
var
  PromptEmbeds: TNNetVolume;
begin
  // TQwenImage21Pipeline.Generate's EncodePrompt + GenerateFromEmbeds.
  PromptEmbeds := TNNetVolume.Create();
  try
    SetGuidance(NegativePrompt, Guidance, 0);
    EncodeKeptPrompt(Prompt, 0, PromptEmbeds);
    FPipeline.GenerateFromEmbeds(PromptEmbeds, Width, Height, StepCount, Seed,
      Image);
  finally
    PromptEmbeds.Free;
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
    // LoadComponents would keep them from their first use.
    FPipeline.UnloadImageEncoders();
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
  FEncodingSourceText := csWebUIImageEncodingSourceText;
  FSmallerText := ImageSmallerText();
end;

destructor TWebUIImageJob.Destroy;
begin
  // A job freed without running (the job system was stopping).
  ReleaseStyle();
  inherited Destroy;
end;

procedure TWebUIImageJob.TakeStyle(Styles: TWebUIImageStyleStore);
begin
  if Settings.Find('style') = nil then exit;
  FStyles := Styles;
  FStyleId := Settings.Objects['style'].Get('id', '');
end;

procedure TWebUIImageJob.ReleaseStyle();
begin
  if FStyleId <> '' then FStyles.Release(FStyleId);
  FStyleId := '';
end;

procedure TWebUIImageJob.Finished();
begin
  ReleaseStyle();
end;

procedure TWebUIImageJob.SelectStyle(Pipeline: TWebUIImagePipeline);
var
  Style: TJSONObject;
  FileName: string;
  Strength: double;
begin
  Style := nil;
  FileName := '';
  Strength := csWebUIImageDefaultStyleStrength;
  if FStyleId <> '' then
  begin
    Style := Settings.Objects['style'];
    FileName := FStyles.StyleFileName(FStyleId);
    Strength := Style.Get('strength', Strength);
  end;
  try
    Pipeline.SelectStyle(FileName, Strength, Settings.Get('width', 0),
      Settings.Get('height', 0));
  except
    on E: EPretrainedLoRAMismatch do
    begin
      WriteLn(MarkControlCharacters('Error: ' + E.Message, false));
      raise EWebUIOutputError.Create(Format('The style %s does not fit %s.' +
        ' Choose another style or None.', [Style.Get('name', ''), Entry.Name]));
    end;
  end;
end;

function TWebUIImageJob.ImageSmallerText(): string;
begin
  if Settings.Find('highres_fix') <> nil then
    Result := 'Turn "High res fix" off, or choose a smaller size.'
  else Result := 'Choose a smaller size or a smaller model.';
end;

function TWebUIImageJob.OpenCLFailureText(): string;
begin
  Result := 'The graphics card could not finish this image; it probably ran' +
    ' out of memory. ' + ImageSmallerText();
end;

procedure TWebUIImageJob.PipelineStage(Stage: TWebUIImageStage);
var
  Detail: string;
  Width, Height: integer;
  Pass: TWebUIImagePass;
begin
  FIsReadingWeights := Stage in [wisReadTextEncoder..wisApplyStyle];
  if Stage in [wisReadTextEncoder..wisReadImageEncoder] then
    AddPhase(csWebUIImagePartPhases[Stage]);
  Detail := csWebUIImagePreparingText;
  if Stage = wisApplyStyle then
  begin
    Detail := csWebUIImageApplyingStyleText;
    if Detail <> FBuildPhase then AddPhase(Detail);
    FBuildPhase := Detail;
  end;
  if Stage = wisBuildImageNetwork then
  begin
    PassSize(Width, Height);
    Detail := Format(csWebUIImageBuildingText, [Width, Height]);
    if Detail <> FBuildPhase then AddPhase(Detail);
    FBuildPhase := Detail;
  end;
  if FIsLoading then
  begin
    CheckCancelled();
    exit;
  end;
  Pass := FPipeline.CurrentPass();
  // Between the high res fix's passes (first decode, encoder build, encode,
  // refining UNet build) the bar keeps the steps done.
  if FHasStepped and (Pass.PassIndex + 1 < Pass.PassCount) and
    (Stage in [wisDecode, wisBuildImageNetwork]) then
  begin
    if Stage = wisDecode then FIsEnlarging := true;
    ReportStep(FFraction, FShownStep, ShownStepCount(), Format(
      csWebUIImageEnlargingText, [Pass.PassIndex + 2, Pass.PassCount,
      FHighResWidth, FHighResHeight]));
  end
  else if (Pass.PassIndex > 0) and (FShownStep <= FStepCount) and
    (Stage = wisBuildImageNetwork) then
    ReportStep(FFraction, FShownStep, ShownStepCount(), Format(
      csWebUIImagePreparingPassText, [Pass.PassIndex + 1, Pass.PassCount,
      FHighResWidth, FHighResHeight]))
  else if (Stage = wisDecode) or (FHasStepped and (FIsReadingWeights or
    (Stage = wisBuildImageNetwork))) then
    ReportStep(1, ShownStepCount(), ShownStepCount(), csWebUIImageFinishingText)
  else if Stage = wisEncodePrompt then
    ReportStep(-1, 0, 0, csWebUIImageEncodingText)
  else if Stage = wisEncodeImage then
    ReportStep(-1, 0, 0, FEncodingSourceText)
  else if FIsReadingWeights or (Stage = wisBuildImageNetwork) then
    ReportStep(-1, 0, 0, Detail);
end;

procedure TWebUIImageJob.PipelineStep(StepIndex, StepCount: integer);
var
  Pass: TWebUIImagePass;
  PassStepCount: integer;
  RefiningCost, DoneCost: double;
  Detail: string;
begin
  FIsReadingWeights := false;
  // The ETA counts denoising steps only, not the parts read before them.
  if not FHasStepped then RestartGeneratingClock();
  FHasStepped := true;
  Pass := FPipeline.CurrentPass();
  FRunStepCount := Pass.StepOffset + StepCount;
  if Pass.PassIndex = 0 then PassStepCount := FStepCount
  else PassStepCount := FHighResStepCount;
  // PNDM runs one step more than asked; the user sees the steps asked.
  FShownStep := Max(1, Min(PassStepCount, Round((StepIndex + 1) *
    PassStepCount / StepCount)));
  // The fraction (and so the ETA) counts a refining step as costly as its
  // pixels over the first pass's.
  RefiningCost := FHighResWidth * FHighResHeight / (Settings.Get('width', 1) *
    Settings.Get('height', 1));
  DoneCost := (StepIndex + 1) / StepCount * PassStepCount;
  if Pass.PassIndex > 0 then
  begin
    Inc(FShownStep, FStepCount);
    DoneCost := FStepCount + DoneCost * RefiningCost;
  end;
  FFraction := DoneCost / (FStepCount + FHighResStepCount * RefiningCost);
  if Pass.PassCount = 1 then
    Detail := Format('Step %d of %d', [FShownStep, ShownStepCount()])
  else if Pass.PassIndex = 0 then
    Detail := Format(csWebUIImagePassStepText, [1, Pass.PassCount, FShownStep,
      ShownStepCount()])
  else
    Detail := Format(csWebUIImageRefiningStepText, [Pass.PassIndex + 1,
      Pass.PassCount, FHighResWidth, FHighResHeight, FShownStep,
      ShownStepCount()]);
  ReportStep(FFraction, FShownStep, ShownStepCount(), Detail);
end;

function TWebUIImageJob.ShownStepCount(): integer;
begin
  Result := FStepCount + FHighResStepCount;
end;

procedure TWebUIImageJob.PassSize(out Width, Height: integer);
begin
  if FIsEnlarging then
  begin
    Width := FHighResWidth;
    Height := FHighResHeight;
    exit;
  end;
  Width := Settings.Get('width', 0);
  Height := Settings.Get('height', 0);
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
    ReportCompute(Pipeline.IsOnOpenCL(), Pipeline.ComputeDescription);
    AddPhase('Weights: ' + Pipeline.WeightFormat);
    // Before Load, so the weights are read once.
    SelectStyle(Pipeline);
    Pipeline.OnStage := @PipelineStage;
    Pipeline.Load(Settings.Get('width', 0), Settings.Get('height', 0));
    Pipeline.OnStage := nil;
  except
    on E: Exception do
    begin
      FIsLoading := false;
      Pipeline.Free;
      if E is ENeuralOpenCLFailure then
        raise EWebUIOutputError.Create(OpenCLFailureText());
      raise;
    end;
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
  SamplerPos, KarrasChoice, AskedStepCount: integer;
  Guidance, HighResScale, HighResStrength: double;
  Seed: int64;
  StartTick: QWord;
begin
  Pipeline := (Loaded as TWebUIImageCheckpoint).Session;
  AskedStepCount := Settings.Get('steps', DefaultStepCount());
  Guidance := Settings.Get('guidance', ImageDefaultGuidance(Entry));
  Seed := Settings.Get('seed', int64(-1));
  if Seed < 0 then Seed := PickWebUISeed();
  ImageSamplerChoice(Entry, Settings, SamplerPos, KarrasChoice);
  Pipeline.SelectSampler(SamplerPos, KarrasChoice);
  FStepCount := PlannedStepCount(Pipeline, AskedStepCount);
  // The checked request's high res fix, else Scale 1 (off).
  HighResScale := 1;
  HighResStrength := csWebUIImageDefaultHighResStrength;
  FHighResStepCount := 0;
  FHighResWidth := Settings.Get('width', 0);
  FHighResHeight := Settings.Get('height', 0);
  if Settings.Find('highres_fix') is TJSONObject then
  begin
    HighResScale := Settings.Objects['highres_fix'].Get('scale', 1.0);
    HighResStrength := Settings.Objects['highres_fix'].Get('strength',
      HighResStrength);
    ImageHighResSize(Entry, Settings.Get('width', 0), Settings.Get('height', 0),
      HighResScale, FHighResWidth, FHighResHeight);
  end;
  Pipeline.SelectHighResFix(HighResScale, HighResStrength);
  if HighResScale > 1 then
    FHighResStepCount := Pipeline.Img2ImgStepCount(AskedStepCount,
      HighResStrength);
  FRunStepCount := 0;
  FFraction := 0;
  FShownStep := 0;
  FHasStepped := false;
  FIsEnlarging := false;
  FBuildPhase := '';
  StartTick := GetTickCount64();
  Image := TNNetVolume.Create();
  FPipeline := Pipeline;
  try
    try
      // Stop arrives through ReportStep in these events.
      Pipeline.OnStage := @PipelineStage;
      Pipeline.OnStep := @PipelineStep;
      FIsSelectingStyle := true;
      FIsReadingWeights := true;
      SelectStyle(Pipeline);
      FIsSelectingStyle := false;
      FIsReadingWeights := false;
      RunPipeline(Pipeline, AskedStepCount, Guidance, cardinal(Seed), Image, Info);
    finally
      Pipeline.OnStage := nil;
      Pipeline.OnStep := nil;
      FPipeline := nil;
    end;
    FIsReadingWeights := false;
    Image.Mul(255);
    SaveImageFromVolumeIntoPNGFile(Image, FileName);
    ReportProgress(1, ShownStepCount(), ShownStepCount(),
      csWebUIImageFinishingText);
    Info.Add('width', Image.SizeX);
    Info.Add('height', Image.SizeY);
  except
    on ENeuralOpenCLFailure do
    begin
      Image.Free;
      // Its graphics card memory may hold the failed calls' buffers: the
      // next job loads the model again.
      UnloadCheckpoint();
      raise EWebUIOutputError.Create(OpenCLFailureText());
    end;
    on EOutOfMemory do
    begin
      Image.Free;
      // The kept parts leave the most room to the next try.
      UnloadCheckpoint();
      raise;
    end;
    on E: Exception do
    begin
      Image.Free;
      // EWebUIOutputError: the style does not fit, and nothing was changed.
      if FIsSelectingStyle and not (E is EWebUIOutputError) then
        UnloadCheckpoint();
      raise;
    end;
  end;
  Image.Free;
  Info.Add('steps', AskedStepCount);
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

function TWebUIImageJob.PlannedStepCount(Pipeline: TWebUIImagePipeline;
  StepCount: integer): integer;
begin
  Result := StepCount;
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
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore;
  AStyles: TWebUIImageStyleStore);
begin
  inherited Create(ACatalogue, AStore, '/api/image');
  FUploads := AUploads;
  FStyles := AStyles;
end;

function TWebUIImageFeature.CheckMask(RequestObject, Settings: TJSONObject;
  SourceWidth, SourceHeight: int64; out Status: integer;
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
  if not (MaskNode is TJSONString) or ((SourceNode is TJSONString) and
    (SourceNode.AsString = MaskNode.AsString)) then
    Exit(WebUIRefuse(400, 'mask_invalid', '"mask_upload" must be the id that' +
      ' POST /api/uploads gave for the marking, not that of the image. Mark' +
      ' the part again.', Status, ErrorCode, ErrorText));
  if not FUploads.Find(MaskNode.AsString, Upload) or (Upload.Kind <> wukImage)
  then
    Exit(WebUIRefuse(404, 'mask_unknown', csMaskGoneText, Status, ErrorCode,
      ErrorText));
  if (Upload.Width <> SourceWidth) or (Upload.Height <> SourceHeight) then
    Exit(WebUIRefuse(400, 'mask_size_mismatch', Format('The marking is %d × %d' +
      ' pixels and the image is %d × %d. Mark the part again.', [Upload.Width,
      Upload.Height, SourceWidth, SourceHeight]), Status, ErrorCode, ErrorText));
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
    IsMarked := FitMask(Mask, Fitted, Settings.Get('width', 0),
      Settings.Get('height', 0));
  finally
    Fitted.Free;
    Mask.Free;
  end;
  if not IsMarked then
    Exit(WebUIRefuse(400, 'mask_empty', 'Nothing is marked in the part of the' +
      ' image that is used. Mark what to change.', Status, ErrorCode,
      ErrorText));
  Result := true;
end;

function TWebUIImageFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  HasSource, HasMask: boolean;
  Source: TWebUISourceFile;
  Mask: TWebUIUpload;
  Width, Height: int64;

  function CheckSource(IsCheckOnly: boolean): boolean;
  begin
    Result := CheckImageSourceRequest(RequestObject, FStore, FUploads,
      'start from', 'Generate', Settings, Source, Width, Height, Status,
      ErrorCode, ErrorText, IsCheckOnly);
  end;

  // Frees the Settings of a refused request and its style's reservation.
  procedure DropSettings();
  begin
    if Settings.Find('style') <> nil then
      FStyles.Release(Settings.Objects['style'].Get('id', ''));
    FreeAndNil(Settings);
  end;

begin
  Result := CheckImageRequest(FCatalogue, FStyles, RequestObject, Entry, Settings,
    HasSource, Status, ErrorCode, ErrorText);
  if not (Result and HasSource) then exit;
  try
    // Every check before the first take: a refusal leaves both uploads waiting.
    HasMask := FindRequestValue(RequestObject, 'mask_upload') <> nil;
    if HasMask then
      Result := CheckSource({IsCheckOnly=}true) and CheckMask(RequestObject,
        Settings, Width, Height, Status, ErrorCode, ErrorText);
    Result := Result and CheckSource({IsCheckOnly=}false);
    if Result and HasMask then
    begin
      Result := FUploads.Take(RequestObject.Get('mask_upload', ''), wukImage, Mask);
      if Result then
      begin
        Settings.Add('mask', true);
        Settings.Add(csMaskFileField, Mask.FileName);
      end
      else
      begin
        DeleteSourceUpload(Source);
        WebUIRefuse(404, 'mask_unknown', csMaskGoneText, Status, ErrorCode,
          ErrorText);
      end;
    end;
  except
    // Decoding the mask can run out of memory.
    DropSettings();
    raise;
  end;
  if not Result then DropSettings();
end;

function TWebUIImageFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
var
  Title, StyleId: string;
  Job: TWebUIImageJob;
begin
  StyleId := '';
  if Settings.Find('style') <> nil then
    StyleId := Settings.Objects['style'].Get('id', '');
  try
    Title := WebUIJobTitle('Image', Settings.Get('prompt', ''));
    if Settings.Find('source') <> nil then
      Job := TWebUIImageStartJob.Create(Title, FCatalogue,
        Handler.JobSystem.CheckpointSlot, FStore, Entry, Settings,
        Handler.Options.TestStepDelayMs)
    else
      Job := TWebUIImageJob.Create(Title, FCatalogue,
        Handler.JobSystem.CheckpointSlot, FStore, Entry, Settings,
        Handler.Options.TestStepDelayMs);
  except
    // No job took over the reservation.
    FStyles.Release(StyleId);
    raise;
  end;
  Job.TakeStyle(FStyles);
  Result := Job;
end;

{ TWebUIImageWithInputJob }

constructor TWebUIImageWithInputJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  FSource := TakeSourceFileSettings(ASettings);
  inherited Create(ATitle, ACatalogue, ASlot, AStore, AEntry, ASettings,
    AStepDelayMs);
  AddCompanion('input', 'input.png');
end;

destructor TWebUIImageWithInputJob.Destroy;
begin
  // A job freed without running (the job system was stopping).
  DeleteSourceUpload(FSource);
  inherited Destroy;
end;

procedure TWebUIImageWithInputJob.Finished();
begin
  DeleteSourceUpload(FSource);
  inherited Finished();
end;

procedure TWebUIImageWithInputJob.ReadSource(Source: TNNetVolume;
  Info: TJSONObject);
begin
  ReportStep(-1, 0, 0, csWebUIImageReadingSourceText);
  ReadImageSource(FSource, Source, CompanionTempName('input.png'));
  Info.Add('input_width', Source.SizeX);
  Info.Add('input_height', Source.SizeY);
end;

{ TWebUIImageStartJob }

// Source (W, H, 3 or 4) of 0..255 becomes Width x Height RGB: the largest
// centred part of that shape, resized. Cropped first, or a strip would explode.
procedure FitStartImage(Source: TNNetVolume; Width, Height: integer);
var
  Cropped: TNNetVolume;
  CropX, CropY, CropWidth, CropHeight: integer;
begin
  CentredCrop(Source.SizeX, Source.SizeY, Width, Height, CropX, CropY,
    CropWidth, CropHeight);
  Cropped := TNNetVolume.Create();
  try
    Cropped.CopyCropping(Source, CropX, CropY, CropWidth, CropHeight);
    if Cropped.Depth = 4 then LayImageOverWhite(Cropped);
    ResizeImagePIL(Cropped, Source, Width, Height, irfLanczos,
      {RoundToBytes=}true);
  finally
    Cropped.Free;
  end;
end;

constructor TWebUIImageStartJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  FMask := Default(TWebUISourceFile);
  FMask.FileName := ASettings.Get(csMaskFileField, '');
  FMask.IsUpload := true;
  ASettings.Delete(csMaskFileField);
  inherited Create(ATitle, ACatalogue, ASlot, AStore, AEntry, ASettings,
    AStepDelayMs);
  if FMask.FileName <> '' then AddCompanion('mask', 'mask.png');
  FEncodingSourceText := csWebUIImageReadingSourceText;
end;

destructor TWebUIImageStartJob.Destroy;
begin
  DeleteSourceUpload(FMask);
  inherited Destroy;
end;

procedure TWebUIImageStartJob.Finished();
begin
  DeleteSourceUpload(FMask);
  inherited Finished();
end;

function TWebUIImageStartJob.PlannedStepCount(Pipeline: TWebUIImagePipeline;
  StepCount: integer): integer;
begin
  Result := Pipeline.Img2ImgStepCount(StepCount, Settings.Get('strength', 1.0));
end;

procedure TWebUIImageStartJob.RunPipeline(Pipeline: TWebUIImagePipeline;
  StepCount: integer; Guidance: double; Seed: cardinal; Image: TNNetVolume;
  Info: TJSONObject);
var
  Source, SentMask, Mask: TNNetVolume;
begin
  Source := TNNetVolume.Create();
  SentMask := TNNetVolume.Create();
  Mask := TNNetVolume.Create();
  try
    ReadSource(Source, Info);
    FitStartImage(Source, Settings.Get('width', 0), Settings.Get('height', 0));
    // The input is what the image started from, so before and after line up.
    SaveImageFromVolumeIntoPNGFile(Source, CompanionTempName('input.png'));
    if FMask.FileName = '' then
    begin
      Pipeline.GenerateFromImage(Settings.Get('prompt', ''),
        Settings.Get('negative_prompt', ''), Source,
        Settings.Get('strength', 1.0), StepCount, Guidance, Seed, Image);
      exit;
    end;
    LoadImageSource(FMask, SentMask);
    FitMask(SentMask, Mask, Source.SizeX, Source.SizeY);
    SentMask.ReSize(1, 1, 1);
    SaveImageFromVolumeIntoPNGFile(Mask, CompanionTempName('mask.png'),
      {pByteSamples=}true);
    Pipeline.GenerateInpaint(Settings.Get('prompt', ''),
      Settings.Get('negative_prompt', ''), Source, Mask,
      Settings.Get('strength', 1.0), StepCount, Guidance, Seed, Image);
    // The decoder redraws every pixel: outside the marking the source's own
    // come back. Image is 0..1, Source 0..255.
    Image.Mul(255);
    PasteInpaintCrop(Image, Source, Mask, 0, 0, Source.SizeX, Source.SizeY,
      irfLanczos, Image);
    Image.Mul(1 / 255);
  finally
    Mask.Free;
    SentMask.Free;
    Source.Free;
  end;
end;

{ TWebUIImageEditJob }

constructor TWebUIImageEditJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(ATitle, ACatalogue, ASlot, AStore, AEntry, ASettings,
    AStepDelayMs);
  FDoingText := 'editing the image';
  FSmallerText := 'Close other programs, or use a computer with more memory.';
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
  Source := TNNetVolume.Create();
  try
    ReadSource(Source, Info);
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
  Source: TWebUISourceFile;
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
  if FindRequestValue(RequestObject, 'mask_upload') <> nil then
    Exit(RefuseMaskNotOffered(Entry, Status, ErrorCode, ErrorText));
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
      DeleteSourceUpload(Source);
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
