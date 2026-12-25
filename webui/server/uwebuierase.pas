unit uwebuierase;

(*
uwebuierase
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

// uwebuierase -- the Erase feature of WebUIServer:
//   POST /api/erase  {"upload": "<id>", "name"?, "mask_upload", "model"?}
//                 or {"output": {"kind": "image"|"upscale"|"cutout"|"colorize"|
//                     "blur"|"detect"|"erase", "id"}, "mask_upload", "model"?}
// The HTTP thread checks the request and takes both uploads; a TWebUIEraseJob
// (a TWebUIGenerateJob of kind "erase") loads the catalogue entry of task
// "erase" (family "lama") into a kept TWebUILaMaEraser when needed and writes a
// PNG of the picture where LaMa filled the marked pixels from what is around
// them; every other pixel stays as it is. The input and the marking stay beside
// it ("input_url", "mask_url"); the uploads are deleted when the job ends.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralpretrained,
  uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

const
  csWebUIErasePath = '/api/erase';
  // The side of the square the net sees; its memory grows with the area.
  csWebUIEraseNetSide = 224;

type
  // A loaded LaMa net of csWebUIEraseNetSide, for pictures of any size.
  // Always on the CPU.
  TWebUILaMaEraser = class(TWebUIOpenCLSession)
  private
    FNet: TNNet;
    FConfig: TLaMaConfig;
  public
    // Builds the net from FileName (big-lama.safetensors); raises when it is
    // not a LaMa checkpoint.
    constructor Create(const FileName: string);
    destructor Destroy; override;
    // Fills the pixels of Color (W, H, 3 of 0..255) that Mask (W, H, 1 of 0 or
    // 255, not all 0) marks.
    procedure Erase(Color, Mask: TNNetVolume);
  end;

  // A loaded Erase checkpoint: owns its eraser.
  TWebUILaMaCheckpoint = specialize TWebUISessionCheckpoint<TWebUILaMaEraser>;

  // Erases the marked part of the source picture.
  TWebUIEraseJob = class(TWebUIImageSourceJob)
  private
    FMask: TWebUISourceFile;
  protected
    function CreateSession(const Local: TWebUICheckpointLocal;
      const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
      Info: TJSONObject); override;
    function GenerateFailureText(const Reason: string): string; override;
    procedure Finished(); override;
  public
    constructor CreateForSource(const ATitle: string;
      ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
      AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
      ASettings: TJSONObject; AStepDelayMs: integer); override;
    destructor Destroy; override;
  end;

  // POST /api/erase. The catalogue and the stores are not owned.
  TWebUIEraseFeature = class(TWebUIImageSourceFeature)
  protected
    function CheckRequest(RequestObject: TJSONObject;
      out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
      out Status: integer; out ErrorCode, ErrorText: string): boolean; override;
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

implementation

uses
  Math, neuraldatasets, neuralhostmemory, neuralimageresize;

{ TWebUILaMaEraser }

constructor TWebUILaMaEraser.Create(const FileName: string);
begin
  inherited Create(Default(TWebUIOpenCLChoice));
  // Not reported: a report from the CPU would mark the graphics card unusable.
  IsComputeReported := true;
  FNet := BuildLaMaFromSafeTensors(FileName, csWebUIEraseNetSide,
    csWebUIEraseNetSide, FConfig, {pTrainable=}false);
end;

destructor TWebUILaMaEraser.Destroy;
begin
  FNet.Free;
  ReturnFreedHostMemory();
  inherited Destroy;
end;

procedure TWebUILaMaEraser.Erase(Color, Mask: TNNetVolume);
var
  Part, PartMask, NetInput, FilledPart: TNNetVolume;
  X1, Y1, X2, Y2, PartSide, PartWidth, PartHeight, FitWidth,
    FitHeight: integer;
  Scale, OutputSum: double;

  // Grows [First, Last) to PartSide around its middle, inside [0, Limit).
  procedure GrowToPartSide(var First, Last: integer; Limit: integer);
  begin
    First := EnsureRange(First - (PartSide - (Last - First)) div 2, 0,
      Max(0, Limit - PartSide));
    Last := Min(First + PartSide, Limit);
  end;

begin
  // The marked square and as much again around it, at least the net's side.
  GetMaskCropRegion(Mask, 1, 1, 0, X1, Y1, X2, Y2);
  PartSide := Max(2 * Max(X2 - X1, Y2 - Y1), csWebUIEraseNetSide);
  GrowToPartSide(X1, X2, Color.SizeX);
  GrowToPartSide(Y1, Y2, Color.SizeY);
  PartWidth := X2 - X1;
  PartHeight := Y2 - Y1;
  // Not square at the edge of a narrow picture; LaMaBuildInput pads the rest.
  Scale := Min(1, csWebUIEraseNetSide / Max(PartWidth, PartHeight));
  FitWidth := Max(1, Round(PartWidth * Scale));
  FitHeight := Max(1, Round(PartHeight * Scale));
  Part := TNNetVolume.Create;
  PartMask := TNNetVolume.Create;
  NetInput := TNNetVolume.Create;
  FilledPart := TNNetVolume.Create;
  try
    Part.CopyCropping(Color, X1, Y1, PartWidth, PartHeight);
    // The box filter reads only the pixels FitMaskPart looks at, so no colour
    // of the erased thing reaches a pixel the net takes as known.
    ResizeImagePIL(Part, Part, FitWidth, FitHeight, irfBox);
    Part.Mul(1 / 255);
    FitMaskPart(Mask, X1, Y1, PartWidth, PartHeight, PartMask, FitWidth,
      FitHeight, 1);
    PartMask.Mul(1 / 255);
    LaMaBuildInput(Part, PartMask, NetInput, csWebUIEraseNetSide,
      csWebUIEraseNetSide);
    try
      FNet.Compute(NetInput);
      // The known pixels are the picture's, so the edge of the mark joins them.
      LaMaComposite(Part, PartMask, FNet.GetLastLayer().Output, FilledPart);
    finally
      FNet.ReleaseHostOutputs();
      ReturnFreedHostMemory();
    end;
    OutputSum := FilledPart.GetSum();
    if IsNan(OutputSum) or IsInfinite(OutputSum) then
      raise EWebUIOutputError.Create('the model gave numbers that are not' +
        ' finite');
    // To the part's exact size: PasteInpaintCrop would crop another shape.
    ResizeImagePIL(FilledPart, FilledPart, PartWidth, PartHeight, irfLanczos);
    PasteInpaintCrop(FilledPart, Color, Mask, X1, Y1, X2, Y2, irfLanczos, Color);
  finally
    FilledPart.Free;
    NetInput.Free;
    PartMask.Free;
    Part.Free;
  end;
end;

{ TWebUIEraseJob }

constructor TWebUIEraseJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  FMask := TakeMaskFileSettings(ASettings);
  inherited Create('erase', ATitle, TWebUILaMaCheckpoint, ACatalogue, ASlot,
    AStore, AEntry, ASettings, AStepDelayMs);
  AddCompanion('mask', 'mask.png');
  FDoingText := 'erasing the marked part';
  FSmallerText := 'Close other programs, or use a computer with more memory.';
end;

destructor TWebUIEraseJob.Destroy;
begin
  DeleteSourceUpload(FMask);
  inherited Destroy;
end;

procedure TWebUIEraseJob.Finished();
begin
  DeleteSourceUpload(FMask);
  inherited Finished();
end;

function TWebUIEraseJob.CreateSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  if (Length(Local.Entry.Sources) <> 1) or
    (Length(Local.Entry.Sources[0].FileNames) <> 1) then
    raise Exception.Create('an erase entry needs one source with one file');
  Result := TWebUILaMaEraser.Create(IncludeTrailingPathDelimiter(
    Local.SourceDirs[0]) + Local.Entry.Sources[0].FileNames[0]);
  AddPhase('Running on ' + Result.ComputeDescription);
end;

procedure TWebUIEraseJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Color, Alpha, SentMask, Mask: TNNetVolume;
  HasAlpha: boolean;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  SentMask := TNNetVolume.Create;
  Mask := TNNetVolume.Create;
  try
    ReadSplitImageSource(Color, Alpha, HasAlpha);
    if not HasAlpha then Alpha.ReSize(1, 1, 1);
    LoadImageSource(FMask, SentMask);
    FitMask(SentMask, Mask, Color.SizeX, Color.SizeY, 1);
    SentMask.ReSize(1, 1, 1);
    SaveImageFromVolumeIntoPNGFile(Mask, CompanionTempName('mask.png'));
    // One pass of the net: no parts to count, so no fraction until it ends.
    AddPhase('Erasing');
    RestartGeneratingClock();
    ReportStep(-1, 0, 1, 'Erasing');
    (Loaded as TWebUILaMaCheckpoint).Session.Erase(Color, Mask);
    AddPhase('Saving the image');
    ReportProgress(1, 1, 1, 'Saving the image');
    SaveSplitImage(Color, Alpha, HasAlpha, FileName, Info);
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    Mask.Free;
    SentMask.Free;
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIEraseJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The marked part could not be erased (' + Reason + '). Choose' +
    ' another image and try again.';
end;

{ TWebUIEraseFeature }

constructor TWebUIEraseFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, AUploads, TWebUIEraseJob,
    csWebUIErasePath, 'erase', 'erase model', 'erase from', 'Erase', 'Erase');
end;

function TWebUIEraseFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
begin
  Settings := nil;
  if not FindGenerateEntry(FCatalogue, RequestObject, FTask, FModelWord, Entry,
    Status, ErrorCode, ErrorText) then
    Exit(false);
  Settings := TJSONObject.Create;
  try
    Result := CheckMaskedImageSourceRequest(RequestObject, FStore, FUploads,
      FActionWord, FButtonName, 'Nothing is marked. Mark what to erase, then' +
      ' press Erase.', {UsedWidth=}0, {UsedHeight=}0, Settings, Status,
      ErrorCode, ErrorText);
  except
    // Decoding the mask can run out of memory.
    FreeAndNil(Settings);
    raise;
  end;
  if not Result then FreeAndNil(Settings);
end;

initialization
  RegisterWebUIEntryLimits(csWebUILaMaFamily, @UploadedImageEntryLimitsJSON);
end.
