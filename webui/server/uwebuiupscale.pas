unit uwebuiupscale;

(*
uwebuiupscale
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

// uwebuiupscale -- the Image Enlarge feature of WebUIServer:
//   POST /api/upscale  {"upload": "<id>", "name"?, "model"?}
//                   or {"output": {"kind": "image"|"upscale"|"cutout"|
//                       "colorize"|"blur"|"detect"|"erase", "id"}, "model"?}
// The HTTP thread checks the request and takes the upload; a TWebUIUpscaleJob
// (a TWebUIGenerateJob of kind "upscale") loads the catalogue entry of task
// "upscale" into a kept upscaler when needed, enlarges the image on the
// graphics card or the CPU (the engine settings) tile by tile into a PNG of the output store and keeps the input beside it
// (<id>.input.png, "input_url"). The upload is deleted when the job ends.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralpretrained,
  uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

const
  csWebUIUpscalePath = '/api/upscale';
  // Requests of POST /api/upscale ("limits" of GET /api/checkpoints/<id>):
  // the input image, in pixels, as the upload store takes it.
  csWebUIUpscaleMaxPixels = csWebUIMaxUploadPixels;
  csWebUIUpscaleMaxSide = csWebUIMaxUploadSide;
  // The kept CAI net's input side, and the input pixels cut from each
  // interior tile side: more than the net's receptive radius (4.5 pixels), so
  // a tiled image equals the whole-image result (no seam blending needed).
  csWebUICAISuperResolutionTileSide = 128;
  // The family's single scale (THistoricalNets.AddCAISuperResolution).
  csWebUICAISuperResolutionScale = 2;
  csWebUICAISuperResolutionTilePad = 6;

type
  // The family layer: enlarges an RGB image of 0..255 by Scale.
  TWebUIUpscaler = class(TWebUIOpenCLSession)
  public
    function Scale(): integer; virtual; abstract;
    // Image (W, H, 3) of 0..255 -> a new (W*Scale, H*Scale, 3) of 0..255
    // (caller frees); OnTile after each part. Image is not changed.
    function Upscale(Image: TNNetVolume; OnTile: TNNetTileEvent):
      TNNetVolume; virtual; abstract;
  end;

  // CAI Super Resolution (examples/SuperResolution): one net built at the
  // tile side, weights read once; a smaller image gets a net of its size
  // with those weights, kept until an image of another small size.
  TWebUICAISuperResolutionUpscaler = class(TWebUIUpscaler)
  private
    FNet: THistoricalNets;
    FReducedNet: THistoricalNets;   // nil, or the net of a side below the tile
    FTileSide, FTilePad: integer;
    // FNet, or FReducedNet built for Width x Height when a side is below the tile.
    function NetFor(Width, Height: integer): THistoricalNets;
  public
    // Reads FileName (structure, then weights) for OpenCL's device; raises
    // with the reason.
    constructor Create(const FileName: string; const OpenCL: TWebUIOpenCLChoice;
      ATileSide: integer = csWebUICAISuperResolutionTileSide;
      ATilePad: integer = csWebUICAISuperResolutionTilePad);
    destructor Destroy; override;
    function Scale(): integer; override;
    function Upscale(Image: TNNetVolume; OnTile: TNNetTileEvent):
      TNNetVolume; override;
    property TileSide: integer read FTileSide;
  end;

  // A loaded Image Enlarge checkpoint: owns its upscaler.
  TWebUIUpscaleCheckpoint = specialize TWebUISessionCheckpoint<TWebUIUpscaler>;

  // Enlarges the source image of Settings into a PNG with the input beside it.
  TWebUIUpscaleJob = class(TWebUIImageSourceJob)
  private
    FTileCount: integer;
    procedure TileStep(TileIndex, TileCount: integer);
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

  // POST /api/upscale. The catalogue and the stores are not owned.
  TWebUIUpscaleFeature = class(TWebUIImageSourceFeature)
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

// The upscaler of Entry's family on OpenCL's device; raises with the reason.
function CreateWebUIUpscaler(Entry: TWebUICheckpointEntry;
  const OpenCL: TWebUIOpenCLChoice): TWebUIUpscaler;
// The session of a TWebUIUpscaleCheckpoint for Local's entry (Image Enlarge
// and Video Enlarge); raises EWebUIOutputError with the load's sentence.
function CreateUpscaleSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
// {"scale", "pixels_max", "side_max", "upload_bytes_max", "video": {...}} of
// an upscale entry; "video" holds the limits of Video Enlarge.
function UpscaleLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;

implementation

uses
  Math, neuraldatasets, neuralimageresize;

function UpscaleLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
begin
  Result := TJSONObject.Create(['scale', csWebUICAISuperResolutionScale,
    'pixels_max', csWebUIUpscaleMaxPixels,
    'side_max', csWebUIUpscaleMaxSide,
    'upload_bytes_max', csWebUIMaxUploadBytes,
    'video', UploadedVideoLimitsJSON()]);
end;

function CreateUpscaleSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  try
    Result := CreateWebUIUpscaler(Local.Entry, OpenCL);
  except
    on E: EOutOfMemory do raise;
    on E: Exception do
      raise EWebUIOutputError.Create(BundledLoadFailureText(Local.Entry,
        E.Message));
  end;
end;

function CreateWebUIUpscaler(Entry: TWebUICheckpointEntry;
  const OpenCL: TWebUIOpenCLChoice): TWebUIUpscaler;
begin
  if Entry.Family = csWebUICAISuperResolutionFamily then
    Result := TWebUICAISuperResolutionUpscaler.Create(
      Entry.Sources[0].LocalFilePath, OpenCL)
  else
    raise Exception.CreateFmt('no upscaler for the family "%s"',
      [Entry.Family]);
end;

// True when Structure (line 1 of a .nn file) builds AddCAISuperResolution's
// layer classes and output sizes; its text format changed over the years.
function IsCAISuperResolutionStructure(const Structure: string): boolean;
var
  FileNet: TNNet;
  BuiltNet: THistoricalNets;
  LayerPos: integer;
  FileOutput, BuiltOutput: TNNetVolume;
begin
  Result := false;
  FileNet := TNNet.Create();
  BuiltNet := THistoricalNets.Create();
  try
    FileNet.LoadStructureFromString(Structure);
    if (FileNet.CountLayers() = 0) or
      (FileNet.GetFirstLayer().Output.Depth <> 3) then exit;
    BuiltNet.AddCAISuperResolution(FileNet.GetFirstLayer().Output.SizeX,
      FileNet.GetFirstLayer().Output.SizeY);
    if FileNet.CountLayers() <> BuiltNet.CountLayers() then exit;
    for LayerPos := 0 to FileNet.GetLastLayerIdx() do
    begin
      FileOutput := FileNet.Layers[LayerPos].Output;
      BuiltOutput := BuiltNet.Layers[LayerPos].Output;
      if (FileNet.Layers[LayerPos].ClassName <>
        BuiltNet.Layers[LayerPos].ClassName) or
        (FileOutput.SizeX <> BuiltOutput.SizeX) or
        (FileOutput.SizeY <> BuiltOutput.SizeY) or
        (FileOutput.Depth <> BuiltOutput.Depth) then exit;
    end;
    Result := true;
  finally
    BuiltNet.Free;
    FileNet.Free;
  end;
end;

{ TWebUICAISuperResolutionUpscaler }

constructor TWebUICAISuperResolutionUpscaler.Create(const FileName: string;
  const OpenCL: TWebUIOpenCLChoice; ATileSide, ATilePad: integer);
var
  Parts: TNNetStringList;
begin
  inherited Create(OpenCL);
  FTileSide := ATileSide;
  FTilePad := ATilePad;
  FNet := THistoricalNets.Create();
  FNet.AddCAISuperResolution(FTileSide, FTileSide);
  Parts := CreateTokenizedStringList('>');
  try
    Parts.LoadFromFile(FileName);
    if Parts.Count <> 2 then
      raise Exception.CreateFmt('the file has %d parts instead of 2',
        [Parts.Count]);
    if not IsCAISuperResolutionStructure(Parts[0]) then
      raise Exception.Create('the file holds another network');
    FNet.LoadDataFromString(Parts[1]);
  finally
    Parts.Free;
  end;
  FNet.SetTrainable(false);
  FNet.ShareHostOutputsByLiveness := true;
  EnableOpenCLOn(FNet);
end;

destructor TWebUICAISuperResolutionUpscaler.Destroy;
begin
  FReducedNet.Free;
  FNet.Free;
  inherited Destroy;
end;

function TWebUICAISuperResolutionUpscaler.Scale(): integer;
begin
  Result := csWebUICAISuperResolutionScale;
end;

function TWebUICAISuperResolutionUpscaler.NetFor(Width,
  Height: integer): THistoricalNets;
var
  NetWidth, NetHeight: integer;
begin
  if (Width >= FTileSide) and (Height >= FTileSide) then Exit(FNet);
  // A side below the tile gets a net of that side (same weights), so the
  // image is never padded with pixels it does not have.
  NetWidth := Min(Width, FTileSide);
  NetHeight := Min(Height, FTileSide);
  if (FReducedNet = nil) or
    (FReducedNet.GetFirstLayer().Output.SizeX <> NetWidth) or
    (FReducedNet.GetFirstLayer().Output.SizeY <> NetHeight) then
  begin
    FreeAndNil(FReducedNet);
    FReducedNet := THistoricalNets.Create();
    FReducedNet.AddCAISuperResolution(NetWidth, NetHeight);
    FReducedNet.CopyWeights(FNet);
    FReducedNet.SetTrainable(false);
    FReducedNet.ShareHostOutputsByLiveness := true;
    EnableOpenCLOn(FReducedNet, FNet);
  end;
  Result := FReducedNet;
end;

function TWebUICAISuperResolutionUpscaler.Upscale(Image: TNNetVolume;
  OnTile: TNNetTileEvent): TNNetVolume;
var
  Input: TNNetVolume;
begin
  Input := TNNetVolume.Create;
  try
    // examples/SuperResolution: x/64 - 2 in, (y + 2) * 64 out.
    Input.Copy(Image);
    Input.Divi(64);
    Input.Sub(2);
    Result := TiledNetCompute(NetFor(Image.SizeX, Image.SizeY), Input,
      {Overlap=}0, FTilePad, nil, OnTile);
    Result.Add(2);
    Result.Mul(64);
  finally
    Input.Free;
  end;
end;

{ TWebUIUpscaleJob }

constructor TWebUIUpscaleJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('upscale', ATitle, TWebUIUpscaleCheckpoint, ACatalogue,
    ASlot, AStore, AEntry, ASettings, AStepDelayMs);
  FDoingText := 'enlarging the image';
  FSmallerText := 'Choose a smaller image.';
end;

function TWebUIUpscaleJob.CreateSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := CreateUpscaleSession(Local, OpenCL);
end;

procedure TWebUIUpscaleJob.TileStep(TileIndex, TileCount: integer);
begin
  FTileCount := TileCount;
  ReportStep((TileIndex + 1) / TileCount, TileIndex + 1, TileCount,
    Format('Enlarging part %d of %d', [TileIndex + 1, TileCount]));
end;

procedure TWebUIUpscaleJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Upscaler: TWebUIUpscaler;
  Color, Alpha, Upscaled, Merged: TNNetVolume;
  HasAlpha: boolean;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  Upscaler := (Loaded as TWebUIUpscaleCheckpoint).Session;
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  Upscaled := nil;
  Merged := nil;
  try
    ReadSplitImageSource(Color, Alpha, HasAlpha);
    Info.Add('input_width', Color.SizeX);
    Info.Add('input_height', Color.SizeY);
    // The ETA counts the parts only.
    RestartGeneratingClock();
    FTileCount := 0;
    Upscaled := Upscaler.Upscale(Color, @TileStep);
    FreeAndNil(Color);
    AddPhase('Saving the image');
    ReportProgress(1, FTileCount, FTileCount, 'Saving the image');
    if HasAlpha then
    begin
      Merged := TNNetVolume.Create;
      MergeColorAndResizedAlpha(Upscaled, Alpha, Merged);
      FreeAndNil(Upscaled);
      SaveImageFromVolumeIntoPNGFile(Merged, FileName);
    end
    else SaveImageFromVolumeIntoPNGFile(Upscaled, FileName);
    if Merged <> nil then
    begin
      Info.Add('width', Merged.SizeX);
      Info.Add('height', Merged.SizeY);
    end
    else
    begin
      Info.Add('width', Upscaled.SizeX);
      Info.Add('height', Upscaled.SizeY);
    end;
    Info.Add('scale', Upscaler.Scale());
    Info.Add('tile_count', FTileCount);
    Info.Add('has_alpha', HasAlpha);
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    Merged.Free;
    Upscaled.Free;
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIUpscaleJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The image could not be enlarged (' + Reason + '). Choose another' +
    ' image and try again.';
end;

{ TWebUIUpscaleFeature }

constructor TWebUIUpscaleFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, AUploads, TWebUIUpscaleJob,
    csWebUIUpscalePath, 'upscale', 'image enlarge model', 'enlarge', 'Enlarge',
    'Enlarge');
end;

initialization
  RegisterWebUIEntryLimits(csWebUICAISuperResolutionFamily, @UpscaleLimitsJSON);
end.
