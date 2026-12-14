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
//                   or {"output": {"kind": "image"|"upscale", "id"}, "model"?}
// The HTTP thread checks the request and takes the upload; a TWebUIUpscaleJob
// (a TWebUIGenerateJob of kind "upscale") loads the catalogue entry of task
// "upscale" into a kept upscaler when needed, enlarges the image on the CPU
// tile by tile into a PNG of the output store and keeps the input beside it
// (<id>.input.png, "input_url"). The upload is deleted when the job ends.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralpretrained,
  uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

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
  TWebUIUpscaler = class(TObject)
  public
    function Scale(): integer; virtual; abstract;
    // Image (W, H, 3) of 0..255 -> a new (W*Scale, H*Scale, 3) of 0..255
    // (caller frees); OnTile after each part. Image is not changed.
    function Upscale(Image: TNNetVolume; OnTile: TNNetTileEvent):
      TNNetVolume; virtual; abstract;
  end;

  // CAI Super Resolution (examples/SuperResolution): one net built at the
  // tile side, weights read once; a smaller image gets a net of its size
  // sharing those weights.
  TWebUICAISuperResolutionUpscaler = class(TWebUIUpscaler)
  private
    FNet: THistoricalNets;
    FTileSide, FTilePad: integer;
  public
    // Reads FileName (structure, then weights); raises with the reason.
    constructor Create(const FileName: string;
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
  TWebUIUpscaleJob = class(TWebUIGenerateJob)
  private
    FSource: TWebUIImageSource;   // the PNG to enlarge
    FTileCount: integer;
    procedure TileStep(TileIndex, TileCount: integer);
  protected
    function LoadCheckpoint(const Local: TWebUICheckpointLocal):
      TWebUILoadedCheckpoint; override;
    procedure Generate(Loaded: TWebUILoadedCheckpoint; const FileName: string;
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

  // POST /api/upscale. The catalogue and the stores are not owned.
  TWebUIUpscaleFeature = class(TWebUIGenerateFeature)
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

// The upscaler of Entry's family; raises with the reason.
function CreateWebUIUpscaler(Entry: TWebUICheckpointEntry): TWebUIUpscaler;
// {"scale", "pixels_max", "side_max", "upload_bytes_max"} of an upscale entry.
function UpscaleLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;

implementation

uses
  Math, neuraldatasets, neuralimageresize;

function UpscaleLimitsJSON(Entry: TWebUICheckpointEntry): TJSONObject;
begin
  Result := TJSONObject.Create(['scale', csWebUICAISuperResolutionScale,
    'pixels_max', csWebUIUpscaleMaxPixels,
    'side_max', csWebUIUpscaleMaxSide,
    'upload_bytes_max', csWebUIMaxUploadBytes]);
end;

function CreateWebUIUpscaler(Entry: TWebUICheckpointEntry): TWebUIUpscaler;
begin
  if Entry.Family = csWebUICAISuperResolutionFamily then
    Result := TWebUICAISuperResolutionUpscaler.Create(
      Entry.Sources[0].BundledPath)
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
  ATileSide, ATilePad: integer);
var
  Parts: TNNetStringList;
begin
  inherited Create;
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
end;

destructor TWebUICAISuperResolutionUpscaler.Destroy;
begin
  FNet.Free;
  inherited Destroy;
end;

function TWebUICAISuperResolutionUpscaler.Scale(): integer;
begin
  Result := csWebUICAISuperResolutionScale;
end;

function TWebUICAISuperResolutionUpscaler.Upscale(Image: TNNetVolume;
  OnTile: TNNetTileEvent): TNNetVolume;
var
  Net: THistoricalNets;
  Input: TNNetVolume;
begin
  Net := FNet;
  Input := TNNetVolume.Create;
  try
    // A side below the tile gets a net of that side (same weights), so the
    // image is never padded with pixels it does not have.
    if (Image.SizeX < FTileSide) or (Image.SizeY < FTileSide) then
    begin
      Net := THistoricalNets.Create();
      Net.AddCAISuperResolution(Min(Image.SizeX, FTileSide),
        Min(Image.SizeY, FTileSide));
      Net.CopyWeights(FNet);
      Net.SetTrainable(false);
      Net.ShareHostOutputsByLiveness := true;
    end;
    // examples/SuperResolution: x/64 - 2 in, (y + 2) * 64 out.
    Input.Copy(Image);
    Input.Divi(64);
    Input.Sub(2);
    Result := TiledNetCompute(Net, Input, {Overlap=}0, FTilePad, nil, OnTile);
    Result.Add(2);
    Result.Mul(64);
  finally
    Input.Free;
    if Net <> FNet then Net.Free;
  end;
end;

{ TWebUIUpscaleJob }

constructor TWebUIUpscaleJob.Create(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  FSource := TakeImageSourceSettings(ASettings);
  inherited Create('upscale', ATitle, ACatalogue, ASlot, AStore, AEntry,
    ASettings, 'png', AStepDelayMs);
  AddCompanion('input', 'input.png');
  FDoingText := 'enlarging the image';
  FSmallerText := 'Choose a smaller image.';
end;

destructor TWebUIUpscaleJob.Destroy;
begin
  // A job freed without running (the job system was stopping).
  DeleteImageSourceUpload(FSource);
  inherited Destroy;
end;

procedure TWebUIUpscaleJob.Finished();
begin
  DeleteImageSourceUpload(FSource);
end;

function TWebUIUpscaleJob.LoadCheckpoint(const Local: TWebUICheckpointLocal):
  TWebUILoadedCheckpoint;
var
  Upscaler: TWebUIUpscaler;
  Loaded: TWebUIUpscaleCheckpoint;
begin
  AddPhase('Reading the model');
  try
    Upscaler := CreateWebUIUpscaler(Local.Entry);
  except
    on E: EOutOfMemory do raise;
    on E: Exception do
      raise EWebUIOutputError.Create(BundledLoadFailureText(Local.Entry,
        E.Message));
  end;
  AddPhase('Running on CPU');
  try
    Loaded := TWebUIUpscaleCheckpoint.Create(Local.Entry.Id, Local.Entry.Name);
  except
    Upscaler.Free;
    raise;
  end;
  Loaded.Session := Upscaler;
  Result := Loaded;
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
  Image, Color, Alpha, Upscaled, Merged: TNNetVolume;
  PixelPos, MaxPixelPos: integer;
  HasAlpha: boolean;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  Upscaler := (Loaded as TWebUIUpscaleCheckpoint).Session;
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  Image := TNNetVolume.Create;
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  Upscaled := nil;
  Merged := nil;
  try
    ReadImageSource(FSource, Image, CompanionTempName('input.png'));
    SplitColorAndAlpha(Image, Color, Alpha);
    HasAlpha := false;
    MaxPixelPos := Alpha.Size - 1;
    for PixelPos := 0 to MaxPixelPos do
      if Alpha.FData[PixelPos] < 255 then HasAlpha := true;
    Info.Add('input_width', Image.SizeX);
    Info.Add('input_height', Image.SizeY);
    FreeAndNil(Image);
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
    Image.Free;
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
  inherited Create(ACatalogue, AStore, csWebUIUpscalePath);
  FUploads := AUploads;
end;

function TWebUIUpscaleFeature.CheckRequest(RequestObject: TJSONObject;
  out Entry: TWebUICheckpointEntry; out Settings: TJSONObject;
  out Status: integer; out ErrorCode, ErrorText: string): boolean;
var
  Source: TWebUIImageSource;
  Width, Height: int64;
begin
  Settings := nil;
  if not FindGenerateEntry(FCatalogue, RequestObject, 'upscale',
    'image enlarge model', Entry, Status, ErrorCode, ErrorText) then
    Exit(false);
  Settings := TJSONObject.Create;
  Result := CheckImageSourceRequest(RequestObject, FStore, FUploads, 'enlarge',
    'Enlarge', Settings, Source, Width, Height, Status, ErrorCode, ErrorText);
  if not Result then FreeAndNil(Settings);
end;

function TWebUIUpscaleFeature.CreateJob(Entry: TWebUICheckpointEntry;
  Settings: TJSONObject): TWebUIGenerateJob;
var
  Source: TJSONObject;
  TitleText: string;
begin
  Source := TJSONObject(Settings.Objects['source']);
  if Source.Get('kind', '') = 'upload' then
    TitleText := Source.Get('name', 'image')
  else if Source.Get('kind', '') = 'image' then
    TitleText := 'image from Image'
  else TitleText := 'enlarged image';
  Result := TWebUIUpscaleJob.Create(WebUIJobTitle('Enlarge', TitleText),
    FCatalogue, Handler.JobSystem.CheckpointSlot, FStore, Entry, Settings,
    Handler.Options.TestStepDelayMs);
end;

initialization
  RegisterWebUIEntryLimits(csWebUICAISuperResolutionFamily, @UpscaleLimitsJSON);
end.
