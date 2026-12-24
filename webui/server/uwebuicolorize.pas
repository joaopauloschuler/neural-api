unit uwebuicolorize;

(*
uwebuicolorize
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

// uwebuicolorize -- the Colorize feature of WebUIServer:
//   POST /api/colorize  {"upload": "<id>", "name"?, "model"?}
//                    or {"output": {"kind": "image"|"upscale"|"cutout"|
//                        "colorize", "id"}, "model"?}
// The HTTP thread checks the request and takes the upload; a TWebUIColorizeJob
// (a TWebUIGenerateJob of kind "colorize") loads the catalogue entry of task
// "colorize" (family "ddcolor") into a kept TWebUIDDColorizer when needed and
// writes a PNG of the picture's size: its own lightness with the colours DDColor
// gives it (examples/ColorizePhoto), and its own alpha. The input stays beside
// it (<id>.input.png, "input_url"); the upload is deleted when the job ends.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, neuralvolume, neuralnetwork, neuralpretrained,
  uwebuioptions, uwebuijobs, uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

const
  csWebUIColorizePath = '/api/colorize';
  // The side of the square DDColor sees; the lightness keeps its full size.
  csWebUIColorizeNetSide = 256;
  // The files of a ddcolor entry (its one source).
  csWebUIDDColorConfigFile = 'config.json';
  csWebUIDDColorWeightsFile = 'pytorch_model.bin';

type
  // A loaded DDColor net of csWebUIColorizeNetSide, for pictures of any size.
  TWebUIDDColorizer = class(TWebUIOpenCLSession)
  private
    FNet: TNNet;
    FConfig: TDDColorConfig;
  public
    // Loads the DDColor files of Folder; raises when they are something else.
    constructor Create(const Folder: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    // Color -> Colorized (both W, H, 3 of 0..255).
    procedure Colorize(Color, Colorized: TNNetVolume);
  end;

  // A loaded Colorize checkpoint: owns its colorizer.
  TWebUIDDColorCheckpoint = specialize TWebUISessionCheckpoint<TWebUIDDColorizer>;

  // Colorizes the source picture into a PNG.
  TWebUIColorizeJob = class(TWebUIImageSourceJob)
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

  // POST /api/colorize. The catalogue and the stores are not owned.
  TWebUIColorizeFeature = class(TWebUIImageSourceFeature)
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
  end;

implementation

uses
  neuraldatasets, neuralimageresize;

{ TWebUIDDColorizer }

constructor TWebUIDDColorizer.Create(const Folder: string;
  const OpenCL: TWebUIOpenCLChoice);
begin
  inherited Create(OpenCL);
  FNet := BuildDDColorFromSafeTensors(Folder + csWebUIDDColorWeightsFile,
    FConfig, {pTrainable=}false, Folder + csWebUIDDColorConfigFile,
    csWebUIColorizeNetSide);
  FNet.ShareHostOutputsByLiveness := true;
  EnableOpenCLOn(FNet);
end;

destructor TWebUIDDColorizer.Destroy;
begin
  FNet.Free;
  inherited Destroy;
end;

procedure TWebUIDDColorizer.Colorize(Color, Colorized: TNNetVolume);
begin
  try
    DDColorColorize(FNet, FConfig, Color, Colorized);
  finally
    FNet.ReleaseHostOutputs();
  end;
end;

{ TWebUIColorizeJob }

constructor TWebUIColorizeJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create('colorize', ATitle, TWebUIDDColorCheckpoint, ACatalogue,
    ASlot, AStore, AEntry, ASettings, AStepDelayMs);
  FDoingText := 'colorizing the image';
  FSmallerText := 'Choose a smaller image.';
end;

function TWebUIColorizeJob.CreateSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := TWebUIDDColorizer.Create(IncludeTrailingPathDelimiter(
    Local.SourceDirs[0]), OpenCL);
end;

procedure TWebUIColorizeJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Colorizer: TWebUIDDColorizer;
  Color, Alpha, Colorized: TNNetVolume;
  HasAlpha: boolean;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  Colorizer := (Loaded as TWebUIDDColorCheckpoint).Session;
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  Colorized := TNNetVolume.Create;
  try
    ReadSplitImageSource(Color, Alpha, HasAlpha);
    // One pass of the net: no parts to count, so no fraction until it ends.
    RestartGeneratingClock();
    ReportStep(-1, 0, 1, 'Colorizing');
    Colorizer.Colorize(Color, Colorized);
    AddPhase('Saving the image');
    ReportProgress(1, 1, 1, 'Saving the image');
    if HasAlpha then
    begin
      // The input's colours are done with: its volume takes the RGBA picture.
      MergeColorAndResizedAlpha(Colorized, Alpha, Color);
      SaveImageFromVolumeIntoPNGFile(Color, FileName);
    end
    else SaveImageFromVolumeIntoPNGFile(Colorized, FileName);
    Info.Add('width', Colorized.SizeX);
    Info.Add('height', Colorized.SizeY);
    Info.Add('has_alpha', HasAlpha);
    Info.Add('elapsed_seconds', (GetTickCount64() - StartTick) / 1000);
  finally
    Colorized.Free;
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIColorizeJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The image could not be colorized (' + Reason + '). Choose' +
    ' another image and try again.';
end;

{ TWebUIColorizeFeature }

constructor TWebUIColorizeFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, AUploads, TWebUIColorizeJob,
    csWebUIColorizePath, 'colorize', 'colorize model', 'colorize', 'Colorize',
    'Colorize');
end;

initialization
  RegisterWebUIEntryLimits(csWebUIDDColorFamily, @UploadedImageEntryLimitsJSON);
end.
