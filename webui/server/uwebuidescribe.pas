unit uwebuidescribe;

(*
uwebuidescribe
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

// uwebuidescribe -- the Describe Pictures feature of WebUIServer:
//   POST /api/describe  {"upload": "<id>", "name"?, "model"?}
//                    or {"output": {"kind": "image"|"upscale"|"cutout"|
//                        "colorize"|"blur"|"detect"|"erase", "id"}, "model"?}
//   POST /api/describe/<id>/description  {"description": "<text>" | null}
// The HTTP thread checks the request and takes the upload; a TWebUIDescribeJob
// (a TWebUIGenerateJob of kind "describe") loads the catalogue entry of task
// "describe" (family "blip") into a kept TWebUIBlipCaptioner when needed and
// publishes the picture as the output file with one English sentence about it in
// its record. The second route puts the user's own text beside the model's
// (TWebUIOutputStore.SetDescriptionByUser). The upload goes when the job ends.

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpjson, fphttpserver, neuralvolume, neuralnetwork,
  neuralpretrained, neuralhftokenizer, uwebuioptions, uwebuihttp, uwebuijobs,
  uwebuicheckpoints, uwebuioutputs, uwebuiuploads;

const
  csWebUIDescribePath = '/api/describe';
  // The most tokens of a description, its end token included; also the length
  // of the decoder (its first token is the start token, the last is never fed).
  csWebUIDescribeMaxTokens = 30;
  // The files of a blip entry (its one source).
  csWebUIBlipConfigFile = 'config.json';
  csWebUIBlipProcessorFile = 'preprocessor_config.json';
  csWebUIBlipWeightsFile = 'pytorch_model.bin';
  csWebUIBlipTokenizerFile = 'tokenizer.json';

type
  // A loaded BLIP captioning model: picture encoder, text decoder, tokenizer.
  TWebUIBlipCaptioner = class(TWebUIOpenCLSession)
  private
    FVisionNet, FTextNet: TNNet;
    FConfig: TBlipConfig;
    FProcessor: TClipImageProcessorConfig;
    FTokenizer: TNeuralHFTokenizer;
  public
    // Loads the BLIP files of Folder; raises when they are something else.
    constructor Create(const Folder: string; const OpenCL: TWebUIOpenCLChoice);
    destructor Destroy; override;
    // The sentence about Color (W, H, 3 of 0..255), '' when the model gives
    // none; TokenCount is its length without the end token.
    function Describe(Color: TNNetVolume; out TokenCount: integer): string;
  end;

  // A loaded Describe Pictures checkpoint: owns its captioner.
  TWebUIBlipCheckpoint = specialize TWebUISessionCheckpoint<TWebUIBlipCaptioner>;

  // Describes the source picture; the picture is the output file.
  TWebUIDescribeJob = class(TWebUIImageSourceJob)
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

  // Both routes. The catalogue and the stores are not owned.
  TWebUIDescribeFeature = class(TWebUIImageSourceFeature)
  private
    procedure HandleSaveDescription(ARequest: TFPHTTPConnectionRequest;
      AResponse: TFPHTTPConnectionResponse; const PathRest: string);
  public
    constructor Create(ACatalogue: TWebUICheckpointCatalogue;
      AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
    procedure RegisterRoutes(); override;
  end;

implementation

uses
  neuralchathttp;

{ TWebUIBlipCaptioner }

constructor TWebUIBlipCaptioner.Create(const Folder: string;
  const OpenCL: TWebUIOpenCLChoice);
begin
  inherited Create(OpenCL);
  FConfig := ReadBlipConfigFromJSONFile(Folder + csWebUIBlipConfigFile);
  FProcessor := ReadClipImageProcessorConfig(Folder + csWebUIBlipProcessorFile);
  RequireStretchingProcessor(FProcessor, FConfig.ImageSize);
  FTokenizer := TNeuralHFTokenizer.Create;
  FTokenizer.LoadFromFile(Folder + csWebUIBlipTokenizerFile);
  BuildBlipForCaptioningFromSafeTensorsWithConfig(Folder +
    csWebUIBlipWeightsFile, FConfig, FVisionNet, FTextNet,
    csWebUIDescribeMaxTokens, {pTrainable=}false);
  FVisionNet.ShareHostOutputsByLiveness := true;
  EnableOpenCLOn(FVisionNet);
  EnableOpenCLOn(FTextNet, FVisionNet);
end;

destructor TWebUIBlipCaptioner.Destroy;
begin
  FTextNet.Free;
  FVisionNet.Free;
  FTokenizer.Free;
  inherited Destroy;
end;

function TWebUIBlipCaptioner.Describe(Color: TNNetVolume;
  out TokenCount: integer): string;
var
  PixelValues: TNNetVolume;
  TokenIds: TNeuralIntegerArray;
begin
  PixelValues := TNNetVolume.Create;
  try
    ClipPreprocessImage(Color, PixelValues, FProcessor);
    TokenIds := DecodeBlipCaptionGreedy(FVisionNet, FTextNet, PixelValues,
      FConfig, csWebUIDescribeMaxTokens, {Parallel=}true);
  finally
    FVisionNet.ReleaseHostOutputs();
    PixelValues.Free;
  end;
  TokenCount := Length(TokenIds);
  // The end token is the config's, not always one the tokenizer calls special.
  if (TokenCount > 0) and (TokenIds[TokenCount - 1] = FConfig.EosTokenId) then
    Dec(TokenCount);
  SetLength(TokenIds, TokenCount);
  Result := Trim(FTokenizer.Decode(TokenIds));
end;

{ TWebUIDescribeJob }

constructor TWebUIDescribeJob.CreateForSource(const ATitle: string;
  ACatalogue: TWebUICheckpointCatalogue; ASlot: TWebUICheckpointSlot;
  AStore: TWebUIOutputStore; AEntry: TWebUICheckpointEntry;
  ASettings: TJSONObject; AStepDelayMs: integer);
begin
  inherited Create(csWebUIDescribeTask, ATitle, TWebUIBlipCheckpoint,
    ACatalogue, ASlot, AStore, AEntry, ASettings, AStepDelayMs,
    {IsInputCompanion=}false);
  FDoingText := 'describing the image';
  FSmallerText := 'Choose a smaller image.';
end;

function TWebUIDescribeJob.CreateSession(const Local: TWebUICheckpointLocal;
  const OpenCL: TWebUIOpenCLChoice): TWebUIOpenCLSession;
begin
  Result := TWebUIBlipCaptioner.Create(IncludeTrailingPathDelimiter(
    Local.SourceDirs[0]), OpenCL);
end;

procedure TWebUIDescribeJob.Generate(Loaded: TWebUILoadedCheckpoint;
  const FileName: string; Info: TJSONObject);
var
  Color, Alpha: TNNetVolume;
  HasAlpha: boolean;
  Description: string;
  TokenCount: integer;
  StartTick: QWord;
begin
  StartTick := GetTickCount64();
  AddPhase('Reading the image');
  ReportStep(-1, 0, 0, 'Reading the image');
  Color := TNNetVolume.Create;
  Alpha := TNNetVolume.Create;
  try
    // The picture itself is the output file.
    ReadSplitImageSource(Color, Alpha, HasAlpha, FileName);
    Info.Add('width', Color.SizeX);
    Info.Add('height', Color.SizeY);
    // The colour of a see-through pixel is one nobody sees.
    LayColorOverWhite(Color, Alpha, HasAlpha);
    AddPhase('Describing the image');
    RestartGeneratingClock();
    ReportStep(-1, 0, 1, 'Describing the image');
    Description := (Loaded as TWebUIBlipCheckpoint).Session.Describe(Color,
      TokenCount);
    if Description = '' then
      raise EWebUIOutputError.Create('The model gave no description for this' +
        ' image. Choose another image and try again.');
    Info.Add('description', Description);
    Info.Add('token_count', TokenCount);
    Info.Add('elapsed_seconds', RoundedNumberJSON((GetTickCount64() -
      StartTick) / 1000, 3));
    ReportProgress(1, 1, 1, 'Describing the image');
  finally
    Alpha.Free;
    Color.Free;
  end;
end;

function TWebUIDescribeJob.GenerateFailureText(const Reason: string): string;
begin
  Result := 'The image could not be described (' + Reason + '). Choose' +
    ' another image and try again.';
end;

{ TWebUIDescribeFeature }

constructor TWebUIDescribeFeature.Create(ACatalogue: TWebUICheckpointCatalogue;
  AStore: TWebUIOutputStore; AUploads: TWebUIUploadStore);
begin
  inherited Create(ACatalogue, AStore, AUploads, TWebUIDescribeJob,
    csWebUIDescribePath, csWebUIDescribeTask, 'image description model',
    'describe', 'Describe', 'Describe');
end;

procedure TWebUIDescribeFeature.RegisterRoutes();
begin
  inherited RegisterRoutes();
  Handler.AddRoute('POST', csWebUIDescribePath + '/', @HandleSaveDescription);
end;

procedure TWebUIDescribeFeature.HandleSaveDescription(
  ARequest: TFPHTTPConnectionRequest; AResponse: TFPHTTPConnectionResponse;
  const PathRest: string);
var
  RequestObject, Item: TJSONObject;
  Id, ErrorCode, ErrorText: string;
  Status: integer;
  IsSaved, IsKeepLimitReached: boolean;
begin
  if not ParseOutputPartPath(ARequest, AResponse, PathRest, 'description', Id) or
    not ParseRequestObject(ARequest, AResponse, RequestObject) then exit;
  try
    IsSaved := FStore.SetDescriptionByUser(Id, RequestObject.Find('description'),
      Item, IsKeepLimitReached, Status, ErrorCode, ErrorText);
  finally
    RequestObject.Free;
  end;
  if IsSaved then SendChangedOutput(AResponse, Item, IsKeepLimitReached)
  else SendError(AResponse, Status, ErrorText, ErrorCode);
end;

initialization
  RegisterWebUIEntryLimits(csWebUIBlipFamily, @UploadedImageEntryLimitsJSON);
end.
