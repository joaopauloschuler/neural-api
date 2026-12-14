unit neuralmusicgensession;

(*
neuralmusicgensession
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

// neuralmusicgensession -- text-to-music from three checkpoints (the T5 text
// encoder with its tokenizer, the MusicGen decoder, the EnCodec codec) for the
// frontends (examples/MusicGenText, a later music HTTP server), as
// neuralkokorosession is for KokoroTTS.
//
// A prompt runs: T5 tokenizer -> T5 encoder -> TMusicGenModel.GenerateEx
// (delay pattern, guidance, top-k, KV-cache) -> TEnCodecModel.
// DecodeCodesToAudio -> mono samples, optionally written as a 16-bit WAV.
// BuildT5FromSafeTensors and BuildMusicGenFromSafeTensors size their networks
// for one token count and one frame count, so the session builds the T5
// encoder and the MusicGen model on first use and rebuilds them only when a
// request needs other counts. The tokenizer and the codec load once.
// MusicGenSessionFiles lists the Hub files the session reads without any
// network access; a caller downloads them with THubFetcher.FetchFiles and
// THubFetcher.TryFetchFile.
//
// Threads: one thread creates the session, calls its methods and frees it;
// OnStep runs on that thread. Cancel may be called from another thread.

{$mode objfpc}{$H+}

interface

uses
  {$IFDEF OpenCL}
  neuralopencl,
  {$ENDIF}
  Classes, SysUtils,
  neuralvolume, neuralnetwork, neuralpretrained, neuralhftokenizer,
  neuralaudio, neuralhfhub;

const
  T5SentencePieceFileName = 'spiece.model';
  GenerationConfigFileName = 'generation_config.json';

type
  // Raised by TMusicGenSession after Cancel; the session stays usable.
  EMusicGenCancelled = class(Exception);

  // Fired before the session reads the weights of PartName ('T5 text encoder',
  // 'MusicGen decoder', 'EnCodec decoder'); an exception here ends the call.
  TMusicGenBuildEvent = procedure(const PartName: string) of object;

  // Hub repo ids of the three checkpoints.
  TMusicGenRepos = record
    MusicGen: string;
    T5: string;
    EnCodec: string;
  end;

  // One Hub repo and the files of it the session reads, in fetch order.
  TMusicGenRepoFiles = record
    RepoId: string;
    FileNames: array of string;          // required: THubFetcher.FetchFiles
    OptionalFileNames: array of string;  // a 404 is fine: TryFetchFile
  end;
  TMusicGenRepoFilesArray = array of TMusicGenRepoFiles;

  // What a frontend passes to TMusicGenSession.Create.
  TMusicGenSessionOptions = record
    MusicGenWeightsFile, MusicGenConfigFile: string;
    T5WeightsFile, T5ConfigFile: string;
    T5TokenizerFile: string;  // spiece.model or tokenizer.json; '' = ids only
    EnCodecWeightsFile, EnCodecConfigFile: string;
    Gpu: boolean;             // T5 encoder and MusicGen model on OpenCL
    GpuPlatform: integer;
    GpuDevice: integer;
  end;

  // Decode settings of one clip.
  TMusicGenRequest = record
    Seconds: TNeuralFloat;        // clip length, used when Frames <= 0
    Frames: integer;              // EnCodec frames; > 0 overrides Seconds
    GuidanceScale: TNeuralFloat;  // classifier-free guidance; <= 1 = off
    TopK: integer;                // weighted top-k draw; <= 0 = greedy argmax
    Temperature: TNeuralFloat;    // > 0
    UseCache: boolean;            // KV-cache incremental decode
    Seed: integer;                // RandSeed before decoding; < 0 = unchanged
  end;

  // One clip made by TMusicGenSession.
  TMusicGenResult = record
    FileName: string;     // '' when no WAV was written
    TokenCount: integer;
    FrameCount: integer;
    SampleCount: integer;
    SampleRate: integer;
    GenerateMs: QWord;    // token ids to samples, incl. any network (re)build
    WriteMs: QWord;
  end;

  TMusicGenSession = class(TObject)
  private
    FOptions: TMusicGenSessionOptions;
    FTokenizer: TNeuralHFTokenizer;
    FTextEncoder: TNNet;
    FTextEncoderConfig: TT5Config;
    FTextEncoderTokenCount: integer;
    FMusicGenModel: TMusicGenModel;
    FMusicGenConfig: TMusicGenConfig;
    FCodec: TEnCodecModel;
    FCodecConfig: TEnCodecConfig;
    FIsOnOpenCL: boolean;
    FComputeDescription: string;
    FOpenCLProblem: string;
    FCancelRequested: longint; // 0 or 1; set with InterLockedExchange
    FOnStep: TMusicGenStepEvent;
    FOnBuild: TMusicGenBuildEvent;
    {$IFDEF OpenCL}
    FOpenCLDevices: TEasyOpenCL;
    {$ENDIF}
    procedure RaiseIfCancelled();
    procedure NotifyBuild(const PartName: string);
    // TMusicGenModel.OnStep handler: raises after Cancel, then calls OnStep.
    procedure MusicGenModelStep(StepIndex, StepCount: integer);
    // GenerateAudioFromIds without clearing a Cancel on exit.
    function RunChain(const Ids: array of integer;
      const Request: TMusicGenRequest; Audio: TNNetVolume): TMusicGenResult;
    function GetSampleRate(): integer;
  public
    // Reads the MusicGen and EnCodec configs and selects the OpenCL device;
    // the networks load on first use. Raises EPretrainedImportError.
    constructor Create(const Options: TMusicGenSessionOptions);
    destructor Destroy(); override;
    // Loads Options.T5TokenizerFile once; raises when the options name none.
    procedure LoadTokenizer();
    // T5 ids of Prompt with </s> appended (no BOS); loads the tokenizer.
    function TokenizePrompt(const Prompt: string): TNeuralIntegerArray;
    // EnCodecFrameCountForSeconds of the codec config.
    function FrameCountForSeconds(Seconds: TNeuralFloat): integer;
    // Request.Frames when > 0, else FrameCountForSeconds(Request.Seconds).
    function FrameCountFor(const Request: TMusicGenRequest): integer;
    // Builds the T5 encoder for TokenCount ids unless it is built for them.
    procedure LoadTextEncoder(TokenCount: integer);
    // Runs the T5 encoder on Ids into TextStates (ids x d_model).
    procedure EncodeText(const Ids: array of integer; TextStates: TNNetVolume);
    // Builds the MusicGen model for TokenCount ids and FrameCount frames
    // unless it is built for them.
    procedure LoadMusicGenModel(TokenCount, FrameCount: integer);
    // Decodes FrameCount frames of codes from TextStates; needs
    // LoadMusicGenModel first.
    procedure GenerateCodes(TextStates: TNNetVolume; FrameCount: integer;
      const Request: TMusicGenRequest; out Codes: TNNetIntArr2D);
    procedure LoadCodec();
    // EnCodec synthesis of Codes into Audio (samples x 1 x 1 at SampleRate).
    procedure DecodeCodes(const Codes: TNNetIntArr2D; Audio: TNNetVolume);
    // The whole chain from token ids. Each Generate* call clears a Cancel
    // when it exits, whether it finished, was cancelled or failed.
    function GenerateAudioFromIds(const Ids: array of integer;
      const Request: TMusicGenRequest; Audio: TNNetVolume): TMusicGenResult;
    function GenerateAudio(const Prompt: string;
      const Request: TMusicGenRequest; Audio: TNNetVolume): TMusicGenResult;
    function GenerateToWav(const Prompt, FileName: string;
      const Request: TMusicGenRequest): TMusicGenResult;
    // Call only while the caller's own Generate* call runs, never once Free
    // began; that call raises EMusicGenCancelled at its next step or stage.
    procedure Cancel();
    property Options: TMusicGenSessionOptions read FOptions;
    // nil until LoadTextEncoder; a rebuild frees the previous TNNet.
    property TextEncoder: TNNet read FTextEncoder;
    property TextEncoderConfig: TT5Config read FTextEncoderConfig;
    // nil until LoadMusicGenModel; a rebuild frees the previous model.
    // GenerateCodes owns its OnStep while it runs.
    property MusicGenModel: TMusicGenModel read FMusicGenModel;
    property MusicGenConfig: TMusicGenConfig read FMusicGenConfig;
    property Codec: TEnCodecModel read FCodec;
    property CodecConfig: TEnCodecConfig read FCodecConfig;
    property SampleRate: integer read GetSampleRate;
    property IsOnOpenCL: boolean read FIsOnOpenCL;
    // 'CPU', 'OpenCL on <platform> / <device>' or 'CPU (<why not OpenCL>)'.
    property ComputeDescription: string read FComputeDescription;
    property OpenCLProblem: string read FOpenCLProblem;
    // Runs on the generating thread after every decode step.
    property OnStep: TMusicGenStepEvent read FOnStep write FOnStep;
    // Runs on the calling thread before each network (re)build: the first
    // use, and a request with another token or frame count.
    property OnBuild: TMusicGenBuildEvent read FOnBuild write FOnBuild;
  end;

function DefaultMusicGenRepos(): TMusicGenRepos;

// Per repo: config.json, model.safetensors; optional spiece.model, tokenizer.json
// (T5) and generation_config.json (MusicGen defaults). No network access.
function MusicGenSessionFiles(const Repos: TMusicGenRepos):
  TMusicGenRepoFilesArray;

function DefaultMusicGenSessionOptions(): TMusicGenSessionOptions;

// Options for three snapshot folders holding MusicGenSessionFiles; the T5
// tokenizer is spiece.model, else tokenizer.json, else ''.
function MusicGenSessionOptionsFromDirs(const MusicGenDir, T5Dir,
  EnCodecDir: string): TMusicGenSessionOptions;

// Options for the committed random pico checkpoints tests/fixtures/
// tiny_musicgen*.{safetensors,_config.json} in FixtureDir; no tokenizer.
function MusicGenPicoFixtureOptions(const FixtureDir: string):
  TMusicGenSessionOptions;

// Greedy, no guidance, 5 s, KV-cache on, RandSeed unchanged.
function DefaultMusicGenRequest(): TMusicGenRequest;

// MusicGen's sampling recipe (guidance 3, top-k 250, temperature 1) with the
// values a generation_config.json sets (ReadGenerationDefaultsFromDir).
function CheckpointMusicGenRequest(
  const GenerationDefaults: TGenerationDefaults): TMusicGenRequest;

implementation

function DefaultMusicGenRepos(): TMusicGenRepos;
begin
  Result.MusicGen := 'facebook/musicgen-small';
  Result.T5 := 'google-t5/t5-base';
  Result.EnCodec := 'facebook/encodec_32khz';
end;

function MusicGenSessionFiles(const Repos: TMusicGenRepos):
  TMusicGenRepoFilesArray;
begin
  Result := nil;
  SetLength(Result, 3);
  Result[0].RepoId := Repos.MusicGen;
  Result[0].FileNames := [HubConfigFileName, HubSafeTensorsFileName];
  Result[0].OptionalFileNames := [GenerationConfigFileName];
  Result[1].RepoId := Repos.T5;
  Result[1].FileNames := [HubConfigFileName, HubSafeTensorsFileName];
  Result[1].OptionalFileNames := [T5SentencePieceFileName,
    HubTokenizerJsonFileName];
  Result[2].RepoId := Repos.EnCodec;
  Result[2].FileNames := [HubConfigFileName, HubSafeTensorsFileName];
  Result[2].OptionalFileNames := nil;
end;

function DefaultMusicGenSessionOptions(): TMusicGenSessionOptions;
begin
  Result := Default(TMusicGenSessionOptions);
  Result.Gpu := false;
  Result.GpuPlatform := 0;
  Result.GpuDevice := 0;
end;

function MusicGenSessionOptionsFromDirs(const MusicGenDir, T5Dir,
  EnCodecDir: string): TMusicGenSessionOptions;
var
  MusicGenFolder, T5Folder, EnCodecFolder: string;
begin
  MusicGenFolder := IncludeTrailingPathDelimiter(MusicGenDir);
  T5Folder := IncludeTrailingPathDelimiter(T5Dir);
  EnCodecFolder := IncludeTrailingPathDelimiter(EnCodecDir);
  Result := DefaultMusicGenSessionOptions();
  Result.MusicGenWeightsFile := MusicGenFolder + HubSafeTensorsFileName;
  Result.MusicGenConfigFile := MusicGenFolder + HubConfigFileName;
  Result.T5WeightsFile := T5Folder + HubSafeTensorsFileName;
  Result.T5ConfigFile := T5Folder + HubConfigFileName;
  if FileExists(T5Folder + T5SentencePieceFileName) then
    Result.T5TokenizerFile := T5Folder + T5SentencePieceFileName
  else if FileExists(T5Folder + HubTokenizerJsonFileName) then
    Result.T5TokenizerFile := T5Folder + HubTokenizerJsonFileName
  else
    Result.T5TokenizerFile := '';
  Result.EnCodecWeightsFile := EnCodecFolder + HubSafeTensorsFileName;
  Result.EnCodecConfigFile := EnCodecFolder + HubConfigFileName;
end;

function MusicGenPicoFixtureOptions(const FixtureDir: string):
  TMusicGenSessionOptions;
begin
  Result := DefaultMusicGenSessionOptions();
  Result.MusicGenWeightsFile := FixtureDir + 'tiny_musicgen.safetensors';
  Result.MusicGenConfigFile := FixtureDir + 'tiny_musicgen_config.json';
  Result.T5WeightsFile := FixtureDir + 'tiny_musicgen_t5enc.safetensors';
  Result.T5ConfigFile := FixtureDir + 'tiny_musicgen_t5enc_config.json';
  Result.EnCodecWeightsFile := FixtureDir + 'tiny_musicgen_encodec.safetensors';
  Result.EnCodecConfigFile := FixtureDir + 'tiny_musicgen_encodec_config.json';
end;

function DefaultMusicGenRequest(): TMusicGenRequest;
begin
  Result.Seconds := 5.0;
  Result.Frames := 0;
  Result.GuidanceScale := 1.0;
  Result.TopK := 0;
  Result.Temperature := 1.0;
  Result.UseCache := true;
  Result.Seed := -1;
end;

function CheckpointMusicGenRequest(
  const GenerationDefaults: TGenerationDefaults): TMusicGenRequest;
begin
  Result := DefaultMusicGenRequest();
  Result.GuidanceScale := 3.0;
  Result.TopK := 250;
  if not GenerationDefaults.Found then exit;
  // do_sample=false means greedy unless the file also pins a top_k.
  if GenerationDefaults.HasDoSample and (not GenerationDefaults.DoSample) then
    Result.TopK := 0;
  if GenerationDefaults.HasTopK then Result.TopK := GenerationDefaults.TopK;
  if GenerationDefaults.HasTemperature then
    Result.Temperature := GenerationDefaults.Temperature;
  if GenerationDefaults.HasGuidanceScale then
    Result.GuidanceScale := GenerationDefaults.GuidanceScale;
end;

constructor TMusicGenSession.Create(const Options: TMusicGenSessionOptions);
begin
  inherited Create();
  FOptions := Options;
  FCancelRequested := 0;
  FTextEncoderTokenCount := 0;
  FMusicGenConfig := ReadMusicGenConfigFromJSONFile(Options.MusicGenConfigFile);
  FCodecConfig := ReadEnCodecConfigFromJSONFile(Options.EnCodecConfigFile);
  FIsOnOpenCL := false;
  FComputeDescription := 'CPU';
  FOpenCLProblem := '';
  {$IFDEF OpenCL}
  if Options.Gpu then
  begin
    FOpenCLDevices := TEasyOpenCL.Create();
    if FOpenCLDevices.SelectPlatformAndDevice(FOptions.GpuPlatform,
      FOptions.GpuDevice, FOpenCLProblem) then
    begin
      FIsOnOpenCL := true;
      FComputeDescription := 'OpenCL on ' +
        FOpenCLDevices.PlatformNames[FOptions.GpuPlatform] + ' / ' +
        FOpenCLDevices.DeviceNames[FOptions.GpuDevice];
    end
    else
    begin
      FreeAndNil(FOpenCLDevices);
      FComputeDescription := 'CPU (' + FOpenCLProblem + ')';
    end;
  end;
  {$ELSE}
  if Options.Gpu then
  begin
    FOpenCLProblem := 'built without OpenCL';
    FComputeDescription := 'CPU (' + FOpenCLProblem + ')';
  end;
  {$ENDIF}
end;

destructor TMusicGenSession.Destroy();
begin
  FTokenizer.Free;
  FTextEncoder.Free;
  FMusicGenModel.Free;
  FCodec.Free;
  // After the nets: their dot-product kernels reference this device.
  {$IFDEF OpenCL}
  FOpenCLDevices.Free;
  {$ENDIF}
  inherited Destroy();
end;

procedure TMusicGenSession.RaiseIfCancelled();
begin
  if FCancelRequested <> 0 then
    raise EMusicGenCancelled.Create('MusicGen: generation cancelled.');
end;

procedure TMusicGenSession.NotifyBuild(const PartName: string);
begin
  if Assigned(FOnBuild) then FOnBuild(PartName);
end;

procedure TMusicGenSession.Cancel();
begin
  InterLockedExchange(FCancelRequested, 1);
end;

procedure TMusicGenSession.MusicGenModelStep(StepIndex, StepCount: integer);
begin
  RaiseIfCancelled();
  if Assigned(FOnStep) then FOnStep(StepIndex, StepCount);
end;

function TMusicGenSession.GetSampleRate(): integer;
begin
  Result := FCodecConfig.SamplingRate;
end;

procedure TMusicGenSession.LoadTokenizer();
begin
  if Assigned(FTokenizer) then exit;
  if FOptions.T5TokenizerFile = '' then
    raise EPretrainedImportError.Create(
      'MusicGen: no T5 tokenizer (spiece.model / tokenizer.json) given.');
  FTokenizer := TNeuralHFTokenizer.Create;
  try
    FTokenizer.LoadFromFile(FOptions.T5TokenizerFile);
  except
    FreeAndNil(FTokenizer);
    raise;
  end;
end;

function TMusicGenSession.TokenizePrompt(const Prompt: string):
  TNeuralIntegerArray;
begin
  RaiseIfCancelled();
  LoadTokenizer();
  Result := FTokenizer.Encode(Prompt);
  if (FTokenizer.EosId >= 0) and
     ((Length(Result) = 0) or (Result[Length(Result) - 1] <> FTokenizer.EosId))
  then
  begin
    SetLength(Result, Length(Result) + 1);
    Result[Length(Result) - 1] := FTokenizer.EosId;
  end;
end;

function TMusicGenSession.FrameCountForSeconds(Seconds: TNeuralFloat): integer;
begin
  Result := EnCodecFrameCountForSeconds(FCodecConfig, Seconds);
end;

function TMusicGenSession.FrameCountFor(const Request: TMusicGenRequest):
  integer;
begin
  if Request.Frames > 0 then Result := Request.Frames
  else Result := FrameCountForSeconds(Request.Seconds);
end;

procedure TMusicGenSession.LoadTextEncoder(TokenCount: integer);
var
  T5Decoder: TNNet;
begin
  RaiseIfCancelled();
  if Assigned(FTextEncoder) and (FTextEncoderTokenCount = TokenCount) then
    exit;
  NotifyBuild('T5 text encoder');
  FreeAndNil(FTextEncoder);
  T5Decoder := nil;
  BuildT5FromSafeTensors(FOptions.T5WeightsFile, FTextEncoder, T5Decoder,
    FTextEncoderConfig, TokenCount, 1, {pTrainable=}false,
    FOptions.T5ConfigFile);
  // BuildT5FromSafeTensors builds both towers; MusicGen reads the encoder only.
  T5Decoder.Free;
  FTextEncoderTokenCount := TokenCount;
  {$IFDEF OpenCL}
  if FIsOnOpenCL then
    FTextEncoder.EnableOpenCL(FOpenCLDevices.PlatformIds[FOptions.GpuPlatform],
      FOpenCLDevices.Devices[FOptions.GpuDevice]);
  {$ENDIF}
end;

procedure TMusicGenSession.EncodeText(const Ids: array of integer;
  TextStates: TNNetVolume);
var
  Tokens: TNNetVolume;
  IdPos: integer;
begin
  RaiseIfCancelled();
  if (not Assigned(FTextEncoder)) or (FTextEncoderTokenCount <> Length(Ids))
  then
    raise EPretrainedImportError.Create('MusicGen: the T5 encoder is not ' +
      'built for ' + IntToStr(Length(Ids)) + ' ids (call LoadTextEncoder).');
  Tokens := TNNetVolume.Create(Length(Ids), 1, 1);
  try
    for IdPos := 0 to High(Ids) do Tokens.FData[IdPos] := Ids[IdPos];
    FTextEncoder.Compute(Tokens);
    TextStates.Copy(FTextEncoder.GetLastLayer.Output);
  finally
    Tokens.Free;
  end;
end;

procedure TMusicGenSession.LoadMusicGenModel(TokenCount, FrameCount: integer);
var
  DecSeqLen: integer;
begin
  RaiseIfCancelled();
  // Room for FrameCount + (K - 1) delay steps, plus 1.
  DecSeqLen := FrameCount + FMusicGenConfig.NumCodebooks - 1 + 1;
  if Assigned(FMusicGenModel) and (FMusicGenModel.EncSeqLen = TokenCount) and
    (FMusicGenModel.DecSeqLen = DecSeqLen) then exit;
  NotifyBuild('MusicGen decoder');
  FreeAndNil(FMusicGenModel);
  FMusicGenModel := BuildMusicGenFromSafeTensors(FOptions.MusicGenWeightsFile,
    FMusicGenConfig, TokenCount, DecSeqLen, {pTrainable=}false,
    FOptions.MusicGenConfigFile);
  {$IFDEF OpenCL}
  // Also arms the width-1 step twins the KV-cache decode loop runs on.
  if FIsOnOpenCL then
    FMusicGenModel.EnableOpenCL(
      FOpenCLDevices.PlatformIds[FOptions.GpuPlatform],
      FOpenCLDevices.Devices[FOptions.GpuDevice]);
  {$ENDIF}
end;

procedure TMusicGenSession.GenerateCodes(TextStates: TNNetVolume;
  FrameCount: integer; const Request: TMusicGenRequest;
  out Codes: TNNetIntArr2D);
var
  Sampler: TNNetSamplerBase;
  NullStates: TNNetVolume;
begin
  RaiseIfCancelled();
  if not Assigned(FMusicGenModel) then
    raise EPretrainedImportError.Create(
      'MusicGen: the model is not built (call LoadMusicGenModel).');
  if TextStates.Depth <> FMusicGenConfig.TextDModel then
    raise EPretrainedImportError.Create('MusicGen: T5 d_model (' +
      IntToStr(TextStates.Depth) + ') <> MusicGen text_d_model (' +
      IntToStr(FMusicGenConfig.TextDModel) + ').');
  Sampler := nil;
  NullStates := nil;
  try
    if Request.TopK > 0 then
      Sampler := TNNetSamplerWeightedTopK.Create(Request.TopK);
    if Request.Seed >= 0 then RandSeed := Request.Seed;
    FMusicGenModel.OnStep := @MusicGenModelStep;
    if Request.GuidanceScale > 1.0 then
    begin
      // The unconditional branch is a zeroed text condition of the same shape.
      NullStates := TNNetVolume.Create;
      NullStates.ReSize(TextStates.SizeX, TextStates.SizeY, TextStates.Depth);
      NullStates.Fill(0);
      FMusicGenModel.GenerateEx(TextStates, NullStates, FrameCount,
        Request.GuidanceScale, Request.UseCache, Sampler, Request.Temperature,
        Codes);
    end
    else
      FMusicGenModel.GenerateEx(TextStates, nil, FrameCount, 1.0,
        Request.UseCache, Sampler, Request.Temperature, Codes);
  finally
    FMusicGenModel.OnStep := nil;
    NullStates.Free;
    Sampler.Free;
  end;
end;

procedure TMusicGenSession.LoadCodec();
begin
  RaiseIfCancelled();
  if Assigned(FCodec) then exit;
  NotifyBuild('EnCodec decoder');
  FCodec := BuildEnCodecFromSafeTensors(FOptions.EnCodecWeightsFile,
    FCodecConfig, FOptions.EnCodecConfigFile);
end;

procedure TMusicGenSession.DecodeCodes(const Codes: TNNetIntArr2D;
  Audio: TNNetVolume);
begin
  LoadCodec();
  if FCodec.NumCodebooks < FMusicGenConfig.NumCodebooks then
    raise EPretrainedImportError.Create('MusicGen: EnCodec has ' +
      IntToStr(FCodec.NumCodebooks) + ' quantizers, fewer than MusicGen K=' +
      IntToStr(FMusicGenConfig.NumCodebooks) + '.');
  FCodec.DecodeCodesToAudio(Codes, Audio, FMusicGenConfig.NumCodebooks);
end;

function TMusicGenSession.RunChain(const Ids: array of integer;
  const Request: TMusicGenRequest; Audio: TNNetVolume): TMusicGenResult;
var
  TextStates: TNNetVolume;
  Codes: TNNetIntArr2D;
  StartTime: QWord;
begin
  if Length(Ids) = 0 then
    raise EPretrainedImportError.Create(
      'MusicGen: the prompt has no token ids to condition on.');
  StartTime := GetTickCount64();
  Result := Default(TMusicGenResult);
  Result.TokenCount := Length(Ids);
  Result.FrameCount := FrameCountFor(Request);
  TextStates := TNNetVolume.Create;
  try
    LoadTextEncoder(Result.TokenCount);
    EncodeText(Ids, TextStates);
    LoadMusicGenModel(Result.TokenCount, Result.FrameCount);
    GenerateCodes(TextStates, Result.FrameCount, Request, Codes);
    DecodeCodes(Codes, Audio);
    RaiseIfCancelled();
  finally
    TextStates.Free;
  end;
  Result.SampleCount := Audio.Size;
  Result.SampleRate := FCodecConfig.SamplingRate;
  Result.GenerateMs := GetTickCount64() - StartTime;
end;

function TMusicGenSession.GenerateAudioFromIds(const Ids: array of integer;
  const Request: TMusicGenRequest; Audio: TNNetVolume): TMusicGenResult;
begin
  try
    Result := RunChain(Ids, Request, Audio);
  finally
    InterLockedExchange(FCancelRequested, 0);
  end;
end;

function TMusicGenSession.GenerateAudio(const Prompt: string;
  const Request: TMusicGenRequest; Audio: TNNetVolume): TMusicGenResult;
begin
  try
    Result := RunChain(TokenizePrompt(Prompt), Request, Audio);
  finally
    InterLockedExchange(FCancelRequested, 0);
  end;
end;

function TMusicGenSession.GenerateToWav(const Prompt, FileName: string;
  const Request: TMusicGenRequest): TMusicGenResult;
var
  Audio: TNNetVolume;
  StartTime: QWord;
begin
  Audio := TNNetVolume.Create;
  try
    Result := RunChain(TokenizePrompt(Prompt), Request, Audio);
    StartTime := GetTickCount64();
    SaveVolumeToWav16(Audio, FileName, Result.SampleRate);
    Result.WriteMs := GetTickCount64() - StartTime;
    Result.FileName := FileName;
  finally
    Audio.Free;
    InterLockedExchange(FCancelRequested, 0);
  end;
end;

end.
