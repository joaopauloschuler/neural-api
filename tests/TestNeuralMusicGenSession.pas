unit TestNeuralMusicGenSession;
(*
Tests for neuralmusicgensession.pas (TMusicGenSession) on the committed pico
MusicGen fixtures (tests/fixtures/tiny_musicgen*, tiny_musicgen_t5enc*,
tiny_musicgen_encodec*: random weights, no tokenizer, no download).
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, fpcunit, testregistry,
  neuralvolume, neuralnetwork, neuralpretrained, neuralhftokenizer,
  neuralmusicgensession;

type
  TTestNeuralMusicGenSession = class(TTestCase)
  private
    FStepCount: integer;
    FLastStepIndex, FLastStepTotal: integer;
    FCancelAtStep: integer;
    FSession: TMusicGenSession;
    FBuiltParts: string;
    FFailingPart: string;  // RecordBuild raises before building this part
    procedure RecordBuild(const PartName: string);
    function FixturePath(const FileName: string): string;
    function PicoOptions(): TMusicGenSessionOptions;
    procedure CountStep(StepIndex, StepCount: integer);
    // Runs Request with OnStep: checks one event per decode step, a Cancel
    // at step 2 and an equal clip after it.
    procedure CheckStepEventAndCancel(const Request: TMusicGenRequest);
    // The pre-session chain of examples/MusicGenText, built from scratch.
    procedure RunDirectChain(const Ids: array of integer; FrameCount: integer;
      const Request: TMusicGenRequest; out Codes: TNNetIntArr2D;
      Audio: TNNetVolume);
    // Runs the session's stage methods on Ids into Codes and Audio.
    procedure RunSessionStages(Session: TMusicGenSession;
      const Ids: array of integer; const Request: TMusicGenRequest;
      out Codes: TNNetIntArr2D; Audio: TNNetVolume);
    procedure AssertSameAudio(const Name: string; Expected, Actual: TNNetVolume);
    procedure AssertSameCodes(const Name: string;
      const Expected, Actual: TNNetIntArr2D);
  published
    procedure TestSessionFilesList;
    procedure TestOptionsFromDirs;
    procedure TestFrameCountForSeconds;
    procedure TestTokenizePromptAppendsEos;
    procedure TestMatchesDirectChain;
    procedure TestSeedRepeatsSampling;
    procedure TestStepEventAndCancel;
    procedure TestStepEventAndCancelGuidedCache;
    procedure TestStepEventAndCancelUncachedGreedy;
    procedure TestSameCountsDoNotRebuild;
    procedure TestRebuildForOtherCounts;
    procedure TestBuildEventNamesEachBuild;
    procedure TestFailedBuildKeepsBuiltNetworks;
  end;

implementation

const
  PicoIds: array[0..4] of integer = (3, 8, 1, 5, 2);
  PicoFrames = 6;

function TTestNeuralMusicGenSession.FixturePath(const FileName: string): string;
begin
  Result := 'fixtures' + DirectorySeparator + FileName;
  if not FileExists(Result) then
    Result := 'tests' + DirectorySeparator + 'fixtures' + DirectorySeparator +
      FileName;
  if not FileExists(Result) then
    Fail('Fixture not found: ' + FileName +
      ' (python tools/musicgen_tiny_fixture.py regenerates it).');
end;

function TTestNeuralMusicGenSession.PicoOptions(): TMusicGenSessionOptions;
begin
  Result := MusicGenPicoFixtureOptions(
    ExtractFilePath(FixturePath('tiny_musicgen.safetensors')));
end;

procedure TTestNeuralMusicGenSession.CountStep(StepIndex, StepCount: integer);
begin
  Inc(FStepCount);
  FLastStepIndex := StepIndex;
  FLastStepTotal := StepCount;
  if (FCancelAtStep >= 0) and (StepIndex = FCancelAtStep) then
    FSession.Cancel();
end;

procedure TTestNeuralMusicGenSession.RunDirectChain(const Ids: array of integer;
  FrameCount: integer; const Request: TMusicGenRequest;
  out Codes: TNNetIntArr2D; Audio: TNNetVolume);
var
  T5Enc, T5Dec: TNNet;
  T5Cfg: TT5Config;
  Model: TMusicGenModel;
  Config: TMusicGenConfig;
  Codec: TEnCodecModel;
  CodecCfg: TEnCodecConfig;
  Tokens, EncStates, NullStates: TNNetVolume;
  Sampler: TNNetSamplerBase;
  Waveform: TNeuralFloatDynArr;
  Options: TMusicGenSessionOptions;
  IdPos, SamplePos: integer;
begin
  Options := PicoOptions();
  T5Enc := nil; T5Dec := nil; Model := nil; Codec := nil; Sampler := nil;
  Tokens := TNNetVolume.Create;
  EncStates := TNNetVolume.Create;
  NullStates := TNNetVolume.Create;
  try
    BuildT5FromSafeTensors(Options.T5WeightsFile, T5Enc, T5Dec, T5Cfg, Length(Ids),
      1, false, Options.T5ConfigFile);
    Tokens.ReSize(Length(Ids), 1, 1);
    for IdPos := 0 to High(Ids) do Tokens.FData[IdPos] := Ids[IdPos];
    T5Enc.Compute(Tokens);
    EncStates.Copy(T5Enc.GetLastLayer.Output);
    Config := ReadMusicGenConfigFromJSONFile(Options.MusicGenConfigFile);
    Model := BuildMusicGenFromSafeTensors(Options.MusicGenWeightsFile, Config,
      Length(Ids), FrameCount + Config.NumCodebooks, false,
      Options.MusicGenConfigFile);
    if Request.TopK > 0 then
      Sampler := TNNetSamplerWeightedTopK.Create(Request.TopK);
    if Request.GuidanceScale > 1.0 then
    begin
      NullStates.ReSize(EncStates.SizeX, EncStates.SizeY, EncStates.Depth);
      NullStates.Fill(0);
      Model.GenerateEx(EncStates, NullStates, FrameCount, Request.GuidanceScale,
        Request.UseCache, Sampler, Request.Temperature, Codes);
    end
    else
      Model.GenerateEx(EncStates, nil, FrameCount, 1.0, Request.UseCache,
        Sampler, Request.Temperature, Codes);
    Codec := BuildEnCodecFromSafeTensors(Options.EnCodecWeightsFile, CodecCfg,
      Options.EnCodecConfigFile);
    Codec.DecodeCodesToAudio(Codes, Waveform, Config.NumCodebooks);
    Audio.ReSize(Length(Waveform), 1, 1);
    for SamplePos := 0 to High(Waveform) do
      Audio.FData[SamplePos] := Waveform[SamplePos];
  finally
    T5Enc.Free;
    T5Dec.Free;
    Model.Free;
    Codec.Free;
    Sampler.Free;
    Tokens.Free;
    EncStates.Free;
    NullStates.Free;
  end;
end;

procedure TTestNeuralMusicGenSession.RunSessionStages(
  Session: TMusicGenSession; const Ids: array of integer;
  const Request: TMusicGenRequest; out Codes: TNNetIntArr2D;
  Audio: TNNetVolume);
var
  TextStates: TNNetVolume;
  FrameCount: integer;
begin
  FrameCount := Session.FrameCountFor(Request);
  TextStates := TNNetVolume.Create;
  try
    Session.LoadTextEncoder(Length(Ids));
    Session.EncodeText(Ids, TextStates);
    Session.LoadMusicGenModel(Length(Ids), FrameCount);
    Session.GenerateCodes(TextStates, FrameCount, Request, Codes);
    Session.DecodeCodes(Codes, Audio);
  finally
    TextStates.Free;
  end;
end;

procedure TTestNeuralMusicGenSession.AssertSameCodes(const Name: string;
  const Expected, Actual: TNNetIntArr2D);
var
  CodebookPos, FramePos, DiffCount: integer;
begin
  AssertEquals(Name + ': codebooks', Length(Expected), Length(Actual));
  DiffCount := 0;
  for CodebookPos := 0 to High(Expected) do
  begin
    AssertEquals(Name + ': frames', Length(Expected[CodebookPos]),
      Length(Actual[CodebookPos]));
    for FramePos := 0 to High(Expected[CodebookPos]) do
      if Expected[CodebookPos][FramePos] <> Actual[CodebookPos][FramePos] then
        Inc(DiffCount);
  end;
  AssertEquals(Name + ': codes that differ', 0, DiffCount);
end;

procedure TTestNeuralMusicGenSession.AssertSameAudio(const Name: string;
  Expected, Actual: TNNetVolume);
var
  SamplePos, DiffCount: integer;
begin
  AssertEquals(Name + ': sample count', Expected.Size, Actual.Size);
  DiffCount := 0;
  for SamplePos := 0 to Expected.Size - 1 do
    if Expected.FData[SamplePos] <> Actual.FData[SamplePos] then Inc(DiffCount);
  AssertEquals(Name + ': samples that differ', 0, DiffCount);
end;

procedure TTestNeuralMusicGenSession.TestSessionFilesList;
var
  RepoFiles: TMusicGenRepoFilesArray;
  Repos: TMusicGenRepos;
begin
  Repos := DefaultMusicGenRepos();
  RepoFiles := MusicGenSessionFiles(Repos);
  AssertEquals('three repos', 3, Length(RepoFiles));
  AssertEquals('facebook/musicgen-small', RepoFiles[0].RepoId);
  AssertEquals('google-t5/t5-base', RepoFiles[1].RepoId);
  AssertEquals('facebook/encodec_32khz', RepoFiles[2].RepoId);
  AssertEquals('MusicGen files', 2, Length(RepoFiles[0].FileNames));
  AssertEquals('T5 files', 2, Length(RepoFiles[1].FileNames));
  AssertEquals('T5 optional files', 2, Length(RepoFiles[1].OptionalFileNames));
  AssertEquals('spiece.model', RepoFiles[1].OptionalFileNames[0]);
  AssertEquals('tokenizer.json', RepoFiles[1].OptionalFileNames[1]);
  AssertEquals('generation_config.json', RepoFiles[0].OptionalFileNames[0]);
  AssertEquals('EnCodec optional files', 0,
    Length(RepoFiles[2].OptionalFileNames));
  AssertEquals('EnCodec files', 2, Length(RepoFiles[2].FileNames));
  AssertEquals('model.safetensors', RepoFiles[2].FileNames[1]);
end;

procedure TTestNeuralMusicGenSession.TestOptionsFromDirs;
var
  Options: TMusicGenSessionOptions;
  Dir: string;
begin
  Dir := ExtractFilePath(FixturePath('tiny_musicgen_config.json'));
  Options := MusicGenSessionOptionsFromDirs(Dir, Dir, Dir);
  AssertEquals(Dir + 'model.safetensors', Options.MusicGenWeightsFile);
  AssertEquals(Dir + 'config.json', Options.EnCodecConfigFile);
  AssertEquals('no tokenizer file in the fixture folder', '',
    Options.T5TokenizerFile);
end;

procedure TTestNeuralMusicGenSession.TestMatchesDirectChain;
var
  Request: TMusicGenRequest;
  ExpectedCodes, ActualCodes: TNNetIntArr2D;
  Expected, Actual: TNNetVolume;
  RunResult: TMusicGenResult;
  Session: TMusicGenSession;
  Pass: integer;
begin
  Expected := TNNetVolume.Create;
  Actual := TNNetVolume.Create;
  try
    // Greedy, guided and sampled; the same RandSeed before the same builds
    // makes the sampled draws equal too.
    for Pass := 0 to 2 do
    begin
      Request := DefaultMusicGenRequest();
      Request.Frames := PicoFrames;
      if Pass >= 1 then Request.GuidanceScale := 3.0;
      if Pass = 2 then Request.TopK := 4;
      RandSeed := 1234;
      RunDirectChain(PicoIds, PicoFrames, Request, ExpectedCodes, Expected);
      RandSeed := 1234;
      Session := TMusicGenSession.Create(PicoOptions());
      try
        RunResult := Session.GenerateAudioFromIds(PicoIds, Request, Actual);
        AssertEquals('frame count', PicoFrames, RunResult.FrameCount);
        AssertEquals('token count', Length(PicoIds), RunResult.TokenCount);
        AssertEquals('sample count', Actual.Size, RunResult.SampleCount);
        AssertEquals('sample rate', Session.CodecConfig.SamplingRate,
          RunResult.SampleRate);
      finally
        Session.Free;
      end;
      AssertSameAudio('pass ' + IntToStr(Pass), Expected, Actual);
      RandSeed := 1234;
      Session := TMusicGenSession.Create(PicoOptions());
      try
        RunSessionStages(Session, PicoIds, Request, ActualCodes, Actual);
      finally
        Session.Free;
      end;
      AssertSameCodes('stages, pass ' + IntToStr(Pass), ExpectedCodes,
        ActualCodes);
      AssertSameAudio('stages, pass ' + IntToStr(Pass), Expected, Actual);
    end;
  finally
    Expected.Free;
    Actual.Free;
  end;
end;

procedure TTestNeuralMusicGenSession.TestSeedRepeatsSampling;
var
  Request: TMusicGenRequest;
  First, Second: TNNetVolume;
  FirstCodes, SecondCodes: TNNetIntArr2D;
  Session: TMusicGenSession;
begin
  First := TNNetVolume.Create;
  Second := TNNetVolume.Create;
  Session := TMusicGenSession.Create(PicoOptions());
  try
    Request := DefaultMusicGenRequest();
    Request.Frames := PicoFrames;
    Request.TopK := 4;
    Request.GuidanceScale := 3.0;
    Request.Seed := 77;
    RunSessionStages(Session, PicoIds, Request, FirstCodes, First);
    RunSessionStages(Session, PicoIds, Request, SecondCodes, Second);
    AssertSameCodes('same seed, reused networks', FirstCodes, SecondCodes);
    AssertSameAudio('same seed, reused networks', First, Second);
    Session.GenerateAudioFromIds(PicoIds, Request, Second);
    AssertSameAudio('same seed, GenerateAudioFromIds', First, Second);
  finally
    Session.Free;
    First.Free;
    Second.Free;
  end;
end;

procedure TTestNeuralMusicGenSession.CheckStepEventAndCancel(
  const Request: TMusicGenRequest);
var
  Audio, Expected: TNNetVolume;
  IsCancelRaised: boolean;
  StepsPerClip: integer;
begin
  Audio := TNNetVolume.Create;
  Expected := TNNetVolume.Create;
  FSession := TMusicGenSession.Create(PicoOptions());
  try
    FSession.OnStep := @CountStep;
    StepsPerClip := Request.Frames + FSession.MusicGenConfig.NumCodebooks - 1;
    FCancelAtStep := -1;
    FStepCount := 0;
    FSession.GenerateAudioFromIds(PicoIds, Request, Expected);
    AssertEquals('one event per decode step', StepsPerClip, FStepCount);
    AssertEquals('last StepIndex', StepsPerClip - 1, FLastStepIndex);
    AssertEquals('StepCount', StepsPerClip, FLastStepTotal);

    FCancelAtStep := 2;
    FStepCount := 0;
    IsCancelRaised := false;
    try
      FSession.GenerateAudioFromIds(PicoIds, Request, Audio);
    except
      on EMusicGenCancelled do IsCancelRaised := true;
    end;
    AssertTrue('Cancel raises EMusicGenCancelled', IsCancelRaised);
    AssertEquals('stopped at the step after the cancel', 3, FStepCount);

    // The cancelled call cleared the request, and GenerateEx restored the
    // KV-cache state.
    FCancelAtStep := -1;
    FSession.GenerateAudioFromIds(PicoIds, Request, Audio);
    AssertSameAudio('after a cancel', Expected, Audio);
  finally
    FreeAndNil(FSession);
    Audio.Free;
    Expected.Free;
  end;
end;

procedure TTestNeuralMusicGenSession.TestStepEventAndCancel;
var
  Request: TMusicGenRequest;
begin
  Request := DefaultMusicGenRequest();
  Request.Frames := PicoFrames;
  CheckStepEventAndCancel(Request);
end;

procedure TTestNeuralMusicGenSession.TestStepEventAndCancelGuidedCache;
var
  Request: TMusicGenRequest;
begin
  Request := DefaultMusicGenRequest();
  Request.Frames := PicoFrames;
  Request.GuidanceScale := 3.0;
  CheckStepEventAndCancel(Request);
end;

procedure TTestNeuralMusicGenSession.TestStepEventAndCancelUncachedGreedy;
var
  Request: TMusicGenRequest;
begin
  Request := DefaultMusicGenRequest();
  Request.Frames := PicoFrames;
  Request.UseCache := false;
  CheckStepEventAndCancel(Request);
end;

procedure TTestNeuralMusicGenSession.TestSameCountsDoNotRebuild;
var
  Request: TMusicGenRequest;
  Audio: TNNetVolume;
  Session: TMusicGenSession;
  FirstTextEncoder: TNNet;
  FirstModel: TMusicGenModel;
  FirstCodec: TEnCodecModel;
begin
  Audio := TNNetVolume.Create;
  Session := TMusicGenSession.Create(PicoOptions());
  try
    Request := DefaultMusicGenRequest();
    Request.Frames := PicoFrames;
    Session.GenerateAudioFromIds(PicoIds, Request, Audio);
    FirstTextEncoder := Session.TextEncoder;
    FirstModel := Session.MusicGenModel;
    FirstCodec := Session.Codec;
    Request.GuidanceScale := 3.0;
    Session.GenerateAudioFromIds([9, 0, 4, 7, 6], Request, Audio);
    AssertTrue('same T5 encoder', FirstTextEncoder = Session.TextEncoder);
    AssertTrue('same MusicGen model', FirstModel = Session.MusicGenModel);
    AssertTrue('same codec', FirstCodec = Session.Codec);
  finally
    Session.Free;
    Audio.Free;
  end;
end;

procedure TTestNeuralMusicGenSession.TestFrameCountForSeconds;
var
  Session: TMusicGenSession;
  Request: TMusicGenRequest;
  HopLength: integer;
begin
  Session := TMusicGenSession.Create(PicoOptions());
  try
    HopLength := EnCodecHopLength(Session.CodecConfig);
    AssertEquals('pico hop = 2 * 2', 4, HopLength);
    AssertEquals('1 s at 8000 Hz', 2000, Session.FrameCountForSeconds(1.0));
    AssertEquals('at least one frame', 1, Session.FrameCountForSeconds(0.0));
    Request := DefaultMusicGenRequest();
    Request.Seconds := 0.5;
    AssertEquals('Seconds when Frames <= 0', 1000,
      Session.FrameCountFor(Request));
    Request.Frames := 7;
    AssertEquals('Frames wins', 7, Session.FrameCountFor(Request));
  finally
    Session.Free;
  end;
end;

procedure TTestNeuralMusicGenSession.TestTokenizePromptAppendsEos;
var
  Options: TMusicGenSessionOptions;
  Session: TMusicGenSession;
  Tokenizer: TNeuralHFTokenizer;
  Plain, WithEos: TNeuralIntegerArray;
  IdPos: integer;
begin
  Options := PicoOptions();
  Options.T5TokenizerFile := FixturePath('tiny_unigram_tokenizer.json');
  Tokenizer := TNeuralHFTokenizer.Create;
  Session := TMusicGenSession.Create(Options);
  try
    Tokenizer.LoadFromFile(Options.T5TokenizerFile);
    AssertTrue('fixture has </s>', Tokenizer.EosId >= 0);
    Plain := Tokenizer.Encode('the cat');
    WithEos := Session.TokenizePrompt('the cat');
    AssertEquals('one id appended', Length(Plain) + 1, Length(WithEos));
    for IdPos := 0 to High(Plain) do
      AssertEquals('content id', Plain[IdPos], WithEos[IdPos]);
    AssertEquals('</s> last', Tokenizer.EosId, WithEos[High(WithEos)]);
    WithEos := Session.TokenizePrompt('');
    AssertEquals('empty prompt still ends with </s>', Tokenizer.EosId,
      WithEos[High(WithEos)]);
  finally
    Session.Free;
    Tokenizer.Free;
  end;
end;

procedure TTestNeuralMusicGenSession.TestRebuildForOtherCounts;
var
  Request: TMusicGenRequest;
  ExpectedCodes: TNNetIntArr2D;
  Expected, Actual: TNNetVolume;
  Session: TMusicGenSession;
  OtherIds: array of integer;
begin
  OtherIds := [9, 0, 4];
  Expected := TNNetVolume.Create;
  Actual := TNNetVolume.Create;
  Session := TMusicGenSession.Create(PicoOptions());
  try
    Request := DefaultMusicGenRequest();
    Request.Frames := PicoFrames;
    Session.GenerateAudioFromIds(PicoIds, Request, Actual);
    Request.Frames := PicoFrames + 2;
    Session.GenerateAudioFromIds(OtherIds, Request, Actual);
    AssertEquals('decoder rebuilt for 3 ids', 3, Session.MusicGenModel.EncSeqLen);
    RunDirectChain(OtherIds, PicoFrames + 2, Request, ExpectedCodes, Expected);
    AssertSameAudio('other token and frame counts', Expected, Actual);
  finally
    Session.Free;
    Expected.Free;
    Actual.Free;
  end;
end;

procedure TTestNeuralMusicGenSession.RecordBuild(const PartName: string);
begin
  if PartName = FFailingPart then
    raise Exception.Create('test failure before building ' + PartName);
  FBuiltParts := FBuiltParts + PartName + ';';
end;

procedure TTestNeuralMusicGenSession.TestBuildEventNamesEachBuild;
var
  Request: TMusicGenRequest;
  Audio: TNNetVolume;
  Session: TMusicGenSession;
begin
  Audio := TNNetVolume.Create;
  Session := TMusicGenSession.Create(PicoOptions());
  try
    Session.OnBuild := @RecordBuild;
    Request := DefaultMusicGenRequest();
    Request.Frames := PicoFrames;
    FBuiltParts := '';
    Session.GenerateAudioFromIds(PicoIds, Request, Audio);
    AssertEquals('first use builds the three parts',
      'T5 text encoder;MusicGen decoder;EnCodec decoder;', FBuiltParts);
    FBuiltParts := '';
    Session.GenerateAudioFromIds(PicoIds, Request, Audio);
    AssertEquals('same counts build nothing', '', FBuiltParts);
    Request.Frames := PicoFrames + 1;
    Session.GenerateAudioFromIds(PicoIds, Request, Audio);
    AssertEquals('another frame count rebuilds the decoder only',
      'MusicGen decoder;', FBuiltParts);
    FBuiltParts := '';
    Session.GenerateAudioFromIds([9, 0, 4], Request, Audio);
    AssertEquals('another token count rebuilds T5 and the decoder',
      'T5 text encoder;MusicGen decoder;', FBuiltParts);
  finally
    Session.Free;
    Audio.Free;
  end;
end;

procedure TTestNeuralMusicGenSession.TestFailedBuildKeepsBuiltNetworks;
var
  Request: TMusicGenRequest;
  Expected, Actual: TNNetVolume;
  Session: TMusicGenSession;
  IsRaised: boolean;
begin
  Expected := TNNetVolume.Create;
  Actual := TNNetVolume.Create;
  Session := TMusicGenSession.Create(PicoOptions());
  try
    Session.OnBuild := @RecordBuild;
    FFailingPart := '';
    Request := DefaultMusicGenRequest();
    Request.Frames := PicoFrames;
    Request.Seed := 7;
    Session.GenerateAudioFromIds(PicoIds, Request, Expected);
    // A request with another frame count fails before its decoder is built.
    FFailingPart := 'MusicGen decoder';
    Request.Frames := PicoFrames + 2;
    IsRaised := false;
    try
      Session.GenerateAudioFromIds(PicoIds, Request, Actual);
    except
      on E: Exception do IsRaised := true;
    end;
    AssertTrue('the build event''s exception ends the call', IsRaised);
    FFailingPart := '';
    FBuiltParts := '';
    Request.Frames := PicoFrames;
    Session.GenerateAudioFromIds(PicoIds, Request, Actual);
    AssertEquals('the earlier counts build nothing', '', FBuiltParts);
    AssertSameAudio('the earlier networks make the earlier clip', Expected,
      Actual);
  finally
    FFailingPart := '';
    Session.Free;
    Expected.Free;
    Actual.Free;
  end;
end;

initialization
  RegisterTest(TTestNeuralMusicGenSession);
end.
