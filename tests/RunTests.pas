// This program requires the LazUtils package to run.
program RunTests;

{$mode objfpc}{$H+}

uses
  {$IFDEF UNIX}
  cmem, cthreads,
  {$ENDIF}
  SysUtils, Classes, consoletestrunner,
  TestNeuralVolume, TestNeuralLayers, TestNeuralThread,
  TestNeuralFit, TestNeuralVolumePairs, TestNeuralSamplers,
  TestNeuralLayersExtra, TestNeuralTraining, TestNeuralNumerical,
  TestNeuralScheduler, TestNeuralDecode, TestNeuralPretrained,
  TestNeuralDPO, TestNeuralGRPO, TestNeuralPreference,
  TestNeuralRewardModel,
  TestNeuralKD, TestNeuralNLPMetrics, TestNeuralMinHash, TestNeuralPacking,
  TestNeuralLengthGrouped,
  TestNeuralMaskedLM,
  TestNeuralHFTokenizer, TestNeuralHFHub, TestNeuralMusicGenSession,
  TestNeuralNumpy,
  TestNeuralTokenizer, TestNeuralImagePreprocess, TestNeuralGIF,
  TestNeuralDiffusion, TestNeuralImageMetrics, TestNeuralAudio,
  TestNeuralAugment, TestNeuralRegistry, TestNeuralCallbacks,
  TestNeuralSWA, TestNeuralFusedSDPA, TestNeuralABFun, TestNeuralReduction,
  TestNeuralBytePrediction, TestNeuralG2P, TestNeuralPlainOps,
  TestNeuralDecision, TestNeuralAnyJev, TestNeuralDecisionHeads,
  TestNeuralGaussianSplat, TestNeuralMesh, TestNeuralSynthDsp, TestNeuralSynthScore, TestNeuralSynthInstruments, TestNeuralSynthRender, TestNeuralSynthSounds, TestNeuralSynthCheck, TestNeuralSynthEdit, TestNeuralSynthStems, TestNeuralSynthNotes, TestNeuralSynthMidi, TestNeuralSynthAgent, TestNeuralSynthVariations{$IFDEF OpenCL}, neuralopencl{$ENDIF};

type
  TMyTestRunner = class(TTestRunner)
  protected
    function GetShortOpts: string; override;
  end;

function TMyTestRunner.GetShortOpts: string;
begin
  Result := inherited GetShortOpts + 'x';
end;

var
  Application: TMyTestRunner;

begin
  // The reports use Format(), which follows the user's locale, and the tests
  // read their numbers as text with a '.' decimal separator.
  DefaultFormatSettings.DecimalSeparator := '.';
  {$IFDEF OpenCL}
  // Few distinct local sizes keep PoCL's per-size kernel compiles low; the
  // NEURAL_OPENCL_LOCAL_SIZE_CAP environment variable picks another cap.
  if OpenCLLocalSizeCap = 0 then OpenCLLocalSizeCap := 8;
  {$ENDIF}
  Application := TMyTestRunner.Create(nil);
  Application.Initialize;
  Application.Title := 'CAI Neural API Test Suite';
  Application.Run;
  Application.Free;
end.
