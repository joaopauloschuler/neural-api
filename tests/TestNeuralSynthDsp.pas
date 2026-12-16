unit TestNeuralSynthDsp;
(*
Tests for neuralsynthdsp.pas: every block of tests/fixtures/synth/dsp.json
(the Python original's filters, tone, fades, band sweep, loudness, finishing
steps and WAV sample rule) within the tolerance the block states, inputs rebuilt
from the formulas of tests/fixtures/synth/README.md; the seeded generator by
properties and by fixed values. Each block prints its check count and largest error.
Coded by Claude (AI).
*)

{$mode objfpc}{$H+}
{$modeswitch nestedprocvars}

interface

uses
  Classes, SysUtils, Math, fpcunit, testregistry, fpjson, jsonparser,
  neuralsynthdsp, SynthMeasures;

type
  TTestNeuralSynthDsp = class(TTestCase)
  published
    procedure TestResponses;
    procedure TestFilteredPow2;
    procedure TestToneFilterCircular;
    procedure TestTonePhase;
    procedure TestFades;
    procedure TestBandSweep;
    procedure TestLoudnessMomentary;
    procedure TestLoudnessIntegrated;
    procedure TestFinishSound;
    procedure TestFinishMusic;
    procedure TestWavSamples;
    // Fixed CRC-32 seeds and first draws: a change of the generator shows here.
    procedure TestRandomFixedValues;
    procedure TestRandomSameSeedSameStream;
    procedure TestRandomDifferentSeedsDiffer;
    procedure TestRandomUniformMoments;
    procedure TestRandomNormalMoments;
    // Beta(1.2, 3) (step_gravel's) and Beta(0.5, 0.5) (a gamma shape under 1): mean and variance.
    procedure TestRandomBetaMoments;
    procedure TestRandomIntegersAndChoice;
    procedure TestRandomPermutation;
    // 6 lengths through one TSynthFFT (4 plans kept), then the first again; release.
    procedure TestFFTPlanEviction;
    { The folded filter (a power of two, folded back) against the exact one at the buffer's own
      length: 100003 samples, a 20 Hz high-pass (the longest response the renderer uses). }
    procedure TestFoldedAgainstExact;
    procedure TestUnequalChannelsRefused;
  end;

implementation

var
  DspFixture: TJSONObject = nil;

// tests/fixtures/synth/dsp.json, parsed once (run from the repo root or from tests/).
function Dsp: TJSONObject;
var
  Path: string;
  Text: TStringStream;
begin
  if DspFixture <> nil then Exit(DspFixture);
  Path := 'fixtures' + DirectorySeparator + 'synth' + DirectorySeparator + 'dsp.json';
  if not FileExists(Path) then
    Path := 'tests' + DirectorySeparator + Path;
  if not FileExists(Path) then
    raise Exception.Create('Fixture not found: synth/dsp.json (run tools/synth_fixture.py).');
  Text := TStringStream.Create('');
  try
    Text.LoadFromFile(Path);
    DspFixture := GetJSON(Text.DataString) as TJSONObject;
  finally
    Text.Free;
  end;
  Result := DspFixture;
end;

function Cases(const BlockName: string): TJSONArray;
begin
  Result := Dsp.Objects[BlockName].Arrays['cases'];
end;

function PeakOf(const X: TSynthSignal): Double;
var
  SamplePos: integer;
begin
  Result := 0;
  for SamplePos := 0 to High(X) do
    Result := Max(Result, Abs(X[SamplePos]));
end;

procedure ReportBlock(const BlockName: string; CheckCount: integer;
  LargestError: Double; const Tolerance: string);
begin
  WriteLn(Format('synth dsp %s: %d checks, largest error %.3e (tolerance %s)',
    [BlockName, CheckCount, LargestError, Tolerance]));
end;

// Largest |Actual - Expected| over the arrays (equal lengths are asserted).
function CompareAbsolute(Test: TTestCase; const Name: string; const Actual,
  Expected: TSynthSignal; Tolerance: Double; var CheckCount: integer): Double;
var
  SamplePos, WorstPos: integer;
begin
  Test.AssertEquals(Name + ' length', Length(Expected), Length(Actual));
  Result := 0;
  WorstPos := 0;
  for SamplePos := 0 to High(Expected) do
    if Abs(Actual[SamplePos] - Expected[SamplePos]) > Result then
    begin
      Result := Abs(Actual[SamplePos] - Expected[SamplePos]);
      WorstPos := SamplePos;
    end;
  Inc(CheckCount, Length(Expected));
  Test.AssertTrue(Format('%s: error %.3e over %.3e at sample %d (%.12g against %.12g)',
    [Name, Result, Tolerance, WorstPos, Actual[WorstPos], Expected[WorstPos]]),
    Result <= Tolerance);
end;

// Compares a loudness with the fixture's value; null is NegInfinity.
function CompareLufs(Test: TTestCase; const Name: string; Actual: Double;
  Expected: TJSONData; Tolerance: Double): Double;
begin
  if Expected.JSONType = jtNull then
  begin
    Test.AssertTrue(Name + ': -inf expected', IsInfinite(Actual) and (Actual < 0));
    Result := 0;
  end
  else
  begin
    Result := Abs(Actual - Expected.AsFloat);
    Test.AssertTrue(Format('%s: %.9f against %.9f', [Name, Actual, Expected.AsFloat]),
      Result <= Tolerance);
  end;
end;

procedure TTestNeuralSynthDsp.TestResponses;
var
  Freqs, Expected: TSynthSignal;
  CaseObj: TJSONObject;
  CasePos, FreqPos, CheckCount: integer;
  Kind: string;
  Actual, Error, LargestRelative, LargestBandAbsolute: Double;
begin
  Freqs := SynthFloatsOf(Dsp.Objects['responses'].Arrays['freqs']);
  CheckCount := 0;
  LargestRelative := 0;
  LargestBandAbsolute := 0;
  AssertEquals('responses cases', 10, Cases('responses').Count);
  for CasePos := 0 to Cases('responses').Count - 1 do
  begin
    CaseObj := Cases('responses').Objects[CasePos];
    Kind := CaseObj.Strings['kind'];
    Expected := SynthFloatsOf(CaseObj.Arrays['gain']);
    for FreqPos := 0 to High(Freqs) do
    begin
      if Kind = 'lowpass' then
        Actual := SynthLowpassGain(Freqs[FreqPos], CaseObj.Floats['cutoff'], CaseObj.Integers['order'])
      else if Kind = 'highpass' then
        Actual := SynthHighpassGain(Freqs[FreqPos], CaseObj.Floats['cutoff'], CaseObj.Integers['order'])
      else if Kind = 'band' then
        Actual := SynthBandGain(Freqs[FreqPos], CaseObj.Floats['center'], CaseObj.Floats['width'])
      else
        Actual := SynthKWeightingGain(Freqs[FreqPos]);
      Inc(CheckCount);
      if (Kind = 'band') and (Expected[FreqPos] < 1e-3) then
      begin
        Error := Abs(Actual - Expected[FreqPos]);
        LargestBandAbsolute := Max(LargestBandAbsolute, Error);
        AssertTrue(Format('band at %g Hz', [Freqs[FreqPos]]), Error <= 1e-12);
      end
      else if Expected[FreqPos] = 0 then
        AssertTrue(Format('%s at %g Hz must be exactly 0', [Kind, Freqs[FreqPos]]), Actual = 0)
      else
      begin
        Error := Abs(Actual - Expected[FreqPos]) / Abs(Expected[FreqPos]);
        LargestRelative := Max(LargestRelative, Error);
        AssertTrue(Format('%s at %g Hz: relative error %.3e', [Kind, Freqs[FreqPos], Error]),
          Error <= 1e-9);
      end;
    end;
  end;
  ReportBlock('responses', CheckCount, LargestRelative, 'relative 1e-9');
  ReportBlock('responses (band below 1e-3)', CheckCount, LargestBandAbsolute, 'absolute 1e-12');
end;

procedure TTestNeuralSynthDsp.TestFilteredPow2;
var
  Fft: TSynthFFT;
  CaseObj, FilterObj: TJSONObject;
  CasePos, CheckCount, Order: integer;
  Kind: string;
  Cutoff, Center, Width, Peak, Error, LargestRelative: Double;
  Input: TSynthChannels;

  function CaseGain(Hz: Double): Double;
  begin
    if Kind = 'lowpass' then Result := SynthLowpassGain(Hz, Cutoff, Order)
    else if Kind = 'highpass' then Result := SynthHighpassGain(Hz, Cutoff, Order)
    else if Kind = 'band' then Result := SynthBandGain(Hz, Center, Width)
    else Result := SynthKWeightingGain(Hz);
  end;

begin
  CheckCount := 0;
  LargestRelative := 0;
  AssertEquals('filtered_pow2 cases', 4, Cases('filtered_pow2').Count);
  for CasePos := 0 to Cases('filtered_pow2').Count - 1 do
  begin
    CaseObj := Cases('filtered_pow2').Objects[CasePos];
    FilterObj := CaseObj.Objects['filter'];
    Kind := FilterObj.Strings['kind'];
    Cutoff := FilterObj.Get('cutoff', 0.0);
    Order := FilterObj.Get('order', 2);
    Center := FilterObj.Get('center', 0.0);
    Width := FilterObj.Get('width', 0.0);
    Input := SynthBuildInput(CaseObj.Objects['input']);
    Peak := PeakOf(Input[0]);
    Error := CompareAbsolute(Self, CaseObj.Strings['name'],
      SynthFiltered(Fft, Input[0], @CaseGain), SynthFloatsOf(CaseObj.Arrays['output']),
      1e-9 * Peak, CheckCount);
    LargestRelative := Max(LargestRelative, Error / Peak);
  end;
  ReportBlock('filtered_pow2', CheckCount, LargestRelative, '1e-9 of the input''s peak');
end;

procedure TTestNeuralSynthDsp.TestToneFilterCircular;
var
  Fft: TSynthFFT;
  CaseObj: TJSONObject;
  CasePos, ChannelPos, CheckCount: integer;
  Output: TSynthChannels;
  Largest: Double;
begin
  CheckCount := 0;
  Largest := 0;
  AssertEquals('tone_filter_circular cases', 2, Cases('tone_filter_circular').Count);
  for CasePos := 0 to Cases('tone_filter_circular').Count - 1 do
  begin
    CaseObj := Cases('tone_filter_circular').Objects[CasePos];
    Output := SynthToneFilter(Fft, SynthBuildInput(CaseObj.Objects['input']),
      CaseObj.Floats['lowpass'], CaseObj.Floats['highpass']);
    for ChannelPos := 0 to High(Output) do
      Largest := Max(Largest, CompareAbsolute(Self, CaseObj.Strings['name'],
        Output[ChannelPos], SynthFloatsOf(CaseObj.Arrays['output'].Arrays[ChannelPos]),
        1e-9, CheckCount));
  end;
  ReportBlock('tone_filter_circular', CheckCount, Largest, 'absolute 1e-9');
end;

procedure TTestNeuralSynthDsp.TestTonePhase;
var
  CaseObj: TJSONObject;
  CasePos, CheckCount: integer;
  Phase: TSynthSignal;
  Largest: Double;
begin
  CheckCount := 0;
  Largest := 0;
  AssertEquals('tone cases', 2, Cases('tone').Count);
  for CasePos := 0 to Cases('tone').Count - 1 do
  begin
    CaseObj := Cases('tone').Objects[CasePos];
    if CaseObj.Elements['hz'].JSONType = jtNumber then
      Phase := SynthTonePhase(CaseObj.Floats['hz'], CaseObj.Integers['n'])
    else
      Phase := SynthTonePhase(SynthBuildInput(CaseObj.Objects['hz'])[0]);
    Largest := Max(Largest, CompareAbsolute(Self, CaseObj.Strings['name'], Phase,
      SynthFloatsOf(CaseObj.Arrays['phase']), 1e-9, CheckCount));
  end;
  ReportBlock('tone', CheckCount, Largest, 'absolute 1e-9');
end;

procedure TTestNeuralSynthDsp.TestFades;
var
  CaseObj: TJSONObject;
  CasePos, CheckCount: integer;
  Largest: Double;
begin
  CheckCount := 0;
  Largest := 0;
  AssertEquals('fades cases', 4, Cases('fades').Count);
  for CasePos := 0 to Cases('fades').Count - 1 do
  begin
    CaseObj := Cases('fades').Objects[CasePos];
    Largest := Max(Largest, CompareAbsolute(Self, 'fades n=' + CaseObj.Strings['n'],
      SynthFades(CaseObj.Integers['n'], CaseObj.Floats['fade_in'], CaseObj.Floats['fade_out']),
      SynthFloatsOf(CaseObj.Arrays['envelope']), 1e-12, CheckCount));
  end;
  ReportBlock('fades', CheckCount, Largest, 'absolute 1e-12');
end;

procedure TTestNeuralSynthDsp.TestBandSweep;
var
  Fft: TSynthFFT;
  CaseObj: TJSONObject;
  CasePos, CheckCount: integer;
  FromHz, ToHz, Largest: Double;

  function CaseCenter(U: Double): Double;
  begin
    Result := FromHz * Power(ToHz / FromHz, U);
  end;

begin
  CheckCount := 0;
  Largest := 0;
  AssertEquals('band_sweep cases', 2, Cases('band_sweep').Count);
  for CasePos := 0 to Cases('band_sweep').Count - 1 do
  begin
    CaseObj := Cases('band_sweep').Objects[CasePos];
    FromHz := CaseObj.Objects['centers'].Floats['from'];
    ToHz := CaseObj.Objects['centers'].Floats['to'];
    Largest := Max(Largest, CompareAbsolute(Self, CaseObj.Strings['name'],
      SynthBandSweep(Fft, SynthBuildInput(CaseObj.Objects['input'])[0], @CaseCenter,
      CaseObj.Floats['width']), SynthFloatsOf(CaseObj.Arrays['output']), 1e-9, CheckCount));
  end;
  ReportBlock('band_sweep', CheckCount, Largest, 'absolute 1e-9');
end;

procedure TTestNeuralSynthDsp.TestLoudnessMomentary;
var
  Fft: TSynthFFT;
  CaseObj: TJSONObject;
  CasePos: integer;
  Largest: Double;
begin
  Largest := 0;
  AssertEquals('loudness_momentary cases', 4, Cases('loudness_momentary').Count);
  for CasePos := 0 to Cases('loudness_momentary').Count - 1 do
  begin
    CaseObj := Cases('loudness_momentary').Objects[CasePos];
    Largest := Max(Largest, CompareLufs(Self, CaseObj.Strings['name'],
      SynthLoudness(Fft, SynthBuildInput(CaseObj.Objects['input'])),
      CaseObj.Elements['lufs'], 1e-6));
  end;
  ReportBlock('loudness_momentary', Cases('loudness_momentary').Count, Largest,
    'absolute 1e-6 LU');
end;

procedure TTestNeuralSynthDsp.TestLoudnessIntegrated;
var
  Fft: TSynthFFT;
  CaseObj: TJSONObject;
  CasePos: integer;
  Largest: Double;
begin
  Largest := 0;
  AssertEquals('loudness_integrated cases', 4, Cases('loudness_integrated').Count);
  for CasePos := 0 to Cases('loudness_integrated').Count - 1 do
  begin
    CaseObj := Cases('loudness_integrated').Objects[CasePos];
    Largest := Max(Largest, CompareLufs(Self, CaseObj.Strings['name'],
      SynthIntegratedLoudness(Fft, SynthBuildInput(CaseObj.Objects['input'])),
      CaseObj.Elements['lufs'], 1e-6));
  end;
  ReportBlock('loudness_integrated', Cases('loudness_integrated').Count, Largest,
    'absolute 1e-6 LU');
end;

procedure TTestNeuralSynthDsp.TestFinishSound;
var
  Fft: TSynthFFT;
  CaseObj: TJSONObject;
  CasePos, CheckCount: integer;
  Output, Expected: TSynthSignal;
  Peak, LargestRelative, LargestLevel: Double;
begin
  CheckCount := 0;
  LargestRelative := 0;
  LargestLevel := 0;
  AssertEquals('finish_sound cases', 2, Cases('finish_sound').Count);
  for CasePos := 0 to Cases('finish_sound').Count - 1 do
  begin
    CaseObj := Cases('finish_sound').Objects[CasePos];
    Output := SynthFinishSound(Fft, SynthBuildInput(CaseObj.Objects['input'])[0],
      CaseObj.Floats['intensity'], CaseObj.Floats['fade_in'], CaseObj.Floats['fade_out']);
    Expected := SynthFloatsOf(CaseObj.Arrays['output']);
    Peak := PeakOf(Expected);
    LargestRelative := Max(LargestRelative, CompareAbsolute(Self, CaseObj.Strings['name'],
      Output, Expected, 2e-7 * Peak, CheckCount) / Peak);
    // Not a fixture rule: the loudness and peak of the output, at finish_music's 1e-4.
    LargestLevel := Max(LargestLevel, CompareLufs(Self, CaseObj.Strings['name'] + ' lufs',
      SynthLoudness(Fft, Output), CaseObj.Elements['lufs'], 1e-4));
    LargestLevel := Max(LargestLevel, Abs(20 * Log10(PeakOf(Output)) - CaseObj.Floats['peak_db']));
    AssertTrue(CaseObj.Strings['name'] + ' peak_db', LargestLevel <= 1e-4);
    Inc(CheckCount, 2);
  end;
  ReportBlock('finish_sound', CheckCount, LargestRelative, '2e-7 of the output''s peak');
  ReportBlock('finish_sound lufs and peak_db', 2 * Cases('finish_sound').Count, LargestLevel,
    'absolute 1e-4, the test''s own');
end;

procedure TTestNeuralSynthDsp.TestFinishMusic;
var
  Fft: TSynthFFT;
  CaseObj: TJSONObject;
  CasePos, ChannelPos, CheckCount: integer;
  Input, Output: TSynthChannels;
  Gain, GainError, LufsError, SampleError: Double;
begin
  CheckCount := 0;
  GainError := 0;
  LufsError := 0;
  SampleError := 0;
  AssertEquals('finish_music cases', 1, Cases('finish_music').Count);
  for CasePos := 0 to Cases('finish_music').Count - 1 do
  begin
    CaseObj := Cases('finish_music').Objects[CasePos];
    Input := SynthBuildInput(CaseObj.Objects['input']);
    Gain := SynthMusicLevelGain(Fft, Input);
    GainError := Max(GainError, Abs(Gain - CaseObj.Floats['gain']) / CaseObj.Floats['gain']);
    AssertTrue('finish_music gain', GainError <= 1e-9);
    Output := SynthFinishMusic(Input, Gain);
    LufsError := Max(LufsError, CompareLufs(Self, 'finish_music lufs_after',
      SynthIntegratedLoudness(Fft, Output), CaseObj.Elements['lufs_after'], 1e-4));
    Inc(CheckCount, 2);
    // Not a fixture rule: the first float32 samples, at 1e-8 absolute.
    for ChannelPos := 0 to High(Output) do
      SampleError := Max(SampleError, CompareAbsolute(Self, 'finish_music first samples',
        Copy(Output[ChannelPos], 0, 8),
        SynthFloatsOf(CaseObj.Arrays['first_samples'].Arrays[ChannelPos]), 1e-8, CheckCount));
  end;
  ReportBlock('finish_music gain', 1, GainError, 'relative 1e-9');
  ReportBlock('finish_music lufs_after', 1, LufsError, 'absolute 1e-4');
  ReportBlock('finish_music first samples', CheckCount - 2, SampleError,
    'absolute 1e-8, the test''s own');
end;

procedure TTestNeuralSynthDsp.TestWavSamples;
var
  Block: TJSONObject;
  Rows, Expected: TJSONArray;
  Channels: TSynthChannels;
  Stream: TMemoryStream;
  FramePos, ChannelPos, SamplePos: integer;
  Sample: smallint;
  Word16: word;
  Word32: longword;
begin
  Block := Dsp.Objects['wav_samples'];
  Rows := Block.Arrays['input'];
  Expected := Block.Arrays['int16'];
  SetLength(Channels, 2);
  for ChannelPos := 0 to 1 do
  begin
    SetLength(Channels[ChannelPos], Rows.Count);
    for FramePos := 0 to Rows.Count - 1 do
      Channels[ChannelPos][FramePos] := Rows.Arrays[FramePos][ChannelPos].AsFloat;
  end;
  Stream := TMemoryStream.Create;
  try
    SynthWriteWav(Stream, Channels);
    AssertEquals('file size', Int64(Block.Integers['header_bytes'] + 2 * Expected.Count), Stream.Size);
    Stream.Position := 4;
    Stream.ReadBuffer(Word32, 4);
    AssertEquals('RIFF size', 36 + 2 * Expected.Count, integer(LEtoN(Word32)));
    Stream.Position := 22;
    Stream.ReadBuffer(Word16, 2);
    AssertEquals('channels', 2, integer(LEtoN(Word16)));
    Stream.ReadBuffer(Word32, 4);
    AssertEquals('sample rate', 48000, integer(LEtoN(Word32)));
    Stream.ReadBuffer(Word32, 4);
    AssertEquals('byte rate', 48000 * 4, integer(LEtoN(Word32)));
    Stream.ReadBuffer(Word16, 2);
    AssertEquals('block align', 4, integer(LEtoN(Word16)));
    Stream.ReadBuffer(Word16, 2);
    AssertEquals('bits per sample', 16, integer(LEtoN(Word16)));
    Stream.Position := 40;
    Stream.ReadBuffer(Word32, 4);
    AssertEquals('data size', 2 * Expected.Count, integer(LEtoN(Word32)));
    Stream.Position := Block.Integers['header_bytes'];
    for SamplePos := 0 to Expected.Count - 1 do
    begin
      Stream.ReadBuffer(Sample, 2);
      AssertEquals('int16 ' + IntToStr(SamplePos), Expected.Integers[SamplePos], integer(LEtoN(Sample)));
    end;
  finally
    Stream.Free;
  end;
  ReportBlock('wav_samples', Expected.Count + 8, 0, 'equal');
end;

procedure TTestNeuralSynthDsp.TestRandomFixedValues;
const
  csSeed0: array[0..2] of QWord = (QWord($99ec5f36cb75f2b4), QWord($bf6e1f784956452a),
    QWord($1a5f849d4933e6e0));
  csSeed7: array[0..2] of QWord = (QWord($b358faf74ef9765a), QWord($475c3d964f482cd2),
    QWord($d6f1d349952c7996));
  csMusicCalm: array[0..2] of QWord = (QWord($75db6fef400995e1), QWord($b8ecb4f209be9544),
    QWord($b984f6465993d4e1));
var
  Rng: TSynthRandom;
  DrawPos: integer;
begin
  // zlib.crc32 of the UTF-8 text, as the original seeds its generators.
  AssertTrue('crc32 of empty', SynthSeedFromText('') = 0);
  AssertTrue('crc32 of abc', SynthSeedFromText('abc') = 891568578);
  AssertTrue('crc32 of music:calm', SynthSeedFromText('music:calm') = 3194675982);
  AssertTrue('crc32 of drum:kick:0.5', SynthSeedFromText('drum:kick:0.5') = 207121461);
  // First draws from a Python model of SplitMix64 + xoshiro256**.
  SynthRandomInit(Rng, 0);
  for DrawPos := 0 to 2 do
    AssertTrue('seed 0 draw ' + IntToStr(DrawPos), SynthRandomNext(Rng) = csSeed0[DrawPos]);
  SynthRandomInit(Rng, 7);
  for DrawPos := 0 to 2 do
    AssertTrue('seed 7 draw ' + IntToStr(DrawPos), SynthRandomNext(Rng) = csSeed7[DrawPos]);
  SynthRandomInit(Rng, 'music:calm');
  for DrawPos := 0 to 2 do
    AssertTrue('music:calm draw ' + IntToStr(DrawPos),
      SynthRandomNext(Rng) = csMusicCalm[DrawPos]);
end;

procedure TTestNeuralSynthDsp.TestRandomSameSeedSameStream;
var
  RngA, RngB: TSynthRandom;
  DrawPos: integer;
begin
  SynthRandomInit(RngA, 12345);
  SynthRandomInit(RngB, 12345);
  for DrawPos := 1 to 1000 do
    AssertTrue('same seed, uniform', SynthRandomUniform(RngA) = SynthRandomUniform(RngB));
  for DrawPos := 1 to 1001 do
    AssertTrue('same seed, normal', SynthRandomNormal(RngA) = SynthRandomNormal(RngB));
  SynthRandomInit(RngA, 'kick:3');
  SynthRandomInit(RngB, 'kick:3');
  for DrawPos := 1 to 1000 do
    AssertTrue('same text seed', SynthRandomInteger(RngA, -5, 9) = SynthRandomInteger(RngB, -5, 9));
end;

procedure TTestNeuralSynthDsp.TestRandomDifferentSeedsDiffer;
var
  RngA, RngB: TSynthRandom;
  DrawPos, EqualCount: integer;
begin
  SynthRandomInit(RngA, 1);
  SynthRandomInit(RngB, 2);
  EqualCount := 0;
  for DrawPos := 1 to 1000 do
    if SynthRandomUniform(RngA) = SynthRandomUniform(RngB) then Inc(EqualCount);
  AssertEquals('seeds 1 and 2 share no uniform draw', 0, EqualCount);
  SynthRandomInit(RngA, 'track:a');
  SynthRandomInit(RngB, 'track:b');
  EqualCount := 0;
  for DrawPos := 1 to 1000 do
    if SynthRandomNext(RngA) = SynthRandomNext(RngB) then Inc(EqualCount);
  AssertEquals('texts a and b share no draw', 0, EqualCount);
end;

procedure TTestNeuralSynthDsp.TestRandomUniformMoments;
const
  csDraws = 200000;
var
  Rng: TSynthRandom;
  Values: TSynthSignal;
  DrawPos: integer;
  Sum, SumSq, Mean, Variance, Value: Double;
begin
  SynthRandomInit(Rng, 'uniform moments');
  Sum := 0;
  SumSq := 0;
  for DrawPos := 1 to csDraws do
  begin
    Value := SynthRandomUniform(Rng);
    AssertTrue('uniform in [0, 1)', (Value >= 0) and (Value < 1));
    Sum := Sum + Value;
    SumSq := SumSq + Value * Value;
  end;
  Mean := Sum / csDraws;
  Variance := SumSq / csDraws - Mean * Mean;
  // 5 standard errors: mean 0.2887/sqrt(n), variance sqrt((1/80 - 1/144)/n).
  WriteLn(Format('synth random uniform: mean %.5f (0.5 +- 0.0033), variance %.5f (0.08333 +- 0.00084)',
    [Mean, Variance]));
  AssertTrue('uniform mean', Abs(Mean - 0.5) <= 0.0033);
  AssertTrue('uniform variance', Abs(Variance - 1 / 12) <= 0.00084);
  Values := SynthRandomUniforms(Rng, 10000, -0.3, 0.7);
  for DrawPos := 0 to High(Values) do
    AssertTrue('uniform in [-0.3, 0.7)', (Values[DrawPos] >= -0.3) and (Values[DrawPos] < 0.7));
end;

procedure TTestNeuralSynthDsp.TestRandomNormalMoments;
const
  csDraws = 200000;
var
  Rng: TSynthRandom;
  Values: TSynthSignal;
  DrawPos: integer;
  Sum, SumSq, Mean, Variance: Double;
begin
  SynthRandomInit(Rng, 'normal moments');
  Values := SynthRandomNormals(Rng, csDraws);
  Sum := 0;
  SumSq := 0;
  for DrawPos := 0 to High(Values) do
  begin
    Sum := Sum + Values[DrawPos];
    SumSq := SumSq + Values[DrawPos] * Values[DrawPos];
  end;
  Mean := Sum / csDraws;
  Variance := SumSq / csDraws - Mean * Mean;
  // 5 standard errors: mean 1/sqrt(n), variance sqrt(2/n).
  WriteLn(Format('synth random normal: mean %.5f (0 +- 0.0112), variance %.5f (1 +- 0.0158)',
    [Mean, Variance]));
  AssertTrue('normal mean', Abs(Mean) <= 0.0112);
  AssertTrue('normal variance', Abs(Variance - 1) <= 0.0158);
  Sum := 0;
  for DrawPos := 1 to 10000 do
    Sum := Sum + SynthRandomNormal(Rng, 3.0, 0.5);
  AssertTrue('normal(3, 0.5) mean', Abs(Sum / 10000 - 3.0) <= 5 * 0.5 / 100);
end;

procedure TTestNeuralSynthDsp.TestRandomBetaMoments;
const
  csDraws = 200000;
  csShapes: array[0..2, 0..1] of Double = ((1.2, 3.0), (0.5, 0.5), (0.001, 0.001));
  // Exact mean and variance, and 5 standard errors of each over csDraws (from the 4th central moment).
  // Beta(0.001, 0.001): both powers of Johnk's method underflow, the log-space branch.
  csMeans: array[0..2] of Double = (0.285714285714, 0.5, 0.5);
  csVariances: array[0..2] of Double = (0.0392464678179, 0.125, 0.249500998004);
  csMeanErrors: array[0..2] of Double = (0.00221, 0.00395, 0.00558);
  csVarianceErrors: array[0..2] of Double = (0.000588, 0.000988, 0.000102);
var
  Rng: TSynthRandom;
  CasePos, DrawPos: integer;
  Sum, SumSq, Mean, Variance, Value: Double;
begin
  for CasePos := 0 to High(csShapes) do
  begin
    SynthRandomInit(Rng, 'beta moments ' + IntToStr(CasePos));
    Sum := 0;
    SumSq := 0;
    for DrawPos := 1 to csDraws do
    begin
      Value := SynthRandomBeta(Rng, csShapes[CasePos, 0], csShapes[CasePos, 1]);
      AssertTrue(Format('beta(%g, %g) %g: finite, in [0, 1]', [csShapes[CasePos, 0], csShapes[CasePos, 1], Value]),
        (Value >= 0) and (Value <= 1));
      Sum := Sum + Value;
      SumSq := SumSq + Value * Value;
    end;
    Mean := Sum / csDraws;
    Variance := SumSq / csDraws - Mean * Mean;
    WriteLn(Format('synth random beta(%g, %g): mean %.5f (%.5f +- %.5f), variance %.6f (%.6f +- %.6f)',
      [csShapes[CasePos, 0], csShapes[CasePos, 1], Mean, csMeans[CasePos], csMeanErrors[CasePos], Variance,
      csVariances[CasePos], csVarianceErrors[CasePos]]));
    AssertTrue('beta mean', Abs(Mean - csMeans[CasePos]) <= csMeanErrors[CasePos]);
    AssertTrue('beta variance', Abs(Variance - csVariances[CasePos]) <= csVarianceErrors[CasePos]);
  end;
end;

procedure TTestNeuralSynthDsp.TestRandomIntegersAndChoice;
const
  csDraws = 70000;
  csChoices: array[0..2] of Double = (-1.0, 0.25, 1.0);
var
  Rng: TSynthRandom;
  Counts: array[-3..3] of integer;
  DrawPos, Value: integer;
  Chosen: Double;
  Raised: boolean;
begin
  SynthRandomInit(Rng, 'integers');
  FillChar(Counts, SizeOf(Counts), 0);
  for DrawPos := 1 to csDraws do
  begin
    Value := SynthRandomInteger(Rng, -3, 4);
    AssertTrue('integer in [-3, 4)', (Value >= -3) and (Value <= 3));
    Inc(Counts[Value]);
  end;
  // Each of 7 values: 10000 expected, 5 standard deviations sqrt(10000 * 6 / 7) = 463.
  for Value := -3 to 3 do
    AssertTrue('integer count of ' + IntToStr(Value), Abs(Counts[Value] - 10000) <= 463);
  for DrawPos := 1 to 1000 do
  begin
    Chosen := SynthRandomChoice(Rng, csChoices);
    AssertTrue('choice from the values', (Chosen = -1.0) or (Chosen = 0.25) or (Chosen = 1.0));
  end;
  AssertTrue('a range of one', SynthRandomInteger(Rng, 5, 6) = 5);
  Raised := false;
  try
    SynthRandomInteger(Rng, 4, 4);
  except
    on E: Exception do Raised := true;
  end;
  AssertTrue('an empty range raises', Raised);
end;

procedure TTestNeuralSynthDsp.TestRandomPermutation;
const
  csCount = 1000;
var
  Rng: TSynthRandom;
  Order: TSynthIndexArray;
  Seen: array of boolean;
  Shuffled: TSynthSignal;
  ItemPos, InPlaceCount: integer;
  Sum: Double;
begin
  SynthRandomInit(Rng, 'permutation');
  Order := SynthRandomPermutation(Rng, csCount);
  AssertEquals('length', csCount, Length(Order));
  SetLength(Seen, csCount);
  InPlaceCount := 0;
  for ItemPos := 0 to csCount - 1 do
  begin
    AssertTrue('in range', (Order[ItemPos] >= 0) and (Order[ItemPos] < csCount));
    AssertFalse('each index once', Seen[Order[ItemPos]]);
    Seen[Order[ItemPos]] := true;
    if Order[ItemPos] = ItemPos then Inc(InPlaceCount);
  end;
  // A uniform permutation leaves about 1 item in place (Poisson, mean 1).
  AssertTrue('shuffled', InPlaceCount <= 10);
  Shuffled := SynthRandomPermutation(Rng, [1.0, 2.0, 4.0, 8.0, 16.0]);
  Sum := 0;
  for ItemPos := 0 to High(Shuffled) do
    Sum := Sum + Shuffled[ItemPos];
  AssertEquals('the values are kept', 31.0, Sum, 0);
  AssertEquals('count 0', 0, Length(SynthRandomPermutation(Rng, 0)));
  AssertEquals('count 1', 0, SynthRandomPermutation(Rng, 1)[0]);
end;

procedure TTestNeuralSynthDsp.TestFFTPlanEviction;
const
  csLengths: array[0..5] of integer = (999, 1000, 1024, 1500, 2048, 777);
var
  Shared, Fresh: TSynthFFT;
  Signal, SharedOut, FreshOut: TSynthSignal;
  LengthPos: integer;

  function Gain(Hz: Double): Double;
  begin
    Result := SynthHighpassGain(Hz, 50.0, 2) * SynthLowpassGain(Hz, 3000.0, 4);
  end;

  // Filters a test signal of Count samples with Shared and with a fresh TSynthFFT.
  procedure CheckLength(Count: integer);
  var
    SamplePos: integer;
  begin
    SetLength(Signal, Count);
    for SamplePos := 0 to Count - 1 do
      Signal[SamplePos] := Sin(0.05 * SamplePos) + 0.3 * Sin(1.7 * SamplePos + 0.2);
    SharedOut := SynthFilteredCircular(Shared, Signal, @Gain);
    SynthFFTRelease(Fresh);
    FreshOut := SynthFilteredCircular(Fresh, Signal, @Gain);
    AssertEquals('length', Count, Length(SharedOut));
    for SamplePos := 0 to Count - 1 do
      AssertTrue(Format('length %d sample %d', [Count, SamplePos]),
        SharedOut[SamplePos] = FreshOut[SamplePos]);
  end;

begin
  for LengthPos := 0 to High(csLengths) do
    CheckLength(csLengths[LengthPos]);
  AssertEquals('plans kept', 4, Length(Shared.Plans));
  AssertTrue('999 was evicted', (Shared.Plans[0].N <> 999) and (Shared.Plans[3].N = 777));
  CheckLength(999);
  AssertTrue('999 is back as the newest plan', Shared.Plans[3].N = 999);
  SynthFFTRelease(Shared);
  AssertEquals('released plans', 0, Length(Shared.Plans));
  AssertEquals('released scratch', 0, Length(Shared.Buffer) + Length(Shared.SpecRe));
  CheckLength(1009);
end;

procedure TTestNeuralSynthDsp.TestFoldedAgainstExact;
const
  csSampleCount = 100003;

  function LowCorner(Hz: Double): Double;
  begin
    Result := SynthHighpassGain(Hz, 20.0, 2) * SynthLowpassGain(Hz, 9000.0, 2);
  end;

var
  Fft: TSynthFFT;
  Signal, Exact, Folded: TSynthSignal;
  SamplePos: integer;
  Error: Double;
begin
  Fft := Default(TSynthFFT);
  SetLength(Signal, csSampleCount);
  for SamplePos := 0 to csSampleCount - 1 do
    Signal[SamplePos] := Sin(2 * Pi * 31 * SamplePos / csSynthRate) + 0.5 * Sin(2 * Pi * 4100 * SamplePos / csSynthRate) +
      Ord(SamplePos mod 9973 = 0);
  try
    AssertEquals('a folded length', 524288, SynthFoldedSize(csSampleCount));
    Exact := SynthFilteredCircular(Fft, Signal, @LowCorner);
    Folded := Copy(Signal);
    SynthFilterFoldedInPlace(Fft, Folded, @LowCorner);
  finally
    SynthFFTRelease(Fft);
  end;
  Error := 0;
  for SamplePos := 0 to csSampleCount - 1 do Error := Max(Error, Abs(Folded[SamplePos] - Exact[SamplePos]));
  WriteLn('folded against exact, 100003 samples, 20 Hz high-pass: largest difference ', FloatToStr(Error));
  AssertTrue('folded equals exact', Error <= 1e-12);
end;

procedure TTestNeuralSynthDsp.TestUnequalChannelsRefused;
var
  Fft: TSynthFFT;
  Channels: TSynthChannels;
  Stream: TMemoryStream;
  RefusedCount: integer;
begin
  SetLength(Channels, 2);
  SetLength(Channels[0], 48000);
  SetLength(Channels[1], 47000);
  RefusedCount := 0;
  try
    SynthLoudness(Fft, Channels);
  except
    on E: Exception do Inc(RefusedCount);
  end;
  try
    SynthIntegratedLoudness(Fft, Channels);
  except
    on E: Exception do Inc(RefusedCount);
  end;
  Stream := TMemoryStream.Create;
  try
    try
      SynthWriteWav(Stream, Channels);
    except
      on E: Exception do Inc(RefusedCount);
    end;
  finally
    Stream.Free;
  end;
  AssertEquals('loudness, integrated loudness and the WAV writer refuse', 3, RefusedCount);
end;

initialization
  RegisterTest(TTestNeuralSynthDsp);

finalization
  FreeAndNil(DspFixture);
end.
